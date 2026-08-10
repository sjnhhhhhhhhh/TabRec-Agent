from __future__ import annotations

import json
import os
import re
import sys
import threading
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from tabrec_agent.deadline import remaining_seconds

from tabrec_agent.integrations.header_parser import (
    assess_header_parse,
    cache_header_parse_plan,
    choose_header_parse_plan,
    discard_header_parse_plan,
)
from tabrec_agent.schemas import RetrievalHit, TableCard, TableIR


DEFAULT_MIMO_ROOT = Path("/Users/sjn/Intern/groupWork/TabRec-agent/MiMoTable-main/MiMoTable-main")


@dataclass(frozen=True)
class RAGSearchResult:
    hits: list[RetrievalHit]
    cards: list[TableCard]
    tables: list[TableIR]


class RetrieverCapacityExceeded(RuntimeError):
    """Every retriever slot is occupied by a call that has not come back."""


# The retriever runs inside the algorithm team's package and talks to their cloud
# BGE-M3 and reranker, so we cannot pass a socket timeout down into it. The only
# ceiling we own is on this side: run it on a bounded pool and stop waiting.
#
# A call we stop waiting for is not cancelled — Python cannot interrupt a blocked
# socket read in another thread. So the slot is released by a done-callback, when
# the work actually finishes, not when we give up on it. That makes the semaphore
# an honest count of occupied threads: a hung upstream fills the pool and every
# later request sheds to the lexical index instead of piling up more threads.
_RETRIEVER_SLOTS = max(1, int(os.environ.get("TABREC_RETRIEVER_SLOTS", "4")))
_retriever_pool = ThreadPoolExecutor(
    max_workers=_RETRIEVER_SLOTS,
    thread_name_prefix="tabrec-retriever",
)
_retriever_slots = threading.Semaphore(_RETRIEVER_SLOTS)
# table_rag is imported by mutating sys.path, which is process-global. Two threads
# doing insert/remove concurrently can drop each other's entry and fail the import.
_SYS_PATH_LOCK = threading.Lock()
DEFAULT_RETRIEVER_TIMEOUT_SECONDS = 25.0


def _resolve_retriever_timeout(explicit: float | None) -> float:
    nominal = (
        explicit
        if explicit is not None
        else float(
            os.environ.get(
                "TABREC_RETRIEVER_TIMEOUT",
                DEFAULT_RETRIEVER_TIMEOUT_SECONDS,
            )
        )
    )
    # Retrieval is the first expensive thing a request does, so it must not be
    # allowed to consume a budget the rest of the run still needs.
    remaining = remaining_seconds()
    if remaining is None:
        return nominal
    return max(0.0, min(nominal, remaining))


def retriever_slots_in_use() -> int:
    """Occupied slots, sampled for the /metrics scrape.

    At the ceiling every new request sheds to the lexical index, so this gauge
    sitting at _RETRIEVER_SLOTS is the signal that the cloud retriever is hung.
    """

    return _RETRIEVER_SLOTS - _retriever_slots._value  # noqa: SLF001


def _with_retriever_timeout(call: Callable[[], Any], *, timeout_seconds: float) -> Any:
    if not _retriever_slots.acquire(blocking=False):
        raise RetrieverCapacityExceeded(
            f"all {_RETRIEVER_SLOTS} retriever slots are occupied"
        )
    future = _retriever_pool.submit(call)
    future.add_done_callback(lambda _: _retriever_slots.release())
    return future.result(timeout=timeout_seconds)


class MiMoRAGAdapter:
    """Adapter over the editable MiMoTable algorithm prototype.

    This is V2's boundary to the RAG side. By default it calls the algorithm
    prototype's full TableRetriever. If that fails, it falls back to a local
    lexical search over chunks.json so the demo backend can still run.
    """

    def __init__(
        self,
        root: Path | None = None,
        max_chunks: int = 80,
        max_table_rows: int | None = None,
    ) -> None:
        self.root = root or Path(os.environ.get("TABREC_MIMO_ROOT", DEFAULT_MIMO_ROOT))
        self.index_dir = self.root / ".table_rag_index"
        self.max_chunks = max_chunks
        self.max_table_rows = max_table_rows or int(
            os.environ.get("TABREC_MAX_TABLE_ROWS", "5000")
        )
        self._chunks: list[dict[str, Any]] | None = None

    @property
    def available(self) -> bool:
        return (self.index_dir / "chunks.json").exists()

    def search(
        self,
        query: str,
        top_k: int = 3,
        *,
        timeout_seconds: float | None = None,
    ) -> RAGSearchResult:
        mode = os.environ.get("TABREC_RAG_MODE", "hybrid").lower()
        if mode in {"hybrid", "full", "mimo"}:
            try:
                result = _with_retriever_timeout(
                    lambda: self._search_full_retriever(query, top_k=top_k),
                    timeout_seconds=_resolve_retriever_timeout(timeout_seconds),
                )
                if result.hits:
                    return result
            except Exception:
                # In hybrid mode a slow or unreachable cloud retriever degrades to
                # the local lexical index rather than failing the request. That
                # fallback predates the timeout; the timeout just gives it a way
                # to trigger on a hang instead of only on an exception.
                if mode in {"full", "mimo"}:
                    raise
        return self._search_lexical(query, top_k=top_k)

    def load_oracle_workbooks(
        self,
        query: str,
        workbook_paths: list[str],
        max_tables: int = 8,
    ) -> RAGSearchResult:
        """Load only benchmark-provided workbooks and rank their sheets locally."""

        candidates: list[tuple[float, TableIR, dict[str, Any]]] = []
        indexed_chunks = self._load_chunks() if self.available else []
        for raw_path in workbook_paths:
            resolved_path = Path(raw_path).expanduser().resolve()
            if not resolved_path.exists():
                raise FileNotFoundError(f"Oracle workbook not found: {resolved_path}")

            try:
                from openpyxl import load_workbook
            except ImportError as error:
                raise RuntimeError("Install openpyxl to parse oracle workbooks.") from error

            workbook = load_workbook(
                resolved_path,
                read_only=False,
                data_only=True,
            )
            sheet_names = list(workbook.sheetnames)
            workbook.close()
            workbook_chunks = _matching_workbook_chunks(
                indexed_chunks,
                resolved_path,
            )

            for sheet_name in sheet_names:
                sheet_chunks = [
                    chunk
                    for chunk in workbook_chunks
                    if str(chunk.get("sheet_name") or "") == sheet_name
                ]
                ranked_chunks = sorted(
                    sheet_chunks,
                    key=lambda chunk: _score_chunk(query, _tokens(query), chunk),
                    reverse=True,
                )
                chunk = ranked_chunks[0] if ranked_chunks else {
                    "workbook_path": str(resolved_path),
                    "sheet_name": sheet_name,
                    "row_start": None,
                    "row_end": None,
                    "text": "",
                    "kind": "oracle_sheet",
                    "embedding_text": "",
                    "lexical_text": "",
                }
                score = _oracle_sheet_score(query, resolved_path, sheet_name, chunk)
                table_id = _table_id(str(resolved_path), sheet_name, chunk)
                parsed_table = self._load_table_ir(
                    table_id=table_id,
                    workbook_path=str(resolved_path),
                    resolved_path=resolved_path,
                    sheet_name=sheet_name,
                    chunk=chunk,
                )
                table = parsed_table.model_copy(
                    update={
                        "confidence": 1.0,
                        "metadata": {
                            **parsed_table.metadata,
                            "oracle_workbook": True,
                        },
                    }
                )
                candidates.append((score, table, chunk))

        candidates.sort(key=lambda item: item[0], reverse=True)
        selected = candidates[:max_tables]
        hits: list[RetrievalHit] = []
        cards: list[TableCard] = []
        tables: list[TableIR] = []
        for rank, (score, table, chunk) in enumerate(selected, start=1):
            hits.append(
                RetrievalHit(
                    table_id=table.table_id,
                    score=round(max(score, 0.001), 4),
                    reason=(
                        "MiMoTable oracle workbook supplied by benchmark; "
                        f"sheet relevance rank {rank}."
                    ),
                )
            )
            card = _card_from_chunk(table, chunk, score)
            if not card.summary:
                card = card.model_copy(
                    update={
                        "summary": (
                            f"Oracle workbook {Path(table.workbook_id).name}, "
                            f"sheet {table.sheet_name}."
                        )
                    }
                )
            cards.append(card)
            tables.append(table)
        return RAGSearchResult(hits=hits, cards=cards, tables=tables)

    def _search_full_retriever(self, query: str, top_k: int = 3) -> RAGSearchResult:
        with _SYS_PATH_LOCK:
            sys.path.insert(0, str(self.root))
            try:
                from table_rag.cli import load_config
                from table_rag.retriever import TableRetriever
            finally:
                try:
                    sys.path.remove(str(self.root))
                except ValueError:
                    pass

        config = load_config(str(self.root / "configs" / "default.yaml"), self.root)
        config.top_workbooks = top_k
        retrieval = TableRetriever(config).search(query)

        hits: list[RetrievalHit] = []
        cards: list[TableCard] = []
        tables: list[TableIR] = []
        for workbook in retrieval.workbooks[:top_k]:
            for sheet in workbook.sheets[:1]:
                if not sheet.chunks:
                    continue
                chunk_hit = sheet.chunks[0]
                chunk = {
                    "chunk_id": chunk_hit.chunk_id,
                    "workbook_path": chunk_hit.workbook_path,
                    "sheet_name": chunk_hit.sheet_name,
                    "row_start": chunk_hit.row_start,
                    "row_end": chunk_hit.row_end,
                    "text": chunk_hit.text,
                    "kind": "row_chunk",
                    "embedding_text": chunk_hit.text,
                    "lexical_text": chunk_hit.text,
                }
                table_id = _table_id(chunk_hit.workbook_path, chunk_hit.sheet_name, chunk)
                resolved_path = self._resolve_workbook_path(chunk_hit.workbook_path)
                table = self._load_table_ir(
                    table_id=table_id,
                    workbook_path=chunk_hit.workbook_path,
                    resolved_path=resolved_path,
                    sheet_name=chunk_hit.sheet_name,
                    chunk=chunk,
                )
                cards.append(_card_from_chunk(table, chunk, chunk_hit.score))
                hits.append(
                    RetrievalHit(
                        table_id=table_id,
                        score=round(float(chunk_hit.score), 4),
                        reason=(
                            "MiMo hybrid RAG hit "
                            "(BGE-M3 dense + BM25 + reranker) "
                            f"from {_basename(chunk_hit.workbook_path)}"
                        ),
                    )
                )
                tables.append(table)

        return RAGSearchResult(hits=hits, cards=cards, tables=tables)

    def _search_lexical(self, query: str, top_k: int = 3) -> RAGSearchResult:
        chunks = self._load_chunks()
        query_tokens = _tokens(query)
        scored = []
        for chunk in chunks:
            score = _score_chunk(query, query_tokens, chunk)
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        workbook_groups: dict[tuple[str, str], list[tuple[float, dict[str, Any]]]] = defaultdict(list)
        for score, chunk in scored[: self.max_chunks]:
            if chunk.get("kind") == "workbook_schema":
                continue
            key = (chunk.get("workbook_path", ""), chunk.get("sheet_name", ""))
            workbook_groups[key].append((score, chunk))

        ranked_groups = sorted(
            workbook_groups.items(),
            key=lambda item: max(score for score, _ in item[1]),
            reverse=True,
        )[:top_k]

        hits: list[RetrievalHit] = []
        cards: list[TableCard] = []
        tables: list[TableIR] = []
        for (workbook_path, sheet_name), group in ranked_groups:
            best_score, best_chunk = max(group, key=lambda item: item[0])
            table_id = _table_id(workbook_path, sheet_name, best_chunk)
            resolved_path = self._resolve_workbook_path(workbook_path)
            table = self._load_table_ir(
                table_id=table_id,
                workbook_path=workbook_path,
                resolved_path=resolved_path,
                sheet_name=sheet_name,
                chunk=best_chunk,
            )
            card = _card_from_chunk(table, best_chunk, best_score)
            hits.append(
                RetrievalHit(
                    table_id=table_id,
                    score=round(float(best_score), 4),
                    reason=f"Fallback lexical RAG hit from {_basename(workbook_path)}",
                )
            )
            cards.append(card)
            tables.append(table)

        return RAGSearchResult(hits=hits, cards=cards, tables=tables)

    def _load_chunks(self) -> list[dict[str, Any]]:
        if self._chunks is None:
            path = self.index_dir / "chunks.json"
            if not path.exists():
                raise FileNotFoundError(f"RAG chunks index not found: {path}")
            self._chunks = json.loads(path.read_text(encoding="utf-8"))
        return self._chunks

    def _resolve_workbook_path(self, workbook_path: str) -> Path | None:
        path = Path(workbook_path)
        if path.exists():
            return path

        file_name = _basename(workbook_path)
        language = "english" if "\\english\\" in workbook_path.lower() or "/english/" in workbook_path.lower() else "chinese"
        candidates = [
            self.root / "data" / "data" / language / "spreadsheet" / file_name,
            self.root / "data" / language / "spreadsheet" / file_name,
            self.root / "data" / "data" / "chinese" / "spreadsheet" / file_name,
            self.root / "data" / "data" / "english" / "spreadsheet" / file_name,
        ]
        return next((candidate for candidate in candidates if candidate.exists()), None)

    def _load_table_ir(
        self,
        table_id: str,
        workbook_path: str,
        resolved_path: Path | None,
        sheet_name: str,
        chunk: dict[str, Any],
    ) -> TableIR:
        if resolved_path is None:
            return TableIR(
                table_id=table_id,
                workbook_id=workbook_path,
                sheet_id=sheet_name,
                sheet_name=sheet_name,
                cell_range=f"{chunk.get('row_start', 1)}:{chunk.get('row_end', 1)}",
                title=_basename(workbook_path),
                columns=_columns_from_chunk(chunk) or ["text"],
                rows=[{"text": chunk.get("text", "")[:2000]}],
                confidence=0.35,
                metadata={"source_path": workbook_path, "resolved": False},
            )

        try:
            from openpyxl import load_workbook
        except ImportError as error:
            raise RuntimeError("Install openpyxl to parse retrieved Excel workbooks.") from error

        workbook = load_workbook(resolved_path, read_only=False, data_only=True)
        sheet = (
            workbook[sheet_name]
            if sheet_name in workbook.sheetnames
            else workbook[workbook.sheetnames[0]]
        )
        raw_rows = _sheet_rows_with_merged_headers(
            sheet,
            max_rows=self.max_table_rows + 16,
        )
        title = _basename(workbook_path)
        header_rows: list[int] = []
        data_start = 1
        parser_name = "merged_multilevel_header_v2"
        parser_source = "rule"
        parser_issues: list[str] = []
        detected_regions: list[dict[str, Any]] = []
        min_row = 1
        min_col = 1
        max_col = max(sheet.max_column, 1)
        region_max_row = min(sheet.max_row, len(raw_rows))
        if not raw_rows:
            rows: list[dict[str, Any]] = []
            columns = _columns_from_chunk(chunk) or ["empty"]
        else:
            start_hint = _safe_positive_int(chunk.get("row_start"))
            matrix_plan = _infer_horizontal_matrix_structure(raw_rows)
            if matrix_plan:
                title_rows, header_rows, data_start = matrix_plan
                parser_name = "horizontal_matrix_header_v1"
                parser_source = "rule_matrix"
            else:
                title_rows, header_rows, data_start = _infer_structure(
                    raw_rows,
                    scan_rows=12,
                    start_hint=start_hint,
                )
            if matrix_plan:
                columns, rows = _materialize_horizontal_matrix(
                    raw_rows,
                    entity_row=header_rows[-2],
                    descriptor_row=header_rows[-1],
                    data_start=data_start,
                    max_row=region_max_row,
                )
            else:
                columns, rows = _materialize_region(
                    raw_rows,
                    header_rows=header_rows,
                    data_start=data_start,
                    min_col=min_col,
                    max_col=max_col,
                    max_row=region_max_row,
                    max_table_rows=self.max_table_rows,
                )
            parser_issues = assess_header_parse(
                columns,
                rows,
                raw_rows,
                data_start,
            )
            if matrix_plan:
                parser_issues = [
                    *parser_issues,
                    "orientation_inferred_by_rule",
                ]
            rule_plan = {
                "min_row": min_row,
                "max_row": region_max_row,
                "min_col": min_col,
                "max_col": max_col,
                "title_rows": title_rows,
                "header_rows": header_rows,
                "data_start_row": data_start,
            }
            model_plan = None
            if not matrix_plan:
                model_plan = choose_header_parse_plan(
                    workbook_path=resolved_path,
                    sheet=sheet,
                    raw_rows=raw_rows,
                    rule_plan=rule_plan,
                    quality_issues=parser_issues,
                )
            if model_plan:
                rule_state = {
                    "min_row": min_row,
                    "region_max_row": region_max_row,
                    "min_col": min_col,
                    "max_col": max_col,
                    "title_rows": title_rows,
                    "header_rows": header_rows,
                    "data_start": data_start,
                    "columns": columns,
                    "rows": rows,
                    "issues": parser_issues,
                }
                min_row = int(model_plan["min_row"])
                region_max_row = min(int(model_plan["max_row"]), len(raw_rows))
                min_col = int(model_plan["min_col"])
                max_col = int(model_plan["max_col"])
                title_rows = [int(value) for value in model_plan.get("title_rows", [])]
                header_rows = [int(value) for value in model_plan["header_rows"]]
                data_start = int(model_plan["data_start_row"])
                detected_regions = list(model_plan.get("regions") or [])
                columns, rows = _materialize_region(
                    raw_rows,
                    header_rows=header_rows,
                    data_start=data_start,
                    min_col=min_col,
                    max_col=max_col,
                    max_row=region_max_row,
                    max_table_rows=self.max_table_rows,
                )
                parser_name = "hybrid_header_parser_v1"
                parser_source = str(model_plan.get("source") or "llm")
                remaining_issues = assess_header_parse(
                    columns,
                    rows,
                    raw_rows[min_row - 1 : region_max_row],
                    max(1, data_start - min_row + 1),
                )
                if _parse_quality_improved(parser_issues, remaining_issues):
                    parser_issues = remaining_issues
                    cache_header_parse_plan(resolved_path, sheet.title, model_plan)
                else:
                    min_row = rule_state["min_row"]
                    region_max_row = rule_state["region_max_row"]
                    min_col = rule_state["min_col"]
                    max_col = rule_state["max_col"]
                    title_rows = rule_state["title_rows"]
                    header_rows = rule_state["header_rows"]
                    data_start = rule_state["data_start"]
                    columns = rule_state["columns"]
                    rows = rule_state["rows"]
                    parser_issues = rule_state["issues"]
                    detected_regions = []
                    parser_name = "merged_multilevel_header_v2"
                    parser_source = "rule_after_llm_rejection"
                    discard_header_parse_plan(resolved_path, sheet.title)

            title_parts = _title_parts(
                raw_rows,
                title_rows,
                min_col=min_col,
                max_col=max_col,
            )
            if title_parts:
                title = " | ".join(title_parts[:4])

        from openpyxl.utils import get_column_letter

        cell_min_row = min(header_rows) if header_rows else min_row
        cell_max_row = min(region_max_row, data_start - 1 + len(rows))
        workbook.close()
        return TableIR(
            table_id=table_id,
            workbook_id=str(resolved_path),
            sheet_id=sheet.title,
            sheet_name=sheet.title,
            cell_range=(
                f"{get_column_letter(min_col)}{max(cell_min_row, 1)}:"
                f"{get_column_letter(max_col)}{max(cell_max_row, 1)}"
            ),
            title=title,
            columns=columns,
            rows=rows,
            confidence=0.9 if parser_source.startswith("llm") and not parser_issues else 0.8,
            metadata={
                "source_path": workbook_path,
                "resolved_path": str(resolved_path),
                "chunk_row_range": [chunk.get("row_start"), chunk.get("row_end")],
                "chunk_kind": chunk.get("kind"),
                "header_rows": header_rows,
                "data_start_row": data_start,
                "parser": parser_name,
                "parser_source": parser_source,
                "parser_issues": parser_issues,
                "detected_regions": detected_regions,
                "region": {
                    "min_row": min_row,
                    "max_row": region_max_row,
                    "min_col": min_col,
                    "max_col": max_col,
                },
            },
        )


def search_mimo_rag(
    query: str,
    top_k: int = 3,
    *,
    timeout_seconds: float | None = None,
) -> RAGSearchResult:
    return MiMoRAGAdapter().search(
        query,
        top_k=top_k,
        timeout_seconds=timeout_seconds,
    )


def _matching_workbook_chunks(
    chunks: list[dict[str, Any]],
    workbook_path: Path,
) -> list[dict[str, Any]]:
    file_name = workbook_path.name.lower()
    normalized_path = str(workbook_path).replace("\\", "/").lower()
    language = (
        "english"
        if "/english/" in normalized_path
        else "chinese"
        if "/chinese/" in normalized_path
        else ""
    )
    matches = []
    for chunk in chunks:
        chunk_path = str(chunk.get("workbook_path") or "").replace("\\", "/").lower()
        if _basename(chunk_path).lower() != file_name:
            continue
        if language and f"/{language}/" not in chunk_path:
            continue
        matches.append(chunk)
    return matches


def _oracle_sheet_score(
    query: str,
    workbook_path: Path,
    sheet_name: str,
    chunk: dict[str, Any],
) -> float:
    query_tokens = _tokens(query)
    score = _score_chunk(query, query_tokens, chunk)
    identity = f"{workbook_path.stem} {sheet_name}".lower()
    identity_tokens = _tokens(identity)
    score += 0.35 * len(query_tokens & identity_tokens)
    if workbook_path.stem.lower() in query.lower():
        score += 2.0
    if sheet_name.lower() in query.lower():
        score += 1.0
    return max(score, 0.001)


def _score_chunk(query: str, query_tokens: set[str], chunk: dict[str, Any]) -> float:
    text = " ".join(
        str(chunk.get(key, ""))
        for key in ("workbook_path", "sheet_name", "text", "embedding_text", "lexical_text")
    ).lower()
    text_tokens = _tokens(text)
    if not query_tokens or not text_tokens:
        return 0.0
    overlap = query_tokens & text_tokens
    score = len(overlap) / max(len(query_tokens), 1)
    for token in query_tokens:
        if len(token) >= 2 and token in text:
            score += 0.25
    if chunk.get("kind") == "sheet_schema":
        score += 0.08
    elif chunk.get("kind") == "row_chunk":
        score += 0.04

    workbook_name = _basename(chunk.get("workbook_path", ""))
    name_overlap = query_tokens & _tokens(workbook_name)
    score += 0.4 * len(name_overlap)
    if workbook_name.lower() in query.lower():
        score += 2.0
    return score


def _tokens(text: str) -> set[str]:
    text = str(text).lower()
    tokens = set(re.findall(r"[a-z0-9_]+", text))
    cjk = re.findall(r"[\u4e00-\u9fff]+", text)
    for segment in cjk:
        if len(segment) == 1:
            tokens.add(segment)
            continue
        tokens.update(segment[index : index + 2] for index in range(len(segment) - 1))
        tokens.add(segment)
    return {token for token in tokens if token.strip()}


def _table_id(workbook_path: str, sheet_name: str, chunk: dict[str, Any]) -> str:
    seed = f"{_basename(workbook_path)}::{sheet_name}::{chunk.get('row_start')}::{chunk.get('row_end')}"
    return re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+", "_", seed).strip("_")[:120]


def _card_from_chunk(table: TableIR, chunk: dict[str, Any], score: float) -> TableCard:
    return TableCard(
        table_id=table.table_id,
        workbook_id=table.workbook_id,
        sheet_name=table.sheet_name,
        title=table.title,
        # README states TableCard.columns is the complete column list, and the
        # planner plans against it. Truncating it here made columns 25+ invisible.
        columns=table.columns,
        summary=str(chunk.get("text", ""))[:800],
        keywords=list(_tokens(str(chunk.get("lexical_text") or chunk.get("text") or "")))[:20],
        sample_rows=table.rows[:3],
        embedding_text=str(chunk.get("embedding_text") or chunk.get("text") or ""),
        unit_notes=f"score={score:.4f}",
    )


def _columns_from_chunk(chunk: dict[str, Any]) -> list[str]:
    text = str(chunk.get("text", ""))
    matches = re.findall(r"(?:^|\s|\|)(\d+):([^|]+)", text)
    columns = [value.strip() for _, value in matches]
    return _unique_columns([value for value in columns if value])


def _sheet_rows_with_merged_headers(sheet: Any, max_rows: int) -> list[list[Any]]:
    merged_values: dict[tuple[int, int], Any] = {}
    for merged in sheet.merged_cells.ranges:
        value = _clean_cell(sheet.cell(merged.min_row, merged.min_col).value)
        for row_number in range(merged.min_row, merged.max_row + 1):
            for column_number in range(merged.min_col, merged.max_col + 1):
                merged_values[(row_number, column_number)] = value

    rows: list[list[Any]] = []
    limit = min(sheet.max_row, max_rows)
    for row_number in range(1, limit + 1):
        row = [
            merged_values.get(
                (row_number, column_number),
                _clean_cell(sheet.cell(row_number, column_number).value),
            )
            for column_number in range(1, sheet.max_column + 1)
        ]
        while row and row[-1] in (None, ""):
            row.pop()
        rows.append(row)
    while rows and not any(value not in (None, "") for value in rows[-1]):
        rows.pop()
    return rows


def _infer_structure(
    rows: list[list[Any]],
    scan_rows: int,
    start_hint: int | None = None,
) -> tuple[list[int], list[int], int]:
    if start_hint is not None:
        scan_start = min(max(start_hint, 1), max(len(rows), 1))
        limit = min(len(rows), scan_start + 6)
        data_start = limit + 1
        for row_number in range(scan_start, limit + 1):
            row = rows[row_number - 1]
            values = [value for value in row if value not in (None, "")]
            numeric_or_code = sum(_is_numeric_or_code(value) for value in values)
            numeric_ratio = numeric_or_code / max(len(values), 1)
            if numeric_or_code >= 1 and numeric_ratio >= 0.3:
                if _repeated_neighbor_row(rows, row_number):
                    continue
                data_start = row_number
                break

        header_rows = []
        for row_number in range(data_start - 1, max(0, data_start - 4), -1):
            if row_number < 1:
                break
            values = [
                value
                for value in rows[row_number - 1]
                if value not in (None, "")
            ]
            if not values:
                break
            normalized_values = {_normalize_header_label(value) for value in values}
            if len(normalized_values) == 1 and header_rows:
                break
            header_rows.append(row_number)
        header_rows.reverse()
        if header_rows:
            return [], header_rows, data_start

    limit = min(len(rows), scan_rows)
    data_start = limit + 1
    for row_number, row in enumerate(rows[:limit], start=1):
        values = [value for value in row if value not in (None, "")]
        numeric_or_code = sum(_is_numeric_or_code(value) for value in values)
        numeric_ratio = numeric_or_code / max(len(values), 1)
        if row_number > 1 and numeric_or_code >= 1 and numeric_ratio >= 0.3:
            if _repeated_neighbor_row(rows, row_number):
                continue
            data_start = row_number
            break

    prefix_rows = list(range(1, data_start))
    title_rows = []
    for row_number in prefix_rows:
        values = [
            str(value).strip()
            for value in rows[row_number - 1]
            if value not in (None, "")
        ]
        unique_values = set(values)
        if len(unique_values) == 1 or (
            len(unique_values) <= 2 and len(values) <= 2
        ):
            title_rows.append(row_number)
    header_rows = [row_number for row_number in prefix_rows if row_number not in title_rows]
    if not header_rows and prefix_rows:
        header_rows = [prefix_rows[-1]]
        title_rows = prefix_rows[:-1]
    if not header_rows:
        header_rows = [1]
        data_start = min(2, len(rows) + 1)
    return title_rows, header_rows, data_start


def _infer_horizontal_matrix_structure(
    rows: list[list[Any]],
) -> tuple[list[int], list[int], int] | None:
    """Recognize sheets where entities are columns and attributes are rows."""

    limit = min(len(rows) - 2, 10)
    for row_number in range(2, limit + 1):
        current = rows[row_number - 1]
        following = rows[row_number]
        if max(len(current), len(following)) < 7:
            continue
        if _normalized_non_empty_row(current) == _normalized_non_empty_row(following):
            continue
        if _numbered_label_count(current) < 4:
            continue
        if _numbered_label_count(following) < 4:
            continue
        data_probe = rows[row_number + 1]
        if sum(value not in (None, "") for value in data_probe) < 4:
            continue
        header_start = max(1, row_number - 1)
        title_rows = [
            index
            for index in range(1, header_start)
            if any(value not in (None, "") for value in rows[index - 1])
        ]
        return title_rows, list(range(header_start, row_number + 2)), row_number + 2
    return None


def _numbered_label_count(row: list[Any]) -> int:
    groups: dict[str, set[int]] = defaultdict(set)
    for value in row:
        if not isinstance(value, str):
            continue
        text = value.strip()
        match = re.fullmatch(r"([^\d]+?)(\d+)", text)
        if match:
            groups[match.group(1)].add(int(match.group(2)))
    return max((len(numbers) for numbers in groups.values()), default=0)


def _flatten_columns(rows: list[list[Any]], header_rows: list[int]) -> list[str]:
    width = max((len(row) for row in rows), default=0)
    columns = []
    for column_index in range(width):
        labels = []
        for row_number in header_rows:
            row = rows[row_number - 1]
            value = row[column_index] if column_index < len(row) else ""
            label = _normalize_header_label(value)
            if label and label not in labels:
                labels.append(label)
        columns.append(" > ".join(labels) if labels else f"column_{column_index + 1}")
    return columns


def _materialize_region(
    raw_rows: list[list[Any]],
    *,
    header_rows: list[int],
    data_start: int,
    min_col: int,
    max_col: int,
    max_row: int,
    max_table_rows: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    region_rows = [row[min_col - 1 : max_col] for row in raw_rows]
    columns = _unique_columns(_flatten_columns(region_rows, header_rows))
    rows: list[dict[str, Any]] = []
    stop = min(max_row, data_start - 1 + max_table_rows)
    for raw in region_rows[data_start - 1 : stop]:
        row = {
            columns[index]
            if index < len(columns)
            else f"column_{index + 1}": _clean_cell(value)
            for index, value in enumerate(raw[: len(columns)])
        }
        if any(value not in (None, "") for value in row.values()):
            rows.append(row)
    return _drop_empty_columns(columns, rows)


def _materialize_horizontal_matrix(
    raw_rows: list[list[Any]],
    *,
    entity_row: int,
    descriptor_row: int,
    data_start: int,
    max_row: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    entity_values = raw_rows[entity_row - 1]
    descriptor_values = raw_rows[descriptor_row - 1]
    entity_columns = [
        index
        for index, value in enumerate(entity_values)
        if re.fullmatch(r".+?\d+", str(value).strip())
    ]
    if not entity_columns:
        return [], []

    first_entity_column = min(entity_columns)
    attribute_labels = []
    attribute_rows = []
    for row_number in range(data_start, min(max_row, len(raw_rows)) + 1):
        row = raw_rows[row_number - 1]
        labels = [
            str(value).strip()
            for value in row[:first_entity_column]
            if value not in (None, "")
        ]
        if not labels:
            continue
        attribute_labels.append(" > ".join(dict.fromkeys(labels)))
        attribute_rows.append(row_number)
    attribute_labels = _unique_columns(attribute_labels)
    columns = ["项目", "摘要", *attribute_labels]

    records = []
    for column_index in entity_columns:
        record: dict[str, Any] = {
            "项目": _clean_cell(entity_values[column_index]),
            "摘要": _clean_cell(
                descriptor_values[column_index]
                if column_index < len(descriptor_values)
                else None
            ),
        }
        for label, row_number in zip(attribute_labels, attribute_rows):
            row = raw_rows[row_number - 1]
            record[label] = _clean_cell(
                row[column_index] if column_index < len(row) else None
            )
        records.append(record)
    return _drop_empty_columns(columns, records)


def _title_parts(
    raw_rows: list[list[Any]],
    title_rows: list[int],
    *,
    min_col: int,
    max_col: int,
) -> list[str]:
    title_parts: list[str] = []
    for row_number in title_rows:
        if not 1 <= row_number <= len(raw_rows):
            continue
        values = [
            str(value).strip()
            for value in raw_rows[row_number - 1][min_col - 1 : max_col]
            if value not in (None, "")
        ]
        title_parts.extend(value for value in values if value not in title_parts)
    return title_parts


def _is_numeric_or_code(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, date):
        return True
    if isinstance(value, (int, float)):
        return True
    text = str(value).strip()
    normalized = text.replace(",", "").replace("%", "").strip()
    if re.fullmatch(r"[-+]?\d+(\.\d+)?", normalized):
        return True
    if re.fullmatch(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:\s+\d{1,2}:\d{2}:\d{2})?", text):
        return True
    if re.fullmatch(r"[￥$¥][-+]?\d[\d,]*(?:\.\d+)?", text):
        return True
    return bool(
        re.search(r"\d", text)
        and re.match(r"[A-Za-z\u4e00-\u9fff]", text)
    )


def _repeated_neighbor_row(rows: list[list[Any]], row_number: int) -> bool:
    current = _normalized_non_empty_row(rows[row_number - 1])
    if len(current) < 3:
        return False
    previous = (
        _normalized_non_empty_row(rows[row_number - 2])
        if row_number > 1
        else []
    )
    following = (
        _normalized_non_empty_row(rows[row_number])
        if row_number < len(rows)
        else []
    )
    return current == previous or current == following


def _normalized_non_empty_row(row: list[Any]) -> list[str]:
    return [str(value).strip() for value in row if value not in (None, "")]


def _parse_quality_improved(before: list[str], after: list[str]) -> bool:
    severity = {
        "empty_table": 5,
        "data_rows_folded_into_headers": 4,
        "data_values_in_headers": 4,
        "data_value_used_as_column_name": 4,
        "multiple_table_regions": 3,
        "header_continuation_parsed_as_data": 3,
        "repeated_header_rows_parsed_as_data": 3,
        "mostly_generic_columns": 2,
    }
    before_score = sum(severity.get(issue, 1) for issue in before)
    after_score = sum(severity.get(issue, 1) for issue in after)
    blocking = {
        "empty_table",
        "data_rows_folded_into_headers",
        "data_values_in_headers",
        "data_value_used_as_column_name",
        "multiple_table_regions",
        "header_continuation_parsed_as_data",
        "repeated_header_rows_parsed_as_data",
    }
    return after_score < before_score and not (set(after) & blocking)


def _drop_empty_columns(
    columns: list[str],
    rows: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]]]:
    active = [
        column
        for column in columns
        if any(row.get(column) not in (None, "") for row in rows)
    ]
    return active, [{column: row.get(column, "") for column in active} for row in rows]


def _normalize_header_label(value: Any) -> str:
    if value in (None, ""):
        return ""
    return re.sub(r"\s+", "", str(value).strip())


def _safe_positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _unique_columns(columns: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    output = []
    for index, column in enumerate(columns):
        base = column or f"column_{index + 1}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        output.append(base if count == 1 else f"{base}_{count}")
    return output


def _clean_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return value


def _basename(path: str) -> str:
    return re.split(r"[\\/]", str(path))[-1]
