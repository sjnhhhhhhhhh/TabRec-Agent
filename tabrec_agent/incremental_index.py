from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from rank_bm25 import BM25Okapi


@dataclass(frozen=True)
class _AlgorithmRuntime:
    config: Any
    parse_workbook: Callable[..., Any]
    build_workbook_chunks: Callable[..., Any]
    model_factory: Callable[..., Any]
    lexical_tokens: Callable[[str], list[str]]


class IncrementalTableIndexBuilder:
    """Reuse unchanged dense vectors while rebuilding global lexical statistics."""

    _COMPATIBILITY_FIELDS = (
        "schema_version",
        "representation_version",
        "model_provider",
        "embedding_model",
        "header_rows",
        "chunk_rows",
        "chunk_overlap",
        "max_chunk_characters",
    )

    def __init__(self, root: Path, current_index_dir: Path) -> None:
        self.root = root.expanduser().resolve()
        self.current_index_dir = current_index_dir.expanduser().resolve()

    def build(self, staging_dir: Path) -> dict[str, Any]:
        started = time.perf_counter()
        runtime = self._load_algorithm_runtime()
        workbooks = self._workbooks(runtime.config)
        current_records = [
            self._file_record(language, path) for language, path in workbooks
        ]
        current_by_key = self._unique_records(current_records, "current knowledge root")

        old_manifest = self._read_json(self.current_index_dir / "manifest.json", {})
        expected_manifest = self._manifest(runtime.config, current_records)
        compatible = self._compatible(old_manifest, expected_manifest)
        old_by_key = self._manifest_records(old_manifest) if compatible else {}

        unchanged_keys = {
            key
            for key, record in current_by_key.items()
            if key in old_by_key and record["sha256"] == old_by_key[key].get("sha256")
        }
        added_keys = set(current_by_key) - set(old_by_key)
        modified_keys = {
            key
            for key in set(current_by_key) & set(old_by_key)
            if current_by_key[key]["sha256"] != old_by_key[key].get("sha256")
        }
        deleted_keys = set(old_by_key) - set(current_by_key)

        if (
            compatible
            and not added_keys
            and not modified_keys
            and not deleted_keys
            and self._complete_index(self.current_index_dir)
        ):
            shutil.copytree(self.current_index_dir, staging_dir)
            return {
                "mode": "reused",
                "reused": True,
                "workbooks": len(workbooks),
                "chunks": self._chunk_count(self.current_index_dir),
                "embedded_workbooks": 0,
                "embedded_chunks": 0,
                "reused_chunks": self._chunk_count(self.current_index_dir),
                "bm25_rebuilt": False,
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
            }

        reused_by_key: dict[str, tuple[list[dict[str, Any]], list[np.ndarray]]] = {}
        if compatible and self._complete_index(self.current_index_dir):
            reused_by_key = self._load_reusable_chunks(
                unchanged_keys,
                current_by_key,
            )

        missing_reuse = unchanged_keys - set(reused_by_key)
        modified_keys.update(missing_reuse)
        unchanged_keys.difference_update(missing_reuse)

        chunks_by_key: dict[str, list[dict[str, Any]]] = {
            key: values[0] for key, values in reused_by_key.items()
        }
        vectors_by_key: dict[str, list[np.ndarray]] = {
            key: values[1] for key, values in reused_by_key.items()
        }

        changed_workbooks = [
            (language, path)
            for language, path in workbooks
            if self._workbook_key(path, language) not in unchanged_keys
        ]
        new_chunk_groups: list[tuple[str, list[dict[str, Any]]]] = []
        for language, path in changed_workbooks:
            generated = runtime.build_workbook_chunks(
                path,
                language,
                runtime.parse_workbook(path),
                runtime.config,
            )
            chunk_dicts = [chunk.to_dict() for chunk in generated]
            if not chunk_dicts:
                raise ValueError(f"Workbook produced no chunks: {path}")
            key = self._workbook_key(path, language)
            chunks_by_key[key] = chunk_dicts
            new_chunk_groups.append((key, chunk_dicts))

        embedded_chunks = sum(len(items) for _, items in new_chunk_groups)
        if embedded_chunks:
            model = runtime.model_factory(runtime.config)
            embedding_texts = [
                chunk.get("embedding_text") or chunk.get("text") or ""
                for _, items in new_chunk_groups
                for chunk in items
            ]
            batches = [
                embedding_texts[index : index + 16]
                for index in range(0, len(embedding_texts), 16)
            ]
            embedded = np.vstack([model.embed(batch) for batch in batches]).astype(
                np.float32
            )
            cursor = 0
            for key, items in new_chunk_groups:
                count = len(items)
                vectors_by_key[key] = [
                    vector for vector in embedded[cursor : cursor + count]
                ]
                cursor += count

        all_chunks: list[dict[str, Any]] = []
        all_vectors: list[np.ndarray] = []
        for language, path in workbooks:
            key = self._workbook_key(path, language)
            workbook_chunks = chunks_by_key.get(key) or []
            workbook_vectors = vectors_by_key.get(key) or []
            if len(workbook_chunks) != len(workbook_vectors):
                raise ValueError(
                    f"Chunk/vector count mismatch for {path.name}: "
                    f"{len(workbook_chunks)} != {len(workbook_vectors)}"
                )
            all_chunks.extend(workbook_chunks)
            all_vectors.extend(workbook_vectors)

        if not all_chunks or not all_vectors:
            raise ValueError("The configured workbooks produced no indexable chunks.")
        vector_matrix = np.vstack(all_vectors).astype(np.float32)
        if vector_matrix.ndim != 2:
            raise ValueError("Dense vectors must be a two-dimensional matrix.")

        staging_dir.mkdir(parents=True, exist_ok=False)
        self._write_dense_index(staging_dir / "dense.faiss", vector_matrix)
        tokenized = [
            runtime.lexical_tokens(chunk.get("lexical_text") or chunk.get("text") or "")
            for chunk in all_chunks
        ]
        lexical = BM25Okapi(tokenized)
        (staging_dir / "chunks.json").write_text(
            json.dumps(all_chunks, ensure_ascii=False),
            encoding="utf-8",
        )
        with (staging_dir / "bm25.pkl").open("wb") as output:
            pickle.dump(lexical, output, protocol=pickle.HIGHEST_PROTOCOL)
        (staging_dir / "manifest.json").write_text(
            json.dumps(expected_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        reused_chunks = len(all_chunks) - embedded_chunks
        return {
            "mode": "incremental" if reused_chunks else "full",
            "reused": False,
            "workbooks": len(workbooks),
            "chunks": len(all_chunks),
            "added_workbooks": len(added_keys),
            "modified_workbooks": len(modified_keys),
            "deleted_workbooks": len(deleted_keys),
            "embedded_workbooks": len(changed_workbooks),
            "embedded_chunks": embedded_chunks,
            "reused_chunks": reused_chunks,
            "bm25_rebuilt": True,
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
        }

    def _load_algorithm_runtime(self) -> _AlgorithmRuntime:
        sys.path.insert(0, str(self.root))
        try:
            from table_rag.cli import load_config
            from table_rag.excel_parser import parse_workbook
            from table_rag.models import LocalModels
            from table_rag.representation import build_workbook_chunks
            from table_rag.text import lexical_tokens
        finally:
            try:
                sys.path.remove(str(self.root))
            except ValueError:
                pass
        config_path = self.root / "configs" / "default.yaml"
        return _AlgorithmRuntime(
            config=load_config(str(config_path), self.root),
            parse_workbook=parse_workbook,
            build_workbook_chunks=build_workbook_chunks,
            model_factory=LocalModels,
            lexical_tokens=lexical_tokens,
        )

    @staticmethod
    def _workbooks(config: Any) -> list[tuple[str, Path]]:
        found: list[tuple[str, Path]] = []
        for language, root in config.knowledge_roots().items():
            if not root.is_dir():
                continue
            found.extend(
                (language, path)
                for path in root.rglob("*.xlsx")
                if not path.name.startswith("~$")
            )
        if not found:
            raise FileNotFoundError("No .xlsx files found in configured knowledge roots.")
        return sorted(found, key=lambda item: str(item[1]).lower())

    @staticmethod
    def _file_record(language: str, path: Path) -> dict[str, Any]:
        return {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size": path.stat().st_size,
            "language": language,
        }

    def _manifest(self, config: Any, records: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "schema_version": 4,
            "representation_version": "schema-first-v1",
            "model_provider": config.model_provider,
            "embedding_model": config.embedding_model,
            "header_rows": config.header_rows,
            "chunk_rows": config.chunk_rows,
            "chunk_overlap": config.chunk_overlap,
            "max_chunk_characters": config.max_chunk_characters,
            "files": [
                {key: record[key] for key in ("path", "sha256", "size")}
                for record in records
            ],
        }

    def _manifest_records(self, manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
        records: dict[str, dict[str, Any]] = {}
        for item in manifest.get("files") or []:
            path = str(item.get("path") or "")
            key = self._workbook_key(path, self._language_from_path(path))
            if key in records:
                raise ValueError(f"Duplicate workbook identity in manifest: {key}")
            records[key] = dict(item)
        return records

    def _unique_records(
        self,
        records: list[dict[str, Any]],
        source: str,
    ) -> dict[str, dict[str, Any]]:
        values: dict[str, dict[str, Any]] = {}
        for record in records:
            key = self._workbook_key(record["path"], record["language"])
            if key in values:
                raise ValueError(f"Duplicate workbook identity in {source}: {key}")
            values[key] = record
        return values

    def _load_reusable_chunks(
        self,
        unchanged_keys: set[str],
        current_by_key: dict[str, dict[str, Any]],
    ) -> dict[str, tuple[list[dict[str, Any]], list[np.ndarray]]]:
        import faiss

        chunks = self._read_json(self.current_index_dir / "chunks.json", [])
        dense = faiss.read_index(str(self.current_index_dir / "dense.faiss"))
        if dense.ntotal != len(chunks):
            raise ValueError(
                f"Existing dense/chunk count mismatch: {dense.ntotal} != {len(chunks)}"
            )
        try:
            vectors = np.asarray(dense.reconstruct_n(0, dense.ntotal), dtype=np.float32)
        except Exception:  # noqa: BLE001
            vectors = np.vstack(
                [dense.reconstruct(index) for index in range(dense.ntotal)]
            ).astype(np.float32)

        chunk_groups: dict[str, list[dict[str, Any]]] = {}
        vector_groups: dict[str, list[np.ndarray]] = {}
        for index, chunk in enumerate(chunks):
            path = str(chunk.get("workbook_path") or "")
            language = str(chunk.get("language") or self._language_from_path(path))
            key = self._workbook_key(path, language)
            if key not in unchanged_keys:
                continue
            rewritten = {
                **chunk,
                "workbook_path": str(current_by_key[key]["path"]),
                "language": current_by_key[key]["language"],
            }
            chunk_groups.setdefault(key, []).append(rewritten)
            vector_groups.setdefault(key, []).append(vectors[index])
        return {
            key: (chunk_groups[key], vector_groups[key])
            for key in chunk_groups
            if chunk_groups[key]
        }

    def _compatible(
        self,
        old_manifest: dict[str, Any],
        expected_manifest: dict[str, Any],
    ) -> bool:
        return bool(old_manifest) and all(
            old_manifest.get(field) == expected_manifest.get(field)
            for field in self._COMPATIBILITY_FIELDS
        )

    @staticmethod
    def _complete_index(path: Path) -> bool:
        return all(
            (path / name).exists()
            for name in ("dense.faiss", "bm25.pkl", "chunks.json", "manifest.json")
        )

    @staticmethod
    def _write_dense_index(path: Path, vectors: np.ndarray) -> None:
        import faiss

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(path))

    @staticmethod
    def _read_json(path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return default

    @staticmethod
    def _chunk_count(index_dir: Path) -> int:
        path = index_dir / "chunks.json"
        if not path.exists():
            return 0
        return len(json.loads(path.read_text(encoding="utf-8")))

    @staticmethod
    def _language_from_path(path: str) -> str:
        normalized = path.replace("\\", "/").lower()
        if "/english/" in normalized:
            return "english"
        return "chinese"

    @staticmethod
    def _workbook_key(path: str | Path, language: str) -> str:
        normalized = str(path).replace("\\", "/")
        parts = [part for part in normalized.split("/") if part]
        lowered = [part.lower() for part in parts]
        if "spreadsheet" in lowered:
            offset = lowered.index("spreadsheet") + 1
            relative = "/".join(parts[offset:])
        else:
            relative = parts[-1] if parts else normalized
        return f"{language.lower()}:{relative.casefold()}"
