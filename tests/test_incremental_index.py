from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from tabrec_agent.incremental_index import (
    IncrementalTableIndexBuilder,
    _AlgorithmRuntime,
)


@dataclass
class _FakeChunk:
    chunk_id: str
    workbook_path: str
    language: str
    sheet_name: str
    row_start: int
    row_end: int
    text: str
    kind: str = "row_chunk"
    embedding_text: str | None = None
    lexical_text: str | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class _FakeModel:
    calls: list[list[str]] = []

    def __init__(self, config) -> None:
        self.config = config

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        return np.asarray(
            [[float(len(text)), float(sum(map(ord, text)) % 97)] for text in texts],
            dtype=np.float32,
        )


def _tokens(text: str) -> list[str]:
    return text.lower().split()


def _fake_runtime(root: Path) -> _AlgorithmRuntime:
    config = SimpleNamespace(
        model_provider="fake",
        embedding_model="fake-embedding-v1",
        header_rows=12,
        chunk_rows=32,
        chunk_overlap=6,
        max_chunk_characters=6000,
        knowledge_roots=lambda: {
            "chinese": root / "data" / "chinese" / "spreadsheet",
            "english": root / "data" / "english" / "spreadsheet",
        },
    )

    def build_chunks(path: Path, language: str, sheets, config) -> list[_FakeChunk]:
        text = path.read_text(encoding="utf-8")
        return [
            _FakeChunk(
                chunk_id=f"new-{path.stem}",
                workbook_path=str(path.resolve()),
                language=language,
                sheet_name="Sheet1",
                row_start=1,
                row_end=2,
                text=text,
                embedding_text=text,
                lexical_text=text,
            )
        ]

    return _AlgorithmRuntime(
        config=config,
        parse_workbook=lambda path: [path],
        build_workbook_chunks=build_chunks,
        model_factory=_FakeModel,
        lexical_tokens=_tokens,
    )


def _seed_windows_index(root: Path, workbook_paths: list[Path]) -> Path:
    index_dir = root / ".table_rag_index"
    index_dir.mkdir()
    chunks = []
    records = []
    vectors = []
    for offset, path in enumerate(workbook_paths, start=1):
        windows_path = (
            "C:\\demo\\data\\chinese\\spreadsheet\\" + path.name
        )
        chunks.append(
            _FakeChunk(
                chunk_id=f"old-{path.stem}",
                workbook_path=windows_path,
                language="chinese",
                sheet_name="Sheet1",
                row_start=1,
                row_end=2,
                text=path.read_text(encoding="utf-8"),
                embedding_text=path.read_text(encoding="utf-8"),
                lexical_text=path.read_text(encoding="utf-8"),
            ).to_dict()
        )
        record = IncrementalTableIndexBuilder._file_record("chinese", path)
        records.append(
            {
                "path": windows_path,
                "sha256": record["sha256"],
                "size": record["size"],
            }
        )
        vectors.append([float(offset), float(offset + 10)])

    dense = faiss.IndexFlatIP(2)
    dense.add(np.asarray(vectors, dtype=np.float32))
    faiss.write_index(dense, str(index_dir / "dense.faiss"))
    (index_dir / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    with (index_dir / "bm25.pkl").open("wb") as output:
        pickle.dump(BM25Okapi([_tokens(item["text"]) for item in chunks]), output)
    (index_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 4,
                "representation_version": "schema-first-v1",
                "model_provider": "fake",
                "embedding_model": "fake-embedding-v1",
                "header_rows": 12,
                "chunk_rows": 32,
                "chunk_overlap": 6,
                "max_chunk_characters": 6000,
                "files": records,
            }
        ),
        encoding="utf-8",
    )
    return index_dir


def test_incremental_build_embeds_only_added_workbook_and_rebuilds_bm25(
    tmp_path: Path,
) -> None:
    chinese = tmp_path / "data" / "chinese" / "spreadsheet"
    english = tmp_path / "data" / "english" / "spreadsheet"
    chinese.mkdir(parents=True)
    english.mkdir(parents=True)
    old_a = chinese / "a.xlsx"
    old_b = chinese / "b.xlsx"
    old_a.write_text("alpha revenue", encoding="utf-8")
    old_b.write_text("beta cost", encoding="utf-8")
    current_index = _seed_windows_index(tmp_path, [old_a, old_b])
    added = chinese / "c.xlsx"
    added.write_text("gamma profit", encoding="utf-8")

    _FakeModel.calls = []
    builder = IncrementalTableIndexBuilder(tmp_path, current_index)
    builder._load_algorithm_runtime = lambda: _fake_runtime(tmp_path)  # type: ignore[method-assign]
    staging = tmp_path / ".table_rag_index.staging"
    result = builder.build(staging)

    assert result["mode"] == "incremental"
    assert result["added_workbooks"] == 1
    assert result["embedded_workbooks"] == 1
    assert result["embedded_chunks"] == 1
    assert result["reused_chunks"] == 2
    assert result["bm25_rebuilt"] is True
    assert _FakeModel.calls == [["gamma profit"]]

    rebuilt_chunks = json.loads((staging / "chunks.json").read_text())
    assert [Path(item["workbook_path"]).name for item in rebuilt_chunks] == [
        "a.xlsx",
        "b.xlsx",
        "c.xlsx",
    ]
    assert all("C:\\demo" not in item["workbook_path"] for item in rebuilt_chunks)
    rebuilt_dense = faiss.read_index(str(staging / "dense.faiss"))
    assert np.allclose(rebuilt_dense.reconstruct(0), np.asarray([1.0, 11.0]))
    assert np.allclose(rebuilt_dense.reconstruct(1), np.asarray([2.0, 12.0]))
    assert not np.allclose(rebuilt_dense.reconstruct(2), np.asarray([1.0, 11.0]))
    with (staging / "bm25.pkl").open("rb") as source:
        rebuilt_bm25 = pickle.load(source)
    assert rebuilt_bm25.corpus_size == 3


def test_no_change_reuses_complete_index_without_embedding(tmp_path: Path) -> None:
    chinese = tmp_path / "data" / "chinese" / "spreadsheet"
    english = tmp_path / "data" / "english" / "spreadsheet"
    chinese.mkdir(parents=True)
    english.mkdir(parents=True)
    workbook = chinese / "stable.xlsx"
    workbook.write_text("stable content", encoding="utf-8")
    current_index = _seed_windows_index(tmp_path, [workbook])

    _FakeModel.calls = []
    builder = IncrementalTableIndexBuilder(tmp_path, current_index)
    builder._load_algorithm_runtime = lambda: _fake_runtime(tmp_path)  # type: ignore[method-assign]
    staging = tmp_path / ".table_rag_index.staging"
    result = builder.build(staging)

    assert result["mode"] == "reused"
    assert result["embedded_chunks"] == 0
    assert result["bm25_rebuilt"] is False
    assert _FakeModel.calls == []
    assert (staging / "dense.faiss").read_bytes() == (
        current_index / "dense.faiss"
    ).read_bytes()


def test_modified_workbook_reembeds_only_changed_chunks(tmp_path: Path) -> None:
    chinese = tmp_path / "data" / "chinese" / "spreadsheet"
    english = tmp_path / "data" / "english" / "spreadsheet"
    chinese.mkdir(parents=True)
    english.mkdir(parents=True)
    stable = chinese / "stable.xlsx"
    changed = chinese / "changed.xlsx"
    stable.write_text("stable content", encoding="utf-8")
    changed.write_text("old content", encoding="utf-8")
    current_index = _seed_windows_index(tmp_path, [stable, changed])
    changed.write_text("updated content", encoding="utf-8")

    _FakeModel.calls = []
    builder = IncrementalTableIndexBuilder(tmp_path, current_index)
    builder._load_algorithm_runtime = lambda: _fake_runtime(tmp_path)  # type: ignore[method-assign]
    staging = tmp_path / ".table_rag_index.staging"
    result = builder.build(staging)

    assert result["modified_workbooks"] == 1
    assert result["embedded_workbooks"] == 1
    assert result["embedded_chunks"] == 1
    assert result["reused_chunks"] == 1
    assert _FakeModel.calls == [["updated content"]]
