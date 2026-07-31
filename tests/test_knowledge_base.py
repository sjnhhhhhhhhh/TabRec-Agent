from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pytest
from openpyxl import Workbook, load_workbook

from tabrec_agent.knowledge_base import (
    KnowledgeBaseConflict,
    KnowledgeBaseError,
    KnowledgeBaseService,
)


def _workbook_bytes(value: str = "收入") -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "数据"
    sheet.append(["指标", "数值"])
    sheet.append([value, 100])
    output = BytesIO()
    workbook.save(output)
    workbook.close()
    return output.getvalue()


def _successful_builder(root: Path):
    def build(staging: Path) -> dict:
        files = sorted((root / "data" / "chinese" / "spreadsheet").glob("*.xlsx"))
        staging.mkdir(parents=True)
        (staging / "chunks.json").write_text(
            json.dumps([{"chunk_id": path.stem} for path in files]),
            encoding="utf-8",
        )
        (staging / "manifest.json").write_text(
            json.dumps(
                {
                    "files": [
                        {"path": str(path), "size": path.stat().st_size}
                        for path in files
                    ]
                }
            ),
            encoding="utf-8",
        )
        return {"reused": False, "workbooks": len(files), "chunks": len(files)}

    return build


def _seed_old_index(root: Path) -> None:
    index = root / ".table_rag_index"
    index.mkdir(parents=True)
    (index / "chunks.json").write_text('[{"chunk_id":"old"}]', encoding="utf-8")
    (index / "manifest.json").write_text('{"files":[]}', encoding="utf-8")


def test_upload_validates_builds_and_activates_index(tmp_path: Path) -> None:
    _seed_old_index(tmp_path)
    service = KnowledgeBaseService(
        tmp_path,
        index_builder=_successful_builder(tmp_path),
    )

    submitted = service.submit_upload("经营分析.xlsx", _workbook_bytes())
    finished = service.wait_for_job(submitted["job_id"])

    assert finished is not None
    assert finished["status"] == "succeeded"
    assert finished["result"]["workbooks"] == 1
    target = tmp_path / "data" / "chinese" / "spreadsheet" / "经营分析.xlsx"
    assert target.exists()
    assert json.loads((tmp_path / ".table_rag_index" / "chunks.json").read_text())[0][
        "chunk_id"
    ] == "经营分析"
    status = service.status()
    assert status["available"] is True
    assert status["workbook_count"] == 1
    assert status["chunk_count"] == 1
    assert status["documents"][0]["indexed"] is True


def test_upload_rejects_unsupported_or_invalid_workbook(tmp_path: Path) -> None:
    service = KnowledgeBaseService(tmp_path, index_builder=_successful_builder(tmp_path))

    with pytest.raises(KnowledgeBaseError, match="仅支持"):
        service.submit_upload("数据.csv", b"a,b")
    with pytest.raises(KnowledgeBaseError, match="无法解析"):
        service.submit_upload("数据.xlsx", b"not an xlsx")


def test_duplicate_requires_explicit_replace(tmp_path: Path) -> None:
    target = tmp_path / "data" / "chinese" / "spreadsheet" / "数据.xlsx"
    target.parent.mkdir(parents=True)
    target.write_bytes(_workbook_bytes("旧值"))
    service = KnowledgeBaseService(tmp_path, index_builder=_successful_builder(tmp_path))

    with pytest.raises(KnowledgeBaseConflict, match="已存在"):
        service.submit_upload("数据.xlsx", _workbook_bytes("新值"))


def test_failed_rebuild_restores_replaced_workbook_and_old_index(tmp_path: Path) -> None:
    target = tmp_path / "data" / "chinese" / "spreadsheet" / "数据.xlsx"
    target.parent.mkdir(parents=True)
    old_content = _workbook_bytes("旧值")
    target.write_bytes(old_content)
    _seed_old_index(tmp_path)

    def fail_build(staging: Path) -> dict:
        staging.mkdir(parents=True)
        raise RuntimeError("embedding service unavailable")

    service = KnowledgeBaseService(tmp_path, index_builder=fail_build)
    submitted = service.submit_upload(
        "数据.xlsx",
        _workbook_bytes("新值"),
        replace=True,
    )
    finished = service.wait_for_job(submitted["job_id"])

    assert finished is not None
    assert finished["status"] == "failed"
    assert "embedding service unavailable" in finished["error"]
    assert target.read_bytes() == old_content
    old_chunks = json.loads((tmp_path / ".table_rag_index" / "chunks.json").read_text())
    assert old_chunks == [{"chunk_id": "old"}]
    workbook = load_workbook(target, read_only=True)
    assert workbook["数据"]["A2"].value == "旧值"
    workbook.close()
