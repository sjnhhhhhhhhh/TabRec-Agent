from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from openpyxl import load_workbook

from tabrec_agent import prom_metrics
from tabrec_agent.integrations.mimo_rag import DEFAULT_MIMO_ROOT


RAG_INDEX_SWAP_LOCK = threading.RLock()


class KnowledgeBaseError(RuntimeError):
    pass


class KnowledgeBaseConflict(KnowledgeBaseError):
    pass


@dataclass
class IngestionJob:
    job_id: str
    kind: str
    filename: str | None
    language: str | None
    status: str = "queued"
    stage: str = "queued"
    message: str = "等待后台任务启动"
    created_at: str = field(default_factory=lambda: _now_iso())
    started_at: str | None = None
    finished_at: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class KnowledgeBaseService:
    """Application-level adapter for the algorithm project's full indexer."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        max_upload_bytes: int | None = None,
        index_builder: Callable[[Path], dict[str, Any]] | None = None,
    ) -> None:
        self.root = (
            root
            or Path(os.environ.get("TABREC_MIMO_ROOT", str(DEFAULT_MIMO_ROOT)))
        ).expanduser().resolve()
        self.index_dir = self.root / ".table_rag_index"
        self.upload_dir = self.root / ".tabrec_uploads"
        self.max_upload_bytes = max_upload_bytes or int(
            os.environ.get("TABREC_MAX_UPLOAD_MB", "30")
        ) * 1024 * 1024
        self._index_builder = index_builder or self._build_staging_index
        self._jobs: dict[str, IngestionJob] = {}
        self._job_events: dict[str, threading.Event] = {}
        self._jobs_lock = threading.RLock()
        self._ingestion_lock = threading.Lock()
        self._chunk_count_cache: tuple[int, int] | None = None

    def status(self) -> dict[str, Any]:
        manifest = self._read_manifest()
        documents = self._documents(manifest)
        with self._jobs_lock:
            jobs = [job.to_dict() for job in reversed(list(self._jobs.values()))]
        active_job = next(
            (job for job in jobs if job["status"] in {"queued", "running"}),
            None,
        )
        return {
            "root": str(self.root),
            "available": (self.index_dir / "chunks.json").exists(),
            "index_mode": "incremental_dense_full_bm25",
            "workbook_count": len(documents),
            "indexed_workbook_count": len(manifest.get("files") or []),
            "chunk_count": self._chunk_count(),
            "documents": documents,
            "active_job": active_job,
            "recent_jobs": jobs[:8],
            "supported_extensions": [".xlsx"],
            "max_upload_mb": round(self.max_upload_bytes / 1024 / 1024),
        }

    def job(self, job_id: str) -> dict[str, Any] | None:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def submit_upload(
        self,
        filename: str,
        content: bytes,
        *,
        language: str = "chinese",
        replace: bool = False,
    ) -> dict[str, Any]:
        if not self._ingestion_lock.acquire(blocking=False):
            # Index rebuilds are serialized to one at a time, so a second
            # submission is shed rather than queued. Counting the refusals is how
            # we tell "nobody uploads" from "everybody is being turned away".
            prom_metrics.record_ingestion_rejected("ingestion_busy")
            raise KnowledgeBaseConflict("已有入库或重建任务正在运行，请等待完成后再试。")

        temp_path: Path | None = None
        target_path: Path | None = None
        backup_path: Path | None = None
        try:
            safe_name = self._validate_filename(filename)
            if language not in {"chinese", "english"}:
                raise KnowledgeBaseError("language must be chinese or english")
            if not content:
                raise KnowledgeBaseError("上传文件为空。")
            if len(content) > self.max_upload_bytes:
                raise KnowledgeBaseError(
                    f"文件超过 {round(self.max_upload_bytes / 1024 / 1024)} MB 限制。"
                )

            roots = self._knowledge_roots()
            target_dir = roots[language]
            target_dir.mkdir(parents=True, exist_ok=True)
            self.upload_dir.mkdir(parents=True, exist_ok=True)

            job_id = uuid.uuid4().hex[:12]
            temp_path = self.upload_dir / f"{job_id}-{safe_name}"
            temp_path.write_bytes(content)
            workbook_info = self._validate_workbook(temp_path)

            target_path = target_dir / safe_name
            if target_path.exists() and not replace:
                raise KnowledgeBaseConflict(
                    f"知识库中已存在 {safe_name}；确认覆盖后再重新上传。"
                )
            if target_path.exists():
                backup_path = self.upload_dir / f"{job_id}-backup-{safe_name}"
                target_path.replace(backup_path)
            temp_path.replace(target_path)
            temp_path = None

            job = IngestionJob(
                job_id=job_id,
                kind="upload_and_reindex",
                filename=safe_name,
                language=language,
                message=(
                    f"已校验 {workbook_info['sheet_count']} 个可见 Sheet，等待重建索引"
                ),
            )
            self._store_job(job)
            self._start_worker(
                job,
                uploaded_path=target_path,
                backup_path=backup_path,
            )
            return job.to_dict()
        except Exception:
            if temp_path and temp_path.exists():
                temp_path.unlink()
            if backup_path and backup_path.exists() and target_path:
                if target_path.exists():
                    target_path.unlink()
                backup_path.replace(target_path)
            self._ingestion_lock.release()
            raise

    def submit_reindex(self) -> dict[str, Any]:
        if not self._ingestion_lock.acquire(blocking=False):
            # Index rebuilds are serialized to one at a time, so a second
            # submission is shed rather than queued. Counting the refusals is how
            # we tell "nobody uploads" from "everybody is being turned away".
            prom_metrics.record_ingestion_rejected("ingestion_busy")
            raise KnowledgeBaseConflict("已有入库或重建任务正在运行，请等待完成后再试。")
        try:
            job = IngestionJob(
                job_id=uuid.uuid4().hex[:12],
                kind="reindex",
                filename=None,
                language=None,
                message="等待重建现有 Excel 知识库索引",
            )
            self._store_job(job)
            self._start_worker(job)
            return job.to_dict()
        except Exception:
            self._ingestion_lock.release()
            raise

    def wait_for_job(self, job_id: str, timeout: float = 10.0) -> dict[str, Any] | None:
        """Block until the job reaches a terminal status, or the timeout expires.

        This used to spin at 20ms, allocating a fresh Event (and its lock) on every
        iteration purely to sleep — 500 throwaway objects per ten-second wait, and
        up to 20ms of latency added to a job that had already finished. The worker
        now signals a single Event per job, so this returns the moment the job is
        done and costs nothing while waiting.
        """

        with self._jobs_lock:
            event = self._job_events.get(job_id)
            if event is None:
                # Either unknown or already evicted from the bounded job table.
                return self.job(job_id)
        event.wait(timeout)
        return self.job(job_id)

    def _start_worker(
        self,
        job: IngestionJob,
        *,
        uploaded_path: Path | None = None,
        backup_path: Path | None = None,
    ) -> None:
        thread = threading.Thread(
            target=self._run_job,
            args=(job.job_id, uploaded_path, backup_path),
            daemon=True,
            name=f"tabrec-ingestion-{job.job_id}",
        )
        thread.start()

    def _run_job(
        self,
        job_id: str,
        uploaded_path: Path | None,
        backup_path: Path | None,
    ) -> None:
        staging_dir = self.root / f".table_rag_index.staging-{job_id}"
        try:
            self._update_job(
                job_id,
                status="running",
                stage="building_index",
                message="正在比对 Workbook 哈希、复用旧向量并更新 Dense 与 BM25 索引",
                started_at=_now_iso(),
            )
            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            result = self._index_builder(staging_dir)
            self._update_job(
                job_id,
                stage="activating_index",
                message="新索引构建完成，正在切换线上索引",
            )
            self._activate_index(staging_dir, job_id)
            if backup_path and backup_path.exists():
                backup_path.unlink()
            self._chunk_count_cache = None
            self._update_job(
                job_id,
                status="succeeded",
                stage="complete",
                message=(
                    f"Excel 已入库：复用 {result.get('reused_chunks', 0)} 个 Chunk 向量，"
                    f"新增 Embedding {result.get('embedded_chunks', 0)} 个 Chunk"
                ),
                finished_at=_now_iso(),
                result=result,
            )
        except Exception as error:  # noqa: BLE001
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            if uploaded_path is not None:
                if uploaded_path.exists():
                    uploaded_path.unlink()
                if backup_path and backup_path.exists():
                    backup_path.replace(uploaded_path)
            self._update_job(
                job_id,
                status="failed",
                stage="failed",
                message="索引构建失败，知识库已恢复到任务前状态",
                finished_at=_now_iso(),
                error=str(error),
            )
        finally:
            self._ingestion_lock.release()

    def _activate_index(self, staging_dir: Path, job_id: str) -> None:
        if not (staging_dir / "chunks.json").exists():
            raise KnowledgeBaseError("临时索引缺少 chunks.json，拒绝切换。")
        backup_dir = self.root / f".table_rag_index.backup-{job_id}"
        with RAG_INDEX_SWAP_LOCK:
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            if self.index_dir.exists():
                self.index_dir.replace(backup_dir)
            try:
                staging_dir.replace(self.index_dir)
            except Exception:
                if backup_dir.exists() and not self.index_dir.exists():
                    backup_dir.replace(self.index_dir)
                raise
            if backup_dir.exists():
                shutil.rmtree(backup_dir)

    def _build_staging_index(self, staging_dir: Path) -> dict[str, Any]:
        from tabrec_agent.incremental_index import IncrementalTableIndexBuilder

        return IncrementalTableIndexBuilder(
            self.root,
            self.index_dir,
        ).build(staging_dir)

    def _knowledge_roots(self) -> dict[str, Path]:
        config_path = self.root / "configs" / "default.yaml"
        if config_path.exists():
            sys.path.insert(0, str(self.root))
            try:
                from table_rag.cli import load_config

                return load_config(str(config_path), self.root).knowledge_roots()
            finally:
                try:
                    sys.path.remove(str(self.root))
                except ValueError:
                    pass
        return {
            "chinese": self.root / "data" / "chinese" / "spreadsheet",
            "english": self.root / "data" / "english" / "spreadsheet",
        }

    def _documents(self, manifest: dict[str, Any]) -> list[dict[str, Any]]:
        indexed_names = {
            Path(str(item.get("path") or "").replace("\\", "/")).name
            for item in manifest.get("files") or []
        }
        documents: list[dict[str, Any]] = []
        for language, root in self._knowledge_roots().items():
            if not root.exists():
                continue
            for path in root.rglob("*.xlsx"):
                if path.name.startswith("~$"):
                    continue
                stat = path.stat()
                documents.append(
                    {
                        "name": path.name,
                        "language": language,
                        "size": stat.st_size,
                        "modified_at": datetime.fromtimestamp(
                            stat.st_mtime, tz=timezone.utc
                        ).isoformat(),
                        "indexed": path.name in indexed_names,
                    }
                )
        return sorted(
            documents,
            key=lambda item: (not item["indexed"], item["modified_at"]),
            reverse=True,
        )

    def _read_manifest(self) -> dict[str, Any]:
        path = self.index_dir / "manifest.json"
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _chunk_count(self) -> int:
        path = self.index_dir / "chunks.json"
        if not path.exists():
            return 0
        mtime = path.stat().st_mtime_ns
        if self._chunk_count_cache and self._chunk_count_cache[0] == mtime:
            return self._chunk_count_cache[1]
        try:
            count = len(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            return 0
        self._chunk_count_cache = (mtime, count)
        return count

    def _validate_filename(self, filename: str) -> str:
        value = Path(filename.strip()).name
        if not value or value != filename.strip() or value.startswith((".", "~$")):
            raise KnowledgeBaseError("文件名不合法。")
        if Path(value).suffix.lower() != ".xlsx":
            raise KnowledgeBaseError("当前仅支持 .xlsx 文件。")
        return value

    @staticmethod
    def _validate_workbook(path: Path) -> dict[str, Any]:
        try:
            workbook = load_workbook(path, read_only=True, data_only=False)
        except Exception as error:  # noqa: BLE001
            raise KnowledgeBaseError(f"无法解析 Excel 文件：{error}") from error
        try:
            visible = [
                sheet.title
                for sheet in workbook.worksheets
                if sheet.sheet_state == "visible"
            ]
            if not visible:
                raise KnowledgeBaseError("Excel 中没有可见 Sheet。")
            return {"sheet_count": len(visible), "sheet_names": visible}
        finally:
            workbook.close()

    def _store_job(self, job: IngestionJob) -> None:
        with self._jobs_lock:
            self._jobs[job.job_id] = job
            self._job_events[job.job_id] = threading.Event()
            while len(self._jobs) > 20:
                evicted = next(iter(self._jobs))
                self._jobs.pop(evicted)
                # Release any waiter on an evicted job rather than making it sit
                # out the full timeout for a job that no longer exists.
                stale = self._job_events.pop(evicted, None)
                if stale is not None:
                    stale.set()

    def _update_job(self, job_id: str, **updates: Any) -> None:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                # Evicted mid-run by the 20-job cap. Losing the status update is
                # acceptable; raising KeyError inside the worker thread was not.
                return
            for key, value in updates.items():
                setattr(job, key, value)
            if job.status not in {"queued", "running"}:
                event = self._job_events.get(job_id)
                if event is not None:
                    event.set()

    def job_status_counts(self) -> dict[str, int]:
        """Job counts by status, sampled for the /metrics scrape.

        ``queued`` or ``running`` staying pinned above zero is the signal that a
        worker died without reaching a terminal status.
        """

        counts = {"queued": 0, "running": 0, "succeeded": 0, "failed": 0}
        with self._jobs_lock:
            for job in self._jobs.values():
                counts[job.status] = counts.get(job.status, 0) + 1
        return counts


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()
