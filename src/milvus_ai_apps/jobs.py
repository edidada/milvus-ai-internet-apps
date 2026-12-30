"""In-process/durable asynchronous ingestion job manager."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from milvus_ai_apps.models import IngestJobResponse, IngestResponse

JobRunner = Callable[[str, str], IngestResponse]


@dataclass(slots=True)
class _JobState:
    job_id: str
    tenant_id: str
    status: str
    created_at: str
    payload_json: str
    started_at: str | None = None
    finished_at: str | None = None
    result: IngestResponse | None = None
    error: str | None = None


class IngestJobManager:
    """Bounded job registry backed by a thread pool and optional SQLite store.

    With ``db_path`` configured, queued/running jobs are persisted and can be
    recovered after process restart. Ingestion is idempotent per document, so
    requeueing interrupted jobs is safe. Without ``db_path`` state is process-local.
    """

    def __init__(
        self,
        *,
        runner: JobRunner,
        max_workers: int = 2,
        history_limit: int = 1000,
        db_path: str = "",
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        if history_limit < 1:
            raise ValueError("history_limit must be positive")
        self._runner = runner
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="ingest-job"
        )
        self._history_limit = history_limit
        self._jobs: dict[str, _JobState] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None
        if db_path:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(
                db_path, check_same_thread=False, timeout=30.0
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingest_jobs (
                    job_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    payload_json TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT
                )
                """
            )
            self._conn.commit()

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

    def _serialize_result(self, result: IngestResponse | None) -> str | None:
        if result is None:
            return None
        return result.model_dump_json()

    def _persist(self, state: _JobState) -> None:
        if self._conn is None:
            return
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO ingest_jobs (
                    job_id, tenant_id, status, created_at, started_at,
                    finished_at, payload_json, result_json, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    state.job_id,
                    state.tenant_id,
                    state.status,
                    state.created_at,
                    state.started_at,
                    state.finished_at,
                    state.payload_json,
                    self._serialize_result(state.result),
                    state.error,
                ),
            )
            self._conn.commit()

    def _delete_persisted(self, job_id: str) -> None:
        if self._conn is None:
            return
        with self._lock:
            self._conn.execute("DELETE FROM ingest_jobs WHERE job_id = ?", (job_id,))
            self._conn.commit()

    def _snapshot(self, state: _JobState) -> IngestJobResponse:
        return IngestJobResponse(
            job_id=state.job_id,
            tenant_id=state.tenant_id,
            status=state.status,
            created_at=state.created_at,
            started_at=state.started_at,
            finished_at=state.finished_at,
            result=state.result.model_copy(deep=True) if state.result else None,
            error=state.error,
        )

    def _evict_if_needed(self) -> None:
        if len(self._jobs) < self._history_limit:
            return
        for job_id, state in list(self._jobs.items()):
            if state.status in {"succeeded", "failed"}:
                del self._jobs[job_id]
                self._delete_persisted(job_id)
                if len(self._jobs) < self._history_limit:
                    return
        raise RuntimeError("ingest job history is full of active jobs")

    def submit(self, tenant_id: str, payload_json: str) -> IngestJobResponse:
        with self._lock:
            if self._closed:
                raise RuntimeError("ingest job manager is closed")
            self._evict_if_needed()
            job_id = uuid.uuid4().hex
            state = _JobState(
                job_id=job_id,
                tenant_id=tenant_id,
                status="queued",
                created_at=self._now(),
                payload_json=payload_json,
            )
            self._jobs[job_id] = state
            self._persist(state)
            snapshot = self._snapshot(state)
        try:
            self._executor.submit(self._run, job_id)
        except RuntimeError as exc:
            with self._lock:
                state.status = "failed"
                state.error = str(exc)
                state.finished_at = self._now()
                self._persist(state)
            raise
        return snapshot

    def _run(self, job_id: str) -> None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return
            state.status = "running"
            state.started_at = self._now()
            self._persist(state)
            tenant_id = state.tenant_id
            payload_json = state.payload_json
        try:
            result = self._runner(tenant_id, payload_json)
        except Exception as exc:  # noqa: BLE001 - job failures are reported via status
            with self._lock:
                state = self._jobs.get(job_id)
                if state is not None:
                    state.status = "failed"
                    state.error = f"{type(exc).__name__}: {exc}"
                    state.finished_at = self._now()
                    self._persist(state)
            return
        with self._lock:
            state = self._jobs.get(job_id)
            if state is not None:
                state.status = "succeeded"
                state.result = result
                state.finished_at = self._now()
                self._persist(state)

    def get(self, tenant_id: str, job_id: str) -> IngestJobResponse | None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None or state.tenant_id != tenant_id:
                return None
            return self._snapshot(state)

    def recover(self) -> int:
        """Load persisted jobs and requeue queued/running jobs after restart."""

        if self._conn is None:
            return 0
        pending: list[str] = []
        with self._lock:
            if self._closed:
                return 0
            rows = self._conn.execute(
                """
                SELECT job_id, tenant_id, status, created_at, started_at,
                       finished_at, payload_json, result_json, error
                FROM ingest_jobs
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (self._history_limit,),
            ).fetchall()
            for row in rows:
                job_id = str(row[0])
                status = str(row[2])
                result_json = row[7]
                result = (
                    IngestResponse.model_validate_json(result_json)
                    if result_json
                    else None
                )
                state = _JobState(
                    job_id=job_id,
                    tenant_id=str(row[1]),
                    status=status,
                    created_at=str(row[3]),
                    payload_json=str(row[6]),
                    started_at=str(row[4]) if row[4] else None,
                    finished_at=str(row[5]) if row[5] else None,
                    result=result,
                    error=str(row[8]) if row[8] else None,
                )
                if status in {"queued", "running"}:
                    state.status = "queued"
                    state.started_at = None
                    state.finished_at = None
                    state.error = None
                    self._persist(state)
                    pending.append(job_id)
                self._jobs[job_id] = state
        for job_id in pending:
            self._executor.submit(self._run, job_id)
        return len(pending)

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=True)
        if self._conn is not None:
            with self._lock:
                self._conn.close()
                self._conn = None