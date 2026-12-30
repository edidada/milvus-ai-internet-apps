"""In-process asynchronous ingestion job manager."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime

from milvus_ai_apps.models import IngestJobResponse, IngestResponse


@dataclass(slots=True)
class _JobState:
    job_id: str
    tenant_id: str
    status: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    result: IngestResponse | None = None
    error: str | None = None


class IngestJobManager:
    """Bounded in-memory job registry backed by a thread pool.

    Jobs are intentionally process-local; a production deployment should swap
    this for a durable queue such as Redis/RQ or Celery.
    """

    def __init__(self, *, max_workers: int = 2, history_limit: int = 1000) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        if history_limit < 1:
            raise ValueError("history_limit must be positive")
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="ingest-job"
        )
        self._history_limit = history_limit
        self._jobs: dict[str, _JobState] = {}
        self._lock = threading.Lock()
        self._closed = False

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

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
                if len(self._jobs) < self._history_limit:
                    return
        raise RuntimeError("ingest job history is full of active jobs")

    def submit(
        self, tenant_id: str, work: Callable[[], IngestResponse]
    ) -> IngestJobResponse:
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
            )
            self._jobs[job_id] = state
            snapshot = self._snapshot(state)
        try:
            self._executor.submit(self._run, job_id, work)
        except RuntimeError as exc:
            with self._lock:
                state.status = "failed"
                state.error = str(exc)
                state.finished_at = self._now()
            raise
        return snapshot

    def _run(self, job_id: str, work: Callable[[], IngestResponse]) -> None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return
            state.status = "running"
            state.started_at = self._now()
        try:
            result = work()
        except Exception as exc:  # noqa: BLE001 - job failures are reported via status
            with self._lock:
                state = self._jobs.get(job_id)
                if state is not None:
                    state.status = "failed"
                    state.error = f"{type(exc).__name__}: {exc}"
                    state.finished_at = self._now()
            return
        with self._lock:
            state = self._jobs.get(job_id)
            if state is not None:
                state.status = "succeeded"
                state.result = result
                state.finished_at = self._now()

    def get(self, tenant_id: str, job_id: str) -> IngestJobResponse | None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None or state.tenant_id != tenant_id:
                return None
            return self._snapshot(state)

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=False)