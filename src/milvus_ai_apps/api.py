"""FastAPI HTTP layer for the multi-tenant knowledge-base retrieval service."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path as FsPath
from threading import Lock
from time import perf_counter
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from milvus_ai_apps._version import __version__
from milvus_ai_apps.config import Settings
from milvus_ai_apps.embeddings import Embedder
from milvus_ai_apps.metrics import MetricsRegistry
from milvus_ai_apps.models import (
    DOC_ID_PATTERN,
    JOB_ID_PATTERN,
    TENANT_ID_PATTERN,
    DeleteResponse,
    DocumentIn,
    ExportResponse,
    FileDocumentRequest,
    HealthResponse,
    IngestJobResponse,
    IngestRequest,
    IngestResponse,
    RestoreRequest,
    RestoreResponse,
    SearchRequest,
    SearchResponse,
)
from milvus_ai_apps.parsers import parse_document
from milvus_ai_apps.query_rewrite import QueryRewriter
from milvus_ai_apps.rate_limit import FixedWindowRateLimiter
from milvus_ai_apps.rerank import Reranker
from milvus_ai_apps.service import InvalidRequestError, KnowledgeBaseService
from milvus_ai_apps.stores import VectorStore

logger = logging.getLogger("milvus_ai_apps.api")
_audit_lock = Lock()
_TENANT_PATH_RE = re.compile(r"^/v1/tenants/([^/]+)")


def _write_audit_log(path: str, entry: dict[str, object]) -> None:
    if not path:
        return
    target = FsPath(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, ensure_ascii=False)
        with _audit_lock:
            with target.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
    except OSError:
        logger.warning("failed to write audit log to %s", path, exc_info=True)

TenantId = Annotated[
    str, Path(min_length=1, max_length=64, pattern=TENANT_ID_PATTERN)
]
DocId = Annotated[str, Path(min_length=1, max_length=128, pattern=DOC_ID_PATTERN)]
JobId = Annotated[str, Path(min_length=8, max_length=64, pattern=JOB_ID_PATTERN)]


def _document_from_file_request(
    payload: FileDocumentRequest, *, ocr_lang: str = "eng"
) -> DocumentIn:
    try:
        raw = base64.b64decode(payload.content_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidRequestError("content_base64 is not valid base64") from exc
    if not raw:
        raise InvalidRequestError("uploaded file is empty")
    try:
        text = parse_document(payload.filename, raw, ocr_lang=ocr_lang)
        return DocumentIn(
            doc_id=payload.doc_id,
            title=payload.title,
            source=payload.source,
            content=text,
            metadata=payload.metadata,
            acl_group=payload.acl_group,
            acl_groups=payload.acl_groups,
            version=payload.version,
        )
    except ValueError as exc:
        raise InvalidRequestError(str(exc)) from exc


def create_app(
    settings: Settings | None = None,
    *,
    store: VectorStore | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    query_rewriter: QueryRewriter | None = None,
) -> FastAPI:
    """Application factory enabling dependency injection for tests and deployments."""

    settings = settings or Settings()
    service = KnowledgeBaseService(
        settings,
        store=store,
        embedder=embedder,
        reranker=reranker,
        query_rewriter=query_rewriter,
    )
    metrics = MetricsRegistry()
    rate_limiter = FixedWindowRateLimiter(settings.rate_limit_requests_per_minute)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        service.startup()
        try:
            yield
        finally:
            service.shutdown()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "Multi-tenant knowledge-base retrieval API backed by Milvus. "
            "Supports idempotent document ingestion, tenant isolation, and hybrid search."
        ),
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.settings = settings
    app.state.metrics = metrics

    @app.middleware("http")
    async def _observe_requests(
        request: Request, call_next: Callable[[Request], object]
    ) -> object:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        started = perf_counter()
        tenant_match = _TENANT_PATH_RE.match(request.url.path)
        tenant_id = tenant_match.group(1) if tenant_match else ""
        if tenant_id and not rate_limiter.allow(tenant_id):
            response = JSONResponse(
                status_code=429, content={"detail": "rate limit exceeded"}
            )
        else:
            response = await call_next(request)
        elapsed_ms = (perf_counter() - started) * 1000.0
        response.headers["x-request-id"] = request_id
        route = request.scope.get("route")
        route_path = getattr(route, "path", request.url.path)
        metrics.observe(request.method, route_path, response.status_code, elapsed_ms)
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        _write_audit_log(
            settings.audit_log_path,
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "request_id": request_id,
                "tenant_id": tenant_id,
                "method": request.method,
                "path": request.url.path,
                "route": route_path,
                "status": response.status_code,
                "duration_ms": round(elapsed_ms, 3),
            },
        )
        return response

    @app.exception_handler(InvalidRequestError)
    async def _handle_invalid_request(
        _: Request, exc: InvalidRequestError
    ) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.get("/healthz", response_model=HealthResponse, tags=["ops"])
    def healthz() -> HealthResponse:
        return HealthResponse(
            status="ok",
            app=settings.app_name,
            version=__version__,
            details={"liveness": True},
        )

    @app.get(
        "/readyz",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse}},
        tags=["ops"],
    )
    def readyz() -> HealthResponse | JSONResponse:
        health = service.health()
        if health.status != "ok":
            return JSONResponse(status_code=503, content=health.model_dump())
        return health

    @app.get("/metrics", tags=["ops"])
    def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(
            metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8"
        )

    @app.post(
        "/v1/tenants/{tenant_id}/documents",
        response_model=IngestResponse,
        status_code=201,
        tags=["knowledge-base"],
    )
    def ingest_documents(tenant_id: TenantId, payload: IngestRequest) -> IngestResponse:
        return service.ingest_documents(tenant_id, payload.documents)

    @app.post(
        "/v1/tenants/{tenant_id}/documents/file",
        response_model=IngestResponse,
        status_code=201,
        tags=["knowledge-base"],
    )
    def ingest_file(tenant_id: TenantId, payload: FileDocumentRequest) -> IngestResponse:
        document = _document_from_file_request(payload, ocr_lang=settings.ocr_lang)
        return service.ingest_documents(tenant_id, [document])

    @app.post(
        "/v1/tenants/{tenant_id}/ingest-jobs",
        response_model=IngestJobResponse,
        status_code=202,
        tags=["knowledge-base"],
    )
    def submit_ingest_job(
        tenant_id: TenantId, payload: IngestRequest
    ) -> IngestJobResponse:
        return service.submit_ingest_job(tenant_id, payload.documents)

    @app.post(
        "/v1/tenants/{tenant_id}/ingest-jobs/file",
        response_model=IngestJobResponse,
        status_code=202,
        tags=["knowledge-base"],
    )
    def submit_ingest_file_job(
        tenant_id: TenantId, payload: FileDocumentRequest
    ) -> IngestJobResponse:
        document = _document_from_file_request(payload, ocr_lang=settings.ocr_lang)
        return service.submit_ingest_job(tenant_id, [document])

    @app.get(
        "/v1/tenants/{tenant_id}/ingest-jobs/{job_id}",
        response_model=IngestJobResponse,
        tags=["knowledge-base"],
    )
    def get_ingest_job(tenant_id: TenantId, job_id: JobId) -> IngestJobResponse:
        snapshot = service.get_ingest_job(tenant_id, job_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="ingest job not found")
        return snapshot

    @app.get(
        "/v1/tenants/{tenant_id}/export",
        response_model=ExportResponse,
        tags=["knowledge-base"],
    )
    def export_tenant(tenant_id: TenantId) -> ExportResponse:
        return service.export_tenant(tenant_id)

    @app.post(
        "/v1/tenants/{tenant_id}/restore",
        response_model=RestoreResponse,
        tags=["knowledge-base"],
    )
    def restore_tenant(
        tenant_id: TenantId, payload: RestoreRequest
    ) -> RestoreResponse:
        return service.restore_tenant(tenant_id, payload)

    @app.post(
        "/v1/tenants/{tenant_id}/search",
        response_model=SearchResponse,
        tags=["knowledge-base"],
    )
    def search(tenant_id: TenantId, payload: SearchRequest) -> SearchResponse:
        return service.search(tenant_id, payload)

    @app.delete(
        "/v1/tenants/{tenant_id}/documents/{doc_id}",
        response_model=DeleteResponse,
        tags=["knowledge-base"],
    )
    def delete_document(tenant_id: TenantId, doc_id: DocId) -> DeleteResponse:
        return service.delete_document(tenant_id, doc_id)

    return app


app = create_app()