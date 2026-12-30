"""FastAPI HTTP layer for the multi-tenant knowledge-base retrieval service."""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Annotated

from fastapi import FastAPI, Path, Request
from fastapi.responses import JSONResponse

from milvus_ai_apps._version import __version__
from milvus_ai_apps.config import Settings
from milvus_ai_apps.embeddings import Embedder
from milvus_ai_apps.models import (
    DOC_ID_PATTERN,
    TENANT_ID_PATTERN,
    DeleteResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
)
from milvus_ai_apps.rerank import Reranker
from milvus_ai_apps.service import InvalidRequestError, KnowledgeBaseService
from milvus_ai_apps.stores import VectorStore

logger = logging.getLogger("milvus_ai_apps.api")

TenantId = Annotated[
    str, Path(min_length=1, max_length=64, pattern=TENANT_ID_PATTERN)
]
DocId = Annotated[str, Path(min_length=1, max_length=128, pattern=DOC_ID_PATTERN)]


def create_app(
    settings: Settings | None = None,
    *,
    store: VectorStore | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> FastAPI:
    """Application factory enabling dependency injection for tests and deployments."""

    settings = settings or Settings()
    service = KnowledgeBaseService(
        settings, store=store, embedder=embedder, reranker=reranker
    )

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

    @app.middleware("http")
    async def _observe_requests(
        request: Request, call_next: Callable[[Request], object]
    ) -> object:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        started = perf_counter()
        response = await call_next(request)
        elapsed_ms = (perf_counter() - started) * 1000.0
        response.headers["x-request-id"] = request_id
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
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

    @app.post(
        "/v1/tenants/{tenant_id}/documents",
        response_model=IngestResponse,
        status_code=201,
        tags=["knowledge-base"],
    )
    def ingest_documents(tenant_id: TenantId, payload: IngestRequest) -> IngestResponse:
        return service.ingest_documents(tenant_id, payload.documents)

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