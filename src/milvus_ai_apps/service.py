"""Application service orchestrating chunking, embedding, storage, and hybrid ranking."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from time import perf_counter

from milvus_ai_apps._version import __version__
from milvus_ai_apps.chunking import TextChunk, TextChunker
from milvus_ai_apps.config import Settings
from milvus_ai_apps.embeddings import Embedder, HashingEmbedder, OpenAICompatibleEmbedder
from milvus_ai_apps.jobs import IngestJobManager
from milvus_ai_apps.models import (
    DOC_ID_PATTERN,
    FILTER_KEY_PATTERN,
    TENANT_ID_PATTERN,
    DeleteResponse,
    DocumentIn,
    ExportRecord,
    ExportResponse,
    HealthResponse,
    IngestedDocument,
    IngestJobResponse,
    IngestResponse,
    RestoreRequest,
    RestoreResponse,
    SearchHitModel,
    SearchRequest,
    SearchResponse,
)
from milvus_ai_apps.query_rewrite import (
    NoopQueryRewriter,
    OpenAICompatibleQueryRewriter,
    QueryRewriter,
)
from milvus_ai_apps.rerank import (
    HttpReranker,
    LexicalReranker,
    Reranker,
    mmr_select,
    rrf_merge,
)
from milvus_ai_apps.stores import (
    InMemoryVectorStore,
    MilvusVectorStore,
    VectorRecord,
    VectorStore,
)

_TENANT_RE = re.compile(TENANT_ID_PATTERN)
_DOC_RE = re.compile(DOC_ID_PATTERN)
_ACL_SLOT_COUNT = 8


class InvalidRequestError(ValueError):
    """Raised when a request violates a domain validation rule."""


def validate_tenant_id(tenant_id: str) -> str:
    if not isinstance(tenant_id, str) or not _TENANT_RE.fullmatch(tenant_id):
        raise InvalidRequestError(
            "tenant_id must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
        )
    return tenant_id


def validate_doc_id(doc_id: str) -> str:
    if not isinstance(doc_id, str) or not _DOC_RE.fullmatch(doc_id):
        raise InvalidRequestError(
            "doc_id must match ^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
        )
    return doc_id


def _embedding_text(title: str, chunk: TextChunk) -> str:
    """Prepend document/section context before embedding and lexical matching."""

    context: list[str] = []
    if title.strip():
        context.append(f"文档：{title.strip()}")
    if chunk.section.strip():
        context.append(f"章节：{chunk.section.strip()}")
    if not context:
        return chunk.content
    return "\n".join(context) + "\n" + chunk.content


def _effective_acl_groups(document: DocumentIn) -> list[str]:
    groups: list[str] = []
    candidates: list[str] = []
    if document.acl_group is not None:
        candidates.append(document.acl_group)
    if document.acl_groups:
        candidates.extend(document.acl_groups)
    for group in candidates:
        if group not in groups:
            groups.append(group)
    if len(groups) > _ACL_SLOT_COUNT:
        raise InvalidRequestError(
            f"too many acl groups: {len(groups)} > {_ACL_SLOT_COUNT}"
        )
    return groups


def _record_metadata(document: DocumentIn) -> dict[str, object]:
    metadata: dict[str, object] = dict(document.metadata)
    groups = _effective_acl_groups(document)
    if groups:
        metadata["acl_group"] = groups[0]
        for index, group in enumerate(groups):
            metadata[f"acl_slot_{index}"] = group
    if document.version is not None:
        metadata["doc_version"] = document.version
    return metadata


class KnowledgeBaseService:
    """Multi-tenant ingestion and hybrid retrieval facade."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        store: VectorStore | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        query_rewriter: QueryRewriter | None = None,
        chunker: TextChunker | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.embedder = embedder or self._build_embedder()
        if self.embedder.dim != self.settings.embedding_dim:
            raise ValueError(
                "embedder.dim must match settings.embedding_dim "
                f"({self.embedder.dim} != {self.settings.embedding_dim})"
            )
        self.store = store or self._build_store()
        self.reranker = reranker or self._build_reranker()
        self.query_rewriter = query_rewriter or self._build_query_rewriter()
        self.chunker = chunker or TextChunker(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.jobs = IngestJobManager(
            runner=self._run_ingest_job,
            max_workers=self.settings.job_max_workers,
            history_limit=self.settings.job_history_limit,
            db_path=self.settings.job_store_path,
        )

    def _build_embedder(self) -> Embedder:
        settings = self.settings
        if settings.embedder_backend == "hash":
            return HashingEmbedder(dim=settings.embedding_dim)
        if settings.embedder_backend == "openai_compatible":
            return OpenAICompatibleEmbedder(
                base_url=settings.embedding_base_url,
                api_key=settings.embedding_api_key,
                model=settings.embedding_model,
                dim=settings.embedding_dim,
                timeout=settings.embedding_timeout_seconds,
                batch_size=settings.embedding_batch_size,
            )
        raise ValueError(f"unsupported embedder_backend: {settings.embedder_backend!r}")

    def _build_reranker(self) -> Reranker:
        settings = self.settings
        if settings.reranker_backend == "lexical":
            return LexicalReranker()
        if settings.reranker_backend == "http":
            return HttpReranker(
                url=settings.reranker_url,
                model=settings.reranker_model,
                api_key=settings.reranker_api_key,
                timeout=settings.reranker_timeout_seconds,
            )
        raise ValueError(f"unsupported reranker_backend: {settings.reranker_backend!r}")

    def _build_query_rewriter(self) -> QueryRewriter:
        settings = self.settings
        if settings.query_rewrite_backend == "none":
            return NoopQueryRewriter()
        if settings.query_rewrite_backend == "openai_compatible":
            return OpenAICompatibleQueryRewriter(
                base_url=settings.query_rewrite_base_url,
                api_key=settings.query_rewrite_api_key,
                model=settings.query_rewrite_model,
                variants=settings.query_rewrite_variants,
                timeout=settings.query_rewrite_timeout_seconds,
            )
        raise ValueError(
            f"unsupported query_rewrite_backend: {settings.query_rewrite_backend!r}"
        )

    def _build_store(self) -> VectorStore:
        if self.settings.store_backend == "memory":
            return InMemoryVectorStore()
        return MilvusVectorStore(
            uri=self.settings.milvus_uri,
            collection_name=self.settings.milvus_collection,
            dim=self.settings.embedding_dim,
            token=self.settings.milvus_token,
            user=self.settings.milvus_user,
            password=self.settings.milvus_password,
            db_name=self.settings.milvus_db,
            index_type=self.settings.milvus_index_type,
            metric_type=self.settings.milvus_metric_type,
            consistency_level=self.settings.milvus_consistency_level,
            hybrid_search=self.settings.milvus_hybrid_search,
            rrf_k=self.settings.milvus_rrf_k,
        )

    def startup(self) -> None:
        self.store.ensure_ready()
        self.jobs.recover()

    def shutdown(self) -> None:
        self.jobs.shutdown()
        self.store.close()

    def ingest_documents(
        self, tenant_id: str, documents: Sequence[DocumentIn]
    ) -> IngestResponse:
        validate_tenant_id(tenant_id)
        if not documents:
            raise InvalidRequestError("at least one document is required")
        if len(documents) > self.settings.max_documents_per_request:
            raise InvalidRequestError(
                "too many documents in one request: "
                f"{len(documents)} > {self.settings.max_documents_per_request}"
            )

        started = perf_counter()
        results: list[IngestedDocument] = []
        for document in documents:
            validate_doc_id(document.doc_id)
            chunks = self.chunker.split(document.content)
            if not chunks:
                raise InvalidRequestError(f"document {document.doc_id!r} has no indexable text")

            embedding_inputs = [
                _embedding_text(document.title, chunk) for chunk in chunks
            ]
            vectors = self.embedder.embed_documents(embedding_inputs)
            if len(vectors) != len(chunks):
                raise InvalidRequestError("embedder returned an unexpected vector count")

            records: list[VectorRecord] = []
            for chunk, vector in zip(chunks, vectors, strict=True):
                if len(vector) != self.settings.embedding_dim:
                    raise InvalidRequestError(
                        "embedder returned a vector with the wrong dimension"
                    )
                content_sha = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()
                raw_key = (
                    f"{tenant_id}\n{document.doc_id}\n{chunk.index}\n{content_sha}"
                ).encode()
                pk = hashlib.sha256(raw_key).hexdigest()
                records.append(
                    VectorRecord(
                        pk=pk,
                        tenant_id=tenant_id,
                        doc_id=document.doc_id,
                        chunk_index=chunk.index,
                        title=document.title,
                        source=document.source,
                        content=chunk.content,
                        content_sha256=content_sha,
                        metadata=_record_metadata(document),
                        vector=[float(value) for value in vector],
                    )
                )

            # Replace the document atomically from the caller's point of view:
            # remove stale chunks from an older version, then upsert new chunks.
            self.store.delete_document(tenant_id, document.doc_id)
            upserted = 0
            batch_size = self.settings.upsert_batch_size
            for offset in range(0, len(records), batch_size):
                upserted += self.store.upsert(records[offset : offset + batch_size])
            results.append(
                IngestedDocument(
                    doc_id=document.doc_id,
                    chunks=len(chunks),
                    upserted=upserted,
                )
            )

        return IngestResponse(
            tenant_id=tenant_id,
            documents=results,
            total_chunks=sum(item.chunks for item in results),
            total_upserted=sum(item.upserted for item in results),
            took_ms=round((perf_counter() - started) * 1000.0, 3),
        )

    def search(self, tenant_id: str, request: SearchRequest) -> SearchResponse:
        validate_tenant_id(tenant_id)
        settings = self.settings
        top_k = request.top_k if request.top_k is not None else settings.default_top_k
        candidate_k = (
            request.candidate_k
            if request.candidate_k is not None
            else settings.default_candidate_k
        )
        candidate_k = max(candidate_k, top_k)
        alpha = request.alpha if request.alpha is not None else settings.default_alpha
        filters = dict(request.filters)
        if request.doc_version is not None:
            existing_version = filters.get("doc_version")
            if existing_version is not None and existing_version != request.doc_version:
                raise InvalidRequestError(
                    "doc_version conflicts with filters['doc_version']"
                )
            filters["doc_version"] = request.doc_version
        if len(filters) > settings.max_filters:
            raise InvalidRequestError(
                f"too many filters: {len(filters)} > {settings.max_filters}"
            )
        for key in filters:
            if not FILTER_KEY_PATTERN.fullmatch(key):
                raise InvalidRequestError(f"invalid filter key: {key!r}")

        started = perf_counter()
        use_query_rewrite = (
            request.query_rewrite
            if request.query_rewrite is not None
            else settings.query_rewrite_backend != "none"
        )
        queries = [request.query]
        if use_query_rewrite:
            try:
                variants = self.query_rewriter.rewrite(request.query)
            except Exception:
                # Rewriting is an optimization; retrieval still proceeds with the original query.
                variants = []
            for variant in variants:
                if variant.strip() and variant not in queries:
                    queries.append(variant)

        candidate_lists = []
        for query_text in queries:
            query_vector = self.embedder.embed_query(query_text)
            if len(query_vector) != settings.embedding_dim:
                raise InvalidRequestError("query embedding has the wrong dimension")
            candidate_lists.append(
                self.store.search(
                    tenant_id,
                    query_vector,
                    limit=candidate_k,
                    filters=filters or None,
                    query_text=query_text,
                    acl_groups=request.acl_groups,
                )
            )
        candidates = (
            candidate_lists[0]
            if len(candidate_lists) == 1
            else rrf_merge(candidate_lists)
        )
        rerank_k = (
            top_k
            if settings.mmr_lambda >= 1.0
            else min(len(candidates), max(top_k, top_k * 4))
        )
        ranked = self.reranker.rerank(
            request.query,
            candidates,
            top_k=rerank_k,
            alpha=alpha,
        )
        if settings.mmr_lambda < 1.0:
            ranked = mmr_select(
                ranked, top_k=top_k, lambda_=settings.mmr_lambda
            )
        hits = [
            SearchHitModel(
                doc_id=item.hit.doc_id,
                chunk_index=item.hit.chunk_index,
                title=item.hit.title,
                source=item.hit.source,
                content=item.hit.content,
                score=round(item.score, 6),
                vector_score=round(item.vector_score, 6),
                lexical_score=round(item.lexical_score, 6),
                metadata=item.hit.metadata,
            )
            for item in ranked[:top_k]
        ]

        return SearchResponse(
            tenant_id=tenant_id,
            query=request.query,
            hits=hits,
            took_ms=round((perf_counter() - started) * 1000.0, 3),
        )

    def _run_ingest_job(self, tenant_id: str, payload_json: str) -> IngestResponse:
        documents = [
            DocumentIn.model_validate(item) for item in json.loads(payload_json)
        ]
        return self.ingest_documents(tenant_id, documents)

    def submit_ingest_job(
        self, tenant_id: str, documents: Sequence[DocumentIn]
    ) -> IngestJobResponse:
        validate_tenant_id(tenant_id)
        if not documents:
            raise InvalidRequestError("at least one document is required")
        payload_json = json.dumps(
            [document.model_dump(mode="json") for document in documents],
            ensure_ascii=False,
        )
        return self.jobs.submit(tenant_id, payload_json)

    def get_ingest_job(
        self, tenant_id: str, job_id: str
    ) -> IngestJobResponse | None:
        validate_tenant_id(tenant_id)
        return self.jobs.get(tenant_id, job_id)

    def export_tenant(self, tenant_id: str) -> ExportResponse:
        validate_tenant_id(tenant_id)
        started = perf_counter()
        records = self.store.export_tenant(tenant_id)
        exported = [
            ExportRecord(
                pk=record.pk,
                doc_id=record.doc_id,
                chunk_index=record.chunk_index,
                title=record.title,
                source=record.source,
                content=record.content,
                content_sha256=record.content_sha256,
                metadata=dict(record.metadata),
                vector=list(record.vector),
            )
            for record in records
        ]
        return ExportResponse(
            tenant_id=tenant_id,
            records=exported,
            total=len(exported),
            took_ms=round((perf_counter() - started) * 1000.0, 3),
        )

    def restore_tenant(self, tenant_id: str, request: RestoreRequest) -> RestoreResponse:
        validate_tenant_id(tenant_id)
        started = perf_counter()
        records: list[VectorRecord] = []
        for item in request.records:
            validate_doc_id(item.doc_id)
            if item.chunk_index < 0:
                raise InvalidRequestError("chunk_index must be non-negative")
            if len(item.vector) != self.settings.embedding_dim:
                raise InvalidRequestError(
                    "restore vector dimension mismatch: "
                    f"expected {self.settings.embedding_dim}, got {len(item.vector)}"
                )
            if any(not math.isfinite(value) for value in item.vector):
                raise InvalidRequestError("restore vectors must contain finite numbers")
            records.append(
                VectorRecord(
                    pk=item.pk,
                    tenant_id=tenant_id,
                    doc_id=item.doc_id,
                    chunk_index=item.chunk_index,
                    title=item.title,
                    source=item.source,
                    content=item.content,
                    content_sha256=item.content_sha256,
                    metadata=dict(item.metadata),
                    vector=[float(value) for value in item.vector],
                )
            )
        upserted = 0
        removed = 0
        if request.replace:
            removed = self.store.delete_tenant(tenant_id)
        batch_size = self.settings.upsert_batch_size
        for offset in range(0, len(records), batch_size):
            upserted += self.store.upsert(records[offset : offset + batch_size])
        return RestoreResponse(
            tenant_id=tenant_id,
            records=len(records),
            upserted=upserted,
            removed=removed,
            took_ms=round((perf_counter() - started) * 1000.0, 3),
        )

    def delete_document(self, tenant_id: str, doc_id: str) -> DeleteResponse:
        validate_tenant_id(tenant_id)
        validate_doc_id(doc_id)
        started = perf_counter()
        removed = self.store.delete_document(tenant_id, doc_id)
        return DeleteResponse(
            tenant_id=tenant_id,
            doc_id=doc_id,
            deleted_chunks=removed,
            took_ms=round((perf_counter() - started) * 1000.0, 3),
        )

    def health(self) -> HealthResponse:
        details = self.store.health()
        status = "ok" if details.get("status") == "ok" else "unavailable"
        return HealthResponse(
            status=status,
            app=self.settings.app_name,
            version=__version__,
            details=details,
        )