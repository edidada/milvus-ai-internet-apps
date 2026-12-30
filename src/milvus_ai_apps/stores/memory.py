"""Thread-safe in-memory vector store for local development and hermetic tests."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

from milvus_ai_apps.embeddings import cosine_similarity
from milvus_ai_apps.stores.base import VectorRecord, VectorSearchHit, VectorStore


class InMemoryVectorStore(VectorStore):
    """A small exact-search store; it never opens a connection or starts Milvus."""

    def __init__(self) -> None:
        self._records: dict[str, VectorRecord] = {}
        self._lock = threading.RLock()

    def ensure_ready(self) -> None:
        return None

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        with self._lock:
            for record in records:
                self._records[record.pk] = record
        return len(records)

    def search(
        self,
        tenant_id: str,
        query_vector: Sequence[float],
        limit: int,
        filters: dict[str, Any] | None = None,
        query_text: str = "",
    ) -> list[VectorSearchHit]:
        if limit <= 0:
            return []
        with self._lock:
            candidates = [
                record
                for record in self._records.values()
                if record.tenant_id == tenant_id
                and all(
                    record.metadata.get(key) == value
                    for key, value in (filters or {}).items()
                )
            ]
        scored = [
            (
                cosine_similarity(query_vector, record.vector),
                record,
            )
            for record in candidates
        ]
        scored.sort(key=lambda item: (-item[0], item[1].pk))
        return [
            VectorSearchHit(
                pk=record.pk,
                doc_id=record.doc_id,
                chunk_index=record.chunk_index,
                title=record.title,
                source=record.source,
                content=record.content,
                metadata=dict(record.metadata),
                score=float(score),
                vector=list(record.vector),
            )
            for score, record in scored[:limit]
        ]

    def delete_document(self, tenant_id: str, doc_id: str) -> int:
        with self._lock:
            stale_keys = [
                pk
                for pk, record in self._records.items()
                if record.tenant_id == tenant_id and record.doc_id == doc_id
            ]
            for pk in stale_keys:
                del self._records[pk]
        return len(stale_keys)

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "memory",
                "status": "ok",
                "records": len(self._records),
            }

    def clear(self) -> None:
        with self._lock:
            self._records.clear()