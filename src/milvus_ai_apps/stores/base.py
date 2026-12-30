"""Vector store contracts shared by the in-memory and Milvus backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class VectorRecord:
    pk: str
    tenant_id: str
    doc_id: str
    chunk_index: int
    title: str
    source: str
    content: str
    content_sha256: str
    metadata: dict[str, Any] = field(default_factory=dict)
    vector: list[float] = field(default_factory=list)


@dataclass(slots=True)
class VectorSearchHit:
    pk: str
    doc_id: str
    chunk_index: int
    title: str
    source: str
    content: str
    metadata: dict[str, Any]
    score: float
    vector: list[float] = field(default_factory=list)


class VectorStore(ABC):
    """Port implemented by every storage backend used by ``KnowledgeBaseService``."""

    @abstractmethod
    def ensure_ready(self) -> None:
        """Create remote resources (collection/index) if they do not exist yet."""

    @abstractmethod
    def upsert(self, records: Sequence[VectorRecord]) -> int:
        """Insert or replace records idempotently by primary key."""

    @abstractmethod
    def search(
        self,
        tenant_id: str,
        query_vector: Sequence[float],
        limit: int,
        filters: dict[str, Any] | None = None,
        query_text: str = "",
        acl_groups: Sequence[str] | None = None,
    ) -> list[VectorSearchHit]:
        """Return the nearest chunks isolated to one tenant, ordered by similarity."""

    @abstractmethod
    def delete_document(self, tenant_id: str, doc_id: str) -> int:
        """Delete every chunk belonging to one document, returning removed chunk count."""

    @abstractmethod
    def delete_tenant(self, tenant_id: str) -> int:
        """Delete every chunk belonging to one tenant, returning removed chunk count."""

    @abstractmethod
    def export_tenant(self, tenant_id: str) -> list[VectorRecord]:
        """Export every chunk belonging to one tenant for backup/restore."""

    @abstractmethod
    def health(self) -> dict[str, Any]:
        """Return a backend health snapshot without raising on connectivity errors."""

    def close(self) -> None:
        """Release resources. The default implementation is a no-op."""