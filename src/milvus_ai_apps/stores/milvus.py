"""Milvus-backed vector store using MilvusClient and partition-key multi-tenancy."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Sequence
from typing import Any

from milvus_ai_apps.stores.base import VectorRecord, VectorSearchHit, VectorStore

_TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_DOC_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_FILTER_KEY_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")
_ACL_GROUP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_ACL_SLOT_COUNT = 8
_EXPORT_LIMIT = 16384
_OUTPUT_FIELDS = [
    "pk",
    "doc_id",
    "chunk_index",
    "title",
    "source",
    "content",
    "metadata",
]


def _validate_identifier(value: str, pattern: re.Pattern[str], name: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def _json_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _filter_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return _json_quote(value)
    raise ValueError(f"unsupported filter value type: {type(value).__name__}")


def build_filter_expression(
    tenant_id: str,
    filters: dict[str, Any] | None = None,
    acl_groups: Sequence[str] | None = None,
) -> str:
    """Build a Milvus boolean expression for tenant, metadata and ACL filtering."""

    clauses = [f"tenant_id == {_json_quote(tenant_id)}"]
    for key, value in (filters or {}).items():
        if not isinstance(key, str) or not _FILTER_KEY_RE.fullmatch(key):
            raise ValueError(f"invalid filter key: {key!r}")
        clauses.append(f"metadata[{_json_quote(key)}] == {_filter_literal(value)}")
    if acl_groups is not None:
        groups: list[str] = []
        for group in acl_groups:
            if not isinstance(group, str) or not _ACL_GROUP_RE.fullmatch(group):
                raise ValueError(f"invalid acl group: {group!r}")
            if group not in groups:
                groups.append(group)
        if "public" not in groups:
            groups.append("public")
        fields = ["acl_group"] + [
            f"acl_slot_{index}" for index in range(_ACL_SLOT_COUNT)
        ]
        acl_terms = [
            f"metadata[{_json_quote(field)}] == {_json_quote(group)}"
            for field in fields
            for group in groups
        ]
        clauses.append("(" + " or ".join(acl_terms) + ")")
    return " and ".join(clauses)


class MilvusVectorStore(VectorStore):
    """Milvus adapter.

    The collection schema uses a VARCHAR primary key (idempotent upserts), a
    ``tenant_id`` partition key (physical tenant isolation and pruning), a JSON
    metadata column, and a dense vector index configured by the caller.

    ``pymilvus`` is imported lazily so the rest of the application can run
    without initializing a Milvus client. Connecting with a local ``*.db`` URI
    uses Milvus Lite in-process on Linux/macOS; production uses a standalone or
    cloud endpoint (``http://host:19530`` / Zilliz Cloud URI).
    """

    def __init__(
        self,
        *,
        uri: str,
        collection_name: str,
        dim: int,
        token: str = "",
        user: str = "",
        password: str = "",
        db_name: str = "",
        index_type: str = "AUTOINDEX",
        metric_type: str = "COSINE",
        consistency_level: str = "Strong",
        hybrid_search: bool = True,
        rrf_k: int = 60,
        client: Any | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.uri = uri
        self.collection_name = collection_name
        self.dim = dim
        self.token = token
        self.user = user
        self.password = password
        self.db_name = db_name
        self.index_type = index_type
        self.metric_type = metric_type
        self.consistency_level = consistency_level
        self.hybrid_search_enabled = hybrid_search
        self.rrf_k = rrf_k
        self._bm25_available = False
        self._client = client
        self._ready = False
        # Re-entrant: ensure_ready() holds the lock while lazily creating the client.
        self._lock = threading.RLock()

    def _get_client(self) -> Any:
        if self._client is None:
            with self._lock:
                if self._client is None:
                    from pymilvus import MilvusClient

                    kwargs: dict[str, Any] = {"uri": self.uri}
                    if self.token:
                        kwargs["token"] = self.token
                    if self.user:
                        kwargs["user"] = self.user
                    if self.password:
                        kwargs["password"] = self.password
                    if self.db_name:
                        kwargs["db_name"] = self.db_name
                    self._client = MilvusClient(**kwargs)
        return self._client

    def ensure_ready(self) -> None:
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            from pymilvus import DataType, Function, FunctionType, MilvusClient

            client = self._get_client()
            created = False
            if not client.has_collection(self.collection_name):
                schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
                schema.add_field(
                    field_name="pk",
                    datatype=DataType.VARCHAR,
                    is_primary=True,
                    max_length=64,
                )
                schema.add_field(
                    field_name="tenant_id",
                    datatype=DataType.VARCHAR,
                    max_length=64,
                    is_partition_key=True,
                )
                schema.add_field(field_name="doc_id", datatype=DataType.VARCHAR, max_length=128)
                schema.add_field(field_name="chunk_index", datatype=DataType.INT64)
                schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=4096)
                schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=4096)
                if self.hybrid_search_enabled:
                    schema.add_field(
                        field_name="content",
                        datatype=DataType.VARCHAR,
                        max_length=16384,
                        enable_analyzer=True,
                    )
                    schema.add_field(
                        field_name="sparse", datatype=DataType.SPARSE_FLOAT_VECTOR
                    )
                    schema.add_function(
                        Function(
                            name="content_bm25",
                            input_field_names=["content"],
                            output_field_names=["sparse"],
                            function_type=FunctionType.BM25,
                        )
                    )
                else:
                    schema.add_field(
                        field_name="content", datatype=DataType.VARCHAR, max_length=16384
                    )
                schema.add_field(
                    field_name="content_sha256", datatype=DataType.VARCHAR, max_length=64
                )
                schema.add_field(field_name="metadata", datatype=DataType.JSON)
                schema.add_field(
                    field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=self.dim
                )
                index_params = MilvusClient.prepare_index_params()
                index_params.add_index(
                    field_name="vector",
                    index_type=self.index_type,
                    metric_type=self.metric_type,
                )
                if self.hybrid_search_enabled:
                    index_params.add_index(
                        field_name="sparse",
                        index_type="SPARSE_INVERTED_INDEX",
                        metric_type="BM25",
                    )
                try:
                    client.create_collection(
                        collection_name=self.collection_name,
                        schema=schema,
                        index_params=index_params,
                        consistency_level=self.consistency_level,
                    )
                    created = True
                except Exception:
                    # Another worker may have created the collection concurrently.
                    if not client.has_collection(self.collection_name):
                        raise
            if created:
                self._bm25_available = self.hybrid_search_enabled
            else:
                self._bm25_available = self._detect_bm25(client)
            self._ready = True

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        if not records:
            return 0
        self.ensure_ready()
        rows = []
        for record in records:
            _validate_identifier(record.tenant_id, _TENANT_RE, "tenant_id")
            _validate_identifier(record.doc_id, _DOC_RE, "doc_id")
            if len(record.vector) != self.dim:
                raise ValueError(
                    f"vector dimension mismatch: expected {self.dim}, got {len(record.vector)}"
                )
            rows.append(
                {
                    "pk": record.pk,
                    "tenant_id": record.tenant_id,
                    "doc_id": record.doc_id,
                    "chunk_index": record.chunk_index,
                    "title": record.title,
                    "source": record.source,
                    "content": record.content,
                    "content_sha256": record.content_sha256,
                    "metadata": record.metadata,
                    "vector": [float(value) for value in record.vector],
                }
            )
        self._get_client().upsert(collection_name=self.collection_name, data=rows)
        return len(rows)

    def _detect_bm25(self, client: Any) -> bool:
        if not self.hybrid_search_enabled:
            return False
        try:
            info = client.describe_collection(self.collection_name)
        except Exception:  # pragma: no cover - depends on server implementation
            return False
        if not isinstance(info, dict):
            return False
        fields = info.get("fields")
        if fields is None and isinstance(info.get("schema"), dict):
            fields = info["schema"].get("fields")
        if not isinstance(fields, list):
            return False
        for field_info in fields:
            name = ""
            if isinstance(field_info, dict):
                name = field_info.get("name", "")
            else:
                name = getattr(field_info, "name", "")
            if name == "sparse":
                return True
        return False

    def _parse_hits(
        self, raw_hits: Sequence[Any], *, normalize_hybrid: bool = False
    ) -> list[VectorSearchHit]:
        normalized: list[VectorSearchHit] = []
        for hit in raw_hits:
            entity = hit.get("entity") or hit
            metadata = entity.get("metadata", {})
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except json.JSONDecodeError:
                    metadata = {}
            if not isinstance(metadata, dict):
                metadata = {}
            normalized.append(
                VectorSearchHit(
                    pk=str(entity.get("pk", hit.get("id", ""))),
                    doc_id=str(entity.get("doc_id", "")),
                    chunk_index=int(entity.get("chunk_index", 0)),
                    title=str(entity.get("title", "")),
                    source=str(entity.get("source", "")),
                    content=str(entity.get("content", "")),
                    metadata=metadata,
                    score=float(hit.get("distance", hit.get("score", 0.0))),
                )
            )
        if normalize_hybrid and normalized:
            max_score = max(item.score for item in normalized)
            if max_score > 0:
                for item in normalized:
                    item.score = item.score / max_score
        return normalized

    def search(
        self,
        tenant_id: str,
        query_vector: Sequence[float],
        limit: int,
        filters: dict[str, Any] | None = None,
        query_text: str = "",
        acl_groups: Sequence[str] | None = None,
    ) -> list[VectorSearchHit]:
        if limit <= 0:
            return []
        _validate_identifier(tenant_id, _TENANT_RE, "tenant_id")
        if len(query_vector) != self.dim:
            raise ValueError(
                f"query vector dimension mismatch: expected {self.dim}, got {len(query_vector)}"
            )
        self.ensure_ready()
        filter_expression = build_filter_expression(tenant_id, filters, acl_groups)
        client = self._get_client()
        if self.hybrid_search_enabled and self._bm25_available and query_text.strip():
            from pymilvus import AnnSearchRequest, RRFRanker

            dense_request = AnnSearchRequest(
                data=[[float(value) for value in query_vector]],
                anns_field="vector",
                param={"metric_type": self.metric_type, "params": {}},
                limit=limit,
                expr=filter_expression,
            )
            sparse_request = AnnSearchRequest(
                data=[query_text],
                anns_field="sparse",
                param={"metric_type": "BM25", "params": {}},
                limit=limit,
                expr=filter_expression,
            )
            results = client.hybrid_search(
                collection_name=self.collection_name,
                reqs=[dense_request, sparse_request],
                ranker=RRFRanker(k=self.rrf_k),
                limit=limit,
                output_fields=_OUTPUT_FIELDS,
            )
            hits = results[0] if results else []
            return self._parse_hits(hits, normalize_hybrid=True)

        results = client.search(
            collection_name=self.collection_name,
            data=[[float(value) for value in query_vector]],
            anns_field="vector",
            filter=filter_expression,
            limit=limit,
            output_fields=_OUTPUT_FIELDS,
            search_params={"metric_type": self.metric_type, "params": {}},
        )
        hits = results[0] if results else []
        return self._parse_hits(hits)

    @staticmethod
    def _parse_delete_count(result: Any) -> int:
        if isinstance(result, dict):
            for key in ("delete_count", "deleted_count"):
                if key in result:
                    return int(result[key])
        if isinstance(result, list):
            # MilvusClient may return the deleted primary keys instead of a count.
            return len(result)
        return 0

    def delete_document(self, tenant_id: str, doc_id: str) -> int:
        _validate_identifier(tenant_id, _TENANT_RE, "tenant_id")
        _validate_identifier(doc_id, _DOC_RE, "doc_id")
        self.ensure_ready()
        result = self._get_client().delete(
            collection_name=self.collection_name,
            filter=f'tenant_id == "{tenant_id}" and doc_id == "{doc_id}"',
        )
        return self._parse_delete_count(result)

    def delete_tenant(self, tenant_id: str) -> int:
        _validate_identifier(tenant_id, _TENANT_RE, "tenant_id")
        self.ensure_ready()
        result = self._get_client().delete(
            collection_name=self.collection_name,
            filter=build_filter_expression(tenant_id),
        )
        return self._parse_delete_count(result)

    def export_tenant(self, tenant_id: str) -> list[VectorRecord]:
        _validate_identifier(tenant_id, _TENANT_RE, "tenant_id")
        self.ensure_ready()
        rows = self._get_client().query(
            collection_name=self.collection_name,
            filter=build_filter_expression(tenant_id),
            output_fields=[
                "pk",
                "doc_id",
                "chunk_index",
                "title",
                "source",
                "content",
                "content_sha256",
                "metadata",
                "vector",
            ],
            limit=_EXPORT_LIMIT,
        )
        if len(rows) >= _EXPORT_LIMIT:
            raise RuntimeError(
                f"tenant export exceeds {_EXPORT_LIMIT} chunks; "
                "split or archive directly from Milvus"
            )
        records: list[VectorRecord] = []
        for row in rows:
            metadata = row.get("metadata", {})
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except json.JSONDecodeError:
                    metadata = {}
            if not isinstance(metadata, dict):
                metadata = {}
            vector = row.get("vector") or []
            records.append(
                VectorRecord(
                    pk=str(row.get("pk", "")),
                    tenant_id=tenant_id,
                    doc_id=str(row.get("doc_id", "")),
                    chunk_index=int(row.get("chunk_index", 0)),
                    title=str(row.get("title", "")),
                    source=str(row.get("source", "")),
                    content=str(row.get("content", "")),
                    content_sha256=str(row.get("content_sha256", "")),
                    metadata=metadata,
                    vector=[float(value) for value in vector],
                )
            )
        return records

    def health(self) -> dict[str, Any]:
        try:
            collections = self._get_client().list_collections()
            exists = self.collection_name in collections
            return {
                "backend": "milvus",
                "status": "ok" if exists else "degraded",
                "collection": self.collection_name,
                "collection_exists": exists,
            }
        except Exception as exc:  # pragma: no cover - depends on external service state
            return {
                "backend": "milvus",
                "status": "error",
                "collection": self.collection_name,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def close(self) -> None:
        client = self._client
        if client is not None:
            try:
                client.close()
            except Exception:  # pragma: no cover - best-effort shutdown
                pass
        self._ready = False