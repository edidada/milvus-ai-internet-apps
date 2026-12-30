from __future__ import annotations

from typing import Any

from milvus_ai_apps.stores.milvus import MilvusVectorStore, build_filter_expression


class DenseOnlyClient:
    def __init__(self) -> None:
        self.search_calls: list[dict[str, Any]] = []
        self.hybrid_calls: list[dict[str, Any]] = []

    def has_collection(self, name: str) -> bool:
        return True

    def describe_collection(self, name: str) -> dict[str, Any]:
        return {"fields": [{"name": "vector"}, {"name": "content"}]}

    def search(self, **kwargs: Any) -> list[list[dict[str, Any]]]:
        self.search_calls.append(kwargs)
        return [
            [
                {
                    "id": "dense-pk",
                    "distance": 0.75,
                    "entity": {
                        "pk": "dense-pk",
                        "doc_id": "doc-1",
                        "chunk_index": 0,
                        "title": "T",
                        "source": "s",
                        "content": "hello",
                        "metadata": {"team": "hr"},
                    },
                }
            ]
        ]


class HybridClient(DenseOnlyClient):
    def describe_collection(self, name: str) -> dict[str, Any]:
        return {"fields": [{"name": "vector"}, {"name": "sparse"}]}

    def hybrid_search(self, **kwargs: Any) -> list[list[dict[str, Any]]]:
        self.hybrid_calls.append(kwargs)
        return [
            [
                {
                    "id": "pk-2",
                    "distance": 0.02,
                    "entity": {
                        "pk": "pk-2",
                        "doc_id": "doc-2",
                        "chunk_index": 1,
                        "title": "Hybrid",
                        "source": "s",
                        "content": "hybrid hit",
                        "metadata": {"team": "platform"},
                    },
                },
                {
                    "id": "pk-1",
                    "distance": 0.01,
                    "entity": {
                        "pk": "pk-1",
                        "doc_id": "doc-1",
                        "chunk_index": 0,
                        "title": "Hybrid",
                        "source": "s",
                        "content": "hybrid hit 2",
                        "metadata": {},
                    },
                },
            ]
        ]


def test_milvus_store_falls_back_to_dense_for_collection_without_sparse() -> None:
    client = DenseOnlyClient()
    store = MilvusVectorStore(
        uri="http://unused", collection_name="c", dim=8, client=client
    )
    hits = store.search("acme", [0.1] * 8, limit=3, query_text="hello")
    assert len(hits) == 1
    assert hits[0].score == 0.75
    assert client.hybrid_calls == []
    assert len(client.search_calls) == 1


def test_milvus_store_uses_hybrid_search_when_sparse_field_exists() -> None:
    client = HybridClient()
    store = MilvusVectorStore(
        uri="http://unused", collection_name="c", dim=8, client=client, rrf_k=42
    )
    hits = store.search("acme", [0.1] * 8, limit=2, query_text="hybrid query")
    assert len(client.hybrid_calls) == 1
    call = client.hybrid_calls[0]
    assert len(call["reqs"]) == 2
    assert call["reqs"][0].anns_field == "vector"
    assert call["reqs"][1].anns_field == "sparse"
    assert call["limit"] == 2
    assert [hit.pk for hit in hits] == ["pk-2", "pk-1"]
    assert hits[0].score == 1.0
    assert hits[1].score == 0.5
    assert client.search_calls == []


def test_build_filter_expression_includes_acl_clause() -> None:
    expression = build_filter_expression(
        "acme", {"team": "finance"}, ["finance", "finance"]
    )
    assert expression.startswith(
        'tenant_id == "acme" and metadata["team"] == "finance" and ('
    )
    assert 'metadata["acl_group"] == "finance"' in expression
    assert 'metadata["acl_slot_0"] == "public"' in expression
    assert expression.count('== "finance"') == 10
    assert expression.count('== "public"') == 9


def test_milvus_export_tenant_returns_vector_records() -> None:
    class ExportClient(DenseOnlyClient):
        def query(self, **kwargs: Any) -> list[dict[str, Any]]:
            self.query_kwargs = kwargs
            return [
                {
                    "pk": "pk-1",
                    "doc_id": "doc-1",
                    "chunk_index": 0,
                    "title": "T",
                    "source": "s",
                    "content": "hello",
                    "content_sha256": "abc",
                    "metadata": {"team": "hr"},
                    "vector": [0.1] * 8,
                }
            ]

    client = ExportClient()
    store = MilvusVectorStore(
        uri="http://unused", collection_name="c", dim=8, client=client
    )
    records = store.export_tenant("acme")
    assert len(records) == 1
    assert records[0].pk == "pk-1"
    assert records[0].vector == [0.1] * 8
    assert client.query_kwargs["filter"] == 'tenant_id == "acme"'
    assert "vector" in client.query_kwargs["output_fields"]