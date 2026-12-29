from milvus_ai_apps.stores import InMemoryVectorStore, VectorRecord


def _record(
    pk: str,
    tenant_id: str,
    doc_id: str,
    chunk_index: int,
    vector: list[float],
    content: str = "content",
) -> VectorRecord:
    return VectorRecord(
        pk=pk,
        tenant_id=tenant_id,
        doc_id=doc_id,
        chunk_index=chunk_index,
        title="title",
        source="source.md",
        content=content,
        content_sha256="0" * 64,
        metadata={"k": "v"},
        vector=vector,
    )


def test_search_orders_by_similarity_and_isolates_tenants() -> None:
    store = InMemoryVectorStore()
    store.upsert(
        [
            _record("p1", "acme", "d1", 0, [1.0, 0.0], "exact"),
            _record("p2", "acme", "d1", 1, [0.0, 1.0], "orthogonal"),
            _record("p3", "globex", "d2", 0, [1.0, 0.0], "other tenant"),
        ]
    )

    hits = store.search("acme", [1.0, 0.0], limit=5)
    assert [hit.pk for hit in hits] == ["p1", "p2"]
    assert hits[0].score > hits[1].score
    assert store.search("acme", [1.0, 0.0], limit=0) == []

    other_hits = store.search("globex", [1.0, 0.0], limit=5)
    assert [hit.doc_id for hit in other_hits] == ["d2"]


def test_upsert_same_pk_replaces_and_delete_removes_document_chunks() -> None:
    store = InMemoryVectorStore()
    store.upsert([_record("p1", "acme", "d1", 0, [1.0, 0.0], "old")])
    store.upsert([_record("p1", "acme", "d1", 0, [1.0, 0.0], "new")])

    assert store.health()["records"] == 1
    assert store.search("acme", [1.0, 0.0], limit=1)[0].content == "new"

    store.upsert([_record("p2", "acme", "d1", 1, [0.5, 0.5], "second")])
    assert store.delete_document("acme", "d1") == 2
    assert store.delete_document("acme", "d1") == 0
    assert store.search("acme", [1.0, 0.0], limit=5) == []