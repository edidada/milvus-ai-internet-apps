import pytest

from milvus_ai_apps.config import Settings
from milvus_ai_apps.embeddings import HashingEmbedder
from milvus_ai_apps.models import DocumentIn, SearchRequest
from milvus_ai_apps.service import InvalidRequestError, KnowledgeBaseService
from milvus_ai_apps.stores.milvus import build_filter_expression


def _service(**overrides) -> KnowledgeBaseService:
    values = {
        "store_backend": "memory",
        "embedding_dim": 256,
        "chunk_size": 100,
        "chunk_overlap": 20,
        "max_documents_per_request": 3,
        "default_top_k": 3,
        "default_candidate_k": 10,
    }
    values.update(overrides)
    return KnowledgeBaseService(Settings(**values))


def test_ingest_search_and_tenant_isolation() -> None:
    service = _service()
    result = service.ingest_documents(
        "acme",
        [
            DocumentIn(
                doc_id="faq-1",
                title="Milvus 向量检索",
                source="kb/faq.md",
                content="Milvus 是向量数据库，支持大规模向量相似性检索和大模型知识库。",
                metadata={"category": "faq"},
            ),
            DocumentIn(
                doc_id="handbook-1",
                title="报销流程",
                source="kb/hr.md",
                content="员工报销需要提交发票并在财务系统中发起审批流程。",
            ),
        ],
    )
    assert result.tenant_id == "acme"
    assert result.total_chunks == 2
    assert result.total_upserted == 2

    service.ingest_documents(
        "globex",
        [
            DocumentIn(
                doc_id="faq-1",
                title="Milvus 向量检索",
                content="Milvus 是向量数据库，支持大规模向量相似性检索。",
            )
        ],
    )

    response = service.search("acme", SearchRequest(query="Milvus 向量相似性检索", top_k=2))
    assert response.hits
    assert response.hits[0].doc_id == "faq-1"
    assert response.hits[0].metadata == {"category": "faq"}
    assert 0.0 <= response.hits[0].score <= 1.0

    other = service.search("globex", SearchRequest(query="员工报销发票审批", top_k=2))
    assert {hit.doc_id for hit in other.hits} == {"faq-1"}
    assert service.search("unknown", SearchRequest(query="Milvus", top_k=2)).hits == []


def test_reingest_replaces_stale_chunks_and_is_idempotent() -> None:
    service = _service(chunk_size=100, chunk_overlap=10)
    long_content = "第一段介绍 Milvus 向量检索。" * 20
    first = service.ingest_documents(
        "acme", [DocumentIn(doc_id="doc-1", content=long_content)]
    )
    assert first.total_chunks > 1
    assert service.store.health()["records"] == first.total_chunks

    second = service.ingest_documents(
        "acme", [DocumentIn(doc_id="doc-1", content="短文档内容。")]
    )
    assert second.total_chunks == 1
    assert service.store.health()["records"] == 1

    third = service.ingest_documents(
        "acme", [DocumentIn(doc_id="doc-1", content="短文档内容。")]
    )
    assert third.total_upserted == 1
    assert service.store.health()["records"] == 1


def test_delete_document_and_validation_errors() -> None:
    service = _service(max_documents_per_request=1)
    service.ingest_documents("acme", [DocumentIn(doc_id="doc-1", content="内容 A。")])

    deleted = service.delete_document("acme", "doc-1")
    assert deleted.deleted_chunks == 1
    assert service.search("acme", SearchRequest(query="内容")).hits == []

    with pytest.raises(InvalidRequestError):
        service.ingest_documents("bad tenant", [DocumentIn(doc_id="doc-2", content="x")])

    with pytest.raises(InvalidRequestError):
        service.ingest_documents(
            "acme",
            [
                DocumentIn(doc_id="doc-2", content="x"),
                DocumentIn(doc_id="doc-3", content="y"),
            ],
        )

    health = service.health()
    assert health.status == "ok"
    assert health.details["backend"] == "memory"


def test_metadata_filters_are_applied_before_ranking() -> None:
    service = _service()
    service.ingest_documents(
        "acme",
        [
            DocumentIn(
                doc_id="faq-1",
                content="Milvus 向量检索",
                metadata={"category": "faq", "lang": "zh"},
            ),
            DocumentIn(
                doc_id="hr-1",
                content="员工报销流程",
                metadata={"category": "hr", "lang": "zh"},
            ),
        ],
    )
    filtered = service.search(
        "acme", SearchRequest(query="向量检索", top_k=2, filters={"category": "hr"})
    )
    assert [hit.doc_id for hit in filtered.hits] == ["hr-1"]

    no_match = service.search(
        "acme", SearchRequest(query="向量检索", filters={"lang": "en"})
    )
    assert no_match.hits == []


def test_contextual_chunk_text_is_used_for_embedding() -> None:
    class RecordingEmbedder:
        dim = 256

        def __init__(self) -> None:
            self.base = HashingEmbedder(dim=256)
            self.document_inputs: list[str] = []

        def embed_documents(self, texts):
            self.document_inputs.extend(texts)
            return self.base.embed_documents(texts)

        def embed_query(self, text):
            return self.base.embed_query(text)

    embedder = RecordingEmbedder()
    service = KnowledgeBaseService(
        Settings(store_backend="memory", embedding_dim=256, chunk_size=100, chunk_overlap=0),
        embedder=embedder,
    )
    service.ingest_documents(
        "acme",
        [
            DocumentIn(
                doc_id="policy-1",
                title="差旅制度",
                content="# 报销\n提交发票并完成审批。",
            )
        ],
    )
    assert len(embedder.document_inputs) == 1
    assert "文档：差旅制度" in embedder.document_inputs[0]
    assert "章节：报销" in embedder.document_inputs[0]
    assert "提交发票" in embedder.document_inputs[0]


def test_build_filter_expression_escapes_values() -> None:
    expression = build_filter_expression(
        "acme",
        {"lang": "zh", "version": 2, "enabled": True, "note": 'a"b\\c'},
    )
    assert expression == (
        'tenant_id == "acme" and metadata["lang"] == "zh" and metadata["version"] == 2 '
        'and metadata["enabled"] == true and metadata["note"] == "a\\"b\\\\c"'
    )
    with pytest.raises(ValueError, match="invalid filter key"):
        build_filter_expression("acme", {"bad key": "x"})