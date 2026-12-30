from fastapi.testclient import TestClient

from milvus_ai_apps.api import create_app
from milvus_ai_apps.config import Settings


def _client() -> TestClient:
    settings = Settings(
        store_backend="memory",
        embedding_dim=128,
        chunk_size=100,
        chunk_overlap=20,
        max_documents_per_request=2,
        default_top_k=3,
        default_candidate_k=10,
    )
    return TestClient(create_app(settings))


def test_health_and_readyz() -> None:
    with _client() as client:
        response = client.get("/healthz")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

        ready = client.get("/readyz")
        assert ready.status_code == 200
        body = ready.json()
        assert body["status"] == "ok"
        assert body["details"]["backend"] == "memory"


def test_ingest_search_delete_flow() -> None:
    with _client() as client:
        payload = {
            "documents": [
                {
                    "doc_id": "faq-001",
                    "title": "Milvus 知识库",
                    "source": "kb/faq.md",
                    "content": "Milvus 是向量数据库，用于向量相似性检索和大模型知识库。",
                    "metadata": {"lang": "zh", "version": 1},
                }
            ]
        }
        ingest = client.post(
            "/v1/tenants/acme/documents",
            json=payload,
            headers={"x-request-id": "test-req-1"},
        )
        assert ingest.status_code == 201, ingest.text
        assert ingest.headers["x-request-id"] == "test-req-1"
        assert ingest.json()["total_chunks"] == 1

        search = client.post(
            "/v1/tenants/acme/search",
            json={"query": "Milvus 向量检索", "top_k": 3},
        )
        assert search.status_code == 200, search.text
        hits = search.json()["hits"]
        assert hits
        top_hit = hits[0]
        assert top_hit["doc_id"] == "faq-001"
        assert top_hit["metadata"] == {"lang": "zh", "version": 1}
        expected_score = (
            0.7 * ((top_hit["vector_score"] + 1.0) / 2.0) + 0.3 * top_hit["lexical_score"]
        )
        assert abs(top_hit["score"] - expected_score) < 1e-4

        other_tenant = client.post(
            "/v1/tenants/globex/search", json={"query": "Milvus 向量检索"}
        )
        assert other_tenant.status_code == 200
        assert other_tenant.json()["hits"] == []

        deleted = client.delete("/v1/tenants/acme/documents/faq-001")
        assert deleted.status_code == 200
        assert deleted.json()["deleted_chunks"] == 1

        after_delete = client.post(
            "/v1/tenants/acme/search", json={"query": "Milvus 向量检索"}
        )
        assert after_delete.json()["hits"] == []


def test_request_validation_errors() -> None:
    with _client() as client:
        assert client.post("/v1/tenants/bad!tenant/search", json={"query": "x"}).status_code == 422
        assert (
            client.post("/v1/tenants/acme/search", json={"query": "   "}).status_code == 422
        )
        assert (
            client.post(
                "/v1/tenants/acme/search", json={"query": "x", "filters": {"bad key": "v"}}
            ).status_code
            == 422
        )
        assert (
            client.post("/v1/tenants/acme/search", json={"query": "x", "top_k": 0}).status_code
            == 422
        )
        assert (
            client.post("/v1/tenants/acme/documents", json={"documents": []}).status_code == 422
        )
        too_many = {
            "documents": [
                {"doc_id": f"doc-{i}", "content": "text"} for i in range(3)
            ]
        }
        overloaded = client.post("/v1/tenants/acme/documents", json=too_many)
        assert overloaded.status_code == 400
        assert "too many documents" in overloaded.json()["detail"]
        assert client.delete("/v1/tenants/acme/documents/bad!doc").status_code == 422