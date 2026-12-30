"""End-to-end integration test against Milvus Lite (enabled only in CI)."""

import os

import pytest
from fastapi.testclient import TestClient

from milvus_ai_apps.api import create_app
from milvus_ai_apps.config import Settings

try:
    import milvus_lite  # noqa: F401

    HAS_MILVUS_LITE = True
except Exception:  # pragma: no cover - optional dependency
    HAS_MILVUS_LITE = False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_MILVUS_LITE") != "1" or not HAS_MILVUS_LITE,
        reason="requires RUN_MILVUS_LITE=1 and the milvus-lite extra",
    ),
]


def test_milvus_lite_end_to_end_api(tmp_path) -> None:
    db_dir = tmp_path / "milvus-lite"
    db_dir.mkdir()
    settings = Settings(
        store_backend="milvus",
        milvus_uri=str(db_dir / "lite.db"),
        milvus_collection="milvus_ai_chunks_it",
        embedding_dim=192,
        chunk_size=120,
        chunk_overlap=20,
        default_top_k=3,
        default_candidate_k=10,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        ready = client.get("/readyz")
        assert ready.status_code == 200, ready.text
        assert ready.json()["details"]["backend"] == "milvus"
        assert ready.json()["details"]["collection_exists"] is True

        payload = {
            "documents": [
                {
                    "doc_id": "faq-milvus",
                    "title": "Milvus 知识库",
                    "source": "kb/faq.md",
                    "content": "Milvus 是向量数据库，用于向量相似性检索、RAG 知识库和智能客服。",
                    "metadata": {"lang": "zh", "team": "platform"},
                    "acl_group": "platform",
                    "version": 2,
                },
                {
                    "doc_id": "manual-hr",
                    "title": "差旅报销",
                    "source": "kb/hr.md",
                    "content": "员工出差后需要在财务系统提交发票并完成报销审批。",
                    "metadata": {"lang": "zh", "team": "hr"},
                    "acl_group": "hr",
                    "version": 1,
                },
            ]
        }
        ingest = client.post("/v1/tenants/acme/documents", json=payload)
        assert ingest.status_code == 201, ingest.text
        assert ingest.json()["total_upserted"] == 2

        search = client.post(
            "/v1/tenants/acme/search",
            json={"query": "Milvus 向量相似性检索 知识库", "top_k": 2},
        )
        assert search.status_code == 200, search.text
        hits = search.json()["hits"]
        assert hits
        assert hits[0]["doc_id"] == "faq-milvus"
        assert hits[0]["metadata"]["team"] == "platform"
        assert hits[0]["metadata"]["acl_group"] == "platform"
        assert hits[0]["metadata"]["doc_version"] == 2

        filtered = client.post(
            "/v1/tenants/acme/search",
            json={
                "query": "差旅报销发票审批",
                "top_k": 2,
                "filters": {"team": "hr"},
            },
        )
        assert filtered.status_code == 200, filtered.text
        assert [hit["doc_id"] for hit in filtered.json()["hits"]] == ["manual-hr"]

        acl_filtered = client.post(
            "/v1/tenants/acme/search",
            json={
                "query": "差旅报销发票审批",
                "top_k": 2,
                "acl_groups": ["hr"],
            },
        )
        assert acl_filtered.status_code == 200, acl_filtered.text
        assert [hit["doc_id"] for hit in acl_filtered.json()["hits"]] == ["manual-hr"]

        versioned = client.post(
            "/v1/tenants/acme/search",
            json={
                "query": "Milvus 向量相似性检索 知识库",
                "top_k": 2,
                "doc_version": 2,
            },
        )
        assert versioned.status_code == 200, versioned.text
        assert [hit["doc_id"] for hit in versioned.json()["hits"]] == ["faq-milvus"]

        exported = client.get("/v1/tenants/acme/export")
        assert exported.status_code == 200, exported.text
        export_records = exported.json()["records"]
        assert {record["doc_id"] for record in export_records} == {
            "faq-milvus",
            "manual-hr",
        }

        isolated = client.post(
            "/v1/tenants/globex/search",
            json={"query": "Milvus 向量相似性检索 知识库", "top_k": 2},
        )
        assert isolated.status_code == 200
        assert isolated.json()["hits"] == []

        deleted = client.delete("/v1/tenants/acme/documents/faq-milvus")
        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["deleted_chunks"] == 1

        after_delete = client.post(
            "/v1/tenants/acme/search", json={"query": "Milvus 知识库", "top_k": 2}
        )
        assert after_delete.status_code == 200
        assert [hit["doc_id"] for hit in after_delete.json()["hits"]] == ["manual-hr"]

        restored = client.post(
            "/v1/tenants/acme/restore",
            json={"records": export_records, "replace": True},
        )
        assert restored.status_code == 200, restored.text
        assert restored.json()["removed"] == 1
        after_restore = client.post(
            "/v1/tenants/acme/search", json={"query": "Milvus 知识库", "top_k": 2}
        )
        assert after_restore.status_code == 200, after_restore.text
        assert "faq-milvus" in {
            hit["doc_id"] for hit in after_restore.json()["hits"]
        }