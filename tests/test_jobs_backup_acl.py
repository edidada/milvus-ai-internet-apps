from __future__ import annotations

import base64
import json
import sqlite3
import time

from fastapi.testclient import TestClient

from milvus_ai_apps.api import create_app
from milvus_ai_apps.config import Settings


def _settings(**overrides) -> Settings:
    values = {
        "store_backend": "memory",
        "embedding_dim": 128,
        "chunk_size": 100,
        "chunk_overlap": 20,
        "default_top_k": 5,
        "default_candidate_k": 10,
        "job_max_workers": 1,
        "job_history_limit": 20,
    }
    values.update(overrides)
    return Settings(**values)


def _wait_job(client: TestClient, tenant_id: str, job_id: str) -> dict:
    deadline = time.time() + 5.0
    while time.time() < deadline:
        response = client.get(f"/v1/tenants/{tenant_id}/ingest-jobs/{job_id}")
        assert response.status_code == 200, response.text
        body = response.json()
        if body["status"] in {"succeeded", "failed"}:
            return body
        time.sleep(0.02)
    raise AssertionError("ingest job did not finish in time")


def test_async_ingest_job_lifecycle_and_tenant_isolation() -> None:
    with TestClient(create_app(_settings())) as client:
        submitted = client.post(
            "/v1/tenants/acme/ingest-jobs",
            json={
                "documents": [
                    {
                        "doc_id": "async-1",
                        "title": "异步文档",
                        "content": "Milvus 异步入库任务与向量检索。",
                        "metadata": {"team": "platform"},
                    }
                ]
            },
        )
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()
        assert job["status"] in {"queued", "running", "succeeded"}
        finished = _wait_job(client, "acme", job["job_id"])
        assert finished["status"] == "succeeded", finished
        assert finished["result"]["total_upserted"] == 1

        search = client.post(
            "/v1/tenants/acme/search", json={"query": "Milvus 异步入库"}
        )
        assert search.status_code == 200, search.text
        assert search.json()["hits"][0]["doc_id"] == "async-1"

        other_tenant = client.get(
            f"/v1/tenants/globex/ingest-jobs/{job['job_id']}"
        )
        assert other_tenant.status_code == 404


def test_async_file_ingest_job_and_failed_job_status() -> None:
    settings = _settings(max_documents_per_request=1)
    with TestClient(create_app(settings)) as client:
        html = "<h1>异步文件</h1><p>通过异步任务解析并入库。</p>".encode()
        submitted = client.post(
            "/v1/tenants/acme/ingest-jobs/file",
            json={
                "doc_id": "file-async-1",
                "filename": "policy.html",
                "content_base64": base64.b64encode(html).decode(),
                "acl_group": "finance",
                "version": 2,
            },
        )
        assert submitted.status_code == 202, submitted.text
        finished = _wait_job(client, "acme", submitted.json()["job_id"])
        assert finished["status"] == "succeeded", finished
        search = client.post(
            "/v1/tenants/acme/search",
            json={
                "query": "异步文件解析",
                "acl_groups": ["finance"],
                "doc_version": 2,
            },
        )
        assert search.status_code == 200, search.text
        assert search.json()["hits"][0]["doc_id"] == "file-async-1"

        failed = client.post(
            "/v1/tenants/acme/ingest-jobs",
            json={
                "documents": [
                    {"doc_id": f"too-many-{index}", "content": "文本"} for index in range(2)
                ]
            },
        )
        assert failed.status_code == 202, failed.text
        failed_job = _wait_job(client, "acme", failed.json()["job_id"])
        assert failed_job["status"] == "failed"
        assert "too many documents" in failed_job["error"]


def test_durable_job_recovery_from_sqlite(tmp_path) -> None:
    db_path = tmp_path / "jobs.sqlite"
    settings = _settings(job_store_path=str(db_path))
    bootstrap = create_app(settings)
    bootstrap.state.service.shutdown()

    job_id = "recovered-job-01"
    payload = json.dumps(
        [
            {
                "doc_id": "recovered-1",
                "title": "恢复任务",
                "content": "服务重启后恢复异步入库任务。",
            }
        ],
        ensure_ascii=False,
    )
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO ingest_jobs (
                job_id, tenant_id, status, created_at, payload_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (job_id, "acme", "queued", "2026-12-30T00:00:00+00:00", payload),
        )

    with TestClient(create_app(settings)) as client:
        finished = _wait_job(client, "acme", job_id)
        assert finished["status"] == "succeeded", finished
        search = client.post(
            "/v1/tenants/acme/search", json={"query": "重启恢复异步入库"}
        )
        assert search.status_code == 200, search.text
        assert search.json()["hits"][0]["doc_id"] == "recovered-1"


def test_export_restore_roundtrip_and_validation() -> None:
    with TestClient(create_app(_settings())) as client:
        ingest = client.post(
            "/v1/tenants/acme/documents",
            json={
                "documents": [
                    {
                        "doc_id": "backup-1",
                        "title": "备份文档",
                        "content": "备份恢复需要导出向量与正文。",
                        "metadata": {"team": "infra"},
                    }
                ]
            },
        )
        assert ingest.status_code == 201, ingest.text

        exported = client.get("/v1/tenants/acme/export")
        assert exported.status_code == 200, exported.text
        payload = exported.json()
        assert payload["total"] == 1
        record = payload["records"][0]
        assert record["doc_id"] == "backup-1"
        assert len(record["vector"]) == 128

        assert client.delete("/v1/tenants/acme/documents/backup-1").status_code == 200
        extra = client.post(
            "/v1/tenants/acme/documents",
            json={
                "documents": [
                    {"doc_id": "extra-after-backup", "content": "备份之后新增的文档。"}
                ]
            },
        )
        assert extra.status_code == 201, extra.text

        restored = client.post(
            "/v1/tenants/acme/restore",
            json={"records": payload["records"], "replace": True},
        )
        assert restored.status_code == 200, restored.text
        assert restored.json()["upserted"] == 1
        assert restored.json()["removed"] == 1
        search = client.post(
            "/v1/tenants/acme/search", json={"query": "备份恢复导出向量"}
        )
        assert search.status_code == 200, search.text
        assert search.json()["hits"][0]["doc_id"] == "backup-1"
        extra_search = client.post(
            "/v1/tenants/acme/search", json={"query": "备份之后新增文档"}
        )
        assert all(
            hit["doc_id"] != "extra-after-backup"
            for hit in extra_search.json()["hits"]
        )

        bad = dict(record)
        bad["vector"] = [0.1, 0.2]
        invalid = client.post("/v1/tenants/acme/restore", json={"records": [bad]})
        assert invalid.status_code == 400


def test_acl_and_document_version_filters() -> None:
    with TestClient(create_app(_settings())) as client:
        docs = [
            {
                "doc_id": "finance-doc",
                "content": "财务报销流程与发票要求。",
                "acl_groups": ["finance", "audit"],
                "version": 2,
            },
            {
                "doc_id": "hr-doc",
                "content": "人事报销与差旅假勤制度。",
                "acl_group": "hr",
                "version": 1,
            },
            {
                "doc_id": "public-doc",
                "content": "公开报销指南。",
                "acl_group": "public",
                "version": 1,
            },
        ]
        ingest = client.post("/v1/tenants/acme/documents", json={"documents": docs})
        assert ingest.status_code == 201, ingest.text

        finance = client.post(
            "/v1/tenants/acme/search",
            json={"query": "报销", "top_k": 5, "acl_groups": ["finance"]},
        )
        assert finance.status_code == 200, finance.text
        finance_ids = {hit["doc_id"] for hit in finance.json()["hits"]}
        assert finance_ids == {"finance-doc", "public-doc"}
        assert all(
            hit["metadata"]["acl_group"] in {"finance", "public"}
            for hit in finance.json()["hits"]
        )

        audit = client.post(
            "/v1/tenants/acme/search",
            json={"query": "报销", "top_k": 5, "acl_groups": ["audit"]},
        )
        assert audit.status_code == 200, audit.text
        assert {hit["doc_id"] for hit in audit.json()["hits"]} == {
            "finance-doc",
            "public-doc",
        }

        versioned = client.post(
            "/v1/tenants/acme/search",
            json={"query": "报销", "top_k": 5, "doc_version": 2},
        )
        assert versioned.status_code == 200, versioned.text
        assert [hit["doc_id"] for hit in versioned.json()["hits"]] == ["finance-doc"]

        conflict = client.post(
            "/v1/tenants/acme/search",
            json={
                "query": "报销",
                "doc_version": 2,
                "filters": {"doc_version": 1},
            },
        )
        assert conflict.status_code == 400