from __future__ import annotations

import base64
import json
from pathlib import Path

from fastapi.testclient import TestClient

from milvus_ai_apps.api import create_app
from milvus_ai_apps.config import Settings
from milvus_ai_apps.embeddings import HashingEmbedder
from milvus_ai_apps.models import DocumentIn, SearchRequest
from milvus_ai_apps.parsers import parse_document
from milvus_ai_apps.service import KnowledgeBaseService


class FailingRewriter:
    def rewrite(self, query: str) -> list[str]:
        raise RuntimeError("rewriter unavailable")


class RecordingRewriter:
    def __init__(self, variants: list[str]) -> None:
        self.variants = variants
        self.calls: list[str] = []

    def rewrite(self, query: str) -> list[str]:
        self.calls.append(query)
        return list(self.variants)


class RecordingEmbedder:
    def __init__(self, dim: int) -> None:
        self._inner = HashingEmbedder(dim=dim)
        self.dim = dim
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self._inner.embed_query(text)


def _settings(**overrides) -> Settings:
    values = {
        "store_backend": "memory",
        "embedding_dim": 128,
        "chunk_size": 100,
        "chunk_overlap": 20,
        "default_top_k": 3,
        "default_candidate_k": 10,
    }
    values.update(overrides)
    return Settings(**values)


def test_query_rewrite_runs_parallel_recall_and_rrf() -> None:
    settings = _settings()
    embedder = RecordingEmbedder(settings.embedding_dim)
    rewriter = RecordingRewriter(["员工差旅报销流程", "出差后如何报销"])
    service = KnowledgeBaseService(settings, embedder=embedder, query_rewriter=rewriter)
    service.ingest_documents(
        "acme",
        [
            DocumentIn(
                doc_id="reimburse-1",
                title="差旅报销",
                content="员工出差后需要在财务系统提交发票并完成报销审批。",
                metadata={"team": "hr"},
            )
        ],
    )
    response = service.search(
        "acme", SearchRequest(query="如何报销差旅费", top_k=2, query_rewrite=True)
    )
    assert rewriter.calls == ["如何报销差旅费"]
    assert embedder.queries == ["如何报销差旅费", "员工差旅报销流程", "出差后如何报销"]
    assert response.hits
    assert response.hits[0].doc_id == "reimburse-1"

    embedder.queries.clear()
    service.search(
        "acme", SearchRequest(query="如何报销差旅费", top_k=2, query_rewrite=False)
    )
    assert embedder.queries == ["如何报销差旅费"]


def test_query_rewrite_failure_degrades_to_original_query() -> None:
    service = KnowledgeBaseService(
        _settings(), query_rewriter=FailingRewriter()
    )
    service.ingest_documents(
        "acme",
        [DocumentIn(doc_id="doc-1", content="Milvus 向量数据库知识库")],
    )
    response = service.search(
        "acme", SearchRequest(query="Milvus 知识库", query_rewrite=True)
    )
    assert response.hits
    assert response.hits[0].doc_id == "doc-1"


def test_parse_document_via_file_upload_and_audit_metrics(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit.jsonl"
    settings = _settings(audit_log_path=str(audit_path))
    app = create_app(settings)
    html = "<h1>报销制度</h1><p>差旅报销需要发票。</p>".encode()

    with TestClient(app) as client:
        upload = client.post(
            "/v1/tenants/acme/documents/file",
            json={
                "doc_id": "policy-1",
                "title": "财务制度",
                "filename": "policy.html",
                "content_base64": base64.b64encode(html).decode(),
                "metadata": {"team": "finance"},
            },
        )
        assert upload.status_code == 201, upload.text
        search = client.post(
            "/v1/tenants/acme/search",
            json={"query": "差旅报销发票", "top_k": 2, "filters": {"team": "finance"}},
        )
        assert search.status_code == 200, search.text
        assert search.json()["hits"][0]["doc_id"] == "policy-1"

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "milvus_ai_apps_http_requests_total" in metrics.text
        assert 'route="/v1/tenants/{tenant_id}/search"' in metrics.text

        invalid = client.post(
            "/v1/tenants/acme/documents/file",
            json={
                "doc_id": "bad-1",
                "filename": "bad.exe",
                "content_base64": "aGVsbG8=",
            },
        )
        assert invalid.status_code == 400

    lines = [json.loads(line) for line in audit_path.read_text("utf-8").splitlines()]
    assert any(entry["path"] == "/v1/tenants/acme/search" for entry in lines)
    assert any(entry["tenant_id"] == "acme" and entry["status"] == 201 for entry in lines)


def test_rate_limit_per_tenant() -> None:
    settings = _settings(rate_limit_requests_per_minute=1)
    with TestClient(create_app(settings)) as client:
        first = client.post("/v1/tenants/acme/search", json={"query": "Milvus"})
        assert first.status_code == 200
        second = client.post("/v1/tenants/acme/search", json={"query": "Milvus"})
        assert second.status_code == 429
        other = client.post("/v1/tenants/globex/search", json={"query": "Milvus"})
        assert other.status_code == 200


def test_parse_document_smoke_dispatch() -> None:
    assert parse_document("a.txt", "你好".encode()) == "你好"