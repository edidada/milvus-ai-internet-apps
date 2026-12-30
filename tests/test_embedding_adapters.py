import pytest

from milvus_ai_apps.embeddings import OpenAICompatibleEmbedder
from milvus_ai_apps.rerank import HttpReranker
from milvus_ai_apps.stores.base import VectorSearchHit


def _hit(doc_id: str, content: str, score: float) -> VectorSearchHit:
    return VectorSearchHit(
        pk=f"pk-{doc_id}",
        doc_id=doc_id,
        chunk_index=0,
        title=f"Title {doc_id}",
        source="",
        content=content,
        metadata={},
        score=score,
    )


def test_openai_compatible_embedder_sends_auth_and_orders_by_index() -> None:
    calls = []

    def transport(url, headers, payload):
        calls.append((url, headers, payload))
        assert payload["model"] == "embed-model"
        assert headers["Authorization"] == "Bearer secret-key"
        inputs = payload["input"]
        entries = [
            {
                "index": i,
                "embedding": [float(i + 1)] + [0.0] * 7,
            }
            for i in range(len(inputs))
        ]
        return {"data": list(reversed(entries))}

    embedder = OpenAICompatibleEmbedder(
        base_url="http://embedding.local/v1/",
        api_key="secret-key",
        model="embed-model",
        dim=8,
        batch_size=1,
        transport=transport,
    )
    vectors = embedder.embed_documents(["first", "second"])
    assert vectors == [[1.0] + [0.0] * 7, [2.0] + [0.0] * 7]
    assert len(calls) == 2
    assert calls[0][0] == "http://embedding.local/v1/embeddings"
    assert calls[0][2]["input"] == ["first"]
    assert calls[1][2]["input"] == ["second"]

    query_calls = []

    def query_transport(url, headers, payload):
        query_calls.append(payload)
        return {"data": [{"index": 0, "embedding": [0.5, 0.5] + [0.0] * 6}]}

    query_embedder = OpenAICompatibleEmbedder(
        base_url="http://embedding.local/v1",
        api_key="",
        model="embed-model",
        dim=8,
        transport=query_transport,
    )
    assert query_embedder.embed_query("hello") == [0.5, 0.5] + [0.0] * 6
    assert query_calls[0]["input"] == ["hello"]


def test_openai_compatible_embedder_validates_dimension_and_count() -> None:
    def bad_dimension(url, headers, payload):
        return {"data": [{"index": 0, "embedding": [1.0, 2.0]}]}

    embedder = OpenAICompatibleEmbedder(
        base_url="http://embedding.local/v1",
        api_key="",
        model="m",
        dim=8,
        transport=bad_dimension,
    )
    with pytest.raises(RuntimeError, match="dimension mismatch"):
        embedder.embed_documents(["a"])

    def bad_count(url, headers, payload):
        return {"data": []}

    broken = OpenAICompatibleEmbedder(
        base_url="http://embedding.local/v1",
        api_key="",
        model="m",
        dim=8,
        transport=bad_count,
    )
    with pytest.raises(RuntimeError, match="unexpected number"):
        broken.embed_documents(["a"])


def test_http_reranker_reorders_candidates_and_keeps_diagnostics() -> None:
    candidates = [_hit("doc-1", "向量检索", 0.8), _hit("doc-2", "报销流程", 0.7)]
    captured = {}

    def transport(url, headers, payload):
        captured.update({"url": url, "headers": headers, "payload": payload})
        return {
            "results": [
                {"index": 1, "relevance_score": 0.95},
                {"index": 0, "relevance_score": 0.2},
            ]
        }

    reranker = HttpReranker(
        url="http://rerank.local/v1/rerank",
        model="rerank-model",
        api_key="rerank-key",
        transport=transport,
    )
    ranked = reranker.rerank(
        "Milvus 向量检索", candidates, top_k=2, alpha=0.7
    )
    assert [item.hit.doc_id for item in ranked] == ["doc-2", "doc-1"]
    assert ranked[0].score == 0.95
    assert ranked[0].vector_score == 0.7
    assert captured["url"] == "http://rerank.local/v1/rerank"
    assert captured["headers"]["Authorization"] == "Bearer rerank-key"
    assert captured["payload"]["query"] == "Milvus 向量检索"
    assert len(captured["payload"]["documents"]) == 2
    assert captured["payload"]["top_n"] == 2


def test_http_reranker_rejects_malformed_response() -> None:
    reranker = HttpReranker(
        url="http://rerank.local/rerank",
        transport=lambda url, headers, payload: {"results": [{"index": 99, "score": 1.0}]},
    )
    with pytest.raises(RuntimeError, match="out-of-range"):
        reranker.rerank("q", [_hit("doc-1", "content", 0.5)], top_k=1, alpha=0.5)