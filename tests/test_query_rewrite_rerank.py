from __future__ import annotations

import pytest

from milvus_ai_apps.query_rewrite import (
    NoopQueryRewriter,
    OpenAICompatibleQueryRewriter,
)
from milvus_ai_apps.rerank import (
    RankedCandidate,
    mmr_select,
    rrf_merge,
)
from milvus_ai_apps.stores.base import VectorSearchHit


def _hit(pk: str, score: float = 0.5, vector: list[float] | None = None) -> VectorSearchHit:
    return VectorSearchHit(
        pk=pk,
        doc_id=f"doc-{pk}",
        chunk_index=0,
        title="",
        source="",
        content=f"content {pk}",
        metadata={},
        score=score,
        vector=vector or [],
    )


def test_openai_compatible_query_rewriter_parses_json_array() -> None:
    captured: dict[str, object] = {}

    def transport(url, headers, payload):
        captured.update(url=url, headers=headers, payload=payload)
        return {
            "choices": [
                {
                    "message": {
                        "content": '```json\n["差旅报销流程", "员工出差后如何报销"]\n```'
                    }
                }
            ]
        }

    rewriter = OpenAICompatibleQueryRewriter(
        base_url="https://llm.example/v1",
        api_key="secret",
        model="chat-model",
        variants=2,
        transport=transport,
    )
    variants = rewriter.rewrite("如何报销")
    assert variants == ["差旅报销流程", "员工出差后如何报销"]
    assert captured["url"] == "https://llm.example/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer secret"


def test_query_rewriter_handles_missing_choices_and_noop() -> None:
    rewriter = OpenAICompatibleQueryRewriter(
        base_url="https://llm.example/v1",
        api_key="",
        model="chat-model",
        transport=lambda url, headers, payload: {"choices": []},
    )
    with pytest.raises(RuntimeError, match="no choices"):
        rewriter.rewrite("query")
    assert NoopQueryRewriter().rewrite("query") == []


def test_rrf_merge_boosts_documents_found_by_multiple_queries() -> None:
    list_a = [_hit("pk-a", 0.9), _hit("pk-b", 0.8)]
    list_b = [_hit("pk-b", 0.7), _hit("pk-c", 0.6)]
    fused = rrf_merge([list_a, list_b], k=60)
    assert [hit.pk for hit in fused] == ["pk-b", "pk-a", "pk-c"]
    assert fused[0].score == pytest.approx(1.0)
    assert fused[1].score < 1.0


def test_mmr_select_prefers_diverse_candidates() -> None:
    def candidate(pk: str, score: float, vector: list[float]) -> RankedCandidate:
        return RankedCandidate(
            hit=_hit(pk, score=score, vector=vector),
            score=score,
            vector_score=score,
            lexical_score=0.0,
        )

    candidates = [
        candidate("a", 1.0, [1.0, 0.0]),
        candidate("b", 0.95, [1.0, 0.0]),
        candidate("c", 0.8, [0.0, 1.0]),
    ]
    selected = mmr_select(candidates, top_k=2, lambda_=0.5)
    assert [item.hit.pk for item in selected] == ["a", "c"]