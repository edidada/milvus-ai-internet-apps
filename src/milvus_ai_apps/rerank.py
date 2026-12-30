"""Hybrid retrieval scoring and pluggable reranker interfaces."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from milvus_ai_apps.embeddings import tokenize
from milvus_ai_apps.http_json import JsonTransport, post_json
from milvus_ai_apps.stores.base import VectorSearchHit


def _token_weight(token: str) -> float:
    # CJK bigrams and longer words are more discriminative than single characters.
    return 2.0 if len(token) >= 2 else 1.0


def lexical_coverage_score(query: str, text: str, title: str = "") -> float:
    """Weighted fraction of query tokens covered by the chunk text or title.

    The score is bounded to ``[0, 1]``. A matching token found in both the body
    and title receives a small boost, which helps FAQ-style documents whose key
    phrase lives in the heading.
    """

    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    body_tokens = set(tokenize(text))
    title_tokens = set(tokenize(title)) if title else set()
    total_weight = sum(_token_weight(token) for token in query_tokens)
    matched_weight = 0.0
    for token in query_tokens:
        in_body = token in body_tokens
        in_title = token in title_tokens
        if in_body and in_title:
            matched_weight += _token_weight(token) * 1.2
        elif in_body or in_title:
            matched_weight += _token_weight(token)
    return min(1.0, matched_weight / total_weight)


def normalize_cosine(score: float) -> float:
    """Map cosine similarity from ``[-1, 1]`` into ``[0, 1]``."""

    return max(0.0, min(1.0, (score + 1.0) / 2.0))


def hybrid_score(vector_score: float, lexical_score: float, alpha: float) -> float:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be within [0, 1]")
    return alpha * normalize_cosine(vector_score) + (1.0 - alpha) * lexical_score


@dataclass(slots=True)
class RankedCandidate:
    hit: VectorSearchHit
    score: float
    vector_score: float
    lexical_score: float


@runtime_checkable
class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        candidates: Sequence[VectorSearchHit],
        *,
        top_k: int,
        alpha: float,
    ) -> list[RankedCandidate]: ...


class LexicalReranker:
    """Offline baseline: dense vector score blended with lexical coverage."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[VectorSearchHit],
        *,
        top_k: int,
        alpha: float,
    ) -> list[RankedCandidate]:
        ranked: list[RankedCandidate] = []
        for hit in candidates:
            lexical = lexical_coverage_score(query, hit.content, hit.title)
            combined = hybrid_score(hit.score, lexical, alpha)
            ranked.append(
                RankedCandidate(
                    hit=hit,
                    score=combined,
                    vector_score=hit.score,
                    lexical_score=lexical,
                )
            )
        ranked.sort(
            key=lambda item: (-item.score, -item.vector_score, item.hit.pk)
        )
        return ranked[:top_k]


class HttpReranker:
    """Cross-encoder reranker adapter for ``POST /rerank`` JSON services.

    Supported response shapes include:

    ``{"results": [{"index": 0, "relevance_score": 0.9}]}``

    and ``{"data": [{"index": 0, "score": 0.9}]}``.
    """

    def __init__(
        self,
        *,
        url: str,
        model: str = "",
        api_key: str = "",
        timeout: float = 30.0,
        transport: JsonTransport | None = None,
    ) -> None:
        if not url.strip():
            raise ValueError("reranker url must not be empty")
        self.url = url
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._transport = transport

    def _post(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        if self._transport is not None:
            return self._transport(url, headers, payload)
        return post_json(url, headers, payload, timeout=self.timeout)

    def rerank(
        self,
        query: str,
        candidates: Sequence[VectorSearchHit],
        *,
        top_k: int,
        alpha: float,
    ) -> list[RankedCandidate]:
        if not candidates or top_k <= 0:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        documents = [
            f"{hit.title}\n{hit.content}" if hit.title else hit.content
            for hit in candidates
        ]
        payload: dict[str, Any] = {
            "query": query,
            "documents": documents,
            "top_n": min(top_k, len(candidates)),
        }
        if self.model:
            payload["model"] = self.model
        response = self._post(self.url, headers, payload)
        entries = response.get("results", response.get("data"))
        if not isinstance(entries, list):
            raise RuntimeError("reranker endpoint returned no results list")
        ranked: list[RankedCandidate] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            try:
                index = int(entry["index"])
                score = float(entry.get("relevance_score", entry.get("score")))
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError("reranker endpoint returned malformed entry") from exc
            if not 0 <= index < len(candidates):
                raise RuntimeError(f"reranker returned out-of-range index: {index}")
            hit = candidates[index]
            ranked.append(
                RankedCandidate(
                    hit=hit,
                    score=score,
                    vector_score=hit.score,
                    lexical_score=lexical_coverage_score(query, hit.content, hit.title),
                )
            )
        ranked.sort(key=lambda item: (-item.score, item.hit.pk))
        return ranked[:top_k]