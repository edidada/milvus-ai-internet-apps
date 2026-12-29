"""Hybrid retrieval scoring: dense cosine similarity blended with lexical coverage."""

from __future__ import annotations

from milvus_ai_apps.embeddings import tokenize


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