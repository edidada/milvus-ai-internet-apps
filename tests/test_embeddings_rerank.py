import math

from milvus_ai_apps.embeddings import HashingEmbedder, cosine_similarity, tokenize
from milvus_ai_apps.rerank import hybrid_score, lexical_coverage_score, normalize_cosine


def test_tokenize_handles_english_and_cjk() -> None:
    tokens = tokenize("Milvus 向量检索")
    assert "milvus" in tokens
    assert "向" in tokens
    assert "向量" in tokens
    assert "检索" in tokens


def test_hashing_embedder_is_deterministic_and_unit_norm() -> None:
    embedder = HashingEmbedder(dim=128)
    first = embedder.embed_query("Milvus 向量数据库")
    second = embedder.embed_documents(["Milvus 向量数据库"])[0]
    assert first == second
    assert len(first) == 128
    assert math.isclose(math.sqrt(sum(value * value for value in first)), 1.0, rel_tol=1e-9)


def test_semantically_related_text_is_closer_than_unrelated_text() -> None:
    embedder = HashingEmbedder(dim=384)
    query = embedder.embed_query("Milvus 向量数据库 相似性检索")
    related = embedder.embed_query("Milvus 是一个向量数据库，用于相似性检索。")
    unrelated = embedder.embed_query("今晚的足球比赛结果和天气预报")
    assert cosine_similarity(query, related) > cosine_similarity(query, unrelated)


def test_lexical_coverage_prefers_matching_text() -> None:
    matched = lexical_coverage_score("Milvus 向量检索", "Milvus 支持向量检索", "Milvus 指南")
    missed = lexical_coverage_score("Milvus 向量检索", "今天天气不错", "")
    assert 0.0 <= missed < matched <= 1.0


def test_hybrid_score_respects_alpha_bounds() -> None:
    assert hybrid_score(1.0, 0.0, 1.0) == 1.0
    assert hybrid_score(-1.0, 0.3, 0.0) == 0.3
    assert normalize_cosine(0.0) == 0.5
    midpoint = hybrid_score(0.0, 0.5, 0.5)
    assert math.isclose(midpoint, 0.5)