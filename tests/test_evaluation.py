import json
from pathlib import Path

import pytest

from milvus_ai_apps.config import Settings
from milvus_ai_apps.evaluation import (
    RetrievalEvalCase,
    evaluate_cases,
    load_eval_dataset,
    mrr_score,
    ndcg_at_k,
    percentile,
    recall_at_k,
    run_evaluation,
)
from milvus_ai_apps.models import DocumentIn
from milvus_ai_apps.service import KnowledgeBaseService


def test_retrieval_metrics_handle_duplicates_and_misses() -> None:
    assert recall_at_k(["a", "a", "b"], ["a", "b"], 2) == 1.0
    assert recall_at_k(["x", "y"], ["a"], 2) == 0.0
    assert mrr_score(["x", "a", "b"], ["a"]) == 0.5
    assert mrr_score(["x", "y"], ["a"]) == 0.0
    assert ndcg_at_k(["a", "x"], ["a"], 2) == 1.0
    assert 0.0 < ndcg_at_k(["x", "a"], ["a"], 2) < 1.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == 40.0


def test_load_eval_dataset_rejects_invalid_payload(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"documents": [], "cases": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="documents"):
        load_eval_dataset(path)

    path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid evaluation dataset JSON"):
        load_eval_dataset(path)


def test_run_evaluation_on_sample_dataset() -> None:
    dataset = Path(__file__).resolve().parents[1] / "examples" / "eval_sample.json"
    documents, cases = load_eval_dataset(dataset)
    service = KnowledgeBaseService(
        Settings(
            store_backend="memory",
            embedding_dim=256,
            chunk_size=200,
            chunk_overlap=20,
            default_top_k=3,
            default_candidate_k=10,
        )
    )
    metrics = run_evaluation(service, "eval", documents, cases, top_k=2)
    assert metrics["case_count"] == 3
    assert metrics["documents"] == 3
    assert metrics["chunks"] >= 3
    assert 0.0 <= metrics["recall_at_k"] <= 1.0
    assert 0.0 <= metrics["mrr"] <= 1.0
    assert 0.0 <= metrics["ndcg_at_k"] <= 1.0
    assert metrics["p95_latency_ms"] >= 0.0
    assert len(metrics["queries"]) == 3


def test_evaluate_cases_requires_cases() -> None:
    service = KnowledgeBaseService(Settings(store_backend="memory", embedding_dim=128))
    with pytest.raises(ValueError, match="at least one"):
        evaluate_cases(service, "eval", [], top_k=2)
    with pytest.raises(ValueError, match="top_k"):
        evaluate_cases(
            service,
            "eval",
            [RetrievalEvalCase(query="q", relevant_doc_ids=("d",))],
            top_k=0,
        )
    service.ingest_documents("eval", [DocumentIn(doc_id="d", content="hello")])
    result = evaluate_cases(
        service,
        "eval",
        [RetrievalEvalCase(query="hello", relevant_doc_ids=("d",))],
        top_k=1,
    )
    assert result["recall_at_k"] > 0.0