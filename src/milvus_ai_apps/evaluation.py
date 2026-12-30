"""Offline retrieval evaluation: dataset loading, Recall@k, MRR, nDCG@k, latency."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from milvus_ai_apps.models import DocumentIn, SearchRequest

if TYPE_CHECKING:
    from milvus_ai_apps.service import KnowledgeBaseService


@dataclass(frozen=True, slots=True)
class RetrievalEvalCase:
    query: str
    relevant_doc_ids: tuple[str, ...]


def _unique_in_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def recall_at_k(
    retrieved_doc_ids: Sequence[str],
    relevant_doc_ids: Sequence[str],
    k: int,
) -> float:
    relevant = set(relevant_doc_ids)
    if not relevant:
        return 0.0
    retrieved = set(_unique_in_order(retrieved_doc_ids)[: max(0, k)])
    return len(retrieved & relevant) / len(relevant)


def mrr_score(
    retrieved_doc_ids: Sequence[str],
    relevant_doc_ids: Sequence[str],
) -> float:
    relevant = set(relevant_doc_ids)
    for rank, doc_id in enumerate(_unique_in_order(retrieved_doc_ids), start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_doc_ids: Sequence[str],
    relevant_doc_ids: Sequence[str],
    k: int,
) -> float:
    relevant = set(relevant_doc_ids)
    if not relevant or k <= 0:
        return 0.0
    retrieved = _unique_in_order(retrieved_doc_ids)[:k]
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil((p / 100.0) * len(ordered)) - 1)
    return float(ordered[min(index, len(ordered) - 1)])


def evaluate_cases(
    service: KnowledgeBaseService,
    tenant_id: str,
    cases: Sequence[RetrievalEvalCase],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    if not cases:
        raise ValueError("at least one evaluation case is required")
    if top_k < 1:
        raise ValueError("top_k must be positive")

    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    latencies: list[float] = []
    details: list[dict[str, Any]] = []
    for case in cases:
        response = service.search(tenant_id, SearchRequest(query=case.query, top_k=top_k))
        retrieved = [hit.doc_id for hit in response.hits]
        recall = recall_at_k(retrieved, case.relevant_doc_ids, top_k)
        mrr = mrr_score(retrieved, case.relevant_doc_ids)
        ndcg = ndcg_at_k(retrieved, case.relevant_doc_ids, top_k)
        recalls.append(recall)
        reciprocal_ranks.append(mrr)
        ndcgs.append(ndcg)
        latencies.append(response.took_ms)
        details.append(
            {
                "query": case.query,
                "relevant_doc_ids": list(case.relevant_doc_ids),
                "retrieved_doc_ids": retrieved,
                "recall_at_k": round(recall, 6),
                "mrr": round(mrr, 6),
                "ndcg_at_k": round(ndcg, 6),
                "latency_ms": response.took_ms,
            }
        )

    count = len(cases)
    return {
        "tenant_id": tenant_id,
        "case_count": count,
        "top_k": top_k,
        "recall_at_k": round(sum(recalls) / count, 6),
        "mrr": round(sum(reciprocal_ranks) / count, 6),
        "ndcg_at_k": round(sum(ndcgs) / count, 6),
        "avg_latency_ms": round(sum(latencies) / count, 3),
        "p95_latency_ms": round(percentile(latencies, 95), 3),
        "queries": details,
    }


def load_eval_dataset(
    path: str | Path,
) -> tuple[list[DocumentIn], list[RetrievalEvalCase]]:
    dataset_path = Path(path)
    try:
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid evaluation dataset JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("evaluation dataset must be a JSON object")
    raw_documents = raw.get("documents")
    raw_cases = raw.get("cases")
    if not isinstance(raw_documents, list) or not raw_documents:
        raise ValueError("evaluation dataset requires a non-empty 'documents' list")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("evaluation dataset requires a non-empty 'cases' list")

    documents = [DocumentIn.model_validate(item) for item in raw_documents]
    cases: list[RetrievalEvalCase] = []
    for item in raw_cases:
        if not isinstance(item, dict):
            raise ValueError("each evaluation case must be a JSON object")
        query = item.get("query")
        relevant = item.get("relevant_doc_ids")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("each evaluation case requires a non-blank 'query'")
        if not isinstance(relevant, list) or not relevant:
            raise ValueError("each evaluation case requires non-empty 'relevant_doc_ids'")
        relevant_ids = tuple(str(doc_id) for doc_id in relevant)
        cases.append(RetrievalEvalCase(query=query, relevant_doc_ids=relevant_ids))
    return documents, cases


def run_evaluation(
    service: KnowledgeBaseService,
    tenant_id: str,
    documents: Sequence[DocumentIn],
    cases: Sequence[RetrievalEvalCase],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    ingest = service.ingest_documents(tenant_id, documents)
    metrics = evaluate_cases(service, tenant_id, cases, top_k=top_k)
    metrics["documents"] = len(documents)
    metrics["chunks"] = ingest.total_chunks
    return metrics