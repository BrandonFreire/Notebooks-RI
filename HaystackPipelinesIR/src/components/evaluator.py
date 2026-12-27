"""Information retrieval evaluation metrics and Haystack evaluator component."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

from haystack import Document, component, default_from_dict, default_to_dict

MIN_RELEVANT_SCORE: int = 1
METRIC_KEYS: tuple[str, ...] = ("P@10", "R@10", "NDCG@10")


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    return k


def _validate_ranking_and_k(ranking: Sequence[str], k: int) -> int:
    validated_k = _validate_k(k)
    if isinstance(ranking, (str, bytes, bytearray)) or not isinstance(ranking, Sequence):
        raise TypeError(f"ranking must be a sequence of doc_id strings, got {type(ranking).__name__}")
    for doc_id in ranking:
        if not isinstance(doc_id, str):
            raise TypeError(f"ranking elements must be str, got {type(doc_id).__name__}")
    if len(set(ranking)) != len(ranking):
        raise ValueError("ranking contains duplicate doc_id entries")
    return validated_k


def _relevant_ids(judgments: Mapping[str, int]) -> set[str]:
    return {doc_id for doc_id, score in judgments.items() if score >= MIN_RELEVANT_SCORE}


def precision_at_k(ranking: Sequence[str], judgments: Mapping[str, int], k: int = 10) -> float:
    """Compute Precision@k over binary relevance (score >= MIN_RELEVANT_SCORE)."""
    validated_k = _validate_ranking_and_k(ranking, k)
    relevant = _relevant_ids(judgments)
    hits = sum(1 for doc_id in ranking[:validated_k] if doc_id in relevant)
    return hits / validated_k


def recall_at_k(ranking: Sequence[str], judgments: Mapping[str, int], k: int = 10) -> float:
    """Compute Recall@k over binary relevance (score >= MIN_RELEVANT_SCORE)."""
    validated_k = _validate_ranking_and_k(ranking, k)
    relevant = _relevant_ids(judgments)
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranking[:validated_k] if doc_id in relevant)
    return hits / len(relevant)


def ndcg_at_k(ranking: Sequence[str], judgments: Mapping[str, int], k: int = 10) -> float:
    """Compute NDCG@k with linear gain (score / log2(pos + 1))."""
    validated_k = _validate_ranking_and_k(ranking, k)
    dcg = sum(
        judgments.get(doc_id, 0) / math.log2(pos + 1)
        for pos, doc_id in enumerate(ranking[:validated_k], start=1)
    )
    ideal = sorted((score for score in judgments.values() if score > 0), reverse=True)[:validated_k]
    idcg = sum(score / math.log2(pos + 1) for pos, score in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0.0 else 0.0


def evaluate_rankings(
    rankings_by_query: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    k: int = 10,
) -> dict[str, dict[str, float]]:
    """Evaluate per-query P@10, R@10, and NDCG@10 for queries present with >=1 relevant doc."""
    validated_k = _validate_k(k)
    if not isinstance(rankings_by_query, Mapping):
        raise TypeError(
            f"rankings_by_query must be a Mapping, got {type(rankings_by_query).__name__}"
        )
    if not isinstance(qrels, Mapping):
        raise TypeError(f"qrels must be a Mapping, got {type(qrels).__name__}")

    per_query: dict[str, dict[str, float]] = {}
    for qid in sorted(qrels):
        if qid not in rankings_by_query:
            continue
        judgments = qrels[qid]
        if not _relevant_ids(judgments):
            continue
        ranking = rankings_by_query[qid]
        per_query[qid] = {
            "P@10": precision_at_k(ranking, judgments, k=validated_k),
            "R@10": recall_at_k(ranking, judgments, k=validated_k),
            "NDCG@10": ndcg_at_k(ranking, judgments, k=validated_k),
        }
    return per_query


def summarize_metrics(per_query: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """Compute macro-average P@10, R@10, and NDCG@10 across evaluated queries."""
    if not isinstance(per_query, Mapping):
        raise TypeError(f"per_query must be a Mapping, got {type(per_query).__name__}")
    if not per_query:
        raise ValueError("Cannot summarize metrics for an empty per_query mapping.")
    return {
        metric: float(mean(scores[metric] for scores in per_query.values()))
        for metric in METRIC_KEYS
    }


@component
class IREvaluator:
    """Haystack component that evaluates retrieved rankings against qrels."""

    def __init__(self, k: int = 10) -> None:
        self.k = _validate_k(k)

    def to_dict(self) -> dict[str, Any]:
        return default_to_dict(self, k=self.k)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IREvaluator:
        return default_from_dict(cls, data)

    @component.output_types(
        documents=list[Document],
        per_query=dict[str, dict[str, float]],
        summary=dict[str, float],
    )
    def run(
        self,
        documents: list[Document] | None = None,
        rankings_by_query: dict[str, list[str]] | None = None,
        qrels: dict[str, dict[str, int]] | None = None,
        query_id: str | None = None,
        k: int | None = None,
    ) -> dict[str, Any]:
        effective_k = self.k if k is None else _validate_k(k)
        docs_out = list(documents) if documents is not None else []

        if rankings_by_query is not None:
            if qrels is None:
                return {
                    "documents": docs_out,
                    "per_query": {},
                    "summary": {},
                }
            per_query = evaluate_rankings(rankings_by_query, qrels, k=effective_k)
            if not per_query:
                raise ValueError(
                    "No queries in qrels matched rankings with at least one relevant document (score >= 1)."
                )
            summary = summarize_metrics(per_query)
            return {
                "documents": docs_out,
                "per_query": per_query,
                "summary": summary,
            }

        # Single-query mode
        if qrels is None or len(qrels) == 0:
            return {
                "documents": docs_out,
                "per_query": {},
                "summary": {},
            }

        if query_id is None:
            raise ValueError(
                "query_id is required when evaluating non-empty qrels in single-query mode."
            )
        ranking = [doc.id for doc in docs_out]
        per_query = evaluate_rankings({query_id: ranking}, qrels, k=effective_k)
        if not per_query:
            raise ValueError(
                f"Query {query_id!r} has no relevant documents (score >= 1) in qrels."
            )
        summary = summarize_metrics(per_query)
        return {
            "documents": docs_out,
            "per_query": per_query,
            "summary": summary,
        }
