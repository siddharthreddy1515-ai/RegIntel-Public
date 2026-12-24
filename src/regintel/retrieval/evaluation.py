"""Evaluate binary chunk relevance when reviewed judgments are available."""

from collections.abc import Callable, Mapping
from math import ceil, log2
from statistics import median
from time import perf_counter_ns

from pydantic import Field, model_validator

from regintel.ingestion.models import Contract
from regintel.retrieval import METHODS, SearchHit, SparseIndex


class QueryCase(Contract):
    query: str = Field(min_length=1)
    relevant_chunk_ids: frozenset[str] | None = None
    reviewed_by: str | None = None
    annotation_provenance: str | None = None

    @model_validator(mode="after")
    def validate_judgment(self) -> "QueryCase":
        if not self.query.strip():
            raise ValueError("query must contain non-whitespace text")
        if self.relevant_chunk_ids is not None and not (self.reviewed_by or "").strip():
            raise ValueError("Relevance judgments require a human reviewer")
        return self


def evaluate(
    index: SparseIndex,
    cases: list[QueryCase],
    *,
    k: int = 10,
    repetitions: int = 10,
) -> dict:
    return evaluate_modes(
        index.chunk_ids,
        cases,
        {
            method: lambda query, limit, method=method: index.search(query, method, limit=limit)
            for method in METHODS
        },
        k=k,
        repetitions=repetitions,
    )


def validate_ranking(hits: list[SearchHit], chunk_ids: frozenset[str], k: int) -> None:
    if len(hits) > k:
        raise ValueError("Ranking exceeds requested cutoff")
    ids = {hit.chunk.chunk_id for hit in hits}
    if len(ids) != len(hits):
        raise ValueError("Duplicate chunk ID in ranking")
    if ids - chunk_ids:
        raise ValueError("Ranking contains a chunk outside the evaluated corpus")


def evaluate_modes(
    chunk_ids: frozenset[str],
    cases: list[QueryCase],
    modes: Mapping[str, Callable[[str, int], list[SearchHit]]],
    *,
    k: int = 10,
    repetitions: int = 10,
) -> dict:
    if not cases or k < 1 or repetitions < 1:
        raise ValueError("Evaluation requires queries, positive k and positive repetitions")
    if not chunk_ids:
        raise ValueError("Evaluation requires a nonempty corpus")
    for case in cases:
        missing = (case.relevant_chunk_ids or frozenset()) - chunk_ids
        if missing:
            raise ValueError(f"Judgment references chunks outside the corpus: {sorted(missing)}")

    sources = {
        c.annotation_provenance or "unspecified legacy review"
        for c in cases
        if c.relevant_chunk_ids is not None
    }
    if len(sources) > 1:
        raise ValueError("Score each annotation provenance separately")
    verified_count = sum(case.relevant_chunk_ids is not None for case in cases)
    no_match_count = sum(case.relevant_chunk_ids == frozenset() for case in cases)
    answerable_count = verified_count - no_match_count
    methods = {}
    for method, search in modes.items():
        timings = []
        metrics = []
        no_match_with_hits = 0
        for case in cases:
            validate_ranking(search(case.query, k), chunk_ids, k)
            for _ in range(repetitions):
                start = perf_counter_ns()
                hits = search(case.query, k)
                timings.append((perf_counter_ns() - start) / 1_000_000)
                validate_ranking(hits, chunk_ids, k)
            if case.relevant_chunk_ids == frozenset():
                no_match_with_hits += bool(hits)
            elif case.relevant_chunk_ids:
                metrics.append(
                    binary_metrics([h.chunk.chunk_id for h in hits], case.relevant_chunk_ids, k)
                )
        timings.sort()
        methods[method] = {
            "p50_ms": median(timings),
            "p95_ms": timings[ceil(0.95 * len(timings)) - 1],
            "latency_samples": len(timings),
            "no_match": {
                "queries": no_match_count,
                "returned_any_at_k": no_match_with_hits,
                "empty_at_k_rate": (
                    (no_match_count - no_match_with_hits) / no_match_count
                    if no_match_count
                    else None
                ),
            },
            "quality": (
                {name: sum(row[name] for row in metrics) / len(metrics) for name in metrics[0]}
                if metrics
                else None
            ),
        }
    return {
        "k": k,
        "chunks": len(chunk_ids),
        "query_count": len(cases),
        "verified_queries": verified_count,
        "annotation_provenance": next(iter(sources), None),
        "answerable_queries": answerable_count,
        "no_match_queries": no_match_count,
        "unreviewed_queries": len(cases) - verified_count,
        "quality_blocker": (
            "No human-verified relevance judgments"
            if not verified_count
            else "No reviewed answerable queries"
            if not answerable_count
            else "Some queries lack human-verified relevance judgments"
            if verified_count < len(cases)
            else None
        ),
        "methods": methods,
    }


def binary_metrics(ids: list[str], gold: frozenset[str], k: int) -> dict[str, float]:
    """Binary ranked retrieval for one answerable query, normalized at requested k."""
    if not gold or k < 1 or len(set(ids)) != len(ids):
        raise ValueError("Expected positive judgments, positive cutoff and unique IDs")
    ranks = [rank for rank, hit in enumerate(ids[:k], 1) if hit in gold]
    relevant = len(gold)
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(k, relevant) + 1))
    return {
        "recall_at_k": len(ranks) / relevant,
        "precision_at_k": len(ranks) / k,
        "mrr_at_k": 1 / ranks[0] if ranks else 0.0,
        "ndcg_at_k": sum(1 / log2(rank + 1) for rank in ranks) / ideal,
    }
