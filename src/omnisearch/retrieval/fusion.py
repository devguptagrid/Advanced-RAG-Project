"""Combine ranked results from multiple retrievers."""

from collections.abc import Sequence
from math import isfinite

from omnisearch.models import RankedResult


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RankedResult]],
    *,
    top_k: int = 5,
    rank_constant: int = 60,
) -> list[RankedResult]:
    """Rank the union of the inputs by summed reciprocal rank."""
    if top_k < 1:
        raise ValueError("Top K must be at least 1.")
    if rank_constant < 1:
        raise ValueError("RRF rank constant must be at least 1.")

    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for hit in ranking:
            if hit.chunk_id in seen:
                continue
            seen.add(hit.chunk_id)
            contribution = 1 / (rank_constant + hit.rank)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + contribution
    return _rank_scores(scores, top_k)


def weighted_score_fusion(
    rankings: Sequence[Sequence[RankedResult]],
    weights: Sequence[float],
    *,
    top_k: int = 5,
) -> list[RankedResult]:
    """Combine rankings after scaling each branch's scores to the range [0, 1]."""
    if top_k < 1:
        raise ValueError("Top K must be at least 1.")
    if len(rankings) != len(weights):
        raise ValueError("Provide one weight per ranking.")
    if any(not isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Fusion weights must be finite and non-negative.")
    total_weight = sum(weights)
    if not isfinite(total_weight) or total_weight <= 0:
        raise ValueError("Fusion weights must have a finite positive sum.")

    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        if not ranking or weight == 0:
            continue
        branch_scores: dict[str, float] = {}
        for hit in ranking:
            if not isfinite(hit.score):
                raise ValueError("Fusion requires finite scores.")
            # Negate distances so the best score is always the largest.
            adjusted = hit.score if hit.higher_is_better else -hit.score
            branch_scores.setdefault(hit.chunk_id, adjusted)

        lowest = min(branch_scores.values())
        highest = max(branch_scores.values())
        branch_weight = weight / total_weight
        for chunk_id, score in branch_scores.items():
            # With no spread, every returned hit receives the full branch weight.
            normalized = (score - lowest) / (highest - lowest) if highest > lowest else 1.0
            scores[chunk_id] = scores.get(chunk_id, 0.0) + branch_weight * normalized
    return _rank_scores(scores, top_k)


def _rank_scores(scores: dict[str, float], top_k: int) -> list[RankedResult]:
    ranked = sorted(scores.items(), key=lambda hit: (-hit[1], hit[0]))[:top_k]
    return [
        RankedResult(chunk_id, rank, score, higher_is_better=True)
        for rank, (chunk_id, score) in enumerate(ranked, start=1)
    ]
