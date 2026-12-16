"""Combine ranked results from multiple retrievers."""

from collections.abc import Sequence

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

    ranked = sorted(scores.items(), key=lambda hit: (-hit[1], hit[0]))[:top_k]
    return [
        RankedResult(chunk_id, rank, score, higher_is_better=True)
        for rank, (chunk_id, score) in enumerate(ranked, start=1)
    ]
