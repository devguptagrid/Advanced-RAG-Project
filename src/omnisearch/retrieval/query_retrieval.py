"""Search the original question and query variants against the same corpus."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from omnisearch.models import RankedResult
from omnisearch.retrieval.fusion import reciprocal_rank_fusion


class Retriever(Protocol):
    """Search contract shared by the dense, sparse, and hybrid retrievers."""

    def search(self, query: str, *, top_k: int) -> list[RankedResult]: ...


@dataclass(frozen=True)
class QuerySearchResult:
    """Final hits and the underlying ranking for each search query."""

    hits: list[RankedResult]
    rankings: dict[str, list[RankedResult]]


def search_query_variants(
    retriever: Retriever,
    queries: Sequence[str],
    *,
    top_k: int = 5,
    candidate_k: int | None = None,
    preserve_variant_coverage: bool = False,
) -> QuerySearchResult:
    """Fuse rankings and optionally keep the best hit from each generated query."""
    if not queries:
        raise ValueError("At least one search query is required.")
    if top_k < 1:
        raise ValueError("Top K must be at least 1.")
    if candidate_k is None:
        candidate_k = max(20, top_k)
    if candidate_k < top_k:
        raise ValueError("Candidate K must be at least Top K.")

    rankings = {
        query: retriever.search(query, top_k=candidate_k)
        for query in dict.fromkeys(queries)
    }
    query_rankings = list(rankings.values())
    if len(query_rankings) == 1:
        hits = query_rankings[0][:top_k]
    elif preserve_variant_coverage:
        hits = _fuse_with_variant_coverage(query_rankings, top_k)
    else:
        hits = reciprocal_rank_fusion(query_rankings, top_k=top_k)
    return QuerySearchResult(hits, rankings)


def _fuse_with_variant_coverage(
    rankings: list[list[RankedResult]], top_k: int
) -> list[RankedResult]:
    # The first ranking belongs to the original question. Reserve evidence for its subquestions.
    required_ids = {ranking[0].chunk_id for ranking in rankings[1:] if ranking}
    ranked = reciprocal_rank_fusion(rankings, top_k=max(top_k, sum(map(len, rankings))))
    extra_slots = max(0, top_k - len(required_ids))
    hits: list[RankedResult] = []
    for hit in ranked:
        if hit.chunk_id not in required_ids:
            if extra_slots == 0:
                continue
            extra_slots -= 1
        hits.append(replace(hit, rank=len(hits) + 1))
    return hits
