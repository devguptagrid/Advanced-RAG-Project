"""Combine dense and sparse search results for a text query."""

from typing import Literal

from omnisearch.models import Chunk, RankedResult
from omnisearch.retrieval.dense import DenseRetriever
from omnisearch.retrieval.fusion import reciprocal_rank_fusion, weighted_score_fusion
from omnisearch.retrieval.sparse import SparseRetriever


FusionMethod = Literal["rrf", "weighted"]


class HybridRetriever:
    """Fuse the candidate rankings from two independently configured retrievers."""

    def __init__(
        self,
        dense: DenseRetriever,
        sparse: SparseRetriever,
        *,
        rank_constant: int = 60,
        fusion_method: FusionMethod = "rrf",
        dense_weight: float = 0.5,
    ) -> None:
        if fusion_method not in ("rrf", "weighted"):
            raise ValueError(f"Unsupported fusion method: {fusion_method!r}.")
        if fusion_method == "rrf" and rank_constant < 1:
            raise ValueError("RRF rank constant must be at least 1.")
        if fusion_method == "weighted" and not 0 <= dense_weight <= 1:
            raise ValueError("Dense fusion weight must be between 0 and 1.")
        self._dense = dense
        self._sparse = sparse
        self._rank_constant = rank_constant
        self._fusion_method = fusion_method
        self._dense_weight = dense_weight

    def search(
        self, query: str, *, top_k: int = 5, candidate_k: int | None = None
    ) -> list[RankedResult]:
        """Retrieve candidates from both branches and return the fused top hits."""
        if top_k < 1:
            raise ValueError("Top K must be at least 1.")
        if candidate_k is None:
            candidate_k = max(20, top_k)
        if candidate_k < top_k:
            raise ValueError("Candidate K must be at least Top K.")

        dense_hits = self._dense.search(query, top_k=candidate_k)
        sparse_hits = self._sparse.search(query, top_k=candidate_k)
        if self._fusion_method == "weighted":
            return weighted_score_fusion(
                [dense_hits, sparse_hits],
                [self._dense_weight, 1 - self._dense_weight],
                top_k=top_k,
            )
        return reciprocal_rank_fusion(
            [dense_hits, sparse_hits], top_k=top_k, rank_constant=self._rank_constant
        )

    def get_chunk(self, chunk_id: str) -> Chunk:
        """Resolve a ranked result to text and source metadata."""
        try:
            return self._dense.get_chunk(chunk_id)
        except KeyError:
            return self._sparse.get_chunk(chunk_id)
