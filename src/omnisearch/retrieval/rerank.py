"""Rescore a shortlist by reading the query and each passage together."""

from collections.abc import Sequence
from math import isfinite

from sentence_transformers import CrossEncoder

from omnisearch.models import Chunk, RankedResult


DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


class CrossEncoderReranker:
    """Rank retrieved chunks by their relevance to a specific query."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = 16,
        local_files_only: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError("Reranker batch size must be at least 1.")
        self._model = CrossEncoder(model_name, device=device, local_files_only=local_files_only)
        self._batch_size = batch_size

    def rerank(
        self, query: str, candidates: Sequence[Chunk], *, top_k: int = 5
    ) -> list[RankedResult]:
        """Return a new ranking for the supplied candidates."""
        query = query.strip()
        if not query:
            raise ValueError("Reranking query must contain text.")
        if top_k < 1:
            raise ValueError("Top K must be at least 1.")
        if not candidates:
            return []

        scores = self._model.predict(
            [(query, chunk.text) for chunk in candidates],
            batch_size=self._batch_size,
            show_progress_bar=False,
        )
        if scores.shape != (len(candidates),) or not all(isfinite(score) for score in scores):
            raise ValueError("Reranker must return one finite score per candidate.")

        scored_chunks = list(zip(candidates, scores, strict=True))
        scored_chunks.sort(key=lambda item: item[1], reverse=True)
        return [
            RankedResult(chunk.chunk_id, rank, float(score), higher_is_better=True)
            for rank, (chunk, score) in enumerate(scored_chunks[:top_k], start=1)
        ]
