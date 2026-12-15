"""Retrieve source-linked chunks from a text query."""

from collections.abc import Sequence
from typing import Literal

from omnisearch.embeddings import SentenceTransformerEmbedder
from omnisearch.models import Chunk, RankedResult
from omnisearch.retrieval.dense_algorithms import DenseMetric
from omnisearch.retrieval.dense_index import (
    FaissFlatIndex,
    FaissIVFFlatIndex,
    FaissIVFPQIndex,
    FaissPQIndex,
)


DenseIndexType = Literal["flat", "ivf_flat", "pq", "ivf_pq"]


class DenseRetriever:
    """Embed a corpus once and search it with the same embedding model."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: SentenceTransformerEmbedder,
        *,
        metric: DenseMetric = "inner_product",
        index_type: DenseIndexType = "flat",
        nlist: int = 4,
        nprobe: int = 1,
        subquantizers: int = 8,
        bits_per_code: int = 8,
    ) -> None:
        if index_type not in ("flat", "ivf_flat", "pq", "ivf_pq"):
            raise ValueError(f"Unsupported dense index: {index_type!r}.")

        corpus = tuple(chunks)
        self._embedder = embedder
        vectors = embedder.embed_chunks(corpus)
        chunk_ids = [chunk.chunk_id for chunk in corpus]
        self._index: FaissFlatIndex | FaissIVFFlatIndex | FaissPQIndex | FaissIVFPQIndex
        if index_type == "ivf_flat":
            self._index = FaissIVFFlatIndex(
                vectors, chunk_ids, metric=metric, nlist=nlist, nprobe=nprobe
            )
        elif index_type == "pq":
            self._index = FaissPQIndex(
                vectors,
                chunk_ids,
                metric=metric,
                subquantizers=subquantizers,
                bits_per_code=bits_per_code,
            )
        elif index_type == "ivf_pq":
            self._index = FaissIVFPQIndex(
                vectors,
                chunk_ids,
                metric=metric,
                nlist=nlist,
                nprobe=nprobe,
                subquantizers=subquantizers,
                bits_per_code=bits_per_code,
            )
        else:
            self._index = FaissFlatIndex(vectors, chunk_ids, metric=metric)
        self._chunks_by_id = {chunk.chunk_id: chunk for chunk in corpus}

    def search(self, query: str, *, top_k: int = 5) -> list[RankedResult]:
        """Embed the query and return its highest-ranked chunks."""
        return self._index.search(self._embedder.embed_query(query), top_k=top_k)

    def get_chunk(self, chunk_id: str) -> Chunk:
        """Resolve a ranked result to text and source metadata."""
        return self._chunks_by_id[chunk_id]
