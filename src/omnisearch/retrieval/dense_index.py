"""Store dense vectors in FAISS and map search hits back to chunk IDs."""

from collections.abc import Sequence

import faiss
import numpy as np
from numpy.typing import NDArray

from omnisearch.models import RankedResult
from omnisearch.retrieval.dense_algorithms import DenseMetric


class _FaissIndex:
    """Share vector validation, search, and chunk mapping across FAISS indexes."""

    def __init__(
        self,
        vectors: NDArray[np.float32],
        chunk_ids: Sequence[str],
        *,
        metric: DenseMetric = "inner_product",
    ) -> None:
        if vectors.ndim != 2 or vectors.shape[1] < 1:
            raise ValueError("Expected a vector matrix with a positive embedding dimension.")
        if vectors.shape[0] != len(chunk_ids):
            raise ValueError("Provide one chunk ID per embedding.")
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Chunk IDs must be unique within the index.")

        if metric not in ("inner_product", "l2"):
            raise ValueError(f"Unsupported dense metric: {metric!r}.")

        self._dimension = vectors.shape[1]
        self._chunk_ids = tuple(chunk_ids)
        self._higher_is_better = metric == "inner_product"
        matrix = np.ascontiguousarray(vectors, dtype=np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError("Embeddings must contain only finite values.")
        self._index = self._build_index(matrix, metric)
        self._index.add(matrix)

    def _build_index(
        self, vectors: NDArray[np.float32], metric: DenseMetric
    ) -> faiss.Index:
        raise NotImplementedError

    def search(self, query: NDArray[np.float32], *, top_k: int) -> list[RankedResult]:
        """Return up to top_k matches for one query embedding."""
        if query.shape != (self._dimension,):
            raise ValueError("Query dimension must match the index dimension.")
        if top_k < 1:
            raise ValueError("Top K must be at least 1.")

        query_batch = np.ascontiguousarray(query[None, :], dtype=np.float32)
        if not np.isfinite(query_batch).all():
            raise ValueError("Query embedding must contain only finite values.")
        limit = min(top_k, len(self._chunk_ids))
        if limit == 0:
            return []

        scores, rows = self._index.search(query_batch, limit)
        hits: list[RankedResult] = []
        for row, score in zip(rows[0], scores[0], strict=True):
            # IVF can return -1 when the probed lists contain too few vectors.
            if row >= 0:
                hits.append(
                    RankedResult(
                        self._chunk_ids[row], len(hits) + 1, float(score), self._higher_is_better
                    )
                )
        return hits


def _flat_index(dimension: int, metric: DenseMetric) -> faiss.Index:
    if metric == "inner_product":
        return faiss.IndexFlatIP(dimension)
    return faiss.IndexFlatL2(dimension)


class FaissFlatIndex(_FaissIndex):
    """An in-memory exact index for one batch of chunk embeddings."""

    def _build_index(
        self, vectors: NDArray[np.float32], metric: DenseMetric
    ) -> faiss.Index:
        return _flat_index(vectors.shape[1], metric)


class FaissIVFFlatIndex(_FaissIndex):
    """Partition embeddings into lists and score candidates without compression."""

    def __init__(
        self,
        vectors: NDArray[np.float32],
        chunk_ids: Sequence[str],
        *,
        nlist: int,
        nprobe: int = 1,
        metric: DenseMetric = "inner_product",
    ) -> None:
        if not 1 <= nprobe <= nlist:
            raise ValueError("IVF requires 1 <= nprobe <= nlist.")
        self._nlist = nlist
        self._nprobe = nprobe
        super().__init__(vectors, chunk_ids, metric=metric)

    def _build_index(
        self, vectors: NDArray[np.float32], metric: DenseMetric
    ) -> faiss.Index:
        if len(vectors) < self._nlist:
            raise ValueError("IVF training requires at least one vector per list.")

        dimension = vectors.shape[1]
        quantizer = _flat_index(dimension, metric)
        index = faiss.IndexIVFFlat(quantizer, dimension, self._nlist, quantizer.metric_type)
        index.train(vectors)
        index.nprobe = self._nprobe
        return index
