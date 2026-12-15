"""Store dense vectors in FAISS and map search hits back to chunk IDs."""

import platform
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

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

        with _limit_faiss_threads(
            enabled=isinstance(self._index, (faiss.IndexPQ, faiss.IndexIVFPQ))
        ):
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


@contextmanager
def _limit_faiss_threads(*, enabled: bool = True) -> Iterator[None]:
    previous_threads = None
    if enabled and sys.platform == "darwin" and platform.machine() == "arm64":
        # Avoid native crashes observed when these FAISS operations run alongside PyTorch.
        previous_threads = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(1)
    try:
        yield
    finally:
        if previous_threads is not None:
            faiss.omp_set_num_threads(previous_threads)


def _train_and_add(index: faiss.Index, vectors: NDArray[np.float32]) -> None:
    with _limit_faiss_threads():
        index.train(vectors)
        index.add(vectors)


def _validate_ivf_settings(nlist: int, nprobe: int) -> None:
    if not 1 <= nprobe <= nlist:
        raise ValueError("IVF requires 1 <= nprobe <= nlist.")


def _validate_ivf_training(vector_count: int, nlist: int) -> None:
    if vector_count < nlist:
        raise ValueError("IVF training requires at least one vector per list.")


def _validate_pq_settings(subquantizers: int, bits_per_code: int) -> None:
    if subquantizers < 1:
        raise ValueError("PQ requires at least one subquantizer.")
    if not 1 <= bits_per_code <= 8:
        raise ValueError("PQ bits per code must be between 1 and 8.")


def _validate_pq_training(
    vectors: NDArray[np.float32], subquantizers: int, bits_per_code: int
) -> None:
    if vectors.shape[1] % subquantizers != 0:
        raise ValueError(
            "The embedding dimension must be divisible by the number of subquantizers."
        )
    codebook_size = 2**bits_per_code
    if len(vectors) < codebook_size:
        raise ValueError(f"PQ training requires at least {codebook_size} vectors.")


class FaissFlatIndex(_FaissIndex):
    """An in-memory exact index for one batch of chunk embeddings."""

    def _build_index(
        self, vectors: NDArray[np.float32], metric: DenseMetric
    ) -> faiss.Index:
        index = _flat_index(vectors.shape[1], metric)
        index.add(vectors)
        return index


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
        _validate_ivf_settings(nlist, nprobe)
        self._nlist = nlist
        self._nprobe = nprobe
        super().__init__(vectors, chunk_ids, metric=metric)

    def _build_index(
        self, vectors: NDArray[np.float32], metric: DenseMetric
    ) -> faiss.Index:
        _validate_ivf_training(len(vectors), self._nlist)

        dimension = vectors.shape[1]
        quantizer = _flat_index(dimension, metric)
        index = faiss.IndexIVFFlat(quantizer, dimension, self._nlist, quantizer.metric_type)
        _train_and_add(index, vectors)
        index.nprobe = self._nprobe
        return index


class FaissPQIndex(_FaissIndex):
    """Search all stored vectors using compressed subvector codes."""

    def __init__(
        self,
        vectors: NDArray[np.float32],
        chunk_ids: Sequence[str],
        *,
        subquantizers: int,
        bits_per_code: int = 8,
        metric: DenseMetric = "inner_product",
    ) -> None:
        _validate_pq_settings(subquantizers, bits_per_code)
        self._subquantizers = subquantizers
        self._bits_per_code = bits_per_code
        super().__init__(vectors, chunk_ids, metric=metric)

    def _build_index(
        self, vectors: NDArray[np.float32], metric: DenseMetric
    ) -> faiss.Index:
        _validate_pq_training(vectors, self._subquantizers, self._bits_per_code)
        dimension = vectors.shape[1]

        metric_type = faiss.METRIC_INNER_PRODUCT if metric == "inner_product" else faiss.METRIC_L2
        index = faiss.IndexPQ(dimension, self._subquantizers, self._bits_per_code, metric_type)
        _train_and_add(index, vectors)
        return index


class FaissIVFPQIndex(_FaissIndex):
    """Search selected IVF lists using PQ codes for their stored vectors."""

    def __init__(
        self,
        vectors: NDArray[np.float32],
        chunk_ids: Sequence[str],
        *,
        nlist: int,
        subquantizers: int,
        nprobe: int = 1,
        bits_per_code: int = 8,
        metric: DenseMetric = "inner_product",
    ) -> None:
        _validate_ivf_settings(nlist, nprobe)
        _validate_pq_settings(subquantizers, bits_per_code)
        self._nlist = nlist
        self._nprobe = nprobe
        self._subquantizers = subquantizers
        self._bits_per_code = bits_per_code
        super().__init__(vectors, chunk_ids, metric=metric)

    def _build_index(
        self, vectors: NDArray[np.float32], metric: DenseMetric
    ) -> faiss.Index:
        _validate_ivf_training(len(vectors), self._nlist)
        _validate_pq_training(vectors, self._subquantizers, self._bits_per_code)

        dimension = vectors.shape[1]
        quantizer = _flat_index(dimension, metric)
        index = faiss.IndexIVFPQ(
            quantizer, dimension, self._nlist, self._subquantizers, self._bits_per_code,
            quantizer.metric_type,
        )
        _train_and_add(index, vectors)
        index.nprobe = self._nprobe
        return index
