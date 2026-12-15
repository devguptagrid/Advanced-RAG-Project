"""Reference implementations for dense vector search."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray


DenseMetric = Literal["inner_product", "l2"]


def exact_top_k(
    vectors: NDArray[np.float32],
    query: NDArray[np.float32],
    *,
    top_k: int,
    metric: DenseMetric = "inner_product",
) -> tuple[NDArray[np.intp], NDArray[np.float32]]:
    """Return matching row indices and scores in best-first order."""
    if vectors.ndim != 2 or query.shape != (vectors.shape[1],):
        raise ValueError("Expected a vector matrix and a query of matching dimension.")
    if top_k < 1:
        raise ValueError("Top K must be at least 1.")

    if metric == "inner_product":
        scores = vectors @ query
        sort_keys = -scores
    elif metric == "l2":
        differences = vectors - query
        # Squaring preserves distance order and matches FAISS's L2 scores.
        scores = np.sum(differences**2, axis=1)
        sort_keys = scores
    else:
        raise ValueError(f"Unsupported dense metric: {metric!r}.")

    # Preserve corpus order when scores tie.
    indices = np.argsort(sort_keys, kind="stable")[:top_k]
    return indices, scores[indices]
