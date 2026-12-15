import numpy as np
import pytest

from omnisearch.retrieval.dense_algorithms import DenseMetric, exact_top_k
from omnisearch.retrieval.dense_index import FaissFlatIndex


@pytest.mark.parametrize(
    ("metric", "expected_rows", "expected_scores"),
    [
        ("inner_product", [0, 1, 2], [3.0, 1.0, 0.0]),
        ("l2", [1, 2, 0], [0.0, 2.0, 4.0]),
    ],
)
def test_faiss_and_numpy_return_expected_exact_hits(
    metric: DenseMetric, expected_rows: list[int], expected_scores: list[float]
) -> None:
    vectors = np.array([[3, 0], [1, 0], [0, 1]], dtype=np.float32)
    query = np.array([1, 0], dtype=np.float32)
    chunk_ids = ["section-c", "section-a", "section-b"]

    rows, scores = exact_top_k(vectors, query, top_k=5, metric=metric)
    index = FaissFlatIndex(vectors, chunk_ids, metric=metric)
    hits = index.search(query, top_k=5)

    assert rows.tolist() == expected_rows
    np.testing.assert_allclose(scores, expected_scores)
    assert [hit.chunk_id for hit in hits] == [chunk_ids[row] for row in expected_rows]
    assert [hit.rank for hit in hits] == [1, 2, 3]
    np.testing.assert_allclose([hit.score for hit in hits], expected_scores)
    assert all(hit.higher_is_better == (metric == "inner_product") for hit in hits)
    assert index.search(query, top_k=1) == hits[:1]


def test_empty_faiss_index_has_no_hits() -> None:
    index = FaissFlatIndex(np.empty((0, 2), dtype=np.float32), [])

    assert index.search(np.array([1, 0], dtype=np.float32), top_k=3) == []


def test_faiss_rejects_mismatched_query_dimension() -> None:
    vectors = np.array([[1, 0]], dtype=np.float32)
    index = FaissFlatIndex(vectors, ["section-a"])

    with pytest.raises(ValueError, match="Query dimension"):
        index.search(np.array([1, 0, 0], dtype=np.float32), top_k=1)
