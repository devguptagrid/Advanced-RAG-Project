import numpy as np
import pytest

from omnisearch.retrieval.dense_algorithms import DenseMetric, exact_top_k
from omnisearch.retrieval.dense_index import (
    FaissFlatIndex,
    FaissIVFFlatIndex,
    FaissIVFPQIndex,
    FaissPQIndex,
)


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


@pytest.fixture
def clustered_corpus() -> tuple[np.ndarray, list[str]]:
    random = np.random.default_rng(29)
    near = random.normal((4, 0, 0, 0), 0.15, size=(128, 4))
    far = random.normal((-4, 0, 0, 0), 0.15, size=(128, 4))
    vectors = np.vstack((near, far)).astype(np.float32)
    return vectors, [f"chunk-{row}" for row in range(len(vectors))]


@pytest.mark.parametrize("nprobe", [1, 2])
def test_ivf_flat_scores_only_opened_lists(
    clustered_corpus: tuple[np.ndarray, list[str]], nprobe: int
) -> None:
    vectors, chunk_ids = clustered_corpus
    query = np.array([4, 0, 0, 0], dtype=np.float32)
    index = FaissIVFFlatIndex(vectors, chunk_ids, nlist=2, nprobe=nprobe, metric="l2")
    hits = index.search(query, top_k=len(vectors))
    expected_count = 128 * nprobe
    flat = FaissFlatIndex(vectors, chunk_ids, metric="l2")

    assert len(hits) == expected_count
    assert hits == flat.search(query, top_k=expected_count)


def test_ivf_pq_returns_unique_hits_from_selected_list(
    clustered_corpus: tuple[np.ndarray, list[str]],
) -> None:
    vectors, chunk_ids = clustered_corpus
    query = np.array([4, 0, 0, 0], dtype=np.float32)
    index = FaissIVFPQIndex(
        vectors, chunk_ids, nlist=2, nprobe=1, subquantizers=2, bits_per_code=2
    )
    hits = index.search(query, top_k=len(vectors))

    assert len(hits) == 128
    assert {hit.chunk_id for hit in hits} == set(chunk_ids[:128])
    assert [hit.rank for hit in hits] == list(range(1, 129))


def test_pq_can_return_every_chunk_when_requested(
    clustered_corpus: tuple[np.ndarray, list[str]],
) -> None:
    vectors, chunk_ids = clustered_corpus
    index = FaissPQIndex(vectors, chunk_ids, subquantizers=2, bits_per_code=2)
    hits = index.search(vectors[0], top_k=len(vectors))

    assert len(hits) == len(chunk_ids)
    assert {hit.chunk_id for hit in hits} == set(chunk_ids)
    assert all(np.isfinite(hit.score) and hit.higher_is_better for hit in hits)


def test_pq_rejects_insufficient_training_examples() -> None:
    vectors = np.ones((3, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="at least 4 vectors"):
        FaissPQIndex(vectors, ["a", "b", "c"], subquantizers=2, bits_per_code=2)
