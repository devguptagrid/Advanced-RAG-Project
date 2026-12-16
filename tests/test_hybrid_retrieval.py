from unittest.mock import Mock

import pytest

from omnisearch.models import Chunk, RankedResult, SourceReference
from omnisearch.retrieval.dense import DenseRetriever
from omnisearch.retrieval.fusion import reciprocal_rank_fusion, weighted_score_fusion
from omnisearch.retrieval.hybrid import FusionMethod, HybridRetriever
from omnisearch.retrieval.query_retrieval import search_query_variants
from omnisearch.retrieval.rerank import CrossEncoderReranker
from omnisearch.retrieval.sparse import SparseRetriever


def test_rrf_rewards_agreement_across_rankings() -> None:
    dense = [RankedResult("a", 1, 0.1, False), RankedResult("b", 2, 0.2, False)]
    sparse = [RankedResult("c", 1, 12.0, True), RankedResult("b", 2, 3.0, True)]

    hits = reciprocal_rank_fusion([dense, sparse])

    assert [hit.chunk_id for hit in hits] == ["b", "a", "c"]
    assert [hit.score for hit in hits] == pytest.approx([2 / 62, 1 / 61, 1 / 61])


def test_weighted_fusion_scales_distances_and_scores_independently() -> None:
    dense = [
        RankedResult("a", 1, 0.2, False),
        RankedResult("b", 2, 0.4, False),
        RankedResult("d", 3, 0.6, False),
    ]
    sparse = [
        RankedResult("c", 1, 8.0, True),
        RankedResult("b", 2, 5.0, True),
        RankedResult("a", 3, 2.0, True),
    ]

    hits = weighted_score_fusion([dense, sparse], [0.6, 0.4])

    assert [hit.chunk_id for hit in hits] == ["a", "b", "c", "d"]
    assert [hit.score for hit in hits] == pytest.approx([0.6, 0.5, 0.4, 0.0])
    assert weighted_score_fusion([dense, sparse], [0.2, 0.8], top_k=1)[0].chunk_id == "c"


def test_weighted_fusion_handles_empty_and_tied_rankings() -> None:
    tied = [RankedResult("b", 1, 3.0, True), RankedResult("a", 2, 3.0, True)]

    hits = weighted_score_fusion([[], tied], [0.25, 0.75])

    assert [hit.chunk_id for hit in hits] == ["a", "b"]
    assert [hit.score for hit in hits] == pytest.approx([0.75, 0.75])


@pytest.mark.parametrize(("method", "expected_chunk_id"), [("rrf", "b"), ("weighted", "a")])
def test_hybrid_passes_candidate_depth_and_returns_fused_top_k(
    method: FusionMethod, expected_chunk_id: str
) -> None:
    source = SourceReference("doc", "example.pdf", page_number=2)
    chunks = {chunk_id: Chunk(chunk_id, f"Evidence {chunk_id}", source) for chunk_id in "abc"}
    dense = Mock(spec=DenseRetriever)
    dense.search.return_value = [
        RankedResult("a", 1, 0.9, True),
        RankedResult("b", 2, 0.3, True),
    ]
    dense.get_chunk.side_effect = chunks.__getitem__
    sparse = Mock(spec=SparseRetriever)
    sparse.search.return_value = [
        RankedResult("c", 1, 5.0, True),
        RankedResult("b", 2, 1.0, True),
    ]
    hybrid = HybridRetriever(dense, sparse, fusion_method=method, dense_weight=0.75)

    hit, = hybrid.search("example question", candidate_k=8, top_k=1)

    dense.search.assert_called_once_with("example question", top_k=8)
    sparse.search.assert_called_once_with("example question", top_k=8)
    assert hit.chunk_id == expected_chunk_id
    assert hybrid.get_chunk(hit.chunk_id).source == source


def test_decomposition_keeps_evidence_for_each_subquestion_at_top_k_one() -> None:
    original, shortlist, final_pick = queries = [
        "Which genres were shortlisted and which one was chosen?",
        "Which genres were shortlisted?",
        "Which genre was chosen?",
    ]
    rankings = {
        original: [RankedResult("shortlist", 1, 0.9, True)],
        shortlist: [RankedResult("shortlist", 1, 0.8, True)],
        final_pick: [RankedResult("chosen-genre", 1, 0.7, True)],
    }
    retriever = Mock(spec=HybridRetriever)
    retriever.search.side_effect = lambda query, *, top_k: rankings[query][:top_k]

    standard = search_query_variants(retriever, queries, top_k=1, candidate_k=8)
    decomposed = search_query_variants(
        retriever, queries, top_k=1, candidate_k=8, preserve_variant_coverage=True
    )

    assert [hit.chunk_id for hit in standard.hits] == ["shortlist"]
    assert [hit.chunk_id for hit in decomposed.hits] == ["shortlist", "chosen-genre"]
    assert [hit.rank for hit in decomposed.hits] == [1, 2]


def test_hybrid_reranks_more_candidates_than_final_top_k() -> None:
    source = SourceReference("doc", "example.pdf")
    reference = Chunk("reference", "References", source)
    answer = Chunk("answer", "Relevant evidence", source)
    dense = Mock(spec=DenseRetriever)
    dense.search.return_value = [
        RankedResult("reference", 1, 0.9, True),
        RankedResult("answer", 2, 0.5, True),
    ]
    dense.get_chunk.side_effect = {chunk.chunk_id: chunk for chunk in (reference, answer)}.__getitem__
    sparse = Mock(spec=SparseRetriever)
    sparse.search.return_value = []
    reranker = Mock(spec=CrossEncoderReranker)
    reranker.rerank.return_value = [RankedResult("answer", 1, 3.7, True)]
    hybrid = HybridRetriever(dense, sparse, reranker=reranker)

    hits = hybrid.search("What happened?", top_k=1, candidate_k=2)

    reranker.rerank.assert_called_once_with("What happened?", [reference, answer], top_k=1)
    assert [hit.chunk_id for hit in hits] == ["answer"]
