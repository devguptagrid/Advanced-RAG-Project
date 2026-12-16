from unittest.mock import Mock

from omnisearch.models import Chunk, RankedResult, SourceReference
from omnisearch.pipeline import run_query
from omnisearch.retrieval.hybrid import HybridRetriever


def test_pipeline_can_search_without_a_text_generator() -> None:
    retriever = Mock(spec=HybridRetriever)
    retriever.search.return_value = [RankedResult("sample", 1, 1.0, True)]

    result = run_query("Find a passage.", retriever, [], include_answer=False, top_k=1)

    retriever.search.assert_called_once_with("Find a passage.", top_k=1, candidate_k=20)
    assert result.hits == retriever.search.return_value
    assert result.answer is None


def test_pipeline_supplies_evidence_from_both_subquestions() -> None:
    shortlist = SourceReference("doc", "movie.pdf", 3)
    decision = SourceReference("doc", "movie.pdf", 8)
    chunks = [
        Chunk("intro", "The shortlisted genres are listed below.", shortlist),
        Chunk("list", "Family and Horror.", shortlist),
        Chunk("choice", "The final choice was Horror.", decision),
    ]
    retriever = Mock(spec=HybridRetriever)
    retriever.get_chunk.side_effect = {chunk.chunk_id: chunk for chunk in chunks}.__getitem__
    retriever.search.side_effect = [
        [RankedResult("intro", 1, 0.9, True)],
        [RankedResult("intro", 1, 0.9, True)],
        [RankedResult("choice", 1, 0.8, True)],
    ]
    generator = Mock(side_effect=[
        '["What was shortlisted?", "What was chosen?"]',
        "Family and Horror were shortlisted [S2], and Horror was chosen [S3].",
    ])

    result = run_query(
        "What was shortlisted and chosen?",
        retriever,
        chunks,
        generate=generator,
        query_transform="decompose",
        top_k=1,
    )

    assert [hit.chunk_id for hit in result.hits] == ["intro", "choice"]
    assert result.evidence == chunks
    assert result.answer is not None
    assert result.answer.citations == {"S2": shortlist, "S3": decision}
