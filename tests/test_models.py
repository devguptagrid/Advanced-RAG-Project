import pytest

from omnisearch.models import Chunk, RankedResult, SourceReference, TraceEvent


@pytest.mark.parametrize(
    ("filename", "page_number"),
    [("report.pdf", 2), ("notes.txt", None), ("scan.png", None)],
)
def test_chunk_preserves_source(filename: str, page_number: int | None) -> None:
    source = SourceReference("doc-1", filename, page_number)
    chunk = Chunk(chunk_id="chunk-1", text="Sample evidence.", source=source)

    assert chunk.source.document_id == "doc-1"
    assert chunk.source.filename == filename
    assert chunk.source.page_number == page_number


def test_source_rejects_page_zero() -> None:
    with pytest.raises(ValueError, match="page numbers must start at 1"):
        SourceReference("doc-1", "report.pdf", page_number=0)


def test_ranked_results_preserve_chunk_identity_and_score_direction() -> None:
    source = SourceReference("doc-1", "report.pdf", page_number=2)
    chunk = Chunk(chunk_id="chunk-1", text="Sample evidence.", source=source)
    chunks = {chunk.chunk_id: chunk}
    similarity = RankedResult("chunk-1", rank=1, score=0.9, higher_is_better=True)
    distance = RankedResult("chunk-1", rank=1, score=0.2, higher_is_better=False)

    assert chunks[similarity.chunk_id] == chunks[distance.chunk_id] == chunk
    assert similarity.score == 0.9 and similarity.higher_is_better
    assert distance.score == 0.2 and not distance.higher_is_better


def test_ranked_result_rejects_rank_zero() -> None:
    with pytest.raises(ValueError, match="ranks must start at 1"):
        RankedResult("chunk-1", rank=0, score=0.9, higher_is_better=True)


def test_trace_events_preserve_stage_and_message() -> None:
    event = TraceEvent(stage="routing", message="Selected sparse retrieval.")

    assert event.stage == "routing"
    assert event.message == "Selected sparse retrieval."
