from collections.abc import Callable

import pymupdf
import pytest

from omnisearch.ingestion.chunking import chunk_text, chunk_text_recursively
from omnisearch.ingestion.extraction import ExtractedText
from omnisearch.ingestion.service import ingest_documents
from omnisearch.ingestion.tables import extract_page_tables
from omnisearch.models import Chunk


@pytest.fixture
def table_pdf() -> bytes:
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Deployment notes")
        page = pdf.new_page(width=360, height=250)
        for x in (35, 175, 325):
            page.draw_line((x, 45), (x, 150))
        for y in (45, 80, 115, 150):
            page.draw_line((35, y), (325, y))
        rows = [("Service", "Port"), ("API", "8080"), ("Worker", "9090")]
        for y, row in zip((68, 103, 138), rows, strict=True):
            for x, value in zip((46, 186), row, strict=True):
                page.insert_text((x, y), value)
        return pdf.tobytes()


def test_extract_page_tables_preserves_structure_and_bounds(table_pdf: bytes) -> None:
    with pymupdf.open(stream=table_pdf, filetype="pdf") as pdf:
        assert extract_page_tables(pdf[0]) == []
        table, = extract_page_tables(pdf[1])

    assert table.headers == ("Service", "Port")
    assert table.rows == (("API", "8080"), ("Worker", "9090"))
    assert table.bbox == (35, 45, 325, 150)


@pytest.mark.parametrize("splitter", [chunk_text, chunk_text_recursively])
def test_batch_indexes_table_rows_with_column_names_and_source_page(
    table_pdf: bytes, splitter: Callable[[ExtractedText], list[Chunk]]
) -> None:
    uploads = [("deployment.pdf", table_pdf)]
    result = ingest_documents(uploads, splitter=splitter)
    rows_by_text = {chunk.text: chunk for chunk in result.chunks}

    for row_text in ("Service: API | Port: 8080", "Service: Worker | Port: 9090"):
        source = rows_by_text[row_text].source
        assert source.filename == "deployment.pdf"
        assert source.page_number == 2
        assert source.bbox == (35, 45, 325, 150)

    assert rows_by_text["Deployment notes"].source.page_number == 1
    assert rows_by_text["Deployment notes"].source.bbox is None
    assert len({chunk.chunk_id for chunk in result.chunks}) == len(result.chunks)
    assert result == ingest_documents(uploads, splitter=splitter)
    assert not result.issues
