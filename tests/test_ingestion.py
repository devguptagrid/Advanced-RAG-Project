from functools import partial

import pymupdf
import pytest

from omnisearch.ingestion.chunking import chunk_text, chunk_text_recursively
from omnisearch.ingestion import extraction
from omnisearch.ingestion.extraction import ExtractedText, extract_text
from omnisearch.ingestion.loaders import load_document
from omnisearch.ingestion.preprocessing import normalize_text
from omnisearch.ingestion.service import ingest_documents
from omnisearch.models import SourceReference


@pytest.fixture
def sample_pdf() -> bytes:
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "First page evidence")
        pdf.new_page()
        pdf.new_page().insert_text((72, 72), "Third page evidence")
        return pdf.tobytes()


def test_extract_pdf_preserves_page_numbers_including_blank_pages(sample_pdf: bytes) -> None:
    document = load_document("report.pdf", sample_pdf)
    pages = extract_text(document)

    assert [page.source.page_number for page in pages] == [1, 2, 3]
    assert [page.text.strip() for page in pages] == [
        "First page evidence",
        "",
        "Third page evidence",
    ]


def test_extract_utf8_text_with_byte_order_marker() -> None:
    document = load_document("notes.TXT", "Café".encode("utf-8-sig"))
    extracted, = extract_text(document)

    assert extracted.text == "Café"
    assert extracted.source == SourceReference(document.document_id, "notes.TXT")


def test_normalize_preserves_paragraphs_and_identifiers() -> None:
    text = "  Case-ID:\tAB-123.\r\n \r\n\r\n  Next paragraph. "
    expected = "Case-ID: AB-123.\n\nNext paragraph."

    assert normalize_text(text) == expected
    assert normalize_text(expected) == expected


def test_batch_keeps_valid_uploads_and_reports_file_issues(sample_pdf: bytes) -> None:
    result = ingest_documents([
        ("broken.pdf", b"not a PDF"),
        ("report.pdf", sample_pdf),
        ("invalid.txt", b"\xff"),
        ("blank.txt", b" \n"),
        ("notes.txt", b"Text evidence"),
        ("image.gif", b"unsupported"),
    ])

    assert [(chunk.text, chunk.source.page_number) for chunk in result.chunks] == [
        ("First page evidence", 1),
        ("Third page evidence", 3),
        ("Text evidence", None),
    ]
    assert [(issue.filename, issue.level) for issue in result.issues] == [
        ("broken.pdf", "error"),
        ("invalid.txt", "error"),
        ("blank.txt", "warning"),
        ("image.gif", "error"),
    ]


def test_batch_deduplicates_identical_uploads() -> None:
    result = ingest_documents([
        ("notes.txt", b"First draft"),
        ("notes.txt", b"First draft"),
        ("notes.txt", b"Second draft"),
    ])

    assert [chunk.text for chunk in result.chunks] == ["First draft", "Second draft"]
    assert len({chunk.source.document_id for chunk in result.chunks}) == 2


def test_batch_accepts_fixed_word_splitter_with_overlap() -> None:
    splitter = partial(chunk_text, chunk_size=4, overlap=2)
    result = ingest_documents(
        [("notes.txt", b"one two three four\n\nfive six")], splitter=splitter
    )

    assert [chunk.text for chunk in result.chunks] == [
        "one two three four",
        "three four\n\nfive six",
    ]


def test_recursive_chunking_prefers_paragraphs_and_preserves_source() -> None:
    source = SourceReference("sample", "report.pdf", 3)
    extracted = ExtractedText("First block.\n\nSecond block.", source)
    chunks = chunk_text_recursively(extracted, max_chars=14)

    assert [chunk.text for chunk in chunks] == ["First block.", "Second block."]
    assert [chunk.source for chunk in chunks] == [source, source]
    assert chunks == chunk_text_recursively(extracted, max_chars=14)


def test_recursive_chunking_advances_offsets_for_repeated_text() -> None:
    source = SourceReference("sample", "notes.txt")
    extracted = ExtractedText("same same same", source)
    chunks = chunk_text_recursively(extracted, max_chars=5)

    assert [chunk.text for chunk in chunks] == ["same", "same", "same"]
    assert len({chunk.chunk_id for chunk in chunks}) == 3


def test_invalid_splitter_settings_reach_caller() -> None:
    splitter = partial(chunk_text, chunk_size=2, overlap=2)

    with pytest.raises(ValueError, match="Overlap"):
        ingest_documents([("notes.txt", b"some words")], splitter=splitter)


def test_batch_routes_scanned_pdf_page_to_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    with pymupdf.open() as pdf:
        native_page = pdf.new_page()
        native_page.insert_text((72, 72), "Native evidence")
        pixels = native_page.get_pixmap()
        scanned_page = pdf.new_page()
        scanned_page.insert_image(scanned_page.rect, pixmap=pixels)
        pdf.new_page()
        content = pdf.tobytes()

    scanned_pages: list[int] = []

    def recognize_page(page: pymupdf.Page) -> str:
        scanned_pages.append(page.number + 1)
        return "Recognized evidence"

    monkeypatch.setattr(extraction, "ocr_pdf_page", recognize_page)
    result = ingest_documents([("mixed.pdf", content)])

    assert scanned_pages == [2]
    assert [(chunk.source.page_number, chunk.text) for chunk in result.chunks] == [
        (1, "Native evidence"),
        (2, "Recognized evidence"),
    ]
    assert not result.issues


def test_batch_routes_image_bytes_to_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    image_bytes = b"sample image payload"
    received: list[bytes] = []

    def recognize_image(content: bytes) -> str:
        received.append(content)
        return "Image evidence"

    monkeypatch.setattr(extraction, "ocr_image", recognize_image)
    result = ingest_documents([("scan.PNG", image_bytes)])

    assert received == [image_bytes]
    chunk, = result.chunks
    assert (chunk.source.filename, chunk.source.page_number, chunk.text) == (
        "scan.PNG", None, "Image evidence"
    )
    assert not result.issues
