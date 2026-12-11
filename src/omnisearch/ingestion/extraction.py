"""Extract source-linked text from supported documents."""

from dataclasses import dataclass

import pymupdf

from omnisearch.ingestion.loaders import UploadedDocument
from omnisearch.models import SourceReference


class ExtractionError(ValueError):
    """Indicate that an uploaded document could not be read."""


@dataclass(frozen=True)
class ExtractedText:
    """Text from one PDF page or one plain-text file."""

    text: str
    source: SourceReference


def extract_text(document: UploadedDocument) -> list[ExtractedText]:
    """Extract text in source order, preserving blank pages for later OCR."""
    if document.kind == "pdf":
        return _extract_pdf(document)

    try:
        text = document.content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExtractionError(f"{document.filename!r} must contain UTF-8 text.") from exc

    source = SourceReference(document.document_id, document.filename)
    return [ExtractedText(text, source)]


def _extract_pdf(document: UploadedDocument) -> list[ExtractedText]:
    pages: list[ExtractedText] = []

    try:
        with pymupdf.open(stream=document.content, filetype="pdf") as pdf:
            if not pdf.is_pdf:
                raise ExtractionError(f"{document.filename!r} is not a PDF.")
            if pdf.needs_pass:
                raise ExtractionError(f"{document.filename!r} is password-protected.")

            for page_number, page in enumerate(pdf, start=1):
                source = SourceReference(
                    document.document_id, document.filename, page_number
                )
                pages.append(ExtractedText(page.get_text(sort=True), source))
    except pymupdf.FileDataError as exc:
        raise ExtractionError(f"Could not read PDF {document.filename!r}.") from exc

    return pages
