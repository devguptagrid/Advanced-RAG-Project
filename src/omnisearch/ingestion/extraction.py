"""Extract source-linked text from supported documents."""

from dataclasses import dataclass, replace

import pymupdf

from omnisearch.ingestion.loaders import UploadedDocument
from omnisearch.ingestion.ocr import ocr_image, ocr_pdf_page
from omnisearch.ingestion.tables import extract_page_tables
from omnisearch.models import SourceReference


class ExtractionError(ValueError):
    """Indicate that an uploaded document could not be read."""


@dataclass(frozen=True)
class ExtractedText:
    """Text from a file, a PDF page, or a section within a page."""

    text: str
    source: SourceReference
    section_id: str | None = None


def extract_text(document: UploadedDocument) -> list[ExtractedText]:
    """Extract text, including table rows and OCR for image-only PDF pages."""
    if document.kind == "pdf":
        return _extract_pdf(document)

    source = SourceReference(document.document_id, document.filename)
    if document.kind == "image":
        try:
            text = ocr_image(document.content)
        except (ValueError, RuntimeError, pymupdf.mupdf.FzErrorBase) as exc:
            raise ExtractionError(
                f"Could not extract text from image {document.filename!r}."
            ) from exc
        return [ExtractedText(text, source)]

    try:
        text = document.content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExtractionError(f"{document.filename!r} must contain UTF-8 text.") from exc

    return [ExtractedText(text, source)]


def _extract_pdf(document: UploadedDocument) -> list[ExtractedText]:
    units: list[ExtractedText] = []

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
                text = page.get_text(sort=True)
                if not text.strip() and page.get_image_info():
                    try:
                        text = ocr_pdf_page(page)
                    except RuntimeError as exc:
                        raise ExtractionError(
                            f"OCR failed for {document.filename!r}, page {page_number}."
                        ) from exc
                    units.append(ExtractedText(text, source))
                    continue
                units.append(ExtractedText(text, source))
                if text.strip():
                    units.extend(_extract_table_rows(page, source))
    except pymupdf.FileDataError as exc:
        raise ExtractionError(f"Could not read PDF {document.filename!r}.") from exc

    return units


def _extract_table_rows(
    page: pymupdf.Page, source: SourceReference
) -> list[ExtractedText]:
    units: list[ExtractedText] = []
    for table_number, table in enumerate(extract_page_tables(page), start=1):
        table_source = replace(source, bbox=table.bbox)
        for row_number, row in enumerate(table.rows, start=1):
            fields = [
                f"{header or f'Column {column}'}: {value}"
                for column, (header, value) in enumerate(zip(table.headers, row), start=1)
                if value and value.strip()
            ]
            if fields:
                section_id = f"table-{table_number}-row-{row_number}"
                units.append(ExtractedText(" | ".join(fields), table_source, section_id))
    return units
