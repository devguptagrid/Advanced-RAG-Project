"""Extract source-linked text from supported documents."""

from dataclasses import dataclass

import pymupdf

from omnisearch.ingestion.loaders import UploadedDocument
from omnisearch.ingestion.ocr import ocr_image, ocr_pdf_page
from omnisearch.models import SourceReference


class ExtractionError(ValueError):
    """Indicate that an uploaded document could not be read."""


@dataclass(frozen=True)
class ExtractedText:
    """Text from one PDF page, plain-text file, or standalone image."""

    text: str
    source: SourceReference


def extract_text(document: UploadedDocument) -> list[ExtractedText]:
    """Extract text in source order, using OCR for image-only PDF pages."""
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
                text = page.get_text(sort=True)
                if not text.strip() and page.get_image_info():
                    try:
                        text = ocr_pdf_page(page)
                    except RuntimeError as exc:
                        raise ExtractionError(
                            f"OCR failed for {document.filename!r}, page {page_number}."
                        ) from exc
                pages.append(ExtractedText(text, source))
    except pymupdf.FileDataError as exc:
        raise ExtractionError(f"Could not read PDF {document.filename!r}.") from exc

    return pages
