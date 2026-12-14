"""Recognize text in document images and scanned PDF pages with PyMuPDF."""

import pymupdf

from omnisearch.config import load_settings


def ocr_pdf_page(
    page: pymupdf.Page,
    *,
    language: str = "eng",
    dpi: int = 200,
    tessdata: str | None = None,
) -> str:
    """Recognize text on an image-only PDF page."""
    if tessdata is None:
        tessdata = load_settings().tessdata_dir
    text_page = page.get_textpage_ocr(
        language=language, dpi=dpi, full=True, tessdata=tessdata
    )
    return page.get_text(textpage=text_page, sort=True)


def ocr_image(
    content: bytes, *, language: str = "eng", tessdata: str | None = None
) -> str:
    """Recognize text in an uploaded image without writing a PDF to disk."""
    if tessdata is None:
        tessdata = load_settings().tessdata_dir
    image = pymupdf.Pixmap(content)
    # PyMuPDF's image OCR expects RGB pixels with no transparency channel.
    if image.alpha:
        image = pymupdf.Pixmap(image, 0)
    if image.colorspace.n != 3:
        image = pymupdf.Pixmap(pymupdf.csRGB, image)

    searchable_pdf = image.pdfocr_tobytes(language=language, tessdata=tessdata)
    with pymupdf.open(stream=searchable_pdf, filetype="pdf") as document:
        return document[0].get_text(sort=True)
