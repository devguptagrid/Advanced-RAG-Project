"""Extract structured tables from PDF pages with selectable text."""

from dataclasses import dataclass

import pymupdf


@dataclass(frozen=True)
class ExtractedTable:
    """Column headings, body rows, and the table's bounds on the page."""

    headers: tuple[str | None, ...]
    rows: tuple[tuple[str | None, ...], ...]
    bbox: tuple[float, float, float, float]


def extract_page_tables(page: pymupdf.Page) -> list[ExtractedTable]:
    """Copy table data while the source PDF page is still open."""
    tables: list[ExtractedTable] = []
    # Start with visible grid lines so detection does not depend on a layout model.
    for table in page.find_tables(use_layout=False).tables:
        rows = table.extract()
        # External headings are outside the grid and do not occupy a body row.
        body_rows = rows if table.header.external else rows[1:]
        left, top, right, bottom = table.bbox
        tables.append(
            ExtractedTable(
                headers=tuple(table.header.names),
                rows=tuple(tuple(row) for row in body_rows),
                bbox=(left, top, right, bottom),
            )
        )
    return tables
