"""Process uploaded files independently and collect searchable chunks."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

from omnisearch.ingestion.chunking import chunk_text_recursively
from omnisearch.ingestion.extraction import ExtractedText, ExtractionError, extract_text
from omnisearch.ingestion.loaders import load_document
from omnisearch.models import Chunk


@dataclass(frozen=True)
class IngestionIssue:
    """A file-specific error or a reason the file produced no chunks."""

    filename: str
    level: Literal["error", "warning"]
    message: str


@dataclass(frozen=True)
class IngestionResult:
    """The usable chunks and any issues encountered in the batch."""

    chunks: tuple[Chunk, ...]
    issues: tuple[IngestionIssue, ...]


def ingest_documents(
    uploads: Iterable[tuple[str, bytes]],
    *,
    splitter: Callable[[ExtractedText], list[Chunk]] = chunk_text_recursively,
) -> IngestionResult:
    """Load, extract, and chunk uploads in order, skipping identical uploads."""
    chunks: list[Chunk] = []
    issues: list[IngestionIssue] = []
    seen_document_ids: set[str] = set()

    for filename, content in uploads:
        try:
            document = load_document(filename, content)
        except ValueError as exc:
            issues.append(IngestionIssue(filename, "error", str(exc)))
            continue

        if document.document_id in seen_document_ids:
            continue
        seen_document_ids.add(document.document_id)

        try:
            extracted_units = extract_text(document)
        except ExtractionError as exc:
            issues.append(IngestionIssue(filename, "error", str(exc)))
            continue

        document_chunks = [
            chunk for unit in extracted_units for chunk in splitter(unit)
        ]
        if not document_chunks:
            issues.append(IngestionIssue(filename, "warning", "No searchable text found."))
        chunks.extend(document_chunks)

    return IngestionResult(tuple(chunks), tuple(issues))
