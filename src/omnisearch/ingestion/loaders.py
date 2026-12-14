"""Prepare uploaded files for text extraction."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal


DocumentKind = Literal["text", "pdf", "image"]
SUPPORTED_SUFFIXES: dict[str, DocumentKind] = {
    ".txt": "text",
    ".pdf": "pdf",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
}


@dataclass(frozen=True)
class UploadedDocument:
    """Keep the original file data together with its ingestion metadata."""

    document_id: str
    filename: str
    kind: DocumentKind
    content: bytes


def load_document(filename: str, content: bytes) -> UploadedDocument:
    """Identify a supported upload and assign it a repeatable ID."""
    suffix = Path(filename).suffix.lower()
    kind = SUPPORTED_SUFFIXES.get(suffix)
    if kind is None:
        supported = ", ".join(SUPPORTED_SUFFIXES)
        raise ValueError(f"Unsupported file type for {filename!r}. Expected one of {supported}.")

    # The fixed-length content digest keeps the bytes and filename distinct.
    content_digest = sha256(content).digest()
    document_id = sha256(content_digest + filename.encode("utf-8")).hexdigest()
    return UploadedDocument(document_id, filename, kind, content)
