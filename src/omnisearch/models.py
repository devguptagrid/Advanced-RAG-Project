"""Data types shared by ingestion, retrieval, and answer generation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceReference:
    """Identify an uploaded document and an optional page or region within it."""

    document_id: str
    filename: str
    page_number: int | None = None
    bbox: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.page_number is not None and self.page_number < 1:
            raise ValueError("Source page numbers must start at 1.")


@dataclass(frozen=True)
class Chunk:
    """A searchable text span with a stable identifier and its source."""

    chunk_id: str
    text: str
    source: SourceReference


@dataclass(frozen=True)
class RankedResult:
    """A retrieval hit with a 1-based rank and its original score."""

    chunk_id: str
    rank: int
    score: float
    higher_is_better: bool

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError("Result ranks must start at 1.")


@dataclass(frozen=True)
class TraceEvent:
    """Describe one stage that ran during a query."""

    stage: str
    message: str
