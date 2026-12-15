"""Index chunk terms and counts for sparse retrieval."""

from collections import Counter
from collections.abc import Iterable, Mapping
from types import MappingProxyType

from omnisearch.models import Chunk
from omnisearch.retrieval.tokenization import tokenize


class SparseIndex:
    """Map each term to the chunks that contain it and its count in each."""

    def __init__(self, chunks: Iterable[Chunk]) -> None:
        self._postings: dict[str, dict[str, int]] = {}
        self._document_lengths: dict[str, int] = {}
        for chunk in chunks:
            chunk_id = chunk.chunk_id
            if chunk_id in self._document_lengths:
                raise ValueError(f"Duplicate chunk ID in sparse index: {chunk_id!r}.")

            terms = tokenize(chunk.text)
            self._document_lengths[chunk_id] = len(terms)
            for term, count in Counter(terms).items():
                self._postings.setdefault(term, {})[chunk_id] = count

        self._average_document_length = (
            sum(self._document_lengths.values()) / self.document_count
            if self.document_count
            else 0.0
        )

    @property
    def document_count(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._document_lengths)

    @property
    def average_document_length(self) -> float:
        """Return the mean number of terms per chunk, counting repetitions."""
        return self._average_document_length

    def document_length(self, chunk_id: str) -> int:
        """Return the number of terms in the specified chunk."""
        return self._document_lengths[chunk_id]

    def document_frequency(self, term: str) -> int:
        """Return how many chunks contain the given normalized term."""
        return len(self._postings.get(term, {}))

    def terms(self) -> Iterable[str]:
        """Return the indexed vocabulary."""
        return self._postings.keys()

    def postings(self, term: str) -> Mapping[str, int]:
        """Return a read-only view of chunk IDs and counts for a normalized term."""
        return MappingProxyType(self._postings.get(term, {}))
