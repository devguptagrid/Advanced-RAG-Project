"""Rank source-linked chunks by their lexical match to a query."""

from collections import Counter
from collections.abc import Sequence
from math import isfinite, log, log1p, sqrt
from typing import Literal

from omnisearch.models import Chunk, RankedResult
from omnisearch.retrieval.sparse_index import SparseIndex
from omnisearch.retrieval.tokenization import tokenize


SparseMethod = Literal["bm25", "tfidf"]


class SparseRetriever:
    """Build an inverted index and search it with BM25 or TF-IDF cosine."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        method: SparseMethod = "bm25",
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        if method not in ("bm25", "tfidf"):
            raise ValueError(f"Unsupported sparse method: {method!r}.")
        if not isfinite(k1) or k1 <= 0:
            raise ValueError("BM25 k1 must be a finite positive number.")
        if not 0 <= b <= 1:
            raise ValueError("BM25 b must be between 0 and 1.")

        self._index = SparseIndex(chunks)
        self._chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self._method = method
        self._k1 = k1
        self._b = b
        self._tfidf_idf: dict[str, float] = {}
        self._tfidf_norms: dict[str, float] = {}
        if method == "tfidf":
            for term in self._index.terms():
                idf = 1 + log(
                    (1 + self._index.document_count)
                    / (1 + self._index.document_frequency(term))
                )
                self._tfidf_idf[term] = idf
                for chunk_id, count in self._index.postings(term).items():
                    self._tfidf_norms[chunk_id] = (
                        self._tfidf_norms.get(chunk_id, 0.0) + (count * idf) ** 2
                    )
            self._tfidf_norms = {
                chunk_id: sqrt(squared_norm)
                for chunk_id, squared_norm in self._tfidf_norms.items()
            }

    def search(self, query: str, *, top_k: int = 5) -> list[RankedResult]:
        """Return the highest-scoring chunks for the query."""
        if top_k < 1:
            raise ValueError("Top K must be at least 1.")

        terms = tokenize(query)
        scores = self._score_tfidf(terms) if self._method == "tfidf" else self._score_bm25(terms)
        ranked = sorted(scores.items(), key=lambda hit: (-hit[1], hit[0]))[:top_k]
        return [
            RankedResult(chunk_id, rank, score, higher_is_better=True)
            for rank, (chunk_id, score) in enumerate(ranked, start=1)
        ]

    def _score_bm25(self, terms: list[str]) -> dict[str, float]:
        scores: dict[str, float] = {}
        average_length = self._index.average_document_length
        if average_length == 0:
            return scores

        # Count each distinct query term once. Document-side counts still affect scores.
        for term in dict.fromkeys(terms):
            postings = self._index.postings(term)
            if not postings:
                continue
            frequency = len(postings)
            idf = log1p((self._index.document_count - frequency + 0.5) / (frequency + 0.5))
            for chunk_id, term_count in postings.items():
                length_ratio = self._index.document_length(chunk_id) / average_length
                length_factor = 1 - self._b + self._b * length_ratio
                weight = term_count * (self._k1 + 1) / (term_count + self._k1 * length_factor)
                scores[chunk_id] = scores.get(chunk_id, 0.0) + idf * weight
        return scores

    def _score_tfidf(self, terms: list[str]) -> dict[str, float]:
        query_weights = {
            term: count * self._tfidf_idf[term]
            for term, count in Counter(terms).items()
            if term in self._tfidf_idf
        }
        if not query_weights:
            return {}

        query_norm = sqrt(sum(weight**2 for weight in query_weights.values()))
        dot_products: dict[str, float] = {}
        # Only matching terms contribute to the dot product. The stored norms use every term.
        for term, query_weight in query_weights.items():
            idf = self._tfidf_idf[term]
            for chunk_id, count in self._index.postings(term).items():
                dot_products[chunk_id] = dot_products.get(chunk_id, 0.0) + query_weight * count * idf
        return {
            chunk_id: dot / (query_norm * self._tfidf_norms[chunk_id])
            for chunk_id, dot in dot_products.items()
        }

    def get_chunk(self, chunk_id: str) -> Chunk:
        """Resolve a ranked result to text and source metadata."""
        return self._chunks_by_id[chunk_id]
