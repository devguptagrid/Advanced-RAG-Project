from math import log, sqrt

import pytest

from omnisearch.models import Chunk, SourceReference
from omnisearch.retrieval.sparse import SparseMethod, SparseRetriever
from omnisearch.retrieval.sparse_index import SparseIndex
from omnisearch.retrieval.tokenization import tokenize


SOURCE = SourceReference("sample", "sample.pdf", page_number=2)


def test_tokenizer_normalizes_unicode_and_preserves_term_counts() -> None:
    assert tokenize("ToolJet TOOLJET, app_id, Cafe\u0301, port ８０８０") == [
        "tooljet", "tooljet", "app", "id", "café", "port", "8080"
    ]


def test_sparse_index_records_postings_and_document_statistics() -> None:
    index = SparseIndex([
        Chunk("a", "ToolJet tooljet architecture", SOURCE),
        Chunk("b", "ToolJet OCR", SOURCE),
        Chunk("c", "...", SOURCE),
    ])

    assert dict(index.postings("tooljet")) == {"a": 2, "b": 1}
    assert index.document_frequency("tooljet") == 2
    assert index.document_count == 3
    assert index.document_length("a") == 3
    assert index.document_length("c") == 0
    assert index.average_document_length == pytest.approx(5 / 3)
    assert not index.postings("unseen")


def test_bm25_scores_distinct_query_terms_and_saturates_document_counts() -> None:
    retriever = SparseRetriever([
        Chunk("a", "tooljet tooljet notes", SOURCE),
        Chunk("b", "tooljet page notes", SOURCE),
        Chunk("c", "ocr page notes", SOURCE),
    ])
    hits = retriever.search("TOOLJET")

    assert [hit.chunk_id for hit in hits] == ["a", "b"]
    assert [hit.score for hit in hits] == pytest.approx([log(1.6) * 4.4 / 3.2, log(1.6)])
    assert retriever.search("tooljet tooljet", top_k=1) == hits[:1]


def test_bm25_length_normalization_favors_shorter_matching_chunk() -> None:
    chunks = [
        Chunk("long", "api plus many other terms", SOURCE),
        Chunk("short", "api", SOURCE),
    ]

    assert SparseRetriever(chunks).search("api", top_k=1)[0].chunk_id == "short"
    hits = SparseRetriever(chunks, b=0).search("api")
    assert hits[0].score == pytest.approx(hits[1].score)


def test_tfidf_cosine_uses_full_chunk_norm_and_resolves_source() -> None:
    retriever = SparseRetriever([
        Chunk("a", "tooljet architecture", SOURCE),
        Chunk("b", "tooljet tooljet", SOURCE),
        Chunk("c", "ocr", SOURCE),
    ], method="tfidf")
    hits = retriever.search("tooljet architecture")
    tooljet_idf = 1 + log(4 / 3)
    architecture_idf = 1 + log(4 / 2)
    partial_score = tooljet_idf / sqrt(tooljet_idf**2 + architecture_idf**2)

    assert [hit.chunk_id for hit in hits] == ["a", "b"]
    assert [hit.score for hit in hits] == pytest.approx([1.0, partial_score])
    assert retriever.search("tooljet architecture unknown") == hits
    assert retriever.get_chunk(hits[0].chunk_id).source == SOURCE


@pytest.mark.parametrize("method", ["bm25", "tfidf"])
def test_sparse_search_returns_no_hits_without_matching_terms(method: SparseMethod) -> None:
    retriever = SparseRetriever([Chunk("a", "tooljet", SOURCE)], method=method)

    assert retriever.search("unseen") == []
    assert retriever.search("!?") == []
    assert SparseRetriever([], method=method).search("tooljet") == []
