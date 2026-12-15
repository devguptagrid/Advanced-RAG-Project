"""Run sparse retrieval on a local document and print the ranked chunks."""

import sys
from pathlib import Path

from omnisearch.ingestion.service import ingest_documents
from omnisearch.retrieval.sparse import SparseMethod, SparseRetriever


DOCUMENT_PATH = Path(__file__).resolve().parent / "ToolJet_Architecture_and_Notes.md.pdf"
QUERY = "What is the frontend architecture?"
TOP_K = 3
METHOD: SparseMethod = "tfidf"


def main() -> int:
    try:
        content = DOCUMENT_PATH.read_bytes()
    except OSError as exc:
        print(f"Could not read {DOCUMENT_PATH}: {exc}", file=sys.stderr)
        return 1

    result = ingest_documents([(DOCUMENT_PATH.name, content)])
    for issue in result.issues:
        print(f"{issue.level}: {issue.filename}: {issue.message}", file=sys.stderr)
    if not result.chunks:
        print("No searchable chunks were found.", file=sys.stderr)
        return 1

    try:
        retriever = SparseRetriever(result.chunks, method=METHOD)
        hits = retriever.search(QUERY, top_k=TOP_K)
    except ValueError as exc:
        print(f"Sparse search configuration error: {exc}", file=sys.stderr)
        return 1

    score_label = "BM25 score" if METHOD == "bm25" else "TF-IDF cosine similarity"
    print(f"Question: {QUERY}")
    print(f"Indexed {len(result.chunks)} chunks | Method: {METHOD} | Top K: {TOP_K}")
    if not hits:
        print("No chunks contain a search term from the query.")

    for hit in hits:
        chunk = retriever.get_chunk(hit.chunk_id)
        location = chunk.source.filename
        if chunk.source.page_number is not None:
            location += f", page {chunk.source.page_number}"
        print(f"\n--- Rank {hit.rank} | {location} | {score_label}: {hit.score:.3f} ---")
        print(chunk.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
