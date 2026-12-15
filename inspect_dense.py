"""Run dense retrieval on a local document and print the ranked chunks."""

import sys
from pathlib import Path

from omnisearch.embeddings import SentenceTransformerEmbedder
from omnisearch.ingestion.service import ingest_documents
from omnisearch.retrieval.dense import DenseIndexType, DenseRetriever
from omnisearch.retrieval.dense_algorithms import DenseMetric


DOCUMENT_PATH = Path(__file__).resolve().parent / "ToolJet_Architecture_and_Notes.md.pdf"
QUERY = "What is the frontend architecture?"
TOP_K = 3
METRIC: DenseMetric = "inner_product"
INDEX_TYPE: DenseIndexType = "ivf_pq"
NLIST = 2  # Number of lists to train when using IVF.
NPROBE = 1  # Number of lists to search when using IVF.
PQ_SUBQUANTIZERS = 8  # Number of blocks in each embedding.
PQ_BITS_PER_CODE = 2  # Use small codebooks for this sample document.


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

    embedder = SentenceTransformerEmbedder()
    try:
        retriever = DenseRetriever(
            result.chunks,
            embedder,
            metric=METRIC,
            index_type=INDEX_TYPE,
            nlist=NLIST,
            nprobe=NPROBE,
            subquantizers=PQ_SUBQUANTIZERS,
            bits_per_code=PQ_BITS_PER_CODE,
        )
        hits = retriever.search(QUERY, top_k=TOP_K)
    except ValueError as exc:
        print(f"Dense search configuration error: {exc}", file=sys.stderr)
        return 1

    print(f"Question: {QUERY}")
    print(
        f"Indexed {len(result.chunks)} chunks | Index: {INDEX_TYPE} "
        f"| Metric: {METRIC} | Top K: {TOP_K}"
    )
    if INDEX_TYPE in ("ivf_flat", "ivf_pq"):
        print(f"IVF lists to search: {NPROBE} of {NLIST}")
    score_label = "Cosine similarity" if METRIC == "inner_product" else "Squared L2 distance"
    if INDEX_TYPE in ("pq", "ivf_pq"):
        print(f"PQ blocks: {PQ_SUBQUANTIZERS} | Bits per block: {PQ_BITS_PER_CODE}")
        score_label = (
            "Approximate inner product" if METRIC == "inner_product"
            else "Approximate squared L2 distance"
        )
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
