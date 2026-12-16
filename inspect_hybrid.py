"""Run hybrid retrieval on a local document and print the fused results."""

import sys
from pathlib import Path

from omnisearch.embeddings import SentenceTransformerEmbedder
from omnisearch.ingestion.service import ingest_documents
from omnisearch.retrieval.dense import DenseIndexType, DenseRetriever
from omnisearch.retrieval.dense_algorithms import DenseMetric
from omnisearch.retrieval.hybrid import FusionMethod, HybridRetriever
from omnisearch.retrieval.sparse import SparseMethod, SparseRetriever


DOCUMENT_PATH = Path(__file__).resolve().parent / "From Data to Box Office_ A Producer’s Playbook for Profitable Movies (6).pdf"
QUERY = "What is the runtime of horror movies?"
DENSE_INDEX: DenseIndexType = "flat"  # Options: "flat", "ivf_flat", "pq", "ivf_pq".
DENSE_METRIC: DenseMetric = "inner_product"  # Options: "inner_product", "l2".
NLIST = 2  # Number of lists to train for IVF indexes.
NPROBE = 1  # Number of lists to search for IVF indexes.
PQ_SUBQUANTIZERS = 8
PQ_BITS_PER_CODE = 2  # Keep the codebooks small for this sample document.
SPARSE_METHOD: SparseMethod = "bm25"  # Options: "bm25", "tfidf".
CANDIDATE_K = 8
TOP_K = 1
FUSION_METHOD: FusionMethod = "weighted"  # Options: "rrf", "weighted".
RRF_RANK_CONSTANT = 60
DENSE_WEIGHT = 0.5  # For weighted fusion, sparse gets 1 - DENSE_WEIGHT.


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
        dense = DenseRetriever(
            result.chunks,
            SentenceTransformerEmbedder(),
            index_type=DENSE_INDEX,
            metric=DENSE_METRIC,
            nlist=NLIST,
            nprobe=NPROBE,
            subquantizers=PQ_SUBQUANTIZERS,
            bits_per_code=PQ_BITS_PER_CODE,
        )
        sparse = SparseRetriever(result.chunks, method=SPARSE_METHOD)
        hybrid = HybridRetriever(
            dense,
            sparse,
            rank_constant=RRF_RANK_CONSTANT,
            fusion_method=FUSION_METHOD,
            dense_weight=DENSE_WEIGHT,
        )
        hits = hybrid.search(QUERY, top_k=TOP_K, candidate_k=CANDIDATE_K)
    except ValueError as exc:
        print(f"Hybrid search configuration error: {exc}", file=sys.stderr)
        return 1

    print(f"Question: {QUERY}")
    print(
        f"Indexed {len(result.chunks)} chunks | Dense: {DENSE_INDEX} ({DENSE_METRIC}) "
        f"| Sparse: {SPARSE_METHOD}"
    )
    print(f"Candidates per retriever: {CANDIDATE_K} | Top K: {TOP_K}")
    if FUSION_METHOD == "weighted":
        print(f"Weighted fusion | Dense: {DENSE_WEIGHT:.0%} | Sparse: {1 - DENSE_WEIGHT:.0%}")
        score_label = "Weighted fusion score"
    else:
        print(f"RRF rank constant: {RRF_RANK_CONSTANT}")
        score_label = "RRF score"
    if DENSE_INDEX in ("ivf_flat", "ivf_pq"):
        print(f"IVF lists to search: {NPROBE} of {NLIST}")
    if DENSE_INDEX in ("pq", "ivf_pq"):
        print(f"PQ blocks: {PQ_SUBQUANTIZERS} | Bits per block: {PQ_BITS_PER_CODE}")
    for hit in hits:
        chunk = hybrid.get_chunk(hit.chunk_id)
        location = chunk.source.filename
        if chunk.source.page_number is not None:
            location += f", page {chunk.source.page_number}"
        print(f"\n--- Rank {hit.rank} | {location} | {score_label}: {hit.score:.5f} ---")
        print(chunk.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
