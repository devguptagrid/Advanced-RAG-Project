"""Run hybrid retrieval on a local document and print the fused results."""

import sys
from pathlib import Path

from omnisearch.embeddings import SentenceTransformerEmbedder
from omnisearch.generation.answer import generate_answer
from omnisearch.generation.model import DEFAULT_GENERATION_MODEL, HuggingFaceTextGenerator
from omnisearch.ingestion.service import ingest_documents
from omnisearch.models import SourceReference
from omnisearch.retrieval.dense import DenseIndexType, DenseRetriever
from omnisearch.retrieval.dense_algorithms import DenseMetric
from omnisearch.retrieval.hybrid import FusionMethod, HybridRetriever
from omnisearch.retrieval.query_retrieval import search_query_variants
from omnisearch.retrieval.query_transform import QueryTransformMode, transform_query
from omnisearch.retrieval.rerank import DEFAULT_RERANKER_MODEL, CrossEncoderReranker
from omnisearch.retrieval.sparse import SparseMethod, SparseRetriever


DOCUMENT_PATH = Path(__file__).resolve().parent / "From Data to Box Office_ A Producer’s Playbook for Profitable Movies (6).pdf"
QUERY = "Which genres does producer shortlisted for investment and what was the theme of the movie?"
DENSE_INDEX: DenseIndexType = "flat"  # Options: "flat", "ivf_flat", "pq", "ivf_pq".
DENSE_METRIC: DenseMetric = "inner_product"  # Options: "inner_product", "l2".
NLIST = 2  # Number of lists to train for IVF indexes.
NPROBE = 1  # Number of lists to search for IVF indexes.
PQ_SUBQUANTIZERS = 8
PQ_BITS_PER_CODE = 2  # Keep the codebooks small for this sample document.
SPARSE_METHOD: SparseMethod = "bm25"  # Options: "bm25", "tfidf".
CANDIDATE_K = 8
TOP_K = 3
FUSION_METHOD: FusionMethod = "weighted"  # Options: "rrf", "weighted".
RRF_RANK_CONSTANT = 60
DENSE_WEIGHT = 0.5  # For weighted fusion, sparse gets 1 - DENSE_WEIGHT.
RERANK = True  # Set to False to keep the original hybrid rankings.
RERANKER_MODEL = DEFAULT_RERANKER_MODEL
QUERY_TRANSFORM: QueryTransformMode | None = "decompose"  # Options: None, "rewrite", "expand", "decompose".
GENERATION_MODEL = DEFAULT_GENERATION_MODEL
MAX_QUERY_VARIANTS = 3
GENERATE_ANSWER = True  # Set to False to inspect ranked passages.
ANSWER_CANDIDATES_PER_SUBQUESTION = 5


def _source_location(source: SourceReference) -> str:
    if source.page_number is None:
        return source.filename
    return f"{source.filename}, page {source.page_number}"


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
        reranker = CrossEncoderReranker(RERANKER_MODEL) if RERANK else None
        hybrid = HybridRetriever(
            dense,
            sparse,
            rank_constant=RRF_RANK_CONSTANT,
            fusion_method=FUSION_METHOD,
            dense_weight=DENSE_WEIGHT,
            reranker=reranker,
        )
        query_search = None
        generator = None
        if QUERY_TRANSFORM is None:
            hits = hybrid.search(QUERY, top_k=TOP_K, candidate_k=CANDIDATE_K)
        else:
            generator = HuggingFaceTextGenerator(GENERATION_MODEL)
            queries = transform_query(
                QUERY, generator.generate, mode=QUERY_TRANSFORM, max_variants=MAX_QUERY_VARIANTS
            )
            query_search = search_query_variants(
                hybrid,
                queries,
                top_k=TOP_K,
                candidate_k=CANDIDATE_K,
                preserve_variant_coverage=QUERY_TRANSFORM == "decompose",
            )
            hits = query_search.hits

        answer = None
        if GENERATE_ANSWER:
            evidence_ids = dict.fromkeys(hit.chunk_id for hit in hits)
            subquestions: list[str] = []
            if QUERY_TRANSFORM == "decompose" and query_search is not None:
                subquestions = list(query_search.rankings)[1:]
                subquestion_rankings = list(query_search.rankings.values())[1:]
                # Add candidates in rank order across subquestions before filling the context.
                for position in range(ANSWER_CANDIDATES_PER_SUBQUESTION):
                    for ranking in subquestion_rankings:
                        if position < len(ranking):
                            evidence_ids.setdefault(ranking[position].chunk_id)
            if generator is None:
                generator = HuggingFaceTextGenerator(GENERATION_MODEL)
            next_chunk_by_id = {
                chunk.chunk_id: following
                for chunk, following in zip(result.chunks, result.chunks[1:])
                if chunk.source == following.source
            }
            evidence = []
            for chunk_id in evidence_ids:
                evidence.append(hybrid.get_chunk(chunk_id))
                # Keep continuations such as lists cut at a chunk boundary on the same page.
                following = next_chunk_by_id.get(chunk_id)
                if following is not None and following.chunk_id not in evidence_ids:
                    evidence.append(following)
            answer = generate_answer(QUERY, evidence, generator.generate, subquestions=subquestions)
    except ValueError as exc:
        print(f"Hybrid search configuration error: {exc}", file=sys.stderr)
        return 1

    print(f"Question: {QUERY}")
    print(
        f"Indexed {len(result.chunks)} chunks | Dense: {DENSE_INDEX} ({DENSE_METRIC}) "
        f"| Sparse: {SPARSE_METHOD}"
    )
    candidate_label = "Candidates per query" if query_search is not None else "Candidates per retriever"
    print(f"{candidate_label}: {CANDIDATE_K} | Top K: {TOP_K}")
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
    if RERANK:
        print(f"Reranker: {RERANKER_MODEL}")
        score_label = "Cross-encoder score"
    if query_search is not None:
        print(f"Query transformation: {QUERY_TRANSFORM} | Model: {GENERATION_MODEL}")
        for number, (query, query_hits) in enumerate(query_search.rankings.items(), start=1):
            label = "Original" if number == 1 else f"Variant {number - 1}"
            print(f"  {label}: {query}")
            for hit in query_hits[:TOP_K]:
                chunk = hybrid.get_chunk(hit.chunk_id)
                print(f"    Rank {hit.rank} | {_source_location(chunk.source)}")
        if len(query_search.rankings) > 1:
            score_label = "Cross-query RRF score"
        else:
            print("No distinct query variants. Using the original ranking.")
        if len(hits) > TOP_K and answer is None:
            print(f"Showing {len(hits)} passages to keep the top hit for each subquestion.")
    if answer is not None:
        print(f"\nAnswer\n{answer.text}")
        if answer.citations:
            print("\nSources")
            for label, source in answer.citations.items():
                print(f"[{label}] {_source_location(source)}")
        return 0

    for hit in hits:
        chunk = hybrid.get_chunk(hit.chunk_id)
        location = _source_location(chunk.source)
        print(f"\n--- Rank {hit.rank} | {location} | {score_label}: {hit.score:.5f} ---")
        print(chunk.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
