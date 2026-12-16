"""Run search and answer generation independently of the user interface."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from omnisearch.generation.answer import GroundedAnswer, generate_answer
from omnisearch.models import Chunk, RankedResult
from omnisearch.retrieval.hybrid import HybridRetriever
from omnisearch.retrieval.query_retrieval import QuerySearchResult, search_query_variants
from omnisearch.retrieval.query_transform import QueryTransformMode, transform_query


@dataclass(frozen=True)
class PipelineResult:
    hits: list[RankedResult]
    query_search: QuerySearchResult | None
    answer: GroundedAnswer | None
    evidence: list[Chunk]


def run_query(
    question: str,
    retriever: HybridRetriever,
    chunks: Sequence[Chunk],
    *,
    generate: Callable[[str], str] | None = None,
    include_answer: bool = True,
    query_transform: QueryTransformMode | None = None,
    max_query_variants: int = 3,
    top_k: int = 5,
    candidate_k: int = 20,
    answer_candidates_per_subquestion: int = 5,
) -> PipelineResult:
    """Retrieve evidence and optionally synthesize one answer to the question."""
    if generate is None and (include_answer or query_transform is not None):
        raise ValueError("Provide a text generator for answers or query transformation.")

    query_search = None
    if query_transform is None:
        hits = retriever.search(question, top_k=top_k, candidate_k=candidate_k)
    else:
        assert generate is not None
        queries = transform_query(question, generate, mode=query_transform, max_variants=max_query_variants)
        query_search = search_query_variants(
            retriever,
            queries,
            top_k=top_k,
            candidate_k=candidate_k,
            preserve_variant_coverage=query_transform == "decompose",
        )
        hits = query_search.hits

    if not include_answer:
        return PipelineResult(hits, query_search, None, [])

    evidence_ids = dict.fromkeys(hit.chunk_id for hit in hits)
    subquestions: list[str] = []
    if query_transform == "decompose" and query_search is not None:
        subquestions = list(query_search.rankings)[1:]
        rankings = list(query_search.rankings.values())[1:]
        for position in range(answer_candidates_per_subquestion):
            for ranking in rankings:
                if position < len(ranking):
                    evidence_ids.setdefault(ranking[position].chunk_id)

    next_chunk_by_id = {
        chunk.chunk_id: following
        for chunk, following in zip(chunks, chunks[1:])
        if chunk.source == following.source
    }
    evidence: list[Chunk] = []
    for chunk_id in evidence_ids:
        evidence.append(retriever.get_chunk(chunk_id))
        # Keep continuations such as lists cut at a chunk boundary on the same page.
        following = next_chunk_by_id.get(chunk_id)
        if following is not None and following.chunk_id not in evidence_ids:
            evidence.append(following)

    assert generate is not None
    answer = generate_answer(question, evidence, generate, subquestions=subquestions)
    return PipelineResult(hits, query_search, answer, evidence)
