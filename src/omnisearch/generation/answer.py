"""Synthesize one answer from retrieved passages."""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from omnisearch.models import Chunk, SourceReference


@dataclass(frozen=True)
class GroundedAnswer:
    text: str
    citations: dict[str, SourceReference]


def generate_answer(
    question: str,
    evidence: Sequence[Chunk],
    generate: Callable[[str], str],
    *,
    subquestions: Sequence[str] = (),
    max_context_chars: int = 12_000,
) -> GroundedAnswer:
    """Answer every part of the original question and resolve cited evidence IDs."""
    blocks: list[str] = []
    passages: dict[str, Chunk] = {}
    remaining = max_context_chars
    for chunk in evidence:
        label = f"S{len(passages) + 1}"
        block = f"[{label}]\n{chunk.text}"
        if len(block) > remaining:
            break
        blocks.append(block)
        passages[label] = chunk
        remaining -= len(block) + 2

    if not blocks:
        return GroundedAnswer("The search found no passages to answer this question.", {})

    context = "\n\n".join(blocks)
    parts = ""
    if subquestions:
        checklist = "\n".join(f"{number}. {part}" for number, part in enumerate(subquestions, 1))
        parts = f"\nCover each of these parts in order:\n{checklist}\n"
    prompt = (
        f"Evidence:\n{context}\n\n"
        f"Original question: {question}\n"
        f"{parts}\n"
        "Write one concise paragraph using only the evidence. When asked for a list, find "
        "the passage that explicitly lists the items and copy only those items. Exclude items "
        "mentioned in background discussion. End each sentence with the exact label of the passage containing "
        "its answer. Use labels from the evidence in brackets. Omit a separate sources section. "
        "If a part lacks evidence, say which part.\n\n"
        "Answer:"
    )
    answer = generate(prompt).strip()
    labels = dict.fromkeys(re.findall(r"\[(S\d+)\]", answer))
    citations = {label: passages[label].source for label in labels if label in passages}
    if answer and not citations:
        citations = _find_supporting_quotes(question, parts, context, passages, generate)
    return GroundedAnswer(answer, citations)


def _find_supporting_quotes(
    question: str,
    parts: str,
    context: str,
    passages: dict[str, Chunk],
    generate: Callable[[str], str],
) -> dict[str, SourceReference]:
    prompt = (
        f"Source passages:\n{context}\n\n"
        f"Question: {question}\n{parts}\n"
        "Find a short excerpt in the passages that answers each part. Copy the words verbatim, "
        "including the words immediately before the answer where useful. An excerpt can be a "
        "sentence fragment or a list. Return one JSON array of pairs, like "
        '[["S1", "exact source text"], ["S2", "another exact excerpt"]].'
    )
    response = generate(prompt).strip()
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", response, re.IGNORECASE)
    if fenced:
        response = fenced.group(1)
    try:
        quotes = json.loads(response)
    except json.JSONDecodeError:
        return {}
    if not isinstance(quotes, list):
        return {}

    def normalize(text: str) -> str:
        return " ".join(text.replace("\u200b", "").replace("●", " ").split()).casefold()

    normalized = {label: normalize(chunk.text) for label, chunk in passages.items()}
    citations: dict[str, SourceReference] = {}
    for item in quotes:
        quote = item[1] if isinstance(item, list) and len(item) == 2 else item
        if not isinstance(quote, str):
            continue
        excerpt = normalize(quote)
        if len(excerpt) < 12:
            continue
        for label, text in normalized.items():
            if excerpt in text:
                citations[label] = passages[label].source
                break
        else:
            # Verify the excerpt independently of the label the model proposed.
            words = excerpt.split()
            label, matched_words = max(
                (
                    (key, SequenceMatcher(None, words, text.split(), autojunk=False)
                     .find_longest_match().size)
                    for key, text in normalized.items()
                ),
                key=lambda match: match[1],
            )
            if matched_words >= 6 and matched_words * 2 >= len(words):
                citations[label] = passages[label].source
    return citations
