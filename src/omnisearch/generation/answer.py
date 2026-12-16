"""Synthesize one answer from retrieved passages."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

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
    sources: dict[str, SourceReference] = {}
    remaining = max_context_chars
    for chunk in evidence:
        label = f"S{len(sources) + 1}"
        block = f"[{label}]\n{chunk.text}"
        if len(block) > remaining:
            break
        blocks.append(block)
        sources[label] = chunk.source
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
    citations = {label: sources[label] for label in labels if label in sources}
    return GroundedAnswer(answer, citations)
