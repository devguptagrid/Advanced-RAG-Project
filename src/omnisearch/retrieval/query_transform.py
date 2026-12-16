"""Generate alternate search queries while preserving the original question."""

import json
from collections.abc import Callable
from typing import Literal


QueryTransformMode = Literal["rewrite", "expand", "decompose"]

_INSTRUCTIONS: dict[QueryTransformMode, str] = {
    "rewrite": "Rewrite the entire question as one clear search query. Keep every part.",
    "expand": "Suggest alternate search queries using synonyms, acronyms, or related terms.",
    "decompose": "Break the question into focused subquestions that can be searched independently.",
}


def transform_query(
    query: str,
    generate: Callable[[str], str],
    *,
    mode: QueryTransformMode,
    max_variants: int = 3,
) -> list[str]:
    """Return the original query followed by distinct generated variants."""
    original = query.strip()
    if not original:
        raise ValueError("Search query must contain text.")
    if max_variants < 1:
        raise ValueError("Maximum query variants must be at least 1.")
    instruction = _INSTRUCTIONS.get(mode)
    if instruction is None:
        raise ValueError(f"Unsupported query transformation: {mode!r}.")

    limit = 1 if mode == "rewrite" else max_variants
    example = '["search query"]' if limit == 1 else '["first query", "second query"]'
    prompt = (
        f"{instruction}\n"
        f"Return only a JSON array of up to {limit} strings, using this shape: {example}\n"
        "Keep names, identifiers, and technical terms from the original. Each item must be a plain string.\n"
        "Omit Markdown fences, JSON objects, and explanatory text.\n"
        f"Original question: {json.dumps(original, ensure_ascii=False)}"
    )
    response = generate(prompt).strip()
    lines = response.splitlines()
    if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
        response = "\n".join(lines[1:-1])
    try:
        candidates = json.loads(response)
    except json.JSONDecodeError:
        return [original]
    if mode == "rewrite" and isinstance(candidates, str):
        candidates = [candidates]
    if not isinstance(candidates, list):
        return [original]

    result = [original]
    seen = {" ".join(original.split()).casefold()}
    for candidate in candidates:
        if not isinstance(candidate, str):
            continue
        variant = " ".join(candidate.split())
        key = variant.casefold()
        if key and key not in seen:
            result.append(variant)
            seen.add(key)
            if len(result) == limit + 1:
                break
    return result
