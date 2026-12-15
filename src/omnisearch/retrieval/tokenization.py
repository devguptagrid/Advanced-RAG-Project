"""Turn text into terms for sparse retrieval."""

import re
import unicodedata


TERM_PATTERN = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """Return case-insensitive letter and number terms in their original order."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return TERM_PATTERN.findall(normalized)
