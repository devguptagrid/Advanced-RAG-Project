"""Normalize whitespace in extracted document text."""

import re


def normalize_text(text: str) -> str:
    """Clean whitespace while preserving line and paragraph breaks."""
    lines = [re.sub(r"[ \t]+", " ", line).strip(" ") for line in text.splitlines()]
    joined_text = "\n".join(lines).strip("\n")
    return re.sub(r"\n{3,}", "\n\n", joined_text)
