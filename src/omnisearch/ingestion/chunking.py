"""Split extracted text into source-linked chunks."""

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from omnisearch.ingestion.extraction import ExtractedText
from omnisearch.ingestion.preprocessing import normalize_text
from omnisearch.models import Chunk


def chunk_text(
    extracted: ExtractedText, *, chunk_size: int = 200, overlap: int = 40
) -> list[Chunk]:
    """Chunk one extracted unit, measuring window size and overlap in words."""
    if chunk_size < 1:
        raise ValueError("Chunk size must be at least 1 word.")
    if not 0 <= overlap < chunk_size:
        raise ValueError("Overlap must be between 0 and chunk size minus 1.")

    text = normalize_text(extracted.text)
    words = list(re.finditer(r"\S+", text))
    step = chunk_size - overlap
    chunks: list[Chunk] = []

    for first_word in range(0, len(words), step):
        past_last_word = min(first_word + chunk_size, len(words))
        start = words[first_word].start()
        end = words[past_last_word - 1].end()
        chunks.append(_make_chunk(text, start, end, extracted))

        # Once a window reaches the end, another window would only repeat text.
        if past_last_word == len(words):
            break

    return chunks


def chunk_text_recursively(
    extracted: ExtractedText, *, max_chars: int = 800, overlap_chars: int = 0
) -> list[Chunk]:
    """Split one extracted unit with LangChain and retain source offsets."""
    if max_chars < 1:
        raise ValueError("Chunk size must be at least 1 character.")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("Overlap must be between 0 and chunk size minus 1.")

    text = normalize_text(extracted.text)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=overlap_chars,
        length_function=len,
        separators=[r"\n\n", r"\n", r"[^\S\n]+", ""],
        is_separator_regex=True,
    )
    chunks: list[Chunk] = []
    previous_start = -1
    previous_end = 0
    for piece in splitter.split_text(text):
        # Repeated text can match inside the overlap. Each chunk must advance.
        search_start = max(previous_start + 1, previous_end - overlap_chars)
        start = text.find(piece, search_start)
        if start == -1:
            raise ValueError("Could not locate a split chunk in its source text.")
        end = start + len(piece)
        chunks.append(_make_chunk(text, start, end, extracted))
        previous_start, previous_end = start, end
    return chunks


def _make_chunk(text: str, start: int, end: int, extracted: ExtractedText) -> Chunk:
    source = extracted.source
    source_location = source.page_number if source.page_number is not None else "file"
    source_id = f"{source.document_id}:{source_location}"
    if extracted.section_id is not None:
        source_id = f"{source_id}:{extracted.section_id}"
    chunk_id = f"{source_id}:{start}:{end}"
    return Chunk(chunk_id, text[start:end], source)
