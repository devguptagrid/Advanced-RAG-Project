"""Run document ingestion on a local file and print the resulting chunks."""

import sys
from pathlib import Path

from omnisearch.ingestion.service import ingest_documents


PDF_PATH = Path(__file__).resolve().parent / "Devanshu_Gupta_Dummy_Offer_Letter.pdf"


def main() -> int:
    try:
        content = PDF_PATH.read_bytes()
    except OSError as exc:
        print(f"Could not read {PDF_PATH}: {exc}", file=sys.stderr)
        return 1

    result = ingest_documents([(PDF_PATH.name, content)])
    print(f"{PDF_PATH.name} | {len(result.chunks)} chunks")

    for number, chunk in enumerate(result.chunks, start=1):
        location = chunk.source.filename
        if chunk.source.page_number is not None:
            location += f", page {chunk.source.page_number}"
        print(f"\n--- Chunk {number} | {location} | {len(chunk.text)} characters ---")
        print(chunk.text)

    for issue in result.issues:
        print(f"{issue.level}: {issue.filename}: {issue.message}", file=sys.stderr)

    return int(any(issue.level == "error" for issue in result.issues))


if __name__ == "__main__":
    raise SystemExit(main())
