# OmniSearch AI

OmniSearch AI is a local research and learning project for advanced retrieval-augmented generation (RAG). It uses Python for document processing, retrieval, and answer generation, with a Streamlit interface planned for exploring the pipeline.

## What we’re building

The finished prototype will let you upload documents, build indexes, choose a retrieval method, and ask questions. Each answer will show source citations, retrieved evidence, and a trace of the retrieval steps.

## Current phase

The Python package now supports batch ingestion of UTF-8 text files and PDFs with a text layer. Each chunk retains its filename and, for PDFs, its page number. Scanned pages will be handled in the OCR phase.

## Local setup

From the project directory, run these commands on macOS or Linux with Python 3.11 or newer.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

The editable install picks up changes under `src/` as you work. The `dev` extra installs pytest. If you need a local configuration override later, copy `.env.example` to `.env` and fill in the setting you need.

## Try document ingestion

From the project directory, replace `report.pdf` and `notes.txt` with paths to one or more local files.

```sh
.venv/bin/python - report.pdf notes.txt <<'PY'
import sys
from pathlib import Path

from omnisearch.ingestion.service import ingest_documents

paths = map(Path, sys.argv[1:])
uploads = ((path.name, path.read_bytes()) for path in paths)
result = ingest_documents(uploads)

for chunk in result.chunks:
    source = chunk.source
    location = source.filename
    if source.page_number is not None:
        location += f", page {source.page_number}"
    print(f"[{location}] {chunk.text}\n")

for issue in result.issues:
    print(f"{issue.level}: {issue.filename}: {issue.message}", file=sys.stderr)
PY
```

The default splitter uses recursive character splitting with an 800-character limit per chunk. To try fixed-word windows, add these imports and replace the `result` assignment in the example.

```python
from functools import partial

from omnisearch.ingestion.chunking import chunk_text

splitter = partial(chunk_text, chunk_size=200, overlap=40)
result = ingest_documents(uploads, splitter=splitter)
```

## Run the tests

```sh
.venv/bin/python -m pytest -q
```

The tests cover source references, ranked results, configuration, text extraction, chunk boundaries, and how batch ingestion handles duplicate or unreadable files.
