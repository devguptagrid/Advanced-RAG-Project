# OmniSearch AI

OmniSearch AI is a local research and learning project for advanced retrieval-augmented generation (RAG). It uses Python for document processing, retrieval, and answer generation, with a Streamlit interface planned for exploring the pipeline.

## What we’re building

The finished prototype will let you upload documents, build indexes, choose a retrieval method, and ask questions. Each answer will show source citations, retrieved evidence, and a trace of the retrieval steps.

## Current phase

The Python package supports batch ingestion of UTF-8 text files, PDFs, PNGs, and JPEGs. Each chunk retains its filename and, for PDFs, its page number.

## Local setup

From the project directory, run these commands on macOS or Linux with Python 3.11 or newer.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

The editable install picks up changes under `src/` as you work. The `dev` extra installs pytest.

OCR uses PyMuPDF with Tesseract language data. On macOS with Homebrew, `brew install tesseract` supplies the English data. If PyMuPDF cannot find it, copy `.env.example` to `.env` and set `OMNISEARCH_TESSDATA_DIR` to the directory containing `eng.traineddata`.

## Try document ingestion

Set `PDF_PATH` near the top of `inspect_ingestion.py` to the file you want to inspect. The script accepts any of the supported formats. Run it from the project directory.

```sh
.venv/bin/python inspect_ingestion.py
```

The script prints each chunk's text, filename, and PDF page number when available.

- A PDF page with selectable text uses its existing text layer. A page with images and no selectable text uses OCR. Standalone PNGs and JPEGs also use OCR.
- A PDF table with visible grid lines and selectable text can produce extra chunks labeled by column, such as `Service: API | Port: 8080`. Scanned tables go through OCR as page text.

The default splitter uses recursive character splitting with an 800-character limit per chunk. To try fixed-word windows, add these imports to the script and use the configured splitter in its ingestion call.

```python
from functools import partial

from omnisearch.ingestion.chunking import chunk_text

splitter = partial(chunk_text, chunk_size=200, overlap=40)
result = ingest_documents([(PDF_PATH.name, content)], splitter=splitter)
```

## Run the tests

```sh
.venv/bin/python -m pytest -q
```

The tests cover source references, configuration, text extraction, OCR routing, table rows, chunk boundaries, and how batch ingestion handles duplicate or unreadable files.
