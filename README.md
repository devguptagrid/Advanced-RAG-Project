# OmniSearch AI

OmniSearch AI is a local research and learning project for advanced retrieval-augmented generation (RAG). It uses Python for document processing, retrieval, and answer generation, with a Streamlit interface planned for exploring the pipeline.

## What we’re building

The finished prototype will let you upload documents, build indexes, choose a retrieval method, and ask questions. Each answer will show source citations, retrieved evidence, and a trace of the retrieval steps.

## Current phase

Phase 1 provides the Python package, local configuration, and data types shared by ingestion, retrieval, and answer generation. The next phase adds text and PDF ingestion.

## Local setup

From the project directory, run these commands on macOS or Linux with Python 3.11 or newer.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

The editable install picks up changes under `src/` as you work. The `dev` extra installs pytest. If you need a local configuration override later, copy `.env.example` to `.env` and fill in the setting you need.

## Run the tests

```sh
.venv/bin/python -m pytest -q
```

The Phase 1 tests check that chunks retain their source information, search hits point back to those chunks, trace events describe what ran, and local configuration follows the expected precedence rules.
