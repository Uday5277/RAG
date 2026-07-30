# Local PDF RAG Pipeline

A local, command-line Retrieval-Augmented Generation (RAG) application that answers questions about one selected PDF at a time. It uses Chroma for vector storage, Ollama for both embeddings and answer generation, and FlashRank to rerank retrieved chunks.

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/) running locally
- The local Ollama models used by the app:

```powershell
ollama pull llama3
ollama pull nomic-embed-text
```

## Setup

From the repository root, create and activate a virtual environment, then install the Python dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Add any PDFs you want to query to `data/documents/`. PDFs are ignored by Git, so personal documents are not accidentally committed.

## Run

```powershell
python -m src.app
```

At startup, select one PDF from the numbered list. Each filename has its own generated collection in `data/vector_store/`; only the selected PDF is loaded and queried. The first selection creates embeddings for that PDF. Selecting the same unchanged file later reuses its stored embeddings. Editing a file rebuilds only that file's collection.

Ask questions at the prompt and enter `exit` to quit.

## Project layout

```text
src/
  app.py        Command-line entry point
  loader.py     PDF loading, chunking, and source fingerprinting
  database.py   Chroma storage, Ollama embeddings, and FlashRank reranking
  generator.py  Ollama answer and follow-up-query generation
data/documents/ Source PDFs
data/models/    FlashRank model assets
data/vector_store/ Generated Chroma data (ignored)
```

## Notes

- The application requires the local Ollama service while it is running.
- Embeddings use `nomic-embed-text`, so no Hugging Face download is required at startup.
- Existing collections built with the former Hugging Face embedding model are rebuilt automatically when that PDF is selected, avoiding incompatible vector dimensions.
- PDFs that were already committed before the ignore rule remain tracked by Git. Removing them from the repository requires a separate deliberate Git change.
