# RAG Based System

A local, privacy-friendly **Retrieval-Augmented Generation (RAG)** pipeline built in Python. It ingests documents, indexes them using both dense (vector) and sparse (BM25) retrieval, re-ranks candidates with a cross-encoder, and generates grounded answers using a locally-hosted LLM via [Ollama](https://ollama.com/).

Everything runs on your own machine — embeddings, vector storage, re-ranking, and generation — with no calls to external/cloud LLM APIs.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Project Status](#project-status)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

This project implements a hybrid RAG pipeline with the following high-level flow:

1. **Ingestion** – Load a source document (e.g. a PDF) and split it into chunks.
2. **Embedding** – Generate dense embeddings for each chunk using an Ollama embedding model.
3. **Indexing** – Store chunk embeddings in a **Qdrant** vector database (dense retrieval) and build a **BM25** index (sparse/keyword retrieval).
4. **Retrieval** – Given a query, pull candidates from both the dense and sparse indexes.
5. **Re-ranking** – Score and re-order the candidate pool with a cross-encoder model for higher-precision relevance.
6. **Generation** – Feed the top re-ranked chunks into a local LLM (via Ollama) to produce a grounded, context-aware answer.

## Architecture

```
                 ┌──────────────────┐
                 │   Source Doc     │
                 │   (e.g. PDF)     │
                 └────────┬─────────┘
                          │
                    DocumentLoader
                          │
                        Chunker
                          │
                     ┌────┴─────┐
                     │Embeddings│  (Ollama: nomic-embed-text)
                     └────┬─────┘
              ┌───────────┴───────────┐
              │                       │
        DenseStore               SparseIndexer
        (Qdrant)                  (BM25)
              │                       │
              └───────────┬───────────┘
                          │
                      Retriever
                  (candidate pooling)
                          │
                       Ranking
                (Cross-Encoder re-rank)
                          │
                      Generator
                (Ollama LLM, e.g. llama3.1:8b)
                          │
                     Final Answer
```

## Tech Stack

| Component            | Technology                                             |
|-----------------------|--------------------------------------------------------|
| Embeddings            | [Ollama](https://ollama.com/) (`nomic-embed-text`)      |
| Dense vector store     | [Qdrant](https://qdrant.tech/)                          |
| Sparse retrieval       | BM25 (`rank-bm25`)                                      |
| Re-ranking             | Cross-Encoder (`BAAI/bge-reranker-base` via `sentence-transformers`) |
| Answer generation      | Ollama LLM (`llama3.1:8b`)                              |
| Framework glue         | LangChain (`langchain-core`, `langchain-community`, `langchain-huggingface`) |
| Language               | Python ≥ 3.14                                           |
| Dependency management  | [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`) |

## Project Structure

```
RAG_BASED_SYSTEM/
├── Ingestion/
│   ├── documentLoader.py        # Loads raw source files (e.g. PDFs)
│   ├── chunker.py                # Splits loaded documents into chunks
│   └── embeddings/
│       ├── embeddings.py         # Wraps the Ollama embedding model
│       ├── dense_store.py        # Qdrant-backed dense vector store
│       └── sparse_indexer.py     # BM25-backed sparse index
├── RetrievalAndGeneration/
│   ├── retriever.py              # Combines dense + sparse candidate retrieval
│   ├── ranking.py                # Cross-encoder re-ranking of candidates
│   └── generator.py              # Generates answers via an Ollama LLM
├── models/                       # Local model assets
├── main.py                       # Entry point / example pipeline run
├── pyproject.toml                # Project metadata & dependencies
└── uv.lock                       # Locked dependency versions
```

## Prerequisites

Before running the project, make sure you have:

1. **Python 3.14+**
2. **[uv](https://docs.astral.sh/uv/getting-started/installation/)** installed for dependency management
3. **[Ollama](https://ollama.com/download)** installed and running locally, with the required models pulled:
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.1:8b
   ```
4. **[Qdrant](https://qdrant.tech/documentation/quick-start/)** running locally (e.g. via Docker):
   ```bash
   docker run -p 6333:6333 qdrant/qdrant
   ```

## Installation

```bash
# Clone the repository
git clone https://github.com/Darkshadow9799/RAG_BASED_SYSTEM.git
cd RAG_BASED_SYSTEM

# Install dependencies with uv
uv sync
```

## Usage

The pipeline is currently driven through `main.py`, which wires together ingestion, retrieval, and generation.

```bash
uv run main.py
```

At a high level, `main.py`:

- Initializes an `Embeddings` client pointed at a local Ollama instance (`http://localhost:11434`, model `nomic-embed-text`).
- Sets up a `SparseIndexer` (BM25) backed by a local index file.
- Sets up a `DenseStore` backed by a local Qdrant instance (`http://localhost:6333`).
- Builds a `Retriever` that pools candidates from both stores and re-ranks them using `Ranking` (`BAAI/bge-reranker-base`).
- Builds a `Generator` that calls a local Ollama model (`llama3.1:8b`) to produce the final answer from retrieved chunks.

> **Note:** As shipped, `main.py` contains a sample/demo flow (hardcoded file path and query) intended to illustrate how the pieces fit together rather than a finished CLI. You'll want to adapt the `ingester()` function's document path and query, and re-enable the ingestion steps (loading, chunking, embedding, and upserting into the stores) for your own documents.

## Configuration

Key parameters are currently set directly in code and can be adjusted as needed:

| Setting                  | Where              | Default                          |
|----------------------------|--------------------|-----------------------------------|
| Ollama host                | `Embeddings`, `Generator` | `http://localhost:11434`   |
| Embedding model             | `Embeddings`        | `nomic-embed-text`                |
| Generation model             | `Generator`          | `llama3.1:8b`                     |
| Qdrant URL                  | `DenseStore`         | `http://localhost:6333`           |
| Embedding dimension          | `DenseStore`         | `768`                              |
| BM25 index path              | `SparseIndexer`      | `./data/bm25_index.pkl`           |
| Re-ranker model               | `Ranking`             | `BAAI/bge-reranker-base`          |
| Candidate pool size            | `Retriever`           | `20`                                |
| Minimum similarity score        | `Retriever`           | `-1.0`                              |

## Project Status

This project is under active/early development. Parts of the ingestion flow in `main.py` are present but commented out, and configuration values are currently hardcoded rather than exposed via a config file or CLI arguments. Contributions to formalize this (config files, CLI, tests) are welcome.

## Contributing

Contributions are welcome:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes
4. Push to your branch and open a Pull Request

## License

No license has been specified for this repository yet. Until a license is added, all rights are reserved by the repository owner — check with [@Darkshadow9799](https://github.com/Darkshadow9799) before reuse.