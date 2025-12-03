# Local RAG

This repository contains a **fully local Retrieval‑Augmented Generation (RAG) pipeline** built with open‑source components and evaluated using **RAGAS**.

## Components
- **PostgreSQL + pgvector** – vector database
- **Sentence‑Transformers** – embedding service
- **llama.cpp** – LLM inference
- **Cross‑encoder** – reranker
- **Docling‑serve** – document parsing

## Quick start
```bash
# Start PostgreSQL (with pgvector)
docker-compose up -d

# Install Python dependencies
python -m venv .venv && source .venv/bin/activate
pip install -e .

# Index documents (example)
rag-cli index path/to/docs

# Query the pipeline
rag-cli query "What is RAG?"
```

## Evaluation
Run the RAGAS evaluation script:
```bash
python run_ragas.py
```

The script will generate `ragas_report.md` with metrics such as faithfulness, answer relevance, and context relevance.
