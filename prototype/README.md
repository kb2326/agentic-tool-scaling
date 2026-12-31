# Prototype: Agentic Tool Scaling System

A complete, runnable proof of the routing and ingestion mechanisms described in `docs/DESIGN.md`. This prototype demonstrates how to solve LLM context degradation when scaling from 50 to 500+ tools.

## What's Here

- `mock_tools.json` — 18 mock tool cards (PayPal-style: invoicing, payments, disputes, reports) plus a RAG tool (`query_knowledge_base`) and system-search tools (`search_capabilities`, `get_request_status`), all modeled the same way.
- `tool_router.py` — The baseline two-stage router using TF-IDF + cosine similarity (runs offline with zero dependencies).
- `semantic_router.py` — **[Advanced]** A production-grade semantic router using Dense Embeddings (`sentence-transformers` & `all-MiniLM-L6-v2`). This solves the "paraphrase problem" (e.g. matching "scrap that bill" to `cancel_invoice`).
- `ingest_openapi.py` — **[Advanced]** An automated pipeline that parses raw OpenAPI JSON files and generates semantic Tool Cards, proving how the system scales to hundreds of APIs automatically.
- `evaluate.py` — An evaluation script that measures `Recall@K` at different catalog sizes. The keyword router drops from 57.9% with 18 tools to 44.7% with 1,000. See [Measured results](../README.md#measured-results).
- `demo.py` — CLI that shows the routing decision. If `ANTHROPIC_API_KEY` is set, it executes a real Claude tool-use call restricted to the narrowed candidate set.

## Running the Advanced Prototype

First, install the required dependencies (including local embedding models):
```bash
pip install -r requirements.txt
pip install sentence-transformers scikit-learn
```

### 1. Test the Semantic Router
Shows which tools the dense-embedding router retrieves for a paraphrased request. This router has not been scored yet:
```bash
python core/semantic_router.py
```

### 2. Test the API Ingestion Pipeline
Demonstrates how 500+ technical APIs are automatically converted into searchable "Tool Cards":
```bash
python scripts/ingest_openapi.py
```

### 3. Run the LLM Demo (Optional)
```bash
python scripts/demo.py "send an invoice for $50 to jane@example.com"
```
*(Set `ANTHROPIC_API_KEY` to see Claude's actual tool selection from the narrowed set)*

## The Core Concept
Notice that regardless of how many tools are ingested or synthesized, the LLM Context Window only ever receives the Top-K (e.g., 5-8) matching schemas. This keeps the prompt the same size as the catalog grows. It does not stop the LLM from choosing a wrong tool or filling in a wrong parameter.
