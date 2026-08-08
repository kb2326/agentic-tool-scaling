# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository state

This repo is a take-home submission: a design report plus a small runnable prototype for a scalable agentic tool-use system (operate over 100s–1000s of tools/APIs without the accuracy degradation LLMs exhibit when too many tools are bound to a single call).

- `docs/DESIGN.md` — the design report: agent structure, tool selection & routing, state management, scalability, error handling, framework choice/trade-offs (LangGraph + LlamaIndex + LangSmith, with DSPy used narrowly), and a worked PayPal 50→500 API example. This is the primary deliverable.
- `prototype/` — a minimal, runnable proof of the routing mechanism (two-stage: coarse category classification, then top-K semantic retrieval), independent of Python framework choice discussed in the report.
- The original assignment brief and job description (`Datazoic Programming Task.md`, `Job Description_AI_Engineer_2025.md`) are kept locally for reference but gitignored — not published in this public repo.

## Working in this repo

- Build/run: no build step. `cd prototype && pip install -r requirements.txt && python demo.py "<query>"`. No test suite yet — the demo script itself is the correctness check (it's asserted against the four example utterances from the task brief).
- Set `ANTHROPIC_API_KEY` to also exercise a real Claude tool-use call restricted to the router's narrowed candidate set (`prototype/demo.py`), rather than only printing the retrieval ranking.
- `prototype/tool_router.py` uses TF-IDF/cosine similarity, not real embeddings — deliberately, so the demo runs offline with no API key or model download. Swap in real embeddings + a vector store (pgvector/Weaviate) for production; the router's public interface (`retrieve(query) -> [(tool, score), ...]`) is designed not to change.
- When extending the design doc or prototype, keep the invariant from `docs/DESIGN.md` §2 intact: the number of tool schemas bound to any single LLM call should stay flat (≈K) regardless of total catalog size.
