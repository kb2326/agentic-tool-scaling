# Prototype: two-stage tool router

A minimal, runnable proof of the routing mechanism described in `docs/DESIGN.md`
(sections 4 and 11): however large the tool catalog gets, only a small,
retrieved subset of tool schemas ever reaches an LLM call.

## What's here

- `mock_tools.json` — 18 mock tool cards (PayPal-style: invoicing, payments,
  disputes, reports) plus a RAG tool (`query_knowledge_base`) and system-search
  tools (`search_capabilities`, `get_request_status`), all modeled the same way.
- `tool_router.py` — the two-stage router: coarse category classification, then
  top-K semantic retrieval within those categories. Uses TF-IDF + cosine
  similarity so it runs offline with no API key or model download — swap in
  real embeddings and a vector DB (pgvector/Weaviate) for production; the
  router's interface (`retrieve(query) -> [(tool, score), ...]`) doesn't change.
- `demo.py` — CLI that shows the routing decision for a typed request, and,
  if `ANTHROPIC_API_KEY` is set, makes a real Claude tool-use call restricted
  to the narrowed candidate set so you can see an actual LLM pick a tool from
  the top-K rather than from the full catalog.

## Run it

```bash
pip install -r requirements.txt
python demo.py
```

Then try, e.g.:

```
> send an invoice for $50 to jane@example.com
> what was my total sales volume last month
> is there a dispute open from user_123
> what tools are available for managing invoices
```

Or pass a query directly: `python demo.py "send an invoice for $50 to jane@example.com"`

Set `ANTHROPIC_API_KEY` first (`export ANTHROPIC_API_KEY=...` / `$env:ANTHROPIC_API_KEY = "..."`)
to also see Claude's actual tool selection from the narrowed set.

## What to notice

The printed "Full catalog size" line stays constant no matter how many tools
are in `mock_tools.json`. The point of the design is that this file could have
18 entries or 1800 — the number of tools that ever reach an LLM call (the
"Stage 2" line) doesn't grow with it.
