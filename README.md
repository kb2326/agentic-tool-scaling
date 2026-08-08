# Scalable Agentic Tool-Use System

Design for an agent that can act across hundreds to thousands of tools/APIs —
concretely, a 50-endpoint PayPal-style API collection scaling to 500+ endpoints
across many services — without the accuracy degradation that comes from
binding hundreds of tool schemas into a single LLM call. Also covers two
required first-class tools: a RAG pipeline tool over a knowledge base, and a
system-search tool for introspecting the system's own capabilities and request
status.

**Start here: [`docs/DESIGN.md`](docs/DESIGN.md)** — the full report covering
agent structure, tool selection & routing, state management, scalability, and
error handling, plus the framework choice and trade-offs.

## Repo layout

```
docs/
  DESIGN.md          <- the design report (main deliverable)
prototype/
  mock_tools.json    <- 18 mock tool cards (PayPal-style + RAG + system-search)
  tool_router.py     <- two-stage router: category classification + top-K retrieval
  demo.py            <- CLI demo of the routing mechanism
  README.md          <- how to run it
```

## Prototype

A minimal, runnable proof of the routing mechanism from the design (section 4):
regardless of how large the tool catalog gets, only a small, retrieved subset
of tools ever reaches an LLM call.

```bash
cd prototype
pip install -r requirements.txt
python demo.py "send an invoice for $50 to jane@example.com"
```

See [`prototype/README.md`](prototype/README.md) for details, including how to
enable a real Claude tool-use call against the narrowed candidate set.
