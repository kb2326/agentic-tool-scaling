# Designing a Scalable Agentic Tool-Use System

**Scenario:** an agent that can act across a 50-endpoint PayPal API collection today, and 500+ endpoints across many services tomorrow, plus a RAG knowledge-base tool and a system-introspection tool — without the accuracy collapse that comes from binding hundreds of tool schemas into a single LLM call.

---

## 1. The core problem, stated precisely

Binding tools to an LLM call is not free. Every tool schema (name, description, parameters) consumes context, and every additional tool is another candidate the model must discriminate against at decision time. Past roughly a few dozen tools, three failure modes show up reliably:

1. **Wrong tool selection** — semantically similar tools (`create_invoice` vs `send_invoice` vs `send_payment`) get confused.
2. **Parameter hallucination** — the model invents or misplaces arguments because it's tracking too many schemas at once.
3. **Silent non-completion** — the model gives up, asks an unnecessary clarifying question, or picks the "closest enough" tool rather than the right one.

The fix is not a bigger context window or a better prompt. It's an architecture where **the LLM never sees more than a handful of tools in any single decision**, no matter how large the underlying catalog grows. Everything below is in service of that one invariant.

---

## 2. Architecture at a glance

```mermaid
flowchart TD
    U[User message] --> ORCH[Orchestrator<br/>LangGraph supervisor]
    ORCH --> CLS[Coarse domain classifier<br/>cheap, fast, no tool schemas]
    CLS -->|"payments / invoicing / disputes / reports / docs / meta"| RET

    subgraph Router["Tool Router (retrieval, not reasoning)"]
        RET[Semantic retrieval over<br/>tool-card vector index]
        RET --> TOPK["Top-K candidate tools<br/>(K ≈ 6-10)"]
    end

    TOPK --> SUB[Domain sub-agent<br/>ReAct loop, only K tools bound]
    SUB --> VAL[Schema validation<br/>Pydantic]
    VAL -->|valid| EXEC[Tool executor]
    VAL -->|invalid| SUB

    EXEC --> API[(50→500+ REST APIs)]
    EXEC --> RAG[RAG tool]
    EXEC --> SEARCH[System Search tool]

    EXEC --> STATE[(LangGraph state<br/>+ checkpointer)]
    STATE --> SUB
    SUB --> ORCH
    ORCH --> RESP[Response / clarifying question]

    RAG --> KB[(Knowledge base<br/>vector store)]
    SEARCH --> STATE
    SEARCH --> REG[(Tool registry / catalog metadata)]
```

Two things to notice: the **Router** box is deliberately *not* an LLM call — it's an embedding lookup. And the **RAG tool** and **System Search tool** sit in the diagram exactly where any other API tool sits. They are not special-cased; they're rows in the same tool registry, described in the same tool-card format, retrieved by the same mechanism. That uniformity is what keeps the design simple as it scales.

---

## 3. Agent structure: hierarchical, not monolithic

A single agent with 500 tools bound is the failure mode, so the structure is a **supervisor + domain sub-agents** pattern (LangGraph's supervisor/sub-graph model):

- **Orchestrator** — owns the conversation, decides which domain the request belongs to (or that it spans several, e.g. "cancel the invoice and tell me why the dispute team hasn't responded" → Invoicing + Disputes), and dispatches to sub-agents. It never sees tool schemas at all — only domain labels.
- **Domain sub-agents** — one per service area (Invoicing, Payments, Disputes, Reporting, and eventually other services as the catalog grows to 500+: Shipping, Subscriptions, Payouts...). Each sub-agent runs a normal ReAct loop but only ever has the router's top-K tools for *that turn* bound to it — typically 6-10, regardless of how many tools exist in its domain or the system as a whole.
- **Compound requests** are handled by the orchestrator invoking multiple sub-agents in sequence (or parallel, where independent) and composing their results, rather than by asking one agent to reason over the union of both tool sets.

This is why "50 → 500 APIs" doesn't change the shape of the graph — it only adds more domains and more tool cards to the registry. The number of *nodes* in the graph grows slowly (roughly one sub-agent per service); the number of tools bound to any single LLM call stays flat.

---

## 4. Tool selection & routing: retrieval, not enumeration

This is the crux of the design. Instead of "which of my N tools should I call?" being a reasoning problem for the main LLM, it's a **two-stage retrieval problem** solved mostly outside the LLM:

**Tool cards.** Every tool — REST endpoint, the RAG tool, the system search tool — is described by a structured card, not just an OpenAPI fragment:

```json
{
  "name": "create_invoice",
  "category": "invoicing",
  "description": "Create a draft PayPal invoice for a specific recipient and amount.",
  "example_utterances": [
    "send an invoice for $50 to jane@example.com",
    "bill customer_123 for last month's consulting",
    "create a draft invoice"
  ],
  "parameters": {"recipient_email": "string", "amount": "number", "currency": "string", "memo": "string?"},
  "side_effect": "write",
  "requires_confirmation": false
}
```

The `example_utterances` field matters more than the API description — it's what gets embedded and matched against, because users describe intent, not endpoints. Good retrieval quality at 500+ tools is a **tool-card content problem** as much as an algorithm problem.

**Stage 1 — coarse classification.** A cheap classification step (small model or even a fine-tuned/DSPy-optimized classifier) maps the user's message to one or two domains. This narrows 500 tools to the ~30-80 tools belonging to that domain before any expensive similarity search runs.

**Stage 2 — semantic retrieval.** Within the selected domain(s), embed the user message and retrieve the top-K most similar tool cards from a vector index (LlamaIndex or a raw pgvector/Weaviate index — see §9). K is fixed (say 8) regardless of catalog size; only the *recall quality* of retrieval needs to hold up as the domain grows, not the count bound to the LLM.

**Only then** does an LLM see tool schemas — the sub-agent's ReAct call gets exactly those K tool definitions bound. This is the mechanism the prototype in `/prototype` demonstrates directly: it builds a tool index over ~18 mock tools and shows that a query surfaces a top-8 candidate set independent of how many tools are in the full registry.

Why not just always retrieve top-K globally and skip domain classification? Because at 500+ tools, near-duplicate intents across domains (e.g. "send" appears in payments, invoicing, and payouts) make single-stage retrieval noisier. Two cheap stages beat one expensive one.

---

## 5. State management

State has to survive across turns, across sub-agent handoffs, and across genuinely long-running operations (a dispute isn't resolved in one HTTP call). LangGraph's checkpointed state graph is used for all of it:

- **Conversation state** — message history, currently active domain(s), the user's authenticated PayPal (and other service) session/OAuth context.
- **Working memory / slot filling** — partially specified requests ("send an invoice" → agent still needs recipient + amount) live as structured slots in state, not re-derived from raw chat history each turn.
- **Multi-step plan state** — for compound or sequential requests (look up the invoice → confirm it's unpaid → send a reminder), the plan and its progress are explicit state fields, so a failure at step 2 doesn't lose step 1's result.
- **Durable checkpointing** — state is persisted (Postgres/Redis-backed checkpointer) keyed by thread/conversation id. This is what makes the **System Search tool**'s "what's the status of my last request?" answerable: it's a query against this same checkpoint/state store, not a separate logging bolt-on.
- **Short-term vs long-term memory** — per-conversation state is short-term; anything that should persist across sessions (saved recipients, preferences) is written out to a small key-value/profile store rather than kept in graph state indefinitely.

---

## 6. The RAG tool and the System Search tool

Both are modeled as ordinary entries in the tool registry — this is the deliberate design choice, not an afterthought:

- **RAG Pipeline Tool** wraps a full retrieve→synthesize chain (LlamaIndex query engine over product docs/guides) behind a single tool interface: `query_knowledge_base(question) -> answer`. However large the knowledge base gets, it contributes exactly **one** tool card to the router — its internal retrieval complexity is invisible to the tool-selection layer. This is the same "hide complexity behind a narrow interface" principle applied recursively.
- **System Search Tool** introspects the system itself: `search_capabilities(query)` (queries the same tool-card vector index used for routing — "what tools exist for managing invoices?" is literally a retrieval call against the registry) and `get_request_status(request_id / "last")` (queries the LangGraph checkpoint store). It's the one tool that's allowed to read the router's and the state store's internals; everything else only reads its own domain.

Treating these as regular tools (rather than special-casing them in the orchestrator) means the same routing, validation, and error-handling machinery applies to them for free.

---

## 7. Scalability: from 50 to 500+ tools

What has to change as the catalog grows, and what doesn't:

| | 50 tools (PayPal only) | 500+ tools (many services) |
|---|---|---|
| Tools bound per LLM call | ~6-10 | ~6-10 (unchanged) |
| Domain classification | Optional — could route on category tags alone | Required — coarse stage becomes load-bearing |
| Tool catalog storage | In-process list is fine | Vector index (pgvector/Weaviate), sharded by domain namespace |
| Sub-agents | A handful (Invoicing, Payments, Disputes, Reports) | One per service, added by config, not by redeploying the orchestrator |
| Onboarding a new API | Hand-write a few tool cards | **Ingestion pipeline**: parse OpenAPI/Postman spec → auto-draft tool cards (name, params, description) → human/LLM-assisted authoring of `example_utterances` → embed → register. This is the actual scaling lever. |
| LLM cost/latency per turn | Low | **Still low** — this is the whole point. Cost scales with conversation volume, not catalog size, because context per call is capped at K tool schemas regardless of N. |
| Retrieval quality risk | Low | Needs an eval set (recall@K on a labeled utterance→tool set) tracked over time as tools are added, to catch drift before it becomes user-visible |

The key claim being made here: **without this architecture, accuracy degrades as O(N) in tool count. With it, accuracy is governed by retrieval recall@K, which is a property you can measure and tune independently of N.** That's the difference between "hope the model handles 500 tools" and "engineer the K=8 subset to be right 99% of the time."

---

## 8. Error handling & guardrails

Errors are handled at the layer where they're cheapest to catch, not surfaced all the way to the user:

1. **Low-confidence retrieval** — if the top-K similarity scores are all low (no tool clearly matches), the router doesn't force a pick. It routes to a clarifying question or to the System Search tool ("closest tools I found were X, Y — did you mean one of these?") instead of letting the LLM guess.
2. **Parameter validation** — every tool call's arguments are validated against the tool card's parameter schema (Pydantic) *before* dispatch. A missing required field or wrong type is bounced back to the sub-agent as a structured error to self-correct, not sent to the live API.
3. **Irreversible actions require confirmation** — tool cards carry a `requires_confirmation` flag (payments, cancellations). LangGraph's `interrupt` mechanism pauses the graph for explicit user confirmation before those tools execute. This is a state-management feature doing double duty as an error-handling/safety feature.
4. **Downstream API failures** — transient errors (5xx, timeouts) get bounded retry with backoff at the tool-executor layer; permanent errors (4xx, auth failure) are translated into a human-readable message plus, where relevant, a suggested next step, rather than a raw stack trace or silent failure.
5. **Circuit breaking per service** — if one downstream service (say, Disputes) is degraded, its sub-agent can be temporarily marked unavailable without affecting Payments or Invoicing — a direct benefit of the domain-partitioned structure.
6. **Observability** — every routing decision (which domain, which candidates, which score) and every tool call is traced (LangSmith). This matters specifically because retrieval-based routing fails *silently* if you're not watching recall — tracing is what turns "the agent seemed confused" into "domain classifier misrouted 12% of disputes queries to payments last week."

---

## 9. Framework choice & trade-offs

**Primary choice: LangGraph** for orchestration, sub-agent graph structure, and state/checkpointing. **LlamaIndex** for the tool-card vector index and the RAG tool specifically. **LangSmith** for tracing across both. DSPy is used narrowly, as an optional optimizer for the coarse domain classifier — not as the orchestration layer.

| Framework | Where it's used here | Why / why not as the primary orchestrator |
|---|---|---|
| **LangGraph** | Orchestrator + sub-agent graph, state, checkpointing, human-in-the-loop interrupts | Chosen because this design is fundamentally a *stateful graph with conditional routing and durable execution* — that's exactly LangGraph's abstraction, not a bolt-on. Explicit state schema and checkpointer beat implicit agent memory when you need "what's the status of my last request" to be answerable and multi-step plans to survive a crash. |
| **LangChain (plain agents)** | Not used as orchestrator | Its higher-level `AgentExecutor`-style loop is fine for a single ReAct agent with a fixed, small tool set, but it doesn't natively model *hierarchical* multi-agent graphs or durable, inspectable state — which is the whole point here. (LangChain's tool/retriever abstractions are still usable as building blocks inside LangGraph nodes.) |
| **LlamaIndex** | Tool-card index + RAG pipeline tool | Purpose-built for retrieval and ingestion pipelines (chunking, indexing, query engines) — better fit for "index 500 tool cards and a product-docs KB" than hand-rolling embedding storage, and better fit than LangGraph for that specific job. |
| **CrewAI** | Not used | Role-based "crew" abstraction is elegant for a small, fixed team of collaborating agents with loosely defined handoffs, but offers less control over explicit state/checkpointing and conditional graph routing than LangGraph — a worse fit when the number of domains is large and growing and state durability matters. |
| **DSPy** | Optional: compiling/optimizing the coarse domain classifier prompt | DSPy's strength is programmatically optimizing a narrow, well-specified prediction task against labeled examples — a good fit for "classify utterance → domain," a poor fit for "orchestrate a multi-agent stateful workflow," which isn't its problem domain. |
| **Custom/from-scratch** | Rejected as primary | Everything above is solving already-solved problems (graph execution, checkpointing, retrieval indexing). Building those from scratch would spend the project's time budget on infrastructure instead of on the actual hard problem — retrieval quality and domain decomposition. The one piece that *is* somewhat custom here is the tool-card schema and the two-stage routing logic itself, because that's the project-specific design decision, not generic infrastructure. |

The general trade-off being made: pick frameworks that are opinionated about the parts of the problem that are genuinely generic (graph execution, vector retrieval, tracing), and keep the parts that are actually specific to this problem (tool-card design, two-stage routing, domain decomposition) as thin, explicit, own code sitting on top — rather than fighting a framework's abstraction for the parts it wasn't built for, or reinventing the parts it already does well.

---

## 10. Worked example

> *"Send an invoice for $50 to jane@example.com"*

1. Orchestrator → coarse classifier → **Invoicing** domain.
2. Router retrieves top-8 tool cards within Invoicing: `create_invoice`, `send_invoice`, `get_invoice_status`, `cancel_invoice`, `list_invoices`, ... (candidates like `send_payment` from the Payments domain never enter this call at all).
3. Invoicing sub-agent, with only those 8 tools bound, resolves this to a two-step plan: `create_invoice(recipient_email="jane@example.com", amount=50, currency="USD")` → `send_invoice(invoice_id=<result>)`.
4. Parameters validate cleanly (all required fields present, types match) → tools execute → state records both calls and their results under this conversation's thread.
5. Orchestrator responds with confirmation.

> *"What was my total sales volume last month?"*

Routes to **Reports** domain instead; retrieves `get_sales_report`/`get_transaction_report`-style tools; no overlap with the Invoicing tools above was ever loaded into context.

> *"Is there a dispute open from user_123?"*

Routes to **Disputes**; retrieves `list_disputes`/`get_dispute_details`; if the retrieval score is borderline (e.g. "user_123" doesn't map cleanly to a customer id field), the sub-agent asks one clarifying question rather than guessing a parameter.

> *"What tools are available for managing invoices?"*

This one routes to the **System Search** tool, which queries the *same* tool-card index directly and returns the Invoicing tool set as an answer, rather than trying to execute any of them.

Scaling this from 50 to 500 APIs changes step 2's search space (more domains, more cards per domain) but not the shape of steps 1, 3, 4, or 5 — which is the property this whole design optimizes for.

---

## 11. Prototype

`/prototype` in this repo contains a runnable, minimal version of §4's routing mechanism: ~18 mock tool cards (PayPal-style, across Invoicing/Payments/Disputes/Reports, plus RAG and system-search entries), a TF-IDF-based two-stage router (category classification + top-K retrieval — swappable for real embeddings/a vector DB in production, kept dependency-light here so it runs offline in seconds), and a CLI (`demo.py`) that shows, for a typed request, which top-K tools get surfaced regardless of total catalog size. See `prototype/README.md` for usage.
