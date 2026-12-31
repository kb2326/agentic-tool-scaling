# Designing a Scalable Agentic Tool-Use System

**Scenario:** Design an agent capable of scaling from 50 (e.g., PayPal APIs) to 500+ endpoints across multiple services, integrating a RAG Knowledge Base and a System Search tool—without suffering from context window degradation or hallucination.

> [!IMPORTANT]  
> **The Core Problem:** Binding 100+ tool schemas to a single LLM prompt causes severe discriminative confusion, parameter hallucination, and unacceptable latency/cost ($O(N)$ scaling).  
> **The Solution:** We must enforce a **Constant-Context Invariant**, where the LLM only ever receives a small, highly relevant subset of tools ($K \approx 5-10$) regardless of the total catalog size ($N$).

---

## 1. Agent Structure

To scale gracefully, we abandon the monolithic single-agent pattern in favor of a **Hierarchical Multi-Agent Graph**.

*   **The Orchestrator (Supervisor):** Built using **LangGraph**, the orchestrator acts as a traffic controller. It possesses **no tool schemas**. Its sole responsibility is to analyze user intent, maintain the conversation state, and route the execution to a domain-specific sub-agent.
*   **Domain Sub-Agents:** Specialized ReAct agents (e.g., `InvoicingAgent`, `DisputesAgent`). When invoked by the supervisor, they are only granted access to tools strictly relevant to their current domain task. 
*   **Compound Requests:** For queries like *"Cancel the invoice and tell me why the dispute team hasn't responded"*, the Orchestrator invokes both the Invoicing and Disputes sub-agents sequentially, passing the state between them.

---

## 2. Tool Selection & Routing (The "Librarian")

Instead of relying on the LLM to filter through 500 tools, tool routing is treated as a **two-stage retrieval problem (Tool RAG)** executed before the LLM is invoked.

1.  **Semantic Tool Cards:** Technical APIs (e.g., `POST /v1/invoices/{id}/cancel`) are converted into JSON "Tool Cards". Crucially, these cards include synthetic `example_utterances` (e.g., *"scrap that bill"*).
2.  **Stage 1 - Coarse Classification:** A lightweight classifier maps the user's intent to a broad domain (e.g., `Invoicing`), narrowing the search space.
3.  **Stage 2 - Dense Vector Retrieval:** We embed the user's natural language query using a Dense Neural Embedding model (e.g., `all-MiniLM-L6-v2`) and perform a cosine similarity search against the Tool Cards in the Vector Database (e.g., pgvector, Qdrant).
4.  **Result:** The domain sub-agent is only bound with the **Top-K matching tools**, so the prompt stays the same size as the catalog grows. The LLM can still pick wrongly, and it cannot pick a tool that retrieval missed.

---

## 3. State Management

State in an enterprise agent must survive multi-turn conversations and multi-step transactions. We utilize **LangGraph** for explicit state management.

*   **Durable Checkpointing:** Graph state is persisted to a database (Postgres/Redis) keyed by a unique `thread_id`. If a server crashes mid-transaction, the workflow resumes precisely where it left off.
*   **Slotted Working Memory:** Rather than forcing the LLM to re-read raw chat history to remember context, the graph state explicitly maintains slots (e.g., `intent: send_invoice`, `recipient: null`, `amount: 50`). The agent is prompted to fill missing slots before executing the API.

---

## 4. Scalability (50 to 500+ APIs)

Scaling to hundreds of APIs requires moving from manual tool-creation to an **Automated Ingestion Pipeline**.

> [!TIP]
> See `prototype/ingest_openapi.py` for a working implementation of this pipeline.

1.  **Parse:** A script automatically parses OpenAPI 3.0 or Postman Collection JSON files.
2.  **Enrich (Offline LLM Processing):** During indexing, an LLM generates 5-10 casual, human-like `example_utterances` for each endpoint to bridge the gap between human colloquialisms and technical endpoints.
3.  **Index:** The enriched Tool Cards are vectorized and upserted into the Vector Database. Scaling the system now only costs offline compute during indexing, not inference latency.

---

## 5. Error Handling & Guardrails

Enterprise systems must fail safely. Our architecture implements guardrails at the framework level:

*   **Low-Confidence Fallback:** If the Vector Search returns a Top-1 score below a minimum threshold ($\tau = 0.60$), the system refuses to guess. It routes to a Clarification Node to ask the user what they meant.
*   **Pydantic Pre-flight Validation:** Before executing a tool, the LLM's JSON output is validated against a Pydantic schema. If an argument is missing or incorrectly typed, the Pydantic error is fed back to the LLM for self-correction *before* hitting the live API.
*   **Human-in-the-Loop Interrupts:** Tools flagged with `requires_confirmation: true` (e.g., `transfer_funds`) trigger a LangGraph `interrupt`. The graph pauses execution, saves its state, and waits for explicit user approval.

---

## 6. Observability & Evaluations

You cannot improve what you cannot measure. 

*   **Observability (LangSmith):** The entire LangGraph execution trace is streamed to LangSmith. This allows engineers to visualize exact sub-agent routing paths, monitor API latency, and most importantly, log the exact tools the LLM chose to execute.
*   **Evaluations (Recall@K):** We evaluate the system not just on LLM accuracy, but on **Retrieval Accuracy**. Using an evaluation script (`prototype/evaluate.py`), we track `Recall@8` (the probability that the correct tool is within the top 8 tools retrieved). The target is above 90% Recall@8 as the catalog grows from 50 to 1,000 tools, using embeddings and BM25 hybrid search. The prototype has not reached it: the baseline keyword router measures 57.9% with 18 tools and 44.7% with 1,000, and the embedding router has not been scored yet. See [Measured results](../README.md#measured-results).

---

## 7. Integration of Special Tools (RAG & System Search)

Rather than hardcoding these requests into the Orchestrator, we treat them as first-class citizens in the Vector Database:

1.  **RAG Pipeline Tool:** Encapsulates a LlamaIndex query engine for product documentation. It has its own Tool Card (`query_knowledge_base`) and is retrieved seamlessly when the user asks a documentation question.
2.  **System Search Tool:** 
    *   *System Capabilities:* Queries the Vector DB metadata (`search_system_capabilities`).
    *   *Request Status:* Queries the LangGraph durable Checkpointer (`get_request_status`) to read the execution history of the current `thread_id`.

---

## 8. Framework Trade-off Justification

| Framework | Role | Why Chosen / Why Rejected |
| :--- | :--- | :--- |
| **LangGraph** | Primary Orchestrator | Chosen for native stateful graph modeling, explicit checkpointing, and `interrupt` capabilities. Far superior to LangChain's basic `AgentExecutor` for multi-agent routing. |
| **LlamaIndex** | Vector Store & RAG | Purpose-built for semantic indexing and document retrieval. |
| **CrewAI** | Rejected | Excellent for persona-based roleplay, but lacks the strict deterministic state control and conditional routing required for financial/API workflows. |
| **DSPy** | Offline Enrichment | Highly effective for compiling the offline Ingestion Pipeline, but not suited as the primary real-time conversational orchestrator. |
