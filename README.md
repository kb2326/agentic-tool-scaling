# Scalable Agentic Tool-Use System 

This repository contains the design and prototype for an agentic system capable of scaling from 50 (e.g., PayPal API collection) to 500+ tools without suffering from LLM context degradation, parameter hallucination, or routing confusion.

## Deliverables

1. **Design Report**: [`docs/DESIGN.md`](docs/DESIGN.md)
   - The primary deliverable answering the 5 core architectural challenges: Agent Structure, Tool Selection & Routing, State Management, Scalability, and Error Handling (plus Observability & Guardrails).
2. **Prototype**: [`prototype/`](prototype/)
   - A runnable proof-of-concept demonstrating the **Two-Stage Semantic Tool Router** and **OpenAPI Ingestion Pipeline**.

## Architecture at a Glance
To solve the $O(N)$ context degradation problem, this architecture decouples tool selection from the LLM prompt. 

It uses a **Hierarchical LangGraph Orchestrator** paired with a **Vector-based Semantic Router (Tool RAG)**. When a user makes a request, the router searches a vector database of 500+ "Tool Cards" (enriched with human-like example utterances) and retrieves only the **Top 5 most relevant tools**. The LLM context window is only ever bound to these 5 tools, so the prompt stays small however large the catalog grows. The LLM can only pick the right tool if the router put it in that short list. That is the weak point today: see [Measured results](#measured-results).

```mermaid
flowchart TD
    %% Styling
    classDef user fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#000
    classDef supervisor fill:#fff3e0,stroke:#f57c00,stroke-width:2px,color:#000
    classDef librarian fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#000
    classDef db fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px,color:#000
    classDef worker fill:#ffebee,stroke:#d32f2f,stroke-width:2px,color:#000
    classDef result fill:#e0f2f1,stroke:#00796b,stroke-width:2px,color:#000

    User(["🗣️ User Request:<br/>'Send an invoice to Jane for $50'"]):::user --> Sup

    Sup["👔 Supervisor Orchestrator<br/>(LangGraph)"]:::supervisor
    
    subgraph ToolRouter ["Tool Router (The Librarian)"]
        Sup --> |"Routes Request"| Class["🗂️ Stage 1: Coarse Classifier<br/>(Identifies 'Invoicing' Domain)"]:::librarian
        Class --> Ret["🔍 Stage 2: Vector Search<br/>(Finds the Top 5 Invoice Tools)"]:::librarian
    end
    
    subgraph VectorDatabase ["Vector Database (The Warehouse)"]
        DB[("📦 500+ Tool Cards<br/>(API Specs + RAG + System)")]:::db -.-> |"Embedding Match"| Ret
    end

    subgraph LLMContext ["LLM Context (The Specialist)"]
        Ret --> |"Hands over ONLY 5 Tools"| Sub["🛠️ Invoicing Sub-Agent<br/>(LLM Context Window)"]:::worker
        Sub --> |"Accurately Selects"| Exec["⚙️ Tool Execution<br/>(create_invoice)"]:::worker
    end
    
    Exec --> Result(["✅ Invoice Created & Sent"]):::result
```

---

## Measured results

`Recall@8` is how often the right tool is among the 8 tools the LLM is shown. If it is missing, the LLM cannot pick it.

| Tools in the catalog | Right tool in the top 8 | Right tool ranked first |
|---:|---:|---:|
| 18 | 57.9% | 36.8% |
| 50 | 57.9% | 31.6% |
| 100 | 55.3% | 31.6% |
| 200 | 55.3% | 31.6% |
| 500 | 47.4% | 31.6% |
| 1,000 | 44.7% | 31.6% |

- **What was tested:** the baseline keyword router (TF-IDF, `prototype/core/tool_router.py`), with 38 everyday phrases that do not appear in the tool cards. There are 18 hand-written tools. The rest are generated fillers.
- **What was not tested:** the embedding router (`prototype/core/semantic_router.py`). It was written to fix this problem, but it has no score yet.
- **Why it misses:** with 18 tools, 15 of the 16 misses happen in stage 1, which picks the wrong domain and so removes the right tool. In 9 of them the phrase shares no useful word with any tool card. For example, "scrap that bill" does not match "invoice".
- **What this shows:** the prompt stays the same size as the catalog grows, but finding the right tool is not solved. The next step is to score the embedding router on the same 38 phrases.

---

## Running the Prototype

The prototype demonstrates how technical API endpoints are enriched into semantic Tool Cards and how the router searches them.

### Setup
```bash
cd prototype
pip install -r requirements.txt
```
*(Note: If you want to test the advanced semantic router, ensure you run `pip install sentence-transformers scikit-learn`)*

### 1. The Semantic Router Demo
Demonstrates how the system narrows down the catalog to just the Top-K relevant tools before invoking the LLM.
```bash
python scripts/demo.py "send an invoice for $50 to jane@example.com"
```

### 2. The OpenAPI Ingestion Pipeline
Demonstrates how to scale to 500+ tools by automatically parsing an OpenAPI JSON spec and generating semantic Tool Cards.
```bash
python scripts/ingest_openapi.py
```

### 3. Evaluation Benchmarks
Measures the `Recall@8` accuracy of the router on a held-out dataset of natural language paraphrases.
```bash
python scripts/evaluate.py
```
The output is explained in [Measured results](#measured-results).

### 4. Interactive Web UI (Streamlit)
To see the two-stage routing happening in real-time through a beautiful web interface, launch the Streamlit app:
```bash
python -m streamlit run prototype/app.py
```
![Streamlit UI Demo](streamlit_demo.png)
