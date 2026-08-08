# Scalable Agentic Tool-Use System (Datazoic Assessment)

This repository contains the design and prototype for an agentic system capable of scaling from 50 (e.g., PayPal API collection) to 500+ tools without suffering from LLM context degradation, parameter hallucination, or routing confusion.

## Deliverables

1. **Design Report**: [`docs/DESIGN.md`](docs/DESIGN.md)
   - The primary deliverable answering the 5 core architectural challenges: Agent Structure, Tool Selection & Routing, State Management, Scalability, and Error Handling (plus Observability & Guardrails).
2. **Prototype**: [`prototype/`](prototype/)
   - A runnable proof-of-concept demonstrating the **Two-Stage Semantic Tool Router** and **OpenAPI Ingestion Pipeline**.

## Architecture at a Glance
To solve the $O(N)$ context degradation problem, this architecture decouples tool selection from the LLM prompt. 

It uses a **Hierarchical LangGraph Orchestrator** paired with a **Vector-based Semantic Router (Tool RAG)**. When a user makes a request, the router searches a vector database of 500+ "Tool Cards" (enriched with human-like example utterances) and retrieves only the **Top 5 most relevant tools**. The LLM context window is only ever bound to these 5 tools, ensuring near-perfect accuracy regardless of the total catalog size.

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

## Running the Prototype

The prototype demonstrates how technical API endpoints are enriched into semantic Tool Cards and how the router retrieves them perfectly using dense embeddings.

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

### 4. Interactive Web UI (Streamlit)
To see the two-stage routing happening in real-time through a beautiful web interface, launch the Streamlit app:
```bash
python -m streamlit run prototype/app.py
```
![Streamlit UI Demo](streamlit_demo.png)
