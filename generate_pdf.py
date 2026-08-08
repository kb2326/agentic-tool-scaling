from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        self.set_font("helvetica", "B", 15)
        self.cell(0, 10, "Datazoic AI Engineer Assessment - Submission Report", ln=True, align="C")
        self.ln(10)

def create_report():
    pdf = PDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=11)
    
    content = [
        "Subject: Datazoic AI Engineer Assessment - Submission",
        "",
        "Hi Team,",
        "",
        "Please find my completed submission for the Scalable Agentic System design task here:",
        "[Insert your GitHub Repo Link Here]",
        "",
        "SOLUTION OVERVIEW:",
        "To solve the core challenge of O(N) LLM context degradation when scaling to 500+ APIs,",
        "I decoupled tool selection from the LLM.",
        "",
        "Instead of a monolithic agent that gets overwhelmed by hundreds of schemas, I designed",
        "a Hierarchical LangGraph Architecture supported by a Two-Stage Semantic Tool Router.",
        "",
        "KEY HIGHLIGHTS:",
        "* Constant-Context Invariant: Regardless of whether the catalog has 50 or 5000 tools,",
        "  the Router strictly bounds the LLM context to only the Top 5 most relevant tools.",
        "  This completely eliminates discriminative confusion and hallucination.",
        "",
        "* Automated Ingestion Pipeline: I included a script (ingest_openapi.py) that demonstrates",
        "  how to automatically scale by parsing OpenAPI specs and enriching them with semantic",
        "  utterances offline.",
        "",
        "* Durable State & Guardrails: The architecture leverages LangGraph Checkpointers for",
        "  conversational memory, and Pydantic pre-flight validation to catch schema errors",
        "  before they hit live endpoints.",
        "",
        "* Special Tools: Both the RAG Pipeline and System Search are treated as first-class",
        "  citizens in the Vector Database, meaning they are retrieved completely naturally.",
        "",
        "The repository includes a comprehensive docs/DESIGN.md addressing Agent Structure,",
        "State Management, Scalability, and Error Handling, as well as a runnable prototype/",
        "directory demonstrating the semantic routing logic in Python.",
        "",
        "I look forward to discussing the design and trade-offs with the engineering team!",
        "",
        "Best regards,",
        "[Your Name]"
    ]
    
    for line in content:
        pdf.cell(0, 7, line, ln=True)
        
    pdf.output("Datazoic_Submission_Report.pdf")

if __name__ == "__main__":
    create_report()
