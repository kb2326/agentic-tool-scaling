import json
import warnings
from pathlib import Path

# Suppress HuggingFace warnings for cleaner CLI output
warnings.filterwarnings("ignore")

try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
except ImportError:
    print("Error: Please run `pip install sentence-transformers scikit-learn`")
    exit(1)

class SemanticToolRouter:
    """
    A two-stage dense semantic router replacing the naive TF-IDF implementation.
    This solves the 'paraphrase problem' (e.g., 'mail the bill' matching 'send_invoice')
    by mapping utterances and tool descriptions into dense vector space.
    """
    
    def __init__(self, tools_path: str | Path, model_name: str = "all-MiniLM-L6-v2", top_k: int = 8, top_categories: int = 2):
        self.top_k = top_k
        self.top_categories = top_categories
        self.tools = json.loads(Path(tools_path).read_text(encoding="utf-8"))
        
        print(f"Loading embedding model '{model_name}' (this may take a moment on first run)...")
        self.model = SentenceTransformer(model_name)
        
        # We embed the "example_utterances" and "description" together.
        # This acts as our dense index.
        self._tool_docs = [
            t["description"] + " " + " ".join(t["example_utterances"]) for t in self.tools
        ]
        
        # Pre-compute embeddings for all tools in the catalog
        self._tool_matrix = self.model.encode(self._tool_docs, convert_to_numpy=True)
        
        # Pre-compute category centroids for Stage 1 coarse routing
        self.categories = sorted({t["category"] for t in self.tools})
        category_docs = [
            " ".join(doc for doc, t in zip(self._tool_docs, self.tools) if t["category"] == cat)
            for cat in self.categories
        ]
        self._category_matrix = self.model.encode(category_docs, convert_to_numpy=True)

    def classify_categories(self, query: str) -> list[tuple[str, float]]:
        """Stage 1: Classify the user query into a high-level domain."""
        q_vec = self.model.encode([query], convert_to_numpy=True)
        scores = cosine_similarity(q_vec, self._category_matrix)[0]
        ranked = sorted(zip(self.categories, scores), key=lambda x: -x[1])
        return ranked[: self.top_categories]

    def retrieve(self, query: str) -> list[tuple[dict, float]]:
        """
        Stage 2: Retrieve the top-K semantically relevant tools from the selected domains.
        Returns the tool schema and its cosine similarity score.
        """
        # 1. Domain filter
        top_cats = {cat for cat, _ in self.classify_categories(query)}
        candidate_idx = [i for i, t in enumerate(self.tools) if t["category"] in top_cats]

        # 2. Dense retrieval within domain
        q_vec = self.model.encode([query], convert_to_numpy=True)
        candidate_matrix = self._tool_matrix[candidate_idx]
        scores = cosine_similarity(q_vec, candidate_matrix)[0]

        # 3. Rank and return top K
        ranked = sorted(zip(candidate_idx, scores), key=lambda x: -x[1])
        top = ranked[: self.top_k]
        return [(self.tools[i], float(score)) for i, score in top]

    def total_tool_count(self) -> int:
        return len(self.tools)

if __name__ == "__main__":
    router = SemanticToolRouter(Path(__file__).parent.parent / "data" / "mock_tools.json")
    query = "mail the bill to whoever it's addressed to"
    print(f"\nQuery: '{query}'")
    
    print("\nStage 1 - Coarse Classification:")
    for cat, score in router.classify_categories(query):
        print(f"  {cat}: {score:.3f}")
        
    print("\nStage 2 - Top Candidate Tools:")
    for tool, score in router.retrieve(query):
        print(f"  [{score:.3f}] {tool['name']}")
