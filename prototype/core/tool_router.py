"""
Two-stage tool router: demonstrates the core mechanism from docs/DESIGN.md section 4.

Stage 1 - coarse category classification: narrow the full catalog down to the
tool cards belonging to the 1-2 most relevant domains.

Stage 2 - semantic retrieval within those domains: rank tools by similarity to
the user's message and return only the top-K.

Similarity here is TF-IDF + cosine, not real embeddings, so the whole thing runs
offline with no API key and no model download - the point being demonstrated is
the *shape* of the routing (catalog size never touches how many tools reach the
LLM), which holds regardless of which similarity function backs it. Swap in
real embeddings (OpenAI/Cohere/sentence-transformers) and a proper vector store
(pgvector/Weaviate) for production; the router's public interface stays the same.
"""

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ToolRouter:
    def __init__(self, tools_path: str | Path, top_k: int = 8, top_categories: int = 2):
        self.top_k = top_k
        self.top_categories = top_categories
        self.tools = json.loads(Path(tools_path).read_text(encoding="utf-8"))

        # One "document" per tool: description + example utterances. This is
        # what gets matched against - matching user phrasing to example
        # utterances is what makes retrieval work, not the API description alone.
        self._tool_docs = [
            t["description"] + " " + " ".join(t["example_utterances"]) for t in self.tools
        ]
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._tool_matrix = self._vectorizer.fit_transform(self._tool_docs)

        self.categories = sorted({t["category"] for t in self.tools})
        # A category's vector is the mean of its tools' vectors - a cheap
        # stand-in for a proper per-domain centroid or classifier.
        self._category_matrix = self._vectorizer.transform(
            [
                " ".join(doc for doc, t in zip(self._tool_docs, self.tools) if t["category"] == cat)
                for cat in self.categories
            ]
        )

    def classify_categories(self, query: str) -> list[tuple[str, float]]:
        q_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self._category_matrix)[0]
        ranked = sorted(zip(self.categories, scores), key=lambda x: -x[1])
        return ranked[: self.top_categories]

    def retrieve(self, query: str) -> list[tuple[dict, float]]:
        """Full two-stage route: category narrowing, then top-K tool retrieval
        within those categories. Returns (tool_card, score) pairs, highest first.
        """
        top_cats = {cat for cat, _ in self.classify_categories(query)}
        candidate_idx = [i for i, t in enumerate(self.tools) if t["category"] in top_cats]

        q_vec = self._vectorizer.transform([query])
        candidate_matrix = self._tool_matrix[candidate_idx]
        scores = cosine_similarity(q_vec, candidate_matrix)[0]

        ranked = sorted(zip(candidate_idx, scores), key=lambda x: -x[1])
        top = ranked[: self.top_k]
        return [(self.tools[i], float(score)) for i, score in top]

    def total_tool_count(self) -> int:
        return len(self.tools)
