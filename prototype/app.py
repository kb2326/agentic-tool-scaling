import streamlit as st
import sys
import os
from pathlib import Path

# Add core to path so we can import the semantic router
sys.path.append(str(Path(__file__).parent))
from core.semantic_router import SemanticToolRouter

st.set_page_config(page_title="Datazoic Tool Router", page_icon="🧠", layout="centered")

@st.cache_resource(show_spinner="Loading embedding model (this takes a moment)...")
def get_router():
    # Load the semantic router with our mock tools data
    tools_path = Path(__file__).parent / "data" / "mock_tools.json"
    return SemanticToolRouter(tools_path)

st.title("Datazoic Semantic Tool Router")
st.markdown("""
Welcome to the Two-Stage Semantic Router demo. 
Instead of sending 500+ APIs to the LLM, type a natural language query below. 
The **Librarian** will instantly retrieve only the **Top 5** most relevant APIs using Dense Vector Embeddings.
""")

router = get_router()

st.info(f"📚 **Warehouse Size:** {router.total_tool_count()} APIs currently indexed.", icon="ℹ️")

query = st.chat_input("E.g., 'scrap that bill' or 'what was my total sales volume?'")

if query:
    st.chat_message("user").write(query)
    
    with st.spinner("Routing..."):
        # Stage 1: Coarse Classification
        categories = router.classify_categories(query)
        
        # Stage 2: Semantic Retrieval
        tools = router.retrieve(query)
        
        st.subheader("Stage 1: Coarse Domain Classification")
        cols = st.columns(len(categories))
        for idx, (cat, score) in enumerate(categories):
            cols[idx].metric(label=cat.upper(), value=f"{score:.2f}")
            
        st.subheader(f"Stage 2: Top-{router.top_k} Candidate Tools (LLM Context)")
        st.caption("These are the ONLY tools the LLM will see, eliminating context degradation.")
        
        for tool, score in tools:
            with st.expander(f"[{score:.2f}] {tool['name']}"):
                st.write(f"**Description:** {tool['description']}")
                st.write(f"**Category:** `{tool['category']}`")
                if tool.get('parameters'):
                    st.write("**Parameters:**", tool['parameters'])
                if tool.get('example_utterances'):
                    st.write("**Matched Utterances:**")
                    for u in tool['example_utterances']:
                        st.write(f"- _{u}_")
