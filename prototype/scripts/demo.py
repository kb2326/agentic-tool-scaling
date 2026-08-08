"""
CLI demo of the two-stage tool router (see docs/DESIGN.md section 4 and 11).

Usage:
    python demo.py
    python demo.py "send an invoice for $50 to jane@example.com"

For each query, prints:
  - the catalog size (fixed regardless of what you type)
  - the coarse category classification (stage 1)
  - the top-K candidate tools that would actually be bound to the LLM call (stage 2)

If ANTHROPIC_API_KEY is set, it goes one step further: it makes a real tool-use
call to Claude with *only* those top-K tools bound, and prints which one the
model picked and with what arguments - the actual accuracy payoff of narrowing
the tool set before the LLM ever sees it. Without a key, it just prints the
routing result, which is the part this prototype exists to demonstrate.
"""

import os
import sys
import sys
from pathlib import Path

# Add parent directory to path so we can import from core/
sys.path.append(str(Path(__file__).parent.parent))
from core.tool_router import ToolRouter

TOOLS_PATH = Path(__file__).parent.parent / "data" / "mock_tools.json"


def to_json_schema(params: dict) -> dict:
    """Convert this prototype's compact {name: "type" or "type?"} shorthand
    into a proper JSON Schema `input_schema` for tool-use APIs."""
    type_map = {"string": "string", "number": "number", "boolean": "boolean"}
    properties, required = {}, []
    for name, spec in params.items():
        optional = spec.endswith("?")
        base_type = spec[:-1] if optional else spec
        properties[name] = {"type": type_map.get(base_type, "string")}
        if not optional:
            required.append(name)
    return {"type": "object", "properties": properties, "required": required}


def print_routing(router: ToolRouter, query: str):
    print(f"\nQuery: {query!r}")
    print(f"Full catalog size: {router.total_tool_count()} tools (unaffected by routing)")

    categories = router.classify_categories(query)
    print("Stage 1 - coarse category classification:")
    for cat, score in categories:
        print(f"    {cat:<12} score={score:.3f}")

    candidates = router.retrieve(query)
    print(f"Stage 2 - top-{router.top_k} candidate tools bound to the LLM call:")
    for tool, score in candidates:
        print(f"    {score:.3f}  {tool['name']:<26} [{tool['category']}]  {tool['description']}")

    return candidates


def maybe_call_claude(query: str, candidates: list[tuple[dict, float]]):
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("\n(Set ANTHROPIC_API_KEY to also see Claude pick a tool from just this narrowed set.)")
        return

    try:
        import anthropic
    except ImportError:
        print("\n(anthropic package not installed - `pip install anthropic` to enable this step.)")
        return

    client = anthropic.Anthropic(api_key=api_key)
    tools = [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": to_json_schema(tool["parameters"]),
        }
        for tool, _ in candidates
    ]

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=512,
        tools=tools,
        messages=[{"role": "user", "content": query}],
    )

    print(f"\nClaude's decision, given only these {len(tools)} tools (not the full catalog):")
    for block in response.content:
        if block.type == "tool_use":
            print(f"    -> called {block.name}({block.input})")
        elif block.type == "text" and block.text.strip():
            print(f"    -> (no tool call) {block.text.strip()}")


def main():
    router = ToolRouter(TOOLS_PATH, top_k=8, top_categories=2)

    if len(sys.argv) > 1:
        queries = [" ".join(sys.argv[1:])]
    else:
        queries = None

    if queries:
        for q in queries:
            candidates = print_routing(router, q)
            maybe_call_claude(q, candidates)
        return

    print("Tool router demo. Type a request (blank line to quit).")
    while True:
        try:
            query = input("\n> ").strip()
        except EOFError:
            break
        if not query:
            break
        candidates = print_routing(router, query)
        maybe_call_claude(query, candidates)


if __name__ == "__main__":
    main()
