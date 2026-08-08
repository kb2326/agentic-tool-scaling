import json
from pathlib import Path

# In a production environment, this would call an LLM (like Claude or GPT-4)
# to synthesize the example utterances. For this prototype, we simulate that
# offline transformation logic.

def synthesize_utterances(endpoint_path: str, method: str, description: str) -> list[str]:
    """
    Mock LLM call that takes a raw, technical API description and generates
    casual, human-like intents that would trigger it.
    """
    # A simple mock heuristic to simulate LLM semantic enrichment
    base = endpoint_path.split("/")[-1].replace("_", " ")
    return [
        f"can you {method.lower()} the {base}",
        f"i need to {method.lower()} my {base}",
        f"please handle the {base}"
    ]

def parse_openapi_to_tool_cards(openapi_path: str, output_path: str):
    """
    Reads a standard OpenAPI JSON file and outputs semantic Tool Cards.
    """
    print(f"Reading raw OpenAPI spec from {openapi_path}...")
    try:
        spec = json.loads(Path(openapi_path).read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Error reading {openapi_path}: {e}")
        return

    tool_cards = []
    
    for path, methods in spec.get("paths", {}).items():
        for method, details in methods.items():
            
            # 1. Extract technical API details
            operation_id = details.get("operationId", f"{method}_{path.replace('/', '_')}")
            description = details.get("summary", "No description provided.")
            tags = details.get("tags", ["general"])
            category = tags[0].lower()
            
            # 2. Offline LLM Enrichment (Simulated)
            utterances = synthesize_utterances(path, method, description)
            
            # 3. Create the Semantic Tool Card
            tool_card = {
                "name": operation_id,
                "category": category,
                "description": description,
                "example_utterances": utterances,
                "parameters": {"resource_id": "string"}, # Simplified for demo
                "side_effect": "write" if method.upper() in ["POST", "PUT", "DELETE"] else "read",
                "requires_confirmation": method.upper() in ["DELETE", "POST"]
            }
            tool_cards.append(tool_card)
            print(f"✅ Generated Tool Card for: {operation_id}")

    # Write to final catalog
    Path(output_path).write_text(json.dumps(tool_cards, indent=2), encoding="utf-8")
    print(f"\nSuccessfully generated {len(tool_cards)} Semantic Tool Cards to {output_path}")

if __name__ == "__main__":
    # Create a dummy OpenAPI spec for demonstration
    dummy_spec = {
        "openapi": "3.0.0",
        "paths": {
            "/v1/invoices/{id}/cancel": {
                "post": {
                    "operationId": "cancel_invoice",
                    "summary": "Cancels a sent invoice.",
                    "tags": ["Invoicing"]
                }
            },
            "/v1/payments/refund": {
                "post": {
                    "operationId": "issue_refund",
                    "summary": "Refunds a completed payment.",
                    "tags": ["Payments"]
                }
            }
        }
    }
    
    dummy_path = Path(__file__).parent.parent / "data" / "dummy_openapi.json"
    dummy_path.write_text(json.dumps(dummy_spec, indent=2))
    
    out_path = Path(__file__).parent.parent / "data" / "generated_tool_cards.json"
    parse_openapi_to_tool_cards(str(dummy_path), str(out_path))
