"""
Measure the router's retrieval quality, and test whether it holds as the
catalog grows.

The design claims that with retrieval-based routing, accuracy stops being a
function of catalog size N and becomes a function of recall@K — a property you
can measure and tune independently of N. This script tests that claim two ways:

  1. recall@K / MRR on a held-out eval set (eval_set.json), whose utterances
     are paraphrases that do NOT appear in the tool cards. Measuring against
     the indexed strings themselves would be circular.

  2. A scaling experiment: pad the catalog with synthetic distractor tools
     (18 -> 500+) and re-measure. If recall@8 stays flat while N grows ~28x,
     the central claim holds for this router. If it degrades, that is the
     honest and more interesting result — it tells you retrieval quality, not
     catalog size, is the thing to engineer.

Usage:
    python evaluate.py              # eval set + scaling curve
    python evaluate.py --verbose    # also print every failing case
"""

import json
import random
import sys
import sys
from pathlib import Path

# Add parent directory to path so we can import from core/
sys.path.append(str(Path(__file__).parent.parent))
from core.tool_router import ToolRouter

HERE = Path(__file__).parent.parent
TOOLS_PATH = HERE / "data" / "mock_tools.json"
EVAL_PATH = HERE / "data" / "eval_set.json"

# Distractor vocabulary for synthesising a larger catalog. Deliberately drawn
# from plausible adjacent SaaS domains, so the distractors compete for
# retrieval rather than being trivially dissimilar.
DISTRACTOR_DOMAINS = {
    "shipping": ("shipment", "parcel", "tracking number", "carrier", "delivery estimate"),
    "subscriptions": ("subscription", "plan", "billing cycle", "renewal", "trial"),
    "payouts": ("payout", "bank transfer", "settlement", "balance", "withdrawal"),
    "identity": ("account", "profile", "verification", "KYC document", "login"),
    "catalog": ("product", "SKU", "price list', 'inventory", "variant"),
    "messaging": ("notification", "email template", "SMS", "webhook", "alert"),
    "tax": ("tax rate", "VAT", "exemption certificate", "filing", "jurisdiction"),
    "fraud": ("risk score", "blocklist", "review queue", "rule", "velocity check"),
}
VERBS = ("create", "update", "delete", "list", "get", "search", "archive", "sync", "validate", "export")


def synthesize_distractors(n: int, seed: int = 0) -> list[dict]:
    """Generate n plausible-but-irrelevant tool cards to pad the catalog."""
    rng = random.Random(seed)
    domains = list(DISTRACTOR_DOMAINS.items())
    out = []
    for i in range(n):
        domain, nouns = domains[i % len(domains)]
        verb = VERBS[(i // len(domains)) % len(VERBS)]
        noun = nouns[i % len(nouns)]
        out.append({
            "name": f"{verb}_{domain}_{i}",
            "category": domain,
            "description": f"{verb.capitalize()} a {noun} record in the {domain} service.",
            "example_utterances": [
                f"{verb} the {noun}",
                f"I need to {verb} a {noun} for my {domain} account",
                f"can you {verb} {noun} details",
            ],
            "parameters": {"resource_id": "string"},
            "side_effect": "read" if verb in ("list", "get", "search") else "write",
            "requires_confirmation": False,
        })
    return out


def evaluate(router: ToolRouter, cases: list[dict]) -> dict:
    """Compute recall@1, recall@K, and MRR over the eval set."""
    hits_at_1 = 0
    hits_at_k = 0
    reciprocal_ranks = 0.0
    failures = []

    for case in cases:
        candidates = router.retrieve(case["utterance"])
        names = [tool["name"] for tool, _ in candidates]
        expected = case["expected_tool"]

        if names and names[0] == expected:
            hits_at_1 += 1
        if expected in names:
            hits_at_k += 1
            reciprocal_ranks += 1.0 / (names.index(expected) + 1)
        else:
            failures.append((case["utterance"], expected, names[:3]))

    n = len(cases)
    return {
        "n": n,
        "recall@1": hits_at_1 / n,
        f"recall@{router.top_k}": hits_at_k / n,
        "mrr": reciprocal_ranks / n,
        "failures": failures,
    }


def main():
    verbose = "--verbose" in sys.argv

    tools = json.loads(TOOLS_PATH.read_text(encoding="utf-8"))
    cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))["cases"]

    print("=" * 72)
    print("Retrieval quality on the held-out eval set")
    print("=" * 72)
    print(f"Catalog: {len(tools)} tools   Eval cases: {len(cases)} (paraphrases, none seen by the index)")

    router = ToolRouter(TOOLS_PATH, top_k=8, top_categories=2)
    result = evaluate(router, cases)
    print(f"\n  recall@1  {result['recall@1']:.1%}   (correct tool ranked first)")
    print(f"  recall@8  {result['recall@8']:.1%}   (correct tool anywhere in the bound set)")
    print(f"  MRR       {result['mrr']:.3f}")

    if result["failures"]:
        print(f"\n  {len(result['failures'])} case(s) where the correct tool never reached the LLM:")
        for utterance, expected, got in result["failures"][: (None if verbose else 5)]:
            print(f"    {utterance!r}")
            print(f"        wanted {expected}, top-3 were {got}")
        if not verbose and len(result["failures"]) > 5:
            print(f"    ... {len(result['failures']) - 5} more (run with --verbose)")

    print()
    print("=" * 72)
    print("Scaling: does recall@8 survive a growing catalog?")
    print("=" * 72)
    print("Padding the same 18 real tools with synthetic distractors from adjacent")
    print("domains, then re-running the identical eval set.\n")
    print(f"  {'catalog size':>13}  {'recall@1':>9}  {'recall@8':>9}  {'MRR':>6}")
    print(f"  {'-' * 13}  {'-' * 9}  {'-' * 9}  {'-' * 6}")

    scaling_rows = []
    for n_distractors in (0, 32, 82, 182, 482, 982):
        padded = tools + synthesize_distractors(n_distractors)
        padded_path = HERE / "data" / ".eval_padded.json"
        padded_path.write_text(json.dumps(padded), encoding="utf-8")
        try:
            r = ToolRouter(padded_path, top_k=8, top_categories=2)
            res = evaluate(r, cases)
            total = len(padded)
            print(f"  {total:>13}  {res['recall@1']:>8.1%}  {res['recall@8']:>8.1%}  {res['mrr']:>6.3f}")
            scaling_rows.append((total, res["recall@1"], res["recall@8"], res["mrr"]))
        finally:
            padded_path.unlink(missing_ok=True)

    first, last = scaling_rows[0], scaling_rows[-1]
    growth = last[0] / first[0]
    delta = last[2] - first[2]
    print()
    print(f"  Catalog grew {growth:.0f}x ({first[0]} -> {last[0]} tools).")
    print(f"  recall@8 moved {delta:+.1%} ({first[2]:.1%} -> {last[2]:.1%}).")
    print(f"  Tools bound to the LLM per turn: 8, at every catalog size.")


if __name__ == "__main__":
    main()
