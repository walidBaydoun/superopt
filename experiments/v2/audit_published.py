"""Audit of the published rule database experiments/rules/rules.json.

1. Reproducibility: if --regen is given (a file written by
   `python -m superopt.rules --out <file>` on this branch), its SHA-256 must equal
   the published file's. This shows the Clifford+T changes to the verifier and the
   enumerator leave the published Clifford database unchanged, byte for byte.
2. Exact cost check: rules.py ranks candidates by a float dot product of gate
   counts with the Kingston weights. The weights have four decimals, so
   W = 10^4 * weight is an exact integer (superopt.ecc_dual.W). A rule whose
   right side is not strictly cheaper in W only looked cheaper through float
   rounding. These are listed, not removed: the published file stays as it is.

    python experiments/v2/audit_published.py [--regen experiments/checkpoints/v2/rules_clifford_regen.json]
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from superopt.ecc_dual import W            # noqa: E402
from superopt.enumerate import COST_KEYS   # noqa: E402

PUBLISHED = os.path.join(ROOT, "experiments", "rules", "rules.json")
OUT = os.path.join(ROOT, "experiments", "v2", "results", "audit_published.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def int_weight(costs):
    return sum(W[k] * costs[k] for k in COST_KEYS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regen", help="a regenerated rules.json to compare byte for byte")
    args = ap.parse_args()

    out = {"published": os.path.relpath(PUBLISHED, ROOT).replace("\\", "/"),
           "published_sha256": sha256(PUBLISHED)}
    if args.regen:
        out["regenerated_sha256"] = sha256(args.regen)
        out["regenerated_identical"] = out["regenerated_sha256"] == out["published_sha256"]
        print("regenerated database identical:", out["regenerated_identical"])

    rules = json.load(open(PUBLISHED))
    ties, worse = [], []
    for r in rules:
        d = int_weight(r["cost_rhs"]) - int_weight(r["cost_lhs"])
        if d == 0:
            ties.append(r)
        elif d > 0:
            worse.append(r)
    out.update({
        "n_rules": len(rules),
        "integer_weights": W,
        "n_not_strictly_cheaper": len(ties) + len(worse),
        "n_equal_integer_weight": len(ties),
        "n_heavier_integer_weight": len(worse),
        "equal_weight_by_context": dict(Counter("plain" if r["discard"] is None else f"c{r['discard']}"
                                               for r in ties)),
        "equal_weight_by_size": dict(Counter(str(r["size"]) for r in ties)),
        "equal_weight_redundant": sum(bool(r["redundant"]) for r in ties),
        "equal_weight_rules": [{"lhs": r["lhs"], "rhs": r["rhs"], "discard": r["discard"],
                                "cost_lhs": r["cost_lhs"], "cost_rhs": r["cost_rhs"]} for r in ties],
    })
    # what changes in each tie: the multiset of cost keys gained and lost
    out["equal_weight_swaps"] = dict(Counter(
        " ".join(f"{k}{r['cost_rhs'][k] - r['cost_lhs'][k]:+d}" for k in COST_KEYS
                 if r["cost_rhs"][k] != r["cost_lhs"][k]) for r in ties))
    print(f"{len(rules):,} rules; not strictly cheaper in exact integer weight: "
          f"{out['n_not_strictly_cheaper']} (equal {len(ties)}, heavier {len(worse)})")
    print("  swaps:", out["equal_weight_swaps"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
