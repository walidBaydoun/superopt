"""Which rule left sides can each matcher see?

For every non-redundant plain rule of the published database (experiments/rules/rules.json)
the left side L is written as a circuit on its own, and we ask whether a matcher would
ever look up L itself:

  window  the published matcher (rewrite_pass.Rewriter) grows a window from L's first op
          in list order and only through ops that share a wire with the window so far;
          L is formable iff that window is all of L.
  graph   the dependency-graph matcher (graph_rewrite.GraphRewriter) looks up every
          connected convex set of <= 4 ops; L on its own is convex, so L is formable
          iff it is connected (its ops are linked through shared qubits or bits).

A left side that cannot be formed is not necessarily lost: a matcher may still reach the
same cost through other rules (for a disconnected left side such as h(0) x(1) h(0), the
graph matcher uses the rule for the connected part h(0) h(0)). So the script also runs
each matcher, with the whole database as its table, on every left side on its own and
reports how often it reaches the rule's right-side cost (the optimum over circuits of
at most 4 ops), in exact integer weight.

    python experiments/v2/matcher_reach.py
"""
import json
import os
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from superopt.graph_rewrite import GraphRewriter, op_weight  # noqa: E402
from superopt.rewrite_pass import Rewriter, _item_from_op, load_rules  # noqa: E402

OUT = os.path.join(ROOT, "experiments", "v2", "results", "matcher_reach.json")


def connected(items):
    seen, stack = {0}, [0]
    while stack:
        i = stack.pop()
        for j, it in enumerate(items):
            if j not in seen and ((it.qubits & items[i].qubits) or (it.clbits & items[i].clbits)):
                seen.add(j)
                stack.append(j)
    return len(seen) == len(items)


def main():
    database = json.load(open(os.path.join(ROOT, "experiments", "rules", "rules.json")))
    table = load_rules(database)
    window = Rewriter(table)
    graph = GraphRewriter(table, objective="weight")
    rules = [r for r in database if r["discard"] is None and not r["redundant"]]
    total, by_w, by_g, reach_w, reach_g = Counter(), Counter(), Counter(), Counter(), Counter()
    seen = set()
    rules_by_lhs = {}
    for r in rules:
        rules_by_lhs.setdefault(tuple(tuple(op) for op in r["lhs"]), []).append(r)

    def weight(ops):
        return sum(op_weight(op) for op in ops)

    for r in rules:
        lhs = tuple(tuple(op) for op in r["lhs"])
        if lhs in seen:                          # a left side can carry a pure and a best rule
            continue
        seen.add(lhs)
        items = [_item_from_op(op) for op in lhs]
        size = len(lhs)
        total[size] += 1
        by_w[size] += window._windows(items, 0) == list(range(size))
        by_g[size] += connected(items)
        best = min(weight(x["rhs"]) for x in rules_by_lhs[lhs])
        for rw, counter in ((window, reach_w), (graph, reach_g)):
            its = [_item_from_op(op) for op in lhs]
            rw.rewrite_items(its, allow_discard=False)
            counter[size] += weight([it.op for it in its]) <= best
    out = {"rules": "non-redundant plain rules of experiments/rules/rules.json (distinct left sides)",
           "by_size": {str(s): {"left_sides": total[s], "window_formable": by_w[s], "graph_formable": by_g[s],
                                "window_reaches_optimum": reach_w[s], "graph_reaches_optimum": reach_g[s]}
                       for s in sorted(total)},
           "total": {"left_sides": sum(total.values()), "window_formable": sum(by_w.values()),
                     "graph_formable": sum(by_g.values()), "window_reaches_optimum": sum(reach_w.values()),
                     "graph_reaches_optimum": sum(reach_g.values())}}
    t = out["total"]
    print(f"{t['left_sides']:,} distinct non-redundant plain left sides: window can form "
          f"{t['window_formable']:,} ({100 * t['window_formable'] / t['left_sides']:.1f}%), graph "
          f"{t['graph_formable']:,} ({100 * t['graph_formable'] / t['left_sides']:.1f}%); reach the optimum: "
          f"window {t['window_reaches_optimum']:,}, graph {t['graph_reaches_optimum']:,}")
    for s, v in out["by_size"].items():
        print(f"  size {s}: {v}")
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
