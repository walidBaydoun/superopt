"""How many of our rules does Qiskit find by itself? (logical census, fast)

For every non-redundant rule of size 2-3 that holds without discarding a bit, compile its
left side with Qiskit 2.6.2 level 3 + the channel-preserving dynamic passes
(superopt.baseline.baseline_dynamic, whole_program=False) into Clifford+T, 3 seeds, best
kept. Qiskit "finds" the rule if its output is at least as cheap as the rule's right side
under the Kingston rule weights (superopt/kingston.py); otherwise it "misses" it.
Rules that need a discarded bit are left out: Qiskit cannot know a bit is dead.

    python experiments/qiskit_misses.py      -> experiments/census/results/qiskit_misses.csv + summary
"""
import csv
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.append(ROOT)

from superopt.baseline import baseline_dynamic  # noqa: E402
from superopt.qiskit_io import circuit_metrics, to_qiskit  # noqa: E402
from superopt.rules import WEIGHTS  # noqa: E402

CLIFFORD_T = ["h", "s", "sdg", "x", "z", "t", "tdg", "rz", "cx", "measure", "reset", "if_else"]
KEYS = {"cx": "cx", "meas": "meas", "cond": "cond", "oneq": "single_qubit", "reset": "reset", "copy": "copy"}


def weighted(m):
    return sum(WEIGHTS[k] * m[v] for k, v in KEYS.items())


def main():
    rules = [r for r in json.load(open(os.path.join(ROOT, "experiments", "rules", "rules.json")))
             if r["size"] <= 3 and not r["redundant"] and r["discard"] is None]
    rows, tally = [], Counter()
    for r in rules:
        lhs = to_qiskit(tuple(map(tuple, r["lhs"])))
        best = min((baseline_dynamic(lhs, seed=s, basis_gates=CLIFFORD_T) for s in range(3)),
                   key=lambda c: weighted(circuit_metrics(c)))
        q = weighted(circuit_metrics(best))
        target = weighted(circuit_metrics(to_qiskit(tuple(map(tuple, r["rhs"])))))
        found = q <= target + 1e-9
        tally[(r["kind"], found)] += 1
        rows.append(dict(kind=r["kind"], size=r["size"], lhs=json.dumps(r["lhs"]), rhs=json.dumps(r["rhs"]),
                         qiskit_weighted=round(q, 4), rule_weighted=round(target, 4), qiskit_finds=found))
    with open(os.path.join(HERE, "census", "results", "qiskit_misses.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rules)} non-redundant rules of size 2-3 (no discarded bit):")
    for kind in ("pure", "secondary", "trade"):
        n = tally[(kind, True)] + tally[(kind, False)]
        print(f"  {kind:9}: {n:4} rules, Qiskit misses {tally[(kind, False)]:4} ({100 * tally[(kind, False)] / max(n, 1):.0f}%)")
    miss = sum(v for (k, f), v in tally.items() if not f)
    print(f"  total    : {len(rules):4} rules, Qiskit misses {miss:4} ({100 * miss / len(rules):.0f}%)")


if __name__ == "__main__":
    main()
