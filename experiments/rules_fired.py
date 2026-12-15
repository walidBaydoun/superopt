"""Which rule families actually fire on the 15 benchmarks? (proposal feedback: "count distinct
rule families and prioritize the rules that actually fire on your benchmarks")

A rule family is a rule's left side up to relabeling of qubits and bits (the canonical form
used by the rules search). For every benchmark we run the same rules stage as
benchmarks/run_benchmarks.py (Qiskit level 3 + Qiskit's dynamic passes, logical Clifford+T,
then DynamicRulesPass, 3 seeds) and record every rewrite window it applied.

    python experiments/rules_fired.py      -> experiments/legacy_15/results/rules_fired.csv + a summary
"""
import csv
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.append(ROOT)

from qiskit import transpile  # noqa: E402
from qiskit.transpiler import PassManager  # noqa: E402

import run_benchmarks as rb  # noqa: E402
from benchmarks import suite  # noqa: E402
from superopt.enumerate import Alphabet, circuit_cost  # noqa: E402
from superopt.rewrite_pass import DynamicRulesPass  # noqa: E402


def family(lhs, discard, alpha):
    canon, d, _ = alpha.canonical(tuple(tuple(o) for o in lhs), discard)
    return json.dumps([list(o) for o in canon]), d


def describe(lhs, rhs):
    a, b = circuit_cost(lhs), circuit_cost(rhs)
    names = ("cx", "meas", "cond", "1q", "reset", "copy")
    return ", ".join(f"{n} {x}->{y}" for n, x, y in zip(names, a, b) if x != y) or "same counts"


def main():
    alpha = Alphabet()
    rp = DynamicRulesPass(rb.RULES)
    fired = defaultdict(Counter)                     # family -> benchmark -> count
    example = {}
    for name, circ in suite():
        lb4 = rb.logical_o3_4(circ)
        for seed in range(3):
            ct = transpile(lb4, basis_gates=rb.CLIFFORD_T, optimization_level=3, seed_transpiler=seed)
            pm = PassManager([rp])
            pm.run(ct)
            for lhs, rhs, d in pm.property_set["dynamic_rules_log"] or []:
                key = family(lhs, d, alpha)
                fired[key][name] += 1
                example.setdefault(key, (lhs, rhs, d))
    rows = []
    for key, per in sorted(fired.items(), key=lambda kv: -sum(kv[1].values())):
        lhs, rhs, d = example[key]
        rows.append(dict(family_lhs=key[0], discard=key[1], example_rhs=json.dumps([list(o) for o in rhs]),
                         change=describe(tuple(map(tuple, lhs)), tuple(map(tuple, rhs))),
                         total_firings=sum(per.values()), benchmarks=len(per),
                         where=";".join(f"{b}:{c}" for b, c in per.items())))
    path = os.path.join(HERE, "legacy_15", "results", "rules_fired.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["family_lhs"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} distinct rule families fired on the 15 benchmarks (3 seeds each); wrote {path}")
    for r in rows[:12]:
        print(f"  {r['total_firings']:4}x in {r['benchmarks']:2} benchmarks  {r['family_lhs']}  ->  {r['example_rhs']}"
              f"   [{r['change']}]  discard={r['discard']}")


if __name__ == "__main__":
    main()
