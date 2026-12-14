"""Which valid dynamic-circuit rewrites does Qiskit's optimization_level=3 miss?

For each rule: (1) prove lhs == rhs with the exact checker, (2) transpile lhs at level 3
with 5 seeds and keep Qiskit's cheapest output, (3) check Qiskit's output is still
equivalent, (4) compare costs. Writes results.csv.
"""
import csv
import sys

import qiskit
from qiskit import transpile

from battery import NEGATIVES, RULES
from dynsim import equivalent_program, equivalent_rule

BASIS = ["h", "s", "sdg", "x", "z", "cx", "cz", "measure", "reset", "if_else"]
SEEDS = range(5)
KEYS = ("2q", "meas", "reset", "cond", "ifblocks", "1q")


def cost(circ, inside_if=False):
    c = dict.fromkeys(KEYS, 0)
    for inst in circ.data:
        op = inst.operation
        if op.name == "if_else":
            c["ifblocks"] += 1
            for block in op.blocks:
                if block is None:
                    continue
                sub = cost(block, True)
                for k in KEYS:
                    c[k] += sub[k]
            continue
        if op.name in ("barrier", "delay"):
            continue
        if op.name == "measure":
            c["meas"] += 1
        elif op.name == "reset":
            c["reset"] += 1
        elif op.num_qubits == 2:
            c["2q"] += 1
        elif op.num_qubits == 1:
            c["1q"] += 1
        if inside_if:
            c["cond"] += 1
    return c


def total(c):  # rough tie-breaker only
    return (c["meas"], c["reset"], c["cond"], c["ifblocks"], c["2q"], c["1q"])


def leq(a, b):
    return all(a[k] <= b[k] for k in KEYS)


def fmt(c):
    return " ".join(f"{k}={c[k]}" for k in KEYS if c[k])  or "(empty)"


def main():
    print("qiskit", qiskit.__version__)
    # sanity: the checker must reject every negative
    for nid, n, m, a, b, mode, disc in NEGATIVES:
        ok = equivalent_rule(a, b, n, m, disc) if mode == "rule" else equivalent_program(a, b, n, m)
        assert not ok, f"checker wrongly accepted negative {nid}"
    print(f"checker rejected all {len(NEGATIVES)} invalid rules")

    rows = []
    for rid, cat, n, m, lhs, rhs, mode, disc, note in RULES:
        eq = (lambda a, b: equivalent_rule(a, b, n, m, disc)) if mode == "rule" else \
             (lambda a, b: equivalent_program(a, b, n, m))
        assert eq(lhs, rhs), f"rule {rid} is NOT valid"
        best, best_c = None, None
        for seed in SEEDS:
            out = transpile(lhs, basis_gates=BASIS, optimization_level=3, seed_transpiler=seed)
            assert eq(lhs, out), f"Qiskit output for {rid} (seed {seed}) not equivalent!"
            oc = cost(out)
            if best_c is None or total(oc) < total(best_c):
                best, best_c = out, oc
        lc, rc = cost(lhs), cost(rhs)
        if leq(best_c, rc):
            verdict = "found"
        elif best_c == lc:
            verdict = "MISSED (no change)"
        else:
            verdict = "MISSED (partial)"
        rows.append(dict(id=rid, category=cat, mode=mode, note=note, lhs=fmt(lc), rhs=fmt(rc),
                         qiskit_o3=fmt(best_c), verdict=verdict))
        print(f"{rid:3} {verdict:20} lhs[{fmt(lc)}] -> rhs[{fmt(rc)}]  qiskit[{fmt(best_c)}]  {note}")

    with open("results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    missed = sum(r["verdict"].startswith("MISSED") for r in rows if r["category"] != "control")
    tested = sum(r["category"] != "control" for r in rows)
    print(f"\nmissed {missed} of {tested} non-control rules")


if __name__ == "__main__":
    sys.exit(main())
