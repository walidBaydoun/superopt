"""Independent re-check of the exhaustive search with Qiskit Aer only.

Samples rewrites from enum_*.csv (all highlighted ones + a random sample), rebuilds both
sides from their printed form, and runs random experiments (random classical start value,
random input state, random measurement basis). Also corrupts rules on purpose (drop one
operation from the right side); those the exact checker calls invalid must be caught here.
"""
import csv
import re
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from dynsim2 import equivalent_rule

SHOTS, TRIALS, THRESHOLD = 20000, 2, 0.05
sim = AerSimulator()
rng = np.random.default_rng(99)


def parse(text, n, m):
    qc = QuantumCircuit(n, m)
    if text == "(nothing)":
        return qc
    for part in text.split("; "):
        if mm := re.fullmatch(r"(h|s|sdg|x|z|reset) q(\d)", part):
            getattr(qc, mm[1])(int(mm[2]))
        elif mm := re.fullmatch(r"cx q(\d),q(\d)", part):
            qc.cx(int(mm[1]), int(mm[2]))
        elif mm := re.fullmatch(r"measure q(\d)->c(\d)", part):
            qc.measure(int(mm[1]), int(mm[2]))
        elif mm := re.fullmatch(r"if\(c(\d)\) (x|z) q(\d)", part):
            with qc.if_test((qc.clbits[int(mm[1])], 1)):
                getattr(qc, mm[2])(int(mm[3]))
        else:
            raise ValueError(part)
    return qc


def experiment(rule, n, m, bits_in, prep, post):
    qc = QuantumCircuit(n + 1, m + n)
    for b in range(m):
        if (bits_in >> b) & 1:
            qc.x(n)
            qc.measure(n, b)
            qc.reset(n)
    for q, (t, p, l) in enumerate(prep["u"]):
        qc.u(t, p, l, q)
    for a, b in prep["cx"]:
        qc.cx(a, b)
    qc.compose(rule, qubits=range(n), clbits=range(m), inplace=True)
    for q, (t, p, l) in enumerate(post):
        qc.u(t, p, l, q)
        qc.measure(q, m + q)
    return qc


def tvd(a, b):
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def worst_tvd(lhs, rhs, n, m):
    """All experiments for one rule go to Aer in one batch (runs in parallel)."""
    circs = []
    for bits_in in range(2 ** m):
        for _ in range(TRIALS):
            prep = {"u": rng.uniform(0, 2 * np.pi, (n, 3)),
                    "cx": [tuple(int(x) for x in rng.choice(n, 2, replace=False)) for _ in range(n - 1)]}
            post = rng.uniform(0, 2 * np.pi, (n, 3))
            circs += [experiment(lhs, n, m, bits_in, prep, post), experiment(rhs, n, m, bits_in, prep, post)]
    res = sim.run(circs, shots=SHOTS, seed_simulator=int(rng.integers(1e9))).result()
    ds = [{k.replace(" ", ""): v / SHOTS for k, v in res.get_counts(i).items()} for i in range(len(circs))]
    return max(tvd(ds[i], ds[i + 1]) for i in range(0, len(ds), 2))


HIGHLIGHT = [
    "measure q0->c0; reset q1; cx q0,q1; if(c0) x q1",
    "measure q0->c0; h q0; cx q1,q0; if(c0) z q1",
    "reset q0; if(c0) x q0; measure q0->c0",
    "reset q0; cx q1,q0; cx q0,q1; reset q1",
    "measure q0->c0; x q0; measure q0->c0",
    "measure q0->c1; if(c0) x q0; measure q0->c1",
]


def main():
    files = [("enum_n2_m2_k4.csv", 2, 2, 14), ("enum_n3_m2_k3.csv", 3, 2, 10)]
    ok = True
    checked = caught = corrupted = 0
    for fname, n, m, k in files:
        rows = [r for r in csv.DictReader(open(fname)) if r["dynamic"] != "unitary-only" and r["qiskit"] == "MISSED"]
        pick = [r for r in rows if r["lhs"] in HIGHLIGHT]
        rest = [r for r in rows if r["lhs"] not in HIGHLIGHT]
        pick += [rest[i] for i in rng.choice(len(rest), size=min(k, len(rest)), replace=False)]
        for r in pick:
            lhs, rhs = parse(r["lhs"], n, m), parse(r["rhs"], n, m)
            d = worst_tvd(lhs, rhs, n, m)
            checked += 1
            if d > THRESHOLD:
                ok = False
                print(f"  DISAGREES (TVD {d:.3f}): {r['lhs']} -> {r['rhs']}")
            print(f"  {'ok ' if d <= THRESHOLD else 'BAD'} worst TVD {d:.3f}: {r['lhs']}  ->  {r['rhs']}", flush=True)
        # corrupted rules: drop one op from the right side (or add an X if it is empty)
        for r in [rest[i] for i in rng.choice(len(rest), size=6, replace=False)]:
            lhs = parse(r["lhs"], n, m)
            parts = [] if r["rhs"] == "(nothing)" else r["rhs"].split("; ")
            bad_txt = "; ".join(parts[1:]) if len(parts) > 1 else "x q0"
            bad = parse(bad_txt or "x q0", n, m)
            if equivalent_rule(lhs, bad, n, m):
                continue                      # corruption happened to stay valid; skip
            corrupted += 1
            d = worst_tvd(lhs, bad, n, m)
            print(f"  corrupted: worst TVD {d:.3f}: {r['lhs']}  ->  {bad_txt}", flush=True)
            if d > THRESHOLD:
                caught += 1
            else:
                ok = False
                print(f"  corrupted rule NOT caught (TVD {d:.3f}): {r['lhs']} -> {bad_txt}")
    print(f"\nAer re-checked {checked} rules from the search: {'all pass' if ok else 'see above'}")
    print(f"corrupted rules caught: {caught}/{corrupted}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
