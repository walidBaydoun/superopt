"""Independent check of every rule, using only Qiskit Aer (no dynsim.py).

Idea: if two circuits are really interchangeable, then no experiment can tell them
apart. So for each rule we run many random experiments:
  1. set the classical bits to some starting value,
  2. put the qubits in a random state (random rotations + random CX),
  3. run the left side OR the right side of the rule,
  4. rotate every qubit by a random amount and measure it.
Same random experiment for both sides -> the measured distributions must match.
We compare them with the total variation distance (TVD): 0 = identical, 1 = disjoint.
The invalid rules in battery.NEGATIVES must be caught by at least one experiment.
"""
import itertools
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from battery import NEGATIVES, RULES

SHOTS = 20000
TRIALS = 6          # random experiments per classical starting value
THRESHOLD = 0.04    # TVD above this = the two sides behave differently
sim = AerSimulator()
rng = np.random.default_rng(2026)


def experiment(rule, n, m, bits_in, prep, post, mode):
    """Wrap one side of a rule in a random experiment. Extra qubit n is a helper."""
    qc = QuantumCircuit(n + 1, m + n)
    if mode == "rule":
        for b in range(m):                      # 1. classical starting value
            if (bits_in >> b) & 1:
                qc.x(n)
                qc.measure(n, b)
                qc.reset(n)
        for q, (t, p, l) in enumerate(prep["u"]):   # 2. random input state
            qc.u(t, p, l, q)
        for a, b in prep["cx"]:
            qc.cx(a, b)
    qc.compose(rule, qubits=range(n), clbits=range(m), inplace=True)   # 3. the rule
    if mode == "rule":
        for q, (t, p, l) in enumerate(post):        # 4. random measurement basis
            qc.u(t, p, l, q)
            qc.measure(q, m + q)
    return qc


def distribution(qc, keep):
    counts = sim.run(qc, shots=SHOTS, seed_simulator=int(rng.integers(1e9))).result().get_counts()
    dist = {}
    for key, c in counts.items():
        bits = key.replace(" ", "")[::-1]           # bits[i] = classical bit i
        k = "".join(bits[i] for i in keep)
        dist[k] = dist.get(k, 0) + c / SHOTS
    return dist


def tvd(p, q):
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in set(p) | set(q))


def worst_tvd(lhs, rhs, n, m, mode, discard):
    keep = [i for i in range(m) if i not in discard]
    if mode == "rule":
        keep += [m + q for q in range(n)]
    worst = 0.0
    starts = range(2 ** m) if mode == "rule" else [0]
    for bits_in, _ in itertools.product(starts, range(TRIALS if mode == "rule" else 1)):
        prep = {"u": rng.uniform(0, 2 * np.pi, (n, 3)),
                "cx": [tuple(rng.choice(n, 2, replace=False)) for _ in range(n - 1)] if n > 1 else []}
        post = rng.uniform(0, 2 * np.pi, (n, 3))
        a = distribution(experiment(lhs, n, m, bits_in, prep, post, mode), keep)
        b = distribution(experiment(rhs, n, m, bits_in, prep, post, mode), keep)
        worst = max(worst, tvd(a, b))
    return worst


def main():
    ok = True
    print("Invalid rules (must be CAUGHT):")
    for nid, n, m, a, b, mode, disc in NEGATIVES:
        d = worst_tvd(a, b, n, m, mode, disc)
        caught = d > THRESHOLD
        ok &= caught
        print(f"  {nid}: worst TVD = {d:.3f}  {'caught' if caught else 'NOT CAUGHT'}")
    print("Rules (must PASS):")
    for rid, cat, n, m, lhs, rhs, mode, disc, note in RULES:
        d = worst_tvd(lhs, rhs, n, m, mode, disc)
        passed = d <= THRESHOLD
        ok &= passed
        print(f"  {rid:3}: worst TVD = {d:.3f}  {'pass' if passed else 'FAIL'}  {note}")
    print("\nALL GOOD" if ok else "\nSOMETHING DISAGREES - look at the lines above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
