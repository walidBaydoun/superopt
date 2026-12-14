"""Independent re-check of every rule in experiments/rules/rules.json.

The rules were found and proved with superopt/semantics.py + superopt/verifier.py. This
script checks them again with benchmarks/program_sim.py, which shares no code with them:
each side is turned into a Qiskit circuit (superopt.qiskit_io.to_qiskit) and its full
channel is computed from Qiskit's own gate matrices, then compared (with the discarded bit
forgotten where the rule needs it).

    python experiments/recheck_rules.py               # every rule size 2-3 + 5,000 random of size 4 (~15 min)
    python experiments/recheck_rules.py --all         # every rule (~4 h at ~0.1 s per rule)
    python experiments/recheck_rules.py 2000          # a random sample of 2000
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.append(ROOT)

from program_sim import equivalent_rule  # noqa: E402
from superopt.qiskit_io import to_qiskit  # noqa: E402

N_QUBITS, N_CLBITS = 3, 2


def as_circuit(ops):
    qc = to_qiskit(tuple(tuple(o) for o in ops))
    if qc.num_qubits < N_QUBITS or qc.num_clbits < N_CLBITS:          # pad to 3 qubits, 2 bits
        from qiskit import QuantumCircuit
        full = QuantumCircuit(N_QUBITS, N_CLBITS)
        full.compose(qc, qubits=range(qc.num_qubits), clbits=range(qc.num_clbits), inplace=True)
        qc = full
    return qc


def main(sample=None):
    rules = json.load(open(os.path.join(ROOT, "experiments", "rules", "rules.json")))
    rng = np.random.default_rng(435)
    if sample == "all":
        idx = list(range(len(rules)))
    elif sample:
        idx = list(rng.choice(len(rules), size=min(sample, len(rules)), replace=False))
    else:
        small = [i for i, r in enumerate(rules) if len(r["lhs"]) <= 3]
        big = [i for i, r in enumerate(rules) if len(r["lhs"]) > 3]
        idx = small + list(rng.choice(big, size=min(5000, len(big)), replace=False))
        print(f"checking all {len(small)} rules of size 2-3 and 5,000 random rules of size 4")
    t, bad = time.time(), []
    for k, i in enumerate(idx):
        r = rules[int(i)]
        d = () if r["discard"] is None else (r["discard"],)
        if not equivalent_rule(as_circuit(r["lhs"]), as_circuit(r["rhs"]), N_QUBITS, N_CLBITS, discard_bits=d):
            bad.append(r)
        if (k + 1) % 10000 == 0:
            print(f"  {k + 1} checked, {len(bad)} failed ({time.time() - t:.0f}s)", flush=True)
    print(f"re-checked {len(idx)} rules independently: {len(bad)} failed ({time.time() - t:.0f}s)")
    for r in bad[:10]:
        print("  FAILED:", r["lhs"], "->", r["rhs"], "discard", r["discard"])
    return 1 if bad else 0


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    sys.exit(main("all" if arg == "--all" else int(arg) if arg else None))
