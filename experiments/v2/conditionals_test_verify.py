"""Check the new version's outputs of the small test (README Section 16.13) by simulation, seed 0, normal version and gates option, every width.

The exact distributions of the measured bits of the input and the output are compared, from |0...0> and from a random product state on the
program's qubits. A qubit whose first operation is a reset starts in |0> in both: like Qiskit, we drop such a reset, since a program starts in |0...0>.
Where the branching simulator of dynamic_pairs.py is too small, the circuits are rewritten with all measurements last and run in Qiskit Aer
(wide_test_verify.py), a Pauli conditioned on a parity first becoming one conditional per bit. Outputs are compiled again here.

  python experiments/v2/conditionals_test_verify.py      # writes results/conditionals_test_verify.json
"""
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import conditionals_test as K
import any_angle as A
import dynamic_pairs as DP
import final_compare as F
import hardware as hw
import numpy as np
import physical_search as P
import time_search as T
import wide_test_verify as V
from qiskit import QuantumCircuit
from qiskit.circuit import Clbit, IfElseOp, Qubit

from superopt.feedforward import one_qubit_conditionals, parity
from superopt.time_search import search_times

OUT = os.path.join(P.RESULTS, "conditionals_test_verify.json")


def pauli(op):
    """X, Y, Z, or a Z rotation by an odd multiple of pi, which is Z up to a phase that no measurement of the branch sees."""
    return op.name in ("x", "y", "z") or op.name == "rz" and abs(math.cos(op.params[0] / 2)) < 1e-12


def single_bits(circ):
    """A Pauli conditioned on the XOR of bits as one conditional per bit: X^(a xor b) = X^a X^b up to a sign."""
    out = circ.copy_empty_like()
    for i in one_qubit_conditionals(circ).data:
        cond = getattr(i.operation, "condition", None)
        if i.operation.name != "if_else" or (isinstance(cond, tuple) and isinstance(cond[0], Clbit)):
            out.append(i)
            continue
        found = parity(circ, cond)
        block = i.operation.blocks[0]
        if found is None or len(i.operation.blocks) > 1 and i.operation.blocks[1] is not None:
            raise ValueError("a condition that is no parity")
        if len(found[0]) > 1 and (len(block.data) != 1 or not pauli(block.data[0].operation)):
            raise ValueError(f"not one Pauli: {[j.operation.name for j in block.data]}")
        bits, want = sorted(found[0]), found[1]
        for k, b in enumerate(bits):                              # the bits' values add up to `want`: all "= 1", the last one flipped when want = 0
            bit = circ.clbits[b]
            body = QuantumCircuit([Qubit()], [bit])
            for j in block.data:
                body.append(j.operation, [0])
            out.append(IfElseOp((bit, want if k == len(bits) - 1 else 1), body), i.qubits, [bit])
    return out


def compared(pre, out):
    """[distance from |0...0>, distance from a random state], and the method."""
    where = out.layout.initial_index_layout(filter_ancillas=True)
    first = {}
    for i in pre.data:
        for q in i.qubits:
            first.setdefault(pre.find_bit(q).index, i.operation.name)
    rng = np.random.default_rng(0)
    angles = {q: rng.uniform(0, math.pi, 3) for q in range(pre.num_qubits) if first.get(q) != "reset"}
    starts = [({}, {}), (angles, {where[q]: a for q, a in angles.items()})]
    if pre.num_qubits <= 11:
        try:
            return [DP.distance(*(DP.distribution(prepared(c, s), list(range(pre.num_clbits))) for c, s in zip((pre, out), pair))) for pair in starts], "branches"
        except DP.TooLarge:
            pass
    a, b = V.deferred(single_bits(pre)), V.deferred(single_bits(out))
    if a is None or b is None:
        return None, "not rewritten"
    res = []
    for s, t in starts:
        x, y = V.distribution(a, s), V.distribution(b, t)
        if x is None or y is None:
            return None, "too wide"
        assert x[0] == y[0], "other bits measured"
        res.append(float(0.5 * np.abs(x[1] - y[1]).sum()))
    return res, "aer"


def prepared(circ, start):
    out = circ.copy_empty_like()
    for q, a in start.items():
        out.u(*a, q)
    for i in circ.data:
        out.append(i)
    return out


def job(key):
    pre, g, rows = P.o3_circuit(key, ""), P._setup(), []
    for arm, gates in (("ours", 0), ("ours_gates", F.GATES)):
        A._forget()
        out, d, _ = search_times(pre, hw.TARGET, 0, g["table"], g["alts"], measure=T._measure, gates=gates)
        try:
            far, how = compared(pre, out)
        except ValueError as e:
            far, how = None, str(e)
        rows.append({"key": key, "arm": arm, "ns": round(d * 1e9, 1), "distance": far, "method": how})
    return rows


def main():
    keys = [c["key"] for c in sorted(K.D.listed(), key=lambda c: c["qubits"])]
    rows = []
    with ProcessPoolExecutor(2) as pool:
        for found in pool.map(job, keys):
            rows += found
            print(*found, sep="\n", flush=True)
    far = [r for r in rows if r["distance"]]
    res = {"outputs": len(rows), "simulated": len(far), "largest": max(max(r["distance"]) for r in far), "not_simulated": [[r["key"], r["arm"], r["method"]] for r in rows if not r["distance"]]}
    with open(OUT, "w") as fh:
        json.dump({**res, "rows": rows}, fh, indent=1)
        fh.write("\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
