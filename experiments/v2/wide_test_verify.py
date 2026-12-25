"""Check the outputs of the wide test (README Section 16.9) by simulation, seed 0: ours and quspect's, on the circuits with up to 22 qubits.

The exact distribution of the measured bits of the input and of the output are compared, from |0...0> and from a random product state on the program's
qubits (Qiskit Aer's statevector in double precision, no code shared with the rule prover). Every output is compiled again here.
Ours may measure a control early, turn its last gates into conditional ones, or use a measured qubit again. For the simulation the circuits are rewritten
with all measurements last (`deferred`), which gives the same distribution.

  python experiments/v2/wide_test_verify.py --workers 3      # needs wide_test.py --part unpack; writes results/wide_test_verify.json
"""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import final_compare  # noqa: F401  first: sets the paths
import numpy as np
from qiskit import transpile
from qiskit.circuit import Clbit

import any_angle as A
import compare_tools as C
import hardware as hw
import physical_search as P
import time_search as T
from superopt.time_search import search_times

LIMIT = 26                                                       # qubits of an output, those it is only routed through included
DIAGONAL = {"rz", "cz", "rzz", "z", "s", "sdg", "t", "tdg", "p"}
ORIG = os.path.join(P.CKPT, "wide", "orig")
ROWS, OUT = os.path.join(P.CKPT, "wide_test_verify.jsonl"), os.path.join(P.RESULTS, "wide_test_verify.json")


def distribution(circ, start):
    """(bits, probabilities) of the measurements, which are all at the end, or None above LIMIT qubits. start: {qubit: angles of a gate put first}."""
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from qiskit.quantum_info import Statevector
    c, used = hw.compact(circ)
    if c.num_qubits > LIMIT:
        return None
    u, measured, place = QuantumCircuit(c.num_qubits), {}, {q: i for i, q in enumerate(used)}
    for q, angles in start.items():
        if q in place:
            u.u(*angles, place[q])
    for inst in c.data:
        qs = [c.find_bit(q).index for q in inst.qubits]
        if inst.operation.name == "measure":
            measured[c.find_bit(inst.clbits[0]).index] = qs[0]
        elif any(q in measured.values() for q in qs):
            raise ValueError("a gate after a measurement")
        else:
            u.append(inst.operation, qs)
    sim, bits = AerSimulator(method="statevector", max_parallel_threads=1), sorted(measured)
    u = transpile(u, basis_gates=["u", "rz", "sx", "x", "h", "cx", "cz"], optimization_level=0)
    u.save_statevector()
    state = Statevector(np.asarray(sim.run(u).result().get_statevector()))
    return bits, state.probabilities([measured[b] for b in bits])


def deferred(circ):
    """circ without conditionals and with its measurements last (deferred measurement), or None for what is not handled. A measured qubit that has other than
    diagonal gates later is copied by a CX to a new qubit, which keeps the bit; a reset qubit goes on as a new one."""
    from qiskit import QuantumCircuit
    ops, touched, copy = [], set(), set()                           # copy: positions of the measurements that need a new qubit
    index = lambda qs: [circ.find_bit(q).index for q in qs]         # noqa: E731
    for i, inst in enumerate(circ.data):
        op, qs = inst.operation, index(inst.qubits)
        if op.name == "if_else":
            cond, blocks = op.condition, [b for b in op.blocks if b is not None]
            bit, want = cond if isinstance(cond, tuple) else (getattr(cond, "var", None), 1)
            if not isinstance(bit, Clbit) or len(blocks) != 1 or any(j.clbits or j.operation.name in ("reset", "if_else") for j in blocks[0].data):
                return None
            for j in blocks[0].data:
                ops.append((i, j.operation, [qs[blocks[0].find_bit(q).index] for q in j.qubits], bit, int(want)))
        elif op.name not in ("barrier", "delay"):
            ops.append((i, op, qs, inst.clbits[0] if inst.clbits else None, None))
    for i, op, qs, *_ in reversed(ops):
        if op.name == "measure":
            if qs[0] in touched:
                copy.add(i)
            touched.add(qs[0])                                      # a wire keeps one bit only
        elif op.name not in DIAGONAL:
            touched.update(qs)
    n = circ.num_qubits + len(copy) + sum(op.name == "reset" for _, op, *_ in ops)
    out, held, fresh, wire = QuantumCircuit(n), {}, circ.num_qubits, list(range(circ.num_qubits))
    out.add_bits(circ.clbits)
    for i, op, qs, bit, want in ops:
        on = [wire[q] for q in qs]
        if op.name == "measure":
            if bit in held:
                return None
            held[bit] = on[0]
            if i in copy:
                out.cx(on[0], fresh)
                held[bit], fresh = fresh, fresh + 1
        elif op.name == "reset":
            wire[qs[0]], fresh = fresh, fresh + 1
        elif want is not None:
            if bit not in held:
                return None
            out.append(op.control(1, ctrl_state=want), [held[bit], *on])
        else:
            out.append(op, on)
    for bit, q in held.items():
        out.measure(q, bit)
    return out


def job(key):
    path = os.path.join(ORIG, key + ".qpy")
    pre, g = P.o3_circuit(key, path), P._setup()
    A._forget()
    out = search_times(pre, hw.TARGET, 0, g["table"], g["alts"], measure=T._measure)[0]
    outs = {"ours": (out, out.layout.initial_index_layout(filter_ancillas=True))}
    for name, c in C.inputs(key, path).items():
        o, _, _, start = C.quspect(c, 0)
        outs["quspect." + name] = (o, start)
    rng, row = np.random.default_rng(0), {"legal": {n: C.legal(o) for n, (o, _) in outs.items()}}
    angles = {i: rng.uniform(0, math.pi, 3) for i in range(pre.num_qubits)}
    flat = deferred(pre)
    want = [None] if flat is None else [distribution(flat, a) for a in ({}, angles)]
    for name, (o, start) in outs.items():
        o = deferred(o)
        got = [None] if o is None else [distribution(o, a) for a in ({}, {start[i]: v for i, v in angles.items()})]
        if None in want or None in got:
            row[name] = "not simulated"
        elif any(a[0] != b[0] for a, b in zip(want, got)):
            row[name] = "other bits measured"
        else:
            row[name] = [float(0.5 * np.abs(a[1] - b[1]).sum()) for a, b in zip(want, got)]
    return key, row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    done = {}
    if os.path.exists(ROWS):
        with open(ROWS) as fh:
            done = dict(map(json.loads, fh))
    with open(os.path.join(P.RESULTS, "wide_test_circuits.json")) as fh:
        found = json.load(fh)
    small = [c["key"] for c in sorted(found["circuits"], key=lambda c: c["ops"]) if c["qubits"] <= 22]
    with ProcessPoolExecutor(args.workers) as pool, open(ROWS, "a") as fh:
        for f in as_completed([pool.submit(job, k) for k in small if k not in done]):
            key, row = f.result()
            done[key] = row
            fh.write(json.dumps([key, row]) + "\n")
            fh.flush()
            print(key, row, flush=True)
    res = {"circuits": len(done), "not_legal": [k for k, r in done.items() if not all(r["legal"].values())]}
    for arm in ("ours", "quspect"):
        got = {(k, n): v for k, r in done.items() for n, v in r.items() if n.startswith(arm)}
        far = {k: v for k, v in got.items() if isinstance(v, list)}
        res[arm] = {"outputs": len(got), "simulated": len(far), "largest": max((max(v) for v in far.values()), default=None),
                    "over_1e-9": [[*k, v] for k, v in far.items() if max(v) > 1e-9], "not_simulated": [[*k, v] for k, v in got.items() if not isinstance(v, list)]}
    with open(OUT, "w") as fh:
        json.dump({**res, "rows": done}, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
