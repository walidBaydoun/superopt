"""Check quspect's and qlin's outputs on the blind test's circuits (README Section 16.7), seed 0.

Every output is checked against Kingston's gates and couplers, and simulated exactly where it is small enough
(compare_tools.verify_job). That simulation has no measurement or reset inside a conditional block, so the circuits
that have one are simulated here with one state per measurement record; our own outputs of them are checked too.

  python experiments/v2/blind_test_verify.py --workers 4        # needs blind_test.py --part unpack; writes results/blind_test_verify.json
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import final_compare as F  # first: sets the paths
import numpy as np
from qiskit.circuit.classical import expr
from standard_suites import _load

import any_angle as A
import blind_test as B
import compare_tools as C
import hardware as hw
import physical_search as P
import time_search as T
from superopt.time_search import search_times

ROWS = os.path.join(P.CKPT, "blind_test_verify.jsonl")
OUT = os.path.join(P.RESULTS, "blind_test_verify.json")
BINARY = {"BIT_AND": lambda a, b: a & b, "BIT_OR": lambda a, b: a | b, "BIT_XOR": lambda a, b: a ^ b, "LOGIC_AND": lambda a, b: a and b,
          "LOGIC_OR": lambda a, b: a or b, "EQUAL": lambda a, b: a == b, "NOT_EQUAL": lambda a, b: a != b}


def _value(cond, record, index):
    """The value of a condition for one measurement record."""
    def bits(v):
        return sum(record[index[b]] << i for i, b in enumerate(v)) if hasattr(v, "__len__") else record[index[v]]
    if isinstance(cond, tuple):
        return bits(cond[0]) == int(cond[1])
    if isinstance(cond, expr.Var):
        return bits(cond.var)
    if isinstance(cond, expr.Value):
        return cond.value
    if isinstance(cond, expr.Cast):
        return _value(cond.operand, record, index)
    if isinstance(cond, expr.Index):
        return (_value(cond.target, record, index) >> _value(cond.index, record, index)) & 1
    if isinstance(cond, expr.Unary):
        if cond.op.name != "LOGIC_NOT":                              # BIT_NOT needs the width; no circuit here has it
            raise NotImplementedError(cond.op.name)
        return int(not _value(cond.operand, record, index))
    return int(BINARY[cond.op.name](_value(cond.left, record, index), _value(cond.right, record, index)))


def records(circ):
    """Exact probabilities of the classical bits from |0>, with any operation allowed inside a conditional block."""
    used = sorted({circ.find_bit(q).index for inst in circ.data for q in inst.qubits})
    place = {u: i for i, u in enumerate(used)}
    zero = np.zeros((2,) * len(used), complex)
    zero[(0,) * len(used)] = 1

    def run(c, qubit, clbit, states):
        for inst in c.data:
            op, qs, new = inst.operation, [qubit[q] for q in inst.qubits], []
            if op.name in ("barrier", "delay"):
                continue
            for v, rec in states:
                if op.name in ("measure", "reset"):
                    for x in (0, 1):
                        w = np.moveaxis(v, qs[0], 0).copy()
                        w[1 - x] = 0
                        if (abs(w) ** 2).sum() < 1e-14:
                            continue
                        if op.name == "measure":
                            i = clbit[inst.clbits[0]]
                            new.append((np.moveaxis(w, 0, qs[0]), rec[:i] + (x,) + rec[i + 1:]))
                        else:
                            new.append((np.moveaxis(w[::-1] if x else w, 0, qs[0]), rec))
                elif op.name == "if_else":
                    body = op.blocks[0] if _value(op.condition, rec, clbit) else (op.blocks[1] if len(op.blocks) > 1 else None)
                    if body is None:
                        new.append((v, rec))
                    else:
                        inner = {**clbit, **{b: clbit[a] for b, a in zip(body.clbits, inst.clbits)}}
                        new += run(body, {b: qubit[a] for b, a in zip(body.qubits, inst.qubits)}, inner, [(v, rec)])
                else:
                    k, axes = len(qs), qs[::-1]                      # Qiskit's first qubit is the last axis of its matrix
                    w = np.tensordot(op.to_matrix().reshape((2,) * (2 * k)), v, axes=(list(range(k, 2 * k)), axes))
                    new.append((np.moveaxis(w, list(range(k)), axes), rec))
            states = new
        return states
    out = {}
    for v, rec in run(circ, {q: place.get(i) for i, q in enumerate(circ.qubits)}, {b: i for i, b in enumerate(circ.clbits)}, [(zero, (0,) * circ.num_clbits)]):
        out[rec] = out.get(rec, 0) + float((abs(v) ** 2).sum())
    return out


def _apart(a, b):
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def job(key):
    path = os.path.join(B.ORIG, key + ".qpy")
    if not C._operations_in_branches(_load(path)):
        return key, C.verify_job(key, path, 0)
    pre, g = P.o3_circuit(key, ""), P._setup()
    want, outs = records(pre), {"qlin." + n: P.plain(c, 0)[0] for n, c in C.qlin_programs(key).items()}
    for gates in (0, 4):
        A._forget()
        outs["ours_gates" if gates else "ours"] = search_times(pre, hw.TARGET, 0, g["table"], g["alts"], measure=T._measure, gates=gates)[0]
    return key, {"measurement_in_a_block": True, "legal": {n: C.legal(c) for n, c in outs.items()}, **{n: [_apart(want, records(c))] for n, c in outs.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    done = {}
    if os.path.exists(ROWS):
        with open(ROWS) as fh:
            done = dict(map(json.loads, fh))
    todo = [c["key"] for c in sorted(B.circuits("run"), key=lambda c: c["ops"]) if c["key"] not in done]
    with ProcessPoolExecutor(args.workers) as pool, open(ROWS, "a") as fh:
        for f in as_completed([pool.submit(job, k) for k in todo]):
            key, row = f.result()
            done[key] = row
            fh.write(json.dumps([key, row]) + "\n")
            fh.flush()
    far = {k: max(max(v) for v in r.values() if isinstance(v, list)) for k, r in done.items() if any(isinstance(v, list) for v in r.values())}
    res = {"circuits": len(done), "not_legal": [k for k, r in done.items() if not all(r["legal"].values())], "simulated": len(far),
           "over_1e-9": {k: v for k, v in far.items() if v > 1e-9}, "not_simulated": sorted(set(done) - set(far)), "rows": done}
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
