"""Check the outputs of the wide test (README Section 16.9) by simulation, seed 0: ours and quspect's, on the circuits with up to 22 qubits.

The exact distribution of the measured bits of the input and of the output are compared, from |0...0> and from a random product state on the program's
qubits (mapping_search._exact_distribution: a statevector, no code shared with the rule prover). Every output is compiled again here.
Ours may measure a control early and turn its last gates into conditional ones. For the simulation these are controlled by the qubit again and
all measurements go last (deferred measurement, `deferred`), which is exact when a measured qubit only has gates that are diagonal on it afterwards.

  python experiments/v2/wide_test_verify.py --workers 3      # needs wide_test.py --part unpack; writes results/wide_test_verify.json
"""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import final_compare  # noqa: F401  first: sets the paths
import numpy as np

import any_angle as A
import compare_tools as C
import hardware as hw
import mapping_search as M
import physical_search as P
import time_search as T
from superopt.time_search import search_times

LIMIT = 24                                                       # qubits of an output, those it is only routed through included
ORIG = os.path.join(P.CKPT, "wide", "orig")
ROWS, OUT = os.path.join(P.CKPT, "wide_test_verify.jsonl"), os.path.join(P.RESULTS, "wide_test_verify.json")


def deferred(circ):
    """circ without conditionals and with its measurements last, or None where that is not exact."""
    out, held = circ.copy_empty_like(), {}                         # held: classical bit -> the measured qubit
    for inst in circ.data:
        op, qs = inst.operation, list(inst.qubits)
        if op.name in ("barrier", "delay"):
            continue
        if op.name == "measure":
            if inst.clbits[0] in held or qs[0] in held.values():
                return None
            held[inst.clbits[0]] = qs[0]
        elif op.name == "if_else":
            cond, blocks = op.condition, [b for b in op.blocks if b is not None]
            bit, want = cond if isinstance(cond, tuple) else (getattr(cond, "var", None), 1)
            if bit not in held or len(blocks) != 1 or any(i.clbits or i.operation.name in ("reset", "if_else") for i in blocks[0].data):
                return None
            for i in blocks[0].data:
                on = [qs[blocks[0].find_bit(q).index] for q in i.qubits]
                if any(q in held.values() for q in on):
                    return None
                out.append(i.operation.control(1, ctrl_state=int(want)), [held[bit], *on])
        elif op.name == "reset" or any(q in held.values() for q in qs) and op.name not in ("rz", "cz", "rzz", "z", "s", "sdg", "t", "tdg", "p"):
            return None
        else:
            out.append(op, qs)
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
    want = [M._exact_distribution(pre, a, LIMIT) for a in ({}, angles)]
    for name, (o, start) in outs.items():
        o = deferred(o)
        got = [None] if o is None else [M._exact_distribution(o, a, LIMIT) for a in ({}, {start[i]: v for i, v in angles.items()})]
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
    small = [c["key"] for c in (found["circuits"] if isinstance(found, dict) else found) if c["qubits"] <= 22]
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
