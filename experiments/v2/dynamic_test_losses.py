"""Why ours loses to qlin on TFIM and the small fan-out (README Section 16.10), looked at after the results.

Those circuits apply one `if` to several qubits (`if c: z a; z b`). superopt/feedforward.py only replaces a conditional block on ONE qubit (_body), so the
gates option leaves them alone, while qlin turns each into CZs. Here every such block is written as one `if` per qubit, which is the same program,
and both forms go through the unchanged optimizer. It is a diagnosis: these circuits are no longer unseen, so a fix has to be tested on others.

  python experiments/v2/dynamic_test_losses.py --seeds 3 --workers 3          # needs dynamic_test.py --part unpack; writes results/dynamic_test_losses.json
"""
import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor

import final_compare as F  # first: sets the paths
from qiskit import QuantumCircuit
from qiskit.circuit import IfElseOp

import any_angle as A
import compare_tools as C
import hardware as hw
import physical_search as P
import time_search as T
from superopt.time_search import search_times

ROWS, OUT = os.path.join(P.RESULTS, "dynamic_test_rows.jsonl.gz"), os.path.join(P.RESULTS, "dynamic_test_losses.json")


def split(circ):
    """(circuit with one `if` per qubit, blocks split): only blocks of one-qubit gates without an else part."""
    out, n = circ.copy_empty_like(), 0
    for inst in circ.data:
        op = inst.operation
        blocks = [b for b in op.blocks if b is not None] if isinstance(op, IfElseOp) else []
        gates = [i for b in blocks for i in b.data if i.operation.name != "barrier"]
        if len(inst.qubits) < 2 or len(blocks) != 1 or any(len(i.qubits) != 1 or i.clbits for i in gates):
            out.append(op, inst.qubits, inst.clbits)
            continue
        n += 1
        for k, q in enumerate(inst.qubits):
            body = QuantumCircuit(1)
            for i in gates:
                if blocks[0].find_bit(i.qubits[0]).index == k:
                    body.append(i.operation, [0])
            if body.data:
                out.append(IfElseOp(op.condition, body), [q], [])
    return out, n


def job(key, seed):
    pre, g, row = P.o3_circuit(key, ""), P._setup(), {}
    for name, circ in (("as_is", pre), ("split", split(pre)[0])):
        A._forget()
        out, d, _ = search_times(circ, hw.TARGET, seed, g["table"], g["alts"], measure=T._measure, gates=F.GATES)
        row[name] = {"us": round(d * 1e6, 3), "if_else": out.count_ops().get("if_else", 0), "legal": C.legal(out), "distance": T.distance(pre, out, seed)}
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    with gzip.open(ROWS, "rt") as fh:
        qlin = {(r["key"], r["seed"]): round(r["tool"]["ns"] / 1e3, 3) for r in map(json.loads, fh) if "error" not in r}
    blocks = {k: split(P.o3_circuit(k, ""))[1] for k in sorted({k for k, _ in qlin})}
    jobs = [(k, s) for k, n in blocks.items() if n for s in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        res = [{"key": k, "seed": s, "blocks": blocks[k], "qlin_us": qlin[k, s], **r} for (k, s), r in zip(jobs, pool.map(job, *zip(*jobs)))]
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    for r in res:
        print(r["key"], r["seed"], "qlin", r["qlin_us"], "as is", r["as_is"]["us"], "split", r["split"]["us"])


if __name__ == "__main__":
    main()
