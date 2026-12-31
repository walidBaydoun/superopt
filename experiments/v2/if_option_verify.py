"""A second check of the outputs of if_option_test.py, with a simulator that shares no code with superopt/ or dynamic_pairs.py

Every kept output of 2.1, the option, both under IBM's rules, and qlin (after level 3) is run exactly from |0...0> and its distribution over the program's bits is compared with the program's.
Mid-circuit measurements and resets split the state; too large means more than QUBITS wires or MOST branches times amplitudes.

  python experiments/v2/if_option_verify.py --workers 4
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(os.path.dirname(HERE), "checkpoints", "v2", "if_option_outputs")
RESULT = os.path.join(HERE, "results", "if_option_verify.json")
ARMS, QUBITS, MOST = ("v21", "new", "v21_ibm", "new_ibm", "qlin"), 15, 2**24


def value(e, b):
    """A classical expression, b: {bit: 0 or 1}."""
    kind = type(e).__name__
    if kind == "Var":
        return b.get(e.var, 0) if type(e.var).__name__ == "Clbit" else sum(b.get(x, 0) << i for i, x in enumerate(e.var))
    if kind == "Value":
        return int(e.value)
    if kind == "Cast":
        return value(e.operand, b)
    if kind == "Unary":
        v = value(e.operand, b)
        return 1 - int(bool(v)) if e.op.name == "LOGIC_NOT" else 2 ** getattr(e.type, "width", 1) - 1 - v
    if kind == "Index":
        return value(e.target, b) >> value(e.index, b) & 1
    x, y, op = value(e.left, b), value(e.right, b), e.op.name
    return int({"BIT_AND": x & y, "BIT_OR": x | y, "BIT_XOR": x ^ y, "LOGIC_AND": bool(x) and bool(y), "LOGIC_OR": bool(x) or bool(y), "EQUAL": x == y, "NOT_EQUAL": x != y,
                "LESS": x < y, "LESS_EQUAL": x <= y, "GREATER": x > y, "GREATER_EQUAL": x >= y}[op])


def answers(circ, bits):
    """{values of the first `bits` bits: probability}, or None if too large."""
    used = sorted({circ.find_bit(q).index for i in circ.data if i.operation.name not in ("barrier", "delay") for q in i.qubits})
    if len(used) > QUBITS:
        return None
    axis, n = {circ.qubits[q]: k for k, q in enumerate(used)}, len(used)
    start = np.zeros((2,) * n, complex)
    start[(0,) * n] = 1
    outer = circ.clbits

    def merged(cur):
        """States with the same bits stay apart (a mixture), except when they are the same state up to a factor."""
        return [(b, p) for b, p in cur if np.vdot(p, p).real > 1e-14]

    def go(data, qs, cs, cur):
        for ins in data:
            op, name = ins.operation, ins.operation.name
            if name in ("barrier", "delay", "id"):
                continue
            ax, cb = [qs[q] for q in ins.qubits], [cs.get(c, c) for c in ins.clbits]
            if name in ("measure", "reset"):
                new = []
                for b, p in cur:
                    for v in (0, 1):
                        z, at = np.zeros_like(p), [slice(None)] * n
                        at[ax[0]] = v
                        piece = p[tuple(at)]
                        if name == "reset":
                            at[ax[0]] = 0
                        z[tuple(at)] = piece
                        new.append(({**b, cb[0]: v} if name == "measure" else b, z))
                cur = merged(new)
                if len(cur) * 2**n > MOST:
                    raise MemoryError
            elif name == "store":
                cur = [({**b, op.lvalue.var: value(op.rvalue, b)}, p) for b, p in cur]
            elif name == "if_else":
                cond, new = op.condition, []
                for b, p in cur:
                    if isinstance(cond, tuple):
                        t, v = cond
                        yes = (b.get(t, 0) if type(t).__name__ == "Clbit" else sum(b.get(x, 0) << i for i, x in enumerate(t))) == int(v)
                    else:
                        yes = bool(value(cond, b))
                    block = op.blocks[0] if yes else op.blocks[1] if len(op.blocks) > 1 else None
                    new += [(b, p)] if block is None else go(block.data, dict(zip(block.qubits, ax)), dict(zip(block.clbits, cb)), [(b, p)])
                cur = new
            else:
                k, u = len(ax), op.to_matrix().reshape((2,) * (2 * len(ax)))
                src = [ax[k - 1 - i] for i in range(k)]
                cur = [(b, np.moveaxis(np.tensordot(u, p, axes=(list(range(k, 2 * k)), src)), list(range(k)), src)) for b, p in cur]
        return cur
    out = {}
    try:
        for b, p in go(circ.data, axis, {}, [({}, start)]):
            k = tuple(b.get(c, 0) for c in outer[:bits])
            out[k] = out.get(k, 0) + np.vdot(p, p).real
    except MemoryError:
        return None
    return out


def one(path):
    from qiskit import qpy
    from qiskit.circuit import QuantumCircuit  # noqa: F401
    with open(path, "rb") as fh:
        pre, out = qpy.load(fh)
    a = answers(pre, pre.num_clbits)
    b = answers(out, pre.num_clbits) if a is not None else None
    if b is None:
        return [os.path.basename(path)[:-4], None]
    return [os.path.basename(path)[:-4], float(sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2)]


def main():
    from multiprocessing import get_context
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    files = sorted(f for f in glob.glob(os.path.join(OUTPUTS, "*.qpy")) if f[:-4].rsplit(".", 1)[1] in ARMS)
    with get_context("spawn").Pool(a.workers) as pool:
        rows = sorted(pool.imap_unordered(one, files, chunksize=2))
    res = {"outputs": len(rows)}
    for arm in ARMS:
        mine = [(d, f) for f, d in rows if f.rsplit(".", 1)[1] == arm]
        sim = [x for x in mine if x[0] is not None]
        res[arm] = {"outputs": len(mine), "simulated": len(sim), "largest_distance": max(sim, default=None), "above_1e-6": [f for d, f in sim if d > 1e-6]}
    res["too_large"] = sorted({f.split(".")[0] for f, d in rows if d is None})
    with open(RESULT, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
