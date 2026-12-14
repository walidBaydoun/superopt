"""Routing gap: Qiskit's layout step ignores two-qubit gates inside if-blocks.
Fix tested: choose the initial layout from a 'flattened' copy (if-bodies inlined), then
route the real dynamic circuit with that layout. Gate set = IBM's (rz, sx, x, cx)."""
import warnings

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap

warnings.filterwarnings("ignore")
BASIS = ["rz", "sx", "x", "cx", "measure", "reset", "if_else"]


def twoq(c):
    n = 0
    for inst in c.data:
        op = inst.operation
        if getattr(op, "blocks", None):
            for blk in op.blocks:
                if blk is not None:
                    n += twoq(blk)
        elif op.num_qubits == 2:
            n += 1
    return n


def flatten(qc):
    """Copy of qc with every if-body inlined unconditionally (only used to pick a layout)."""
    out = QuantumCircuit(*qc.qregs, *qc.cregs)

    def emit(circ, qmap, cmap):
        for inst in circ.data:
            op = inst.operation
            qs = [qmap[circ.find_bit(q).index] for q in inst.qubits]
            cs = [cmap[circ.find_bit(c).index] for c in inst.clbits]
            if getattr(op, "blocks", None):
                for blk in op.blocks:
                    if blk is not None:
                        emit(blk, qs, cs)
            else:
                out.append(op, [out.qubits[i] for i in qs], [out.clbits[i] for i in cs])

    emit(qc, list(range(qc.num_qubits)), list(range(qc.num_clbits)))
    return out


def make(n, seed, n_out=3, n_in=8):
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n, 1)
    for _ in range(n_out):
        a, b = rng.choice(n, 2, replace=False)
        qc.cx(int(a), int(b))
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        for _ in range(n_in):
            a, b = rng.choice(n, 2, replace=False)
            qc.cx(int(a), int(b))
            qc.h(int(b))
    return qc


def best(qc, cmap, **kw):
    return min((transpile(qc, coupling_map=cmap, basis_gates=BASIS, optimization_level=3,
                          seed_transpiler=s, **kw) for s in range(5)), key=twoq)


def main():
    line = CouplingMap.from_line(7)
    tot_d = tot_f = 0
    for seed in range(12):
        qc = make(7, seed)
        default = best(qc, line)
        flat = transpile(flatten(qc), coupling_map=line, basis_gates=BASIS, optimization_level=3,
                         seed_transpiler=0)
        lay = flat.layout.initial_virtual_layout(filter_ancillas=True)
        fixed = best(qc, line, initial_layout=[lay[q] for q in qc.qubits])
        tot_d += twoq(default)
        tot_f += twoq(fixed)
        print(f"circuit {seed:2}: CX default={twoq(default):3}   layout-from-flattened={twoq(fixed):3}")
    print(f"TOTAL CX: default {tot_d}, fixed {tot_f}  ({100 * (tot_d - tot_f) / tot_d:.1f}% fewer)")


if __name__ == "__main__":
    main()
