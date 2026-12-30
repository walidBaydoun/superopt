"""Exact simulation of small circuits with measurements, resets, conditionals and copies of bits, and a check of a compiled circuit by it.

This check knows nothing about the rules, the router or the proofs. It compares the distribution of the measured bits, so it also covers
what no proof covers: Qiskit's own passes, which run after the search.
"""
import math

import numpy as np
from qiskit import ClassicalRegister
from qiskit.circuit import CircuitError, Gate
from qiskit.circuit.classical import expr
from qiskit.quantum_info import Operator

from .qiskit_fixes import condition_clbits


def _value(e, bits, circ):
    """A classical expression (or a (bit or register, value) condition) on every branch."""
    find = lambda c: bits[:, circ.find_bit(c).index].astype(object)                             # noqa: E731
    reg = lambda r: sum(find(c) * (1 << i) for i, c in enumerate(r))                            # noqa: E731
    if isinstance(e, tuple):
        return (reg(e[0]) if isinstance(e[0], ClassicalRegister) else find(e[0])) == int(e[1])
    if isinstance(e, expr.Var):
        return reg(e.var) if isinstance(e.var, ClassicalRegister) else find(e.var)
    if isinstance(e, expr.Value):
        return np.full(len(bits), int(e.value), dtype=object)
    if isinstance(e, expr.Cast):
        return _value(e.operand, bits, circ)
    if isinstance(e, expr.Unary) and e.op.name == "LOGIC_NOT":
        return 1 - _value(e.operand, bits, circ).astype(bool).astype(int).astype(object)
    if isinstance(e, expr.Unary) and e.op.name == "BIT_NOT":
        ones = (1 << getattr(e.type, "width", 1)) - 1                 # a Bool has one bit
        return _value(e.operand, bits, circ).astype(int).astype(object) ^ ones
    a, b = _value(e.left, bits, circ), _value(e.right, bits, circ)
    return {"BIT_XOR": lambda: a ^ b, "BIT_AND": lambda: a & b, "BIT_OR": lambda: a | b,
            "LOGIC_AND": lambda: (a != 0) & (b != 0), "LOGIC_OR": lambda: (a != 0) | (b != 0),
            "EQUAL": lambda: a == b, "NOT_EQUAL": lambda: a != b}[e.op.name]()


class NotSimulated(Exception):
    """This simulator cannot run the circuit."""


class TooLarge(NotSimulated):
    pass


def distribution(circ, outputs, limit=2**25, work=math.inf):
    """{values of the outputs clbits: probability}, exact, from |0...0>, on the qubits circ uses. A
    measurement whose qubit and bit are not used again is read off at the end; every other one splits
    the state into branches (psi: one row per branch, not normalized). TooLarge above `limit` amplitudes,
    or if the gates change more than `work` amplitudes in all."""
    used = sorted({circ.find_bit(q).index for inst in circ.data for q in inst.qubits if inst.operation.name != "barrier"})
    n = len(used)
    final, busy = {}, set()                              # instruction index -> (qubit, bit)
    for i in range(len(circ.data) - 1, -1, -1):
        inst = circ.data[i]
        op = inst.operation
        if op.name in ("barrier", "delay"):
            continue
        wires = set(inst.qubits) | set(inst.clbits)
        if op.name == "if_else":
            wires |= set(condition_clbits(op))
        elif op.name == "store":
            wires |= {op.lvalue.var} | {v.var for v in expr.iter_vars(op.rvalue)}
        if op.name == "measure" and not wires & busy:
            final[i] = (used.index(circ.find_bit(inst.qubits[0]).index), circ.find_bit(inst.clbits[0]).index)
        busy |= wires

    def fits(rows):
        if rows * 2**n > limit:
            raise TooLarge(f"{n} qubits, {rows} branches")

    fits(1)
    psi, bits = np.zeros((1, 2**n), complex), np.zeros((1, circ.num_clbits), np.uint8)
    psi[0, 0] = 1

    def value(e):
        try:
            return _value(e, bits, circ)
        except (KeyError, AttributeError) as error:
            raise NotSimulated(f"the expression {e}") from error

    done = 0

    def gate(rows, mat, qs):
        nonlocal psi, done
        k, t = len(qs), psi[rows]
        done += t.size
        if done > work:
            raise TooLarge(f"more than {work} steps")
        if np.count_nonzero(mat - np.diag(np.diagonal(mat))) == 0:          # only phases: rz, cz, t, ...
            t = t.reshape([-1] + [2] * n)
            for v, phase in enumerate(np.diagonal(mat)):
                if phase != 1:
                    at = [slice(None)] * (n + 1)
                    for j, q in enumerate(qs):
                        at[n - q] = v >> j & 1                              # axis 0 is the branch
                    t[tuple(at)] *= phase
        elif k == 1:
            t = t.reshape(len(t), -1, 2, 2**qs[0])
            zero, one = t[:, :, 0], t[:, :, 1]
            t[:, :, 0], t[:, :, 1] = mat[0, 0] * zero + mat[0, 1] * one, mat[1, 0] * zero + mat[1, 1] * one
        else:
            axes = [n - q for q in reversed(qs)]
            t = np.moveaxis(t.reshape([-1] + [2] * n), axes, range(1, k + 1))
            shape = t.shape
            t = np.einsum("ab,rbc->rac", mat, t.reshape(shape[0], 2**k, -1)).reshape(shape)
            t = np.moveaxis(t, range(1, k + 1), axes)
        psi[rows] = t.reshape(len(t), -1)

    def split(q, c, reset=False):
        nonlocal psi, bits
        fits(2 * len(psi))
        one = (np.arange(2**n) >> q) & 1 == 1
        p0, p1, b0, b1 = np.where(one, 0, psi), np.where(one, psi, 0), bits.copy(), bits.copy()
        if reset:
            p1 = np.roll(p1.reshape(len(p1), -1, 2, 2**q), 1, axis=2).reshape(p1.shape)
        else:
            b0[:, c], b1[:, c] = 0, 1
        psi, bits = np.concatenate([p0, p1]), np.concatenate([b0, b1])
        keep = (np.abs(psi)**2).sum(1) > 1e-13
        psi, bits = psi[keep], bits[keep]

    def run(cc, qmap, rows=None):
        for i, inst in enumerate(cc.data):
            if cc is circ and i in final:
                continue
            op, name = inst.operation, inst.operation.name
            if name in ("barrier", "delay"):
                continue
            if rows is not None and not isinstance(op, Gate):
                raise NotSimulated(f"{name} inside a conditional")
            qs = [qmap[cc.find_bit(q).index] for q in inst.qubits]
            if name == "measure":
                split(qs[0], circ.find_bit(inst.clbits[0]).index)
            elif name == "reset":
                split(qs[0], None, reset=True)
            elif name == "store":
                bits[:, circ.find_bit(op.lvalue.var).index] = value(op.rvalue).astype(np.uint8)
            elif name == "if_else":
                hit = value(op.condition).astype(bool)
                for block, sel in zip(op.blocks, (hit, ~hit)):
                    if block is not None and sel.any():
                        run(block, qs, np.flatnonzero(sel))          # blocks hold gates only
            else:
                if not isinstance(op, Gate):
                    raise NotSimulated(name)
                try:
                    matrix = op.to_matrix()
                except CircuitError:                             # a gate that is only defined by other gates
                    matrix = Operator(op).data
                gate(slice(None) if rows is None else rows, matrix, qs)

    run(circ, {q: i for i, q in enumerate(used)})
    prob, groups, out = np.abs(psi)**2, {}, {}
    for i, row in enumerate(bits[:, outputs]):
        groups.setdefault(row.tobytes(), []).append(i)
    last = [(q, outputs.index(c)) for q, c in final.values() if c in outputs]
    code = sum((((np.arange(2**n) >> q) & 1) << j for j, (q, _) in enumerate(last)), np.zeros(2**n, int))
    for key, members in groups.items():
        total = np.bincount(code, prob[members].sum(0))
        row = np.frombuffer(key, np.uint8).copy()
        for v in np.flatnonzero(total > 1e-15):
            for j, (_, place) in enumerate(last):
                row[place] = v >> j & 1
            out[row.tobytes()] = out.get(row.tobytes(), 0.0) + float(total[v])
    return out


def distance(a, b):
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def _started(circuit, angles):
    """The circuit with a rotation of these qubits in front: {qubit: three angles}."""
    out = circuit.copy_empty_like()
    for q, a in angles.items():
        out.u(*a, q)
    for i in circuit.data:
        out.append(i)
    return out


def _with_readout(circuit, qubits, angles):
    """The circuit followed by a rotation and a measurement of each of these qubits, into new bits."""
    out = circuit.copy()
    bits = ClassicalRegister(len(qubits), "check")
    out.add_register(bits)
    for q, a, b in zip(qubits, angles, bits):
        out.u(*a, q)
        out.measure(q, b)
    return out


def compare(program, compiled, seed=0, limit=2**18, work=2**30):
    """The largest total variation distance between the answers of a program and of its compiled version, from |0...0> and from a random product state.

    0 means the same distribution up to rounding (about 1e-12). If the program measures nothing, its qubits are read at the end, each in a random
    basis. `compiled` needs its layout (compiled.layout). TooLarge if a simulation would need more than `limit` amplitudes or `work` steps (distribution),
    NotSimulated if a circuit has an instruction that the simulator does not know."""
    rng = np.random.default_rng(seed)
    first = {}
    for i in program.data:
        for q in i.qubits:
            first.setdefault(program.find_bit(q).index, i.operation.name)
    where = compiled.layout.initial_index_layout(filter_ancillas=True)
    if "measure" not in program.count_ops():
        angles = rng.uniform(0, math.pi, (program.num_qubits, 3))
        final = compiled.layout.final_index_layout(filter_ancillas=True)
        layout, program = compiled.layout, _with_readout(program, range(program.num_qubits), angles)
        compiled = _with_readout(compiled, final, angles)
        compiled._layout = layout
    # a qubit that is reset first starts in |0> in both: Qiskit drops such a reset, because a program starts in |0...0>
    angles = {q: rng.uniform(0, math.pi, 3) for q in range(program.num_qubits) if first.get(q) != "reset"}
    bits, worst = list(range(program.num_clbits)), 0.0
    for start in ({}, angles):
        a = distribution(_started(program, start), bits, limit, work)
        b = distribution(_started(compiled, {where[q]: x for q, x in start.items()}), bits, limit, work)
        worst = max(worst, distance(a, b))
    return float(worst)
