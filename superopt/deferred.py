"""Deferred-measurement form of a dynamic circuit, for checkers that take unitary circuits.

`lower(circuit)` turns a Qiskit circuit with measure, reset, if_else and classical stores
into a circuit of gates only, on more qubits:

* every classical bit is a qubit holding its value in the computational basis; each bit
  starts on its own |0> qubit (Qiskit's classical register starts at 0);
* `measure q -> c` copies q onto a fresh |0> qubit with a CX, which becomes c's qubit;
* `store c = e` computes e (a Boolean function of bits) onto a fresh |0> qubit with
  multi-controlled X gates, one for each assignment of the bits e reads that makes e true;
* `reset q` gives q a fresh |0> qubit; the old one keeps its state, discarded;
* `if_else(cond)` applies each gate of the branch taken, for each assignment of the bits
  cond reads, controlled on those bits' qubits being in that assignment; a condition on
  more than 3 bits is first computed onto a fresh |0> qubit (CX for XOR, Toffoli for
  AND, ...), which then controls the branches (a classical copy, discarded at the end).

A bit's qubit is only ever a control after it is written, so it behaves as a classical
bit: tracing it out, or reading it in the computational basis, gives the measurement's
statistics, and the lowered circuit followed by tracing out the discarded qubits and
reading the bits is the same channel as the original circuit (`tests/test_deferred.py`
proves this on random circuits with modcheck).

Layout of the result, `n` data qubits and `m` bits: qubits 0..n-1 are the data qubits at
input and output, qubits n..n+m-1 hold the final bit values, and the rest are discarded
("garbage"); every qubit from n on starts in |0> ("ancillary"). A permutation of SWAPs at
the end puts each final qubit in its place.
"""
from itertools import product

from qiskit.circuit import Clbit, ClassicalRegister, IfElseOp, QuantumCircuit
from qiskit.circuit.classical import expr, types
from qiskit.circuit.library import MCXGate, SdgGate, XGate


ENUM_MAX = 3      # conditions on more bits are computed onto a fresh qubit (_compute)


class Unsupported(ValueError):
    """An instruction the lowering does not handle (e.g. a measurement inside an if body)."""


def _bits_of(circuit, e):
    """Bit indices a condition or expression reads, in order of first use."""
    out = []
    if isinstance(e, tuple):
        target = e[0]
        regs = list(target) if isinstance(target, ClassicalRegister) else [target]
        return [circuit.find_bit(b).index for b in regs]
    for v in expr.iter_vars(e):
        bits = list(v.var) if isinstance(v.var, ClassicalRegister) else [v.var]
        for b in bits:
            if not isinstance(b, Clbit):
                raise Unsupported(f"classical variable {v.var!r}")
            i = circuit.find_bit(b).index
            if i not in out:
                out.append(i)
    return out


def _value(circuit, e, val):
    """Value of a condition or expression when bit i has value val[i]."""
    if isinstance(e, tuple):
        target, want = e
        if isinstance(target, Clbit):
            return val[circuit.find_bit(target).index] == int(want)
        bits = [circuit.find_bit(b).index for b in target]
        return sum(val[i] << k for k, i in enumerate(bits)) == int(want)
    if isinstance(e, expr.Var):
        v = e.var
        if isinstance(v, Clbit):
            return bool(val[circuit.find_bit(v).index])
        return sum(val[circuit.find_bit(b).index] << k for k, b in enumerate(v))
    if isinstance(e, expr.Value):
        return e.value
    if isinstance(e, expr.Cast):
        x = _value(circuit, e.operand, val)
        return bool(x) if e.type.kind is types.Bool else int(x)
    if isinstance(e, expr.Unary):
        x = _value(circuit, e.operand, val)
        if e.op is expr.Unary.Op.LOGIC_NOT:
            return not x
        if e.op is expr.Unary.Op.BIT_NOT:
            return (not x) if isinstance(x, bool) else (~x) & ((1 << e.type.width) - 1)
        raise Unsupported(f"unary {e.op}")
    if isinstance(e, expr.Binary):
        x, y = _value(circuit, e.left, val), _value(circuit, e.right, val)
        O = expr.Binary.Op
        table = {O.BIT_AND: lambda: x & y, O.BIT_OR: lambda: x | y, O.BIT_XOR: lambda: x ^ y,
                 O.LOGIC_AND: lambda: bool(x) and bool(y), O.LOGIC_OR: lambda: bool(x) or bool(y),
                 O.EQUAL: lambda: x == y, O.NOT_EQUAL: lambda: x != y}
        if e.op not in table:
            raise Unsupported(f"binary {e.op}")
        return table[e.op]()
    raise Unsupported(f"expression {e!r}")


class _Lowering:
    def __init__(self, n, m):
        self.ops = []                    # (gate, wires)
        self.n_wires = n + m             # data wires 0..n-1, initial bit wires n..n+m-1
        self.q = list(range(n))          # current wire of each data qubit
        self.c = list(range(n, n + m))   # current wire of each bit

    def fresh(self):
        self.n_wires += 1
        return self.n_wires - 1

    def run(self, circuit, qmap, cmap, controls=()):
        """Lower circuit's instructions; qmap/cmap map its qubits/bits to outer indices."""
        for inst in circuit.data:
            op = inst.operation
            qs = [qmap[circuit.find_bit(x).index] for x in inst.qubits]
            cs = [cmap[circuit.find_bit(x).index] for x in inst.clbits]
            name = op.name
            if name in ("barrier", "delay", "id"):
                continue
            if isinstance(op, IfElseOp):
                self._if_else(circuit, op, inst, qmap, cmap, controls)
            elif name in ("measure", "reset", "store"):
                if controls:
                    raise Unsupported(f"{name} inside an if body")
                if name == "measure":
                    w = self.fresh()
                    self.ops.append((MCXGate(1), [self.q[qs[0]], w]))
                    self.c[cs[0]] = w
                elif name == "reset":
                    self.q[qs[0]] = self.fresh()
                else:
                    self._store(circuit, op, cmap)
            elif op.num_clbits:
                raise Unsupported(f"instruction {name}")
            else:
                self._gate(op, [self.q[x] for x in qs], controls)

    def _gate(self, op, wires, controls):
        if not controls:
            self.ops.append((op, wires))
            return
        ctrl_wires = [w for w, _ in controls]
        state = "".join(str(v) for _, v in reversed(controls))    # Qiskit: little-endian
        self.ops.append((op.control(len(controls), ctrl_state=state, annotated=False), ctrl_wires + wires))

    def _compute(self, circuit, e, cmap):
        """A fresh qubit holding the value of a Boolean condition (linear in its size).

        Used for conditions on more than ENUM_MAX bits, where one controlled copy of the
        body per assignment would be exponential (e.g. parity corrections in dynamic GHZ).
        """
        w = self.fresh()
        self._xor_into(circuit, e, cmap, w)
        return w

    def _lit(self, circuit, e, cmap):
        """(qubit, polarity) whose value equals e when polarity is 1, its negation when 0."""
        if isinstance(e, expr.Var) and isinstance(e.var, Clbit):
            return self.c[cmap[circuit.find_bit(e.var).index]], 1
        if isinstance(e, tuple) and isinstance(e[0], Clbit):
            return self.c[cmap[circuit.find_bit(e[0]).index]], int(bool(e[1]))
        if isinstance(e, expr.Unary) and e.op in (expr.Unary.Op.LOGIC_NOT, expr.Unary.Op.BIT_NOT) \
                and e.type.kind is types.Bool:
            w, pol = self._lit(circuit, e.operand, cmap)
            return w, 1 - pol
        return self._compute(circuit, e, cmap), 1

    def _xor_into(self, circuit, e, cmap, w):
        """XOR the value of e into qubit w (gates only on w, controlled by bit qubits)."""
        O = expr.Binary.Op

        def bit(b):
            return self.c[cmap[circuit.find_bit(b).index]]

        if isinstance(e, tuple):
            target, want = e
            bits = [target] if isinstance(target, Clbit) else list(target)
            self.ops.append((MCXGate(len(bits), ctrl_state=int(want)), [bit(b) for b in bits] + [w]))
        elif isinstance(e, expr.Var) and isinstance(e.var, Clbit):
            self.ops.append((MCXGate(1), [bit(e.var), w]))
        elif isinstance(e, expr.Value):
            if e.value:
                self.ops.append((XGate(), [w]))
        elif isinstance(e, expr.Unary) and e.op in (expr.Unary.Op.LOGIC_NOT, expr.Unary.Op.BIT_NOT) \
                and e.type.kind is types.Bool:
            self._xor_into(circuit, e.operand, cmap, w)
            self.ops.append((XGate(), [w]))
        elif isinstance(e, expr.Binary) and e.type.kind is types.Bool and isinstance(e.left, expr.Var) \
                and isinstance(e.left.var, ClassicalRegister) and isinstance(e.right, expr.Value) \
                and e.op in (O.EQUAL, O.NOT_EQUAL):
            bits = list(e.left.var)
            self.ops.append((MCXGate(len(bits), ctrl_state=int(e.right.value)), [bit(b) for b in bits] + [w]))
            if e.op is O.NOT_EQUAL:
                self.ops.append((XGate(), [w]))
        elif isinstance(e, expr.Binary) and e.left.type.kind is types.Bool \
                and e.right.type.kind is types.Bool:
            if e.op in (O.BIT_XOR, O.NOT_EQUAL, O.EQUAL):
                self._xor_into(circuit, e.left, cmap, w)
                self._xor_into(circuit, e.right, cmap, w)
                if e.op is O.EQUAL:
                    self.ops.append((XGate(), [w]))
            elif e.op in (O.BIT_AND, O.LOGIC_AND, O.BIT_OR, O.LOGIC_OR):
                (x, px), (y, py) = self._lit(circuit, e.left, cmap), self._lit(circuit, e.right, cmap)
                if e.op in (O.BIT_AND, O.LOGIC_AND):        # w ^= x & y
                    self.ops.append((MCXGate(2, ctrl_state=px | (py << 1)), [x, y, w]))
                else:                                       # w ^= not(not x & not y)
                    self.ops.append((MCXGate(2, ctrl_state=(1 - px) | ((1 - py) << 1)), [x, y, w]))
                    self.ops.append((XGate(), [w]))
            else:
                raise Unsupported(f"binary {e.op}")
        else:
            raise Unsupported(f"condition {e!r}")

    def _store(self, circuit, op, cmap):
        lv = op.lvalue
        if not (isinstance(lv, expr.Var) and isinstance(lv.var, Clbit)):
            raise Unsupported("store into something other than one bit")
        dst = cmap[circuit.find_bit(lv.var).index]
        reads = _bits_of(circuit, op.rvalue)
        if len(reads) > ENUM_MAX:
            self.c[dst] = self._compute(circuit, op.rvalue, cmap)
            return
        w = self.fresh()
        wires = [self.c[cmap[i]] for i in reads]
        for vals in product((0, 1), repeat=len(reads)):
            val = {i: v for i, v in zip(reads, vals)}
            if _value(circuit, op.rvalue, val):
                state = "".join(str(v) for v in reversed(vals))
                self.ops.append((MCXGate(len(reads), ctrl_state=state) if reads else XGate(), wires + [w]))
        self.c[dst] = w

    def _if_else(self, circuit, op, inst, qmap, cmap, controls):
        reads = _bits_of(circuit, op.condition)
        inner_q = [qmap[circuit.find_bit(x).index] for x in inst.qubits]
        inner_c = [cmap[circuit.find_bit(x).index] for x in inst.clbits]
        if len(reads) > ENUM_MAX:
            if controls:
                raise Unsupported("a many-bit condition inside an if body")
            w = self._compute(circuit, op.condition, cmap)
            for v, body in ((1, op.blocks[0]), (0, op.blocks[1] if len(op.blocks) > 1 else None)):
                if body is not None:
                    self.run(body, dict(enumerate(inner_q)), dict(enumerate(inner_c)), ((w, v),))
            return
        wires = [self.c[cmap[i]] for i in reads]
        for vals in product((0, 1), repeat=len(reads)):
            taken = _value(circuit, op.condition, dict(zip(reads, vals)))
            body = op.blocks[0] if taken else (op.blocks[1] if len(op.blocks) > 1 else None)
            if body is None:
                continue
            self.run(body, dict(enumerate(inner_q)), dict(enumerate(inner_c)),
                     tuple(controls) + tuple(zip(wires, vals)))


def lower(circuit, width=None, readout="z"):
    """(lowered circuit, n data qubits, m bits). width pads with idle discarded qubits.

    readout "x" adds an H on every data qubit at the end, so that a checker reading the
    data qubits in the computational basis reads them in the X basis instead.
    """
    n, m = circuit.num_qubits, circuit.num_clbits
    low = _Lowering(n, m)
    low.run(circuit, list(range(n)), list(range(m)))
    total = max(low.n_wires, width or 0)
    final = low.q + low.c
    rest = [w for w in range(total) if w not in set(final)]
    perm = final + rest                    # perm[k] = wire that ends at position k
    out = QuantumCircuit(total, global_phase=circuit.global_phase)
    for op, wires in low.ops:
        out.append(op, wires)
    pos = list(range(total))               # pos[w] = position currently holding wire w
    at = list(range(total))                # at[k] = wire currently at position k
    for k in range(total):
        w = perm[k]
        j = pos[w]
        if j != k:
            out.swap(k, j)
            wk = at[k]
            at[k], at[j] = w, wk
            pos[w], pos[wk] = k, j
    if readout == "x":
        for k in range(n):
            out.h(k)
    return out, n, m


def lowered_pair(a, b, readout="z"):
    """Both circuits lowered to the same width (a, b must have the same qubits and bits)."""
    if (a.num_qubits, a.num_clbits) != (b.num_qubits, b.num_clbits):
        raise ValueError("circuits on different wires")
    la, n, m = lower(a, readout=readout)
    lb, _, _ = lower(b, readout=readout)
    w = max(la.num_qubits, lb.num_qubits)
    if la.num_qubits < w:
        la, _, _ = lower(a, width=w, readout=readout)
    if lb.num_qubits < w:
        lb, _, _ = lower(b, width=w, readout=readout)
    return la, lb, n, m


def tomography_form(lowered, n, m, interleave=True):
    """The lowered circuit with input and output basis choices made by extra input qubits.

    Adds 4 selector qubits per data qubit i: a_i, b_i pick its input among |0>, |1>, |+>,
    |->, |+i>, |-i> (H if a_i, then S if b_i, on the basis input of qubit i), and c_i, d_i
    pick its readout basis (Z; X if c_i; Y if d_i alone: S-dagger then H). Bits are read
    in Z. For two circuits, "the same output probabilities for every computational-basis
    input" (QCEC's partial equivalence, with the discarded qubits as garbage) then holds
    exactly when the two dynamic circuits are the same channel: the inputs span every
    operator on the data qubits, and Z, X, Y readouts of every qubit determine each output
    state (local Pauli tomography).

    Data qubit i is at position 5i and its selectors at 5i+1..5i+4 (interleave, which keeps
    QCEC's decision diagrams smaller), or at i and n+4i..n+4i+3. QCEC expects the ancillary
    and garbage qubits last, so the lowered circuit's other qubits follow, from 5n on.
    Returns (circuit, positions of the discarded qubits).
    """
    W = lowered.num_qubits
    qc = QuantumCircuit(W + 4 * n, global_phase=lowered.global_phase)
    if interleave:
        dat = lambda i: 5 * i                  # noqa: E731
        sel = lambda i, k: 5 * i + 1 + k       # noqa: E731
    else:
        dat = lambda i: i                      # noqa: E731
        sel = lambda i, k: n + 4 * i + k       # noqa: E731
    for i in range(n):
        qc.ch(sel(i, 0), dat(i))
        qc.cs(sel(i, 1), dat(i))
    qc.compose(lowered, qubits=[dat(i) for i in range(n)] + list(range(5 * n, W + 4 * n)), inplace=True)
    for i in range(n):
        qc.append(SdgGate().control(1, annotated=False), [sel(i, 3), dat(i)])
        qc.ch(sel(i, 2), dat(i))
        qc.ch(sel(i, 3), dat(i))
    return qc, list(range(5 * n + m, W + 4 * n))
