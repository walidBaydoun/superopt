"""Quantum gates in place of measurement and feed-forward (deferred measurement), as extra
versions of a dynamic circuit for the joint search (mapping_search.py).

A gate conditioned on a measured bit can be controlled by the measured qubit itself when that
qubit still holds the bit's value: `measure q -> c; if c: x t` is `cx q, t; measure q -> c`. On
Kingston a measurement and its feed-forward take 2.88 us, a CZ 0.07 us, so the gates can be much
faster. They can also be slower: a qubit that the program measures, resets and uses again needs a
second qubit, and the added gates need couplers. So `gate_versions` returns several circuits, from
all conditionals replaced to a few, and the search keeps one only when its result is the fastest.

`replace_feedforward(circuit, window, reuse)` makes one of them:

* The measurements, in program order, are cut into groups of `window` (None: one group). A
  conditional belongs to the group of the next measurement of its target, and becomes gates when
  every bit it reads was measured in that group. Between groups the feed-forward stays. On the
  measured QFT this is a QFT on `window` qubits at a time.
* A measured qubit that is reset (`reset q`, or `if c: x q` right on the qubit that c came from)
  while its value is still needed keeps its wire, and the program's qubit goes on, in |0>, on a new
  wire. With `reuse`, that is the wire of an earlier group, reset with its own measured bit.

Only conditionals on one bit, or X, Y, Z on the parity of several, with a body of X, Y, Z and Z
rotations, are replaced. Everything else keeps its feed-forward. A conditional that acts on several
qubits with one-qubit gates only is first written as one conditional per qubit (`one_qubit_conditionals`).

Why it is exact
---------------
Let wire w hold bit c, i.e. c is the result of measuring w and since then w has only been a control
or had diagonal gates. All of these commute with the measurement of w, so it can be done at any
point in between, and a gate conditioned on c equals the gate controlled by w, up to a phase that
depends on c alone, which the measurement removes. Before any other gate on w, any classical use of c,
and any new value of c, the measurement is put in. A wire that is left behind is measured and not
used again, and discarding it changes nothing. So the joint state of all bits and of the program's
qubits, each on the wire `where` gives, is that of the input circuit. tests/test_feedforward.py
compares the two channels on random dynamic circuits.
"""
import math

from qiskit import QuantumCircuit
from qiskit.circuit import Clbit, ControlFlowOp, IfElseOp, Qubit
from qiskit.circuit.classical import expr, types

from .deferred import _bits_of

_ANGLE = {"s": 0.5, "sdg": -0.5, "t": 0.25, "tdg": -0.25}           # in units of pi
_DIAGONAL = {"rz", "p", "u1", "z", "s", "sdg", "t", "tdg", "id", "cz", "cp", "crz", "rzz", "ccz"}
_CONTROLS = {"cx": 1, "ccx": 2, "ch": 1, "cy": 1, "crx": 1, "cry": 1}
_PAULI = {"x", "y", "z"}


def parity(circuit, cond):
    """(bits, value) when cond says that the XOR of these bits has this value, else None."""
    if isinstance(cond, tuple):
        target, want = cond
        if not isinstance(target, Clbit):
            if len(target) != 1:
                return None
            target = target[0]
        return frozenset([circuit.find_bit(target).index]), int(want)
    if cond.type.kind is not types.Bool:
        return None
    if isinstance(cond, expr.Var):
        return (frozenset([circuit.find_bit(cond.var).index]), 1) if isinstance(cond.var, Clbit) else None
    if isinstance(cond, expr.Value):
        return frozenset(), int(not cond.value)
    if isinstance(cond, expr.Unary) and cond.op in (expr.Unary.Op.LOGIC_NOT, expr.Unary.Op.BIT_NOT):
        p = parity(circuit, cond.operand)
        return p and (p[0], 1 - p[1])
    if isinstance(cond, expr.Binary):
        op = expr.Binary.Op
        if cond.op in (op.BIT_XOR, op.EQUAL, op.NOT_EQUAL):
            a, b = parity(circuit, cond.left), parity(circuit, cond.right)
            if a is not None and b is not None:
                # "XOR of the bits is v" is the Boolean (XOR ^ v ^ 1); equality is XOR, negated
                return a[0] ^ b[0], a[1] ^ b[1] ^ 1 ^ (cond.op is op.EQUAL)
    return None


def one_qubit_conditionals(circuit):
    """The circuit with every conditional block of one-qubit gates on several qubits as one conditional per qubit.
    It is the same program: gates on different qubits commute, and such a block changes no bit, so every new
    conditional reads what the old one read. Blocks with other operations or an else part stay as they are."""
    out = circuit.copy_empty_like()
    for inst in circuit.data:
        op = inst.operation
        blocks = [b for b in op.blocks if b is not None] if isinstance(op, IfElseOp) else []
        inside = [i for b in blocks for i in b.data if i.operation.name != "barrier"]
        if len(inst.qubits) < 2 or len(blocks) != 1 or op.blocks[0] is None or any(
                len(i.qubits) != 1 or i.clbits or i.operation.name in ("reset", "delay") or isinstance(i.operation, ControlFlowOp) for i in inside):
            out.append(op, inst.qubits, inst.clbits)
            continue
        gates = {}
        for i in inside:
            gates.setdefault(blocks[0].find_bit(i.qubits[0]).index, []).append(i.operation)
        for k in sorted(gates):
            body = QuantumCircuit([Qubit()], blocks[0].clbits)             # with the bits of the condition, as Qiskit does
            for g in gates[k]:
                body.append(g, [0])
            out.append(IfElseOp(op.condition, body), [inst.qubits[k]], inst.clbits)
    return out


def _body(op):
    """The body as [(gate, angle)] on one qubit, or None when it is not made of X, Y, Z and Z rotations."""
    blocks = [b for b in op.blocks if b is not None]
    if len(blocks) != 1 or op.blocks[0] is None or blocks[0].num_qubits != 1:
        return None
    out = []
    for inst in blocks[0].data:
        name, params = inst.operation.name, inst.operation.params
        if name in _PAULI:
            out.append((name, None))
        elif name in _ANGLE:
            out.append(("rz", _ANGLE[name] * math.pi))
        elif name in ("rz", "p", "u1"):
            out.append(("rz", float(params[0])))
        elif name not in ("id", "barrier"):
            return None
    return out


def _is_diagonal(op, k):
    """Whether op commutes with a measurement of its k-th qubit."""
    if isinstance(op, IfElseOp):
        return all(_is_diagonal(i.operation, i.qubits.index(q)) for b in op.blocks if b is not None
                   for q in [b.qubits[k]] for i in b.data if q in i.qubits)
    return op.name in _DIAGONAL or op.name in ("barrier", "delay") or k < _CONTROLS.get(op.name, 0)


class _Writer:
    def __init__(self, circuit, window, reuse):
        self.src, self.reuse = circuit, reuse
        self.ops, self.n = [], circuit.num_qubits                    # (operation, wires, clbits)
        self.wire = list(range(self.n))                              # current wire of each program qubit
        self.holds, self.pending = {}, set()                         # bit -> its wire; bits not measured yet
        self.free, self.replaced = [], 0
        self.splits, self.zs = {}, []                                # hints for conversion_proof.check
        self._plan(window)

    def _plan(self, window):
        """For every conditional: (bits, value, body) if it is to become gates. uses[c]: the
        positions of the conditionals to be replaced that read c."""
        src, group, count = self.src, {}, 0
        index = lambda bits: [src.find_bit(b).index for b in bits]              # noqa: E731
        for i, inst in enumerate(src.data):
            if inst.operation.name == "measure":
                group[i] = 0 if window is None else count // window
                count += 1
        last = max(group.values(), default=0)
        coming, target_group = {}, {}
        for i in range(len(src.data) - 1, -1, -1):
            inst = src.data[i]
            if i in group:
                coming[index(inst.qubits)[0]] = group[i]
            elif isinstance(inst.operation, IfElseOp):
                target_group[i] = min(coming.get(q, last) for q in index(inst.qubits))
        self.plan, self.uses, written = {}, {}, {}
        for i, inst in enumerate(src.data):
            if i in group:
                written[index(inst.clbits)[0]] = group[i]
            elif isinstance(inst.operation, IfElseOp):
                p, body = parity(src, inst.operation.condition), _body(inst.operation)
                if p is None or body is None or not p[0]:
                    continue
                if len(p[0]) > 1 and any(name == "rz" for name, _ in body):
                    continue
                if all(written.get(c) == target_group[i] for c in p[0]):
                    self.plan[i] = (sorted(p[0]), p[1], body)
                    for c in p[0]:
                        self.uses.setdefault(c, []).append(i)

    def emit(self, name, wires, *params):
        self.ops.append((name, params, wires, ()))

    def measured(self, bits):
        """Put in the measurements of these bits that are still to be done."""
        for c in bits:
            if c in self.pending:
                self.pending.discard(c)
                self.ops.append(("measure", (), (self.holds[c],), (c,)))

    def disturb(self, w):
        """Wire w is about to lose the bits it holds."""
        held = [c for c, x in self.holds.items() if x == w]
        self.measured(held)
        for c in held:
            del self.holds[c]

    def needed(self, w, i):
        """Whether a conditional after position i is to be controlled by wire w."""
        return any(x == w and any(k > i for k in self.uses.get(c, ())) for c, x in self.holds.items())

    def new_wire(self, i):
        if self.reuse:
            for w in self.free:
                bits = [c for c, x in self.holds.items() if x == w]
                if bits and not self.needed(w, i):
                    self.free.remove(w)
                    self.disturb(w)
                    bit = self.src.clbits[bits[0]]
                    body = QuantumCircuit([Qubit(), bit])
                    body.x(0)
                    self.ops.append((IfElseOp((bit, True), body), (), (w,), (bits[0],)))
                    return w
        self.n += 1
        return self.n - 1

    def leave(self, q, i):
        """Program qubit q goes on in |0> on another wire; its old wire keeps the bits it holds."""
        old = self.wire[q]
        self.wire[q] = self.new_wire(i)
        self.free.append(old)
        self.replaced += 1

    def controlled(self, bits, value, body, t):
        """body on wire t when the XOR of the bits is value, controlled by the wires that hold them."""
        wires = [self.holds[c] for c in bits]
        for name, angle in body:
            for g in ("z", "x") if name == "y" else (name,):
                sign = 1
                if not value:                                       # on 0: always, then undone on 1
                    self.emit(g, (t,), *([angle] if g == "rz" else []))
                    sign = -1
                if g == "rz":
                    self.emit("rz", (t,), sign * angle / 2)
                    self.emit("cx", (wires[0], t))
                    self.emit("rz", (t,), -sign * angle / 2)
                    self.emit("cx", (wires[0], t))
                    continue
                if g == "z":
                    self.zs.append((len(self.ops), len(self.ops) + len(wires) + 1))
                    self.emit("h", (t,))
                for w in wires:
                    self.emit("cx", (w, t))
                if g == "z":
                    self.emit("h", (t,))

    def run(self):
        src = self.src
        for i, inst in enumerate(src.data):
            op, name = inst.operation, inst.operation.name
            qs = [src.find_bit(q).index for q in inst.qubits]
            cs = [src.find_bit(c).index for c in inst.clbits]
            if name == "measure":
                self.measured(cs)
                self.holds[cs[0]] = self.wire[qs[0]]
                self.pending.add(cs[0])
                continue
            if name == "reset" and self.needed(self.wire[qs[0]], i):
                self.leave(qs[0], i)
                continue
            if i in self.plan:
                bits, value, body = self.plan[i]
                t = self.wire[qs[0]]
                if all(c in self.holds for c in bits):
                    if len(bits) == 1 and self.holds[bits[0]] == t:
                        if value and [g for g, _ in body] == ["x"]:
                            self.leave(qs[0], i)
                            continue
                    elif all(self.holds[c] != t for c in bits):
                        if any(g in ("x", "y") for g, _ in body):
                            self.disturb(t)
                        self.controlled(bits, value, body, t)
                        self.replaced += 1
                        continue
            reads = []
            if isinstance(op, IfElseOp):
                reads = _bits_of(src, op.condition)
            elif name == "store":
                reads = _bits_of(src, op.rvalue) + [src.find_bit(op.lvalue.var).index]
            self.measured(set(reads) | set(cs))
            for k, q in enumerate(qs):
                if not _is_diagonal(op, k):
                    self.disturb(self.wire[q])
            if name == "store":                                     # its target no longer matches a wire
                self.holds.pop(src.find_bit(op.lvalue.var).index, None)
            if isinstance(op, IfElseOp):
                for c in cs:
                    if any(c in {b.find_bit(x).index for j in b.data for x in j.clbits} for b in op.blocks if b is not None):
                        self.holds.pop(c, None)
            self.ops.append((op, (), tuple(self.wire[q] for q in qs), tuple(cs)))
        self.measured(sorted(self.pending))


def replace_feedforward(circuit, window=None, reuse=False, zs=None):
    """(circuit with gates in place of feed-forward, where, number of replacements); where[q] is the
    qubit of the new circuit that program qubit q ends on. zs: a list that gets the hints for conversion_proof.check. See the module docstring."""
    circuit = one_qubit_conditionals(circuit)
    w = _Writer(circuit, window, reuse)
    w.run()
    if zs is not None:
        zs.extend(w.zs)
    out = QuantumCircuit(w.n, global_phase=circuit.global_phase)
    out.add_bits(circuit.clbits)
    for reg in circuit.cregs:
        out.add_register(reg)
    for op, params, wires, bits in w.ops:
        if isinstance(op, str):
            getattr(out, op)(*params, *wires, *bits)
        else:
            out.append(op, list(wires), list(bits))
    return out, w.wire, w.replaced


def gate_versions(circuit, max_qubits, proofs=None):
    """[(name, circuit)]: all conditionals replaced, and groups of 2, 4, 8, ... measurements, each with
    new and with reused qubits; without repeats, and without those wider than max_qubits.
    proofs: a dict that gets the arguments of conversion_proof.check for every name."""
    if not any(isinstance(i.operation, IfElseOp) for i in circuit.data):
        return []
    measures = circuit.count_ops().get("measure", 0)
    windows = [None] + [2 ** k for k in range(1, 12) if 2 ** k < measures]
    out = []
    for window in windows:
        for reuse in (False, True):
            zs = []
            new, where, replaced = replace_feedforward(circuit, window, reuse, zs)
            if replaced and new.num_qubits <= max_qubits and not any(new == c for _, c in out):
                out.append((f"gates {window or 'all'}{' reuse' if reuse else ''}", new))
                if proofs is not None:
                    proofs[out[-1][0]] = (circuit, new, where, None, False, zs)
    return out
