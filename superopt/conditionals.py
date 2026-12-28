"""Conditionals in a form that rules can use, and the rules of free_phases.py applied to whole circuits.

The matchers know a conditional only as "one bit is 1" with one phase or Pauli gate. Everything else (a condition on an XOR, on a register, on a negated bit or an
expression; a block with several gates, with an else part, with a two-qubit gate) was opaque to them.

read        any block of one-qubit gates, cx, cz, cp, crz and rzz as a list of steps, each a gate for everybody or a core that alone is conditional. A one-qubit
            gate U = V D V^-1 becomes V^-1 for everybody, D if the condition holds, V for everybody, since V V^-1 = 1 when it does not hold. A phase of U
            depends on the condition alone, which was measured, so it has no effect.
simple      the circuit with its conditionals so split: a Pauli on the XOR of bits is one conditional Pauli per bit, one on a 0 is one for everybody and one on a 1.
            Bits that no instruction has written yet are 0, as on the device.
Writer      feed-forward replaced by gates (feedforward.py has the argument), for every core and every condition on up to MAX_BITS bits, with the circuits that
            free_phases.py finds. A measured qubit that goes on gets its value copied to a new wire by one cx.
versions    like feedforward.gate_versions.
"""
import cmath
import itertools
import math
from fractions import Fraction

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import IfElseOp

from . import free_phases
from .deferred import Unsupported, _bits_of, _value
from .feedforward import _Writer

MAX_BITS, CLOSE = 4, 1e-9
_TWO = {"cx", "cz", "cp", "crz", "rzz"}
_H = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
_S = np.diag([1, 1j])


def _phase_like(u, v):
    """u = v up to a phase"""
    k = np.unravel_index(np.argmax(abs(v)), v.shape)
    return abs(u[k]) > CLOSE and np.allclose(u, v * (u[k] / v[k]), atol=CLOSE)


def _eigen(u):
    """(gates of V^-1, angle, gates of V) with u = V diag(1, e^{i angle}) V^-1 up to a phase. Gates are (name, *params) on one qubit."""
    if abs(u[0, 1]) < CLOSE and abs(u[1, 0]) < CLOSE:
        return [], cmath.phase(u[1, 1] / u[0, 0]), []
    x = _H @ u @ _H
    if abs(x[0, 1]) < CLOSE and abs(x[1, 0]) < CLOSE:
        return [("h",)], cmath.phase(x[1, 1] / x[0, 0]), [("h",)]
    values, v = np.linalg.eig(u)
    v[:, 1] -= v[:, 0] * np.vdot(v[:, 0], v[:, 1])
    v[:, 1] /= np.linalg.norm(v[:, 1])
    angle = cmath.phase(values[1] / values[0])
    # V only matters up to a phase per column: V = rz(a) h rz(b) h, b from the sizes and a from the relative phase
    b = 2 * math.atan2(abs(v[1, 0]), abs(v[0, 0]))
    r = np.array([[math.cos(b / 2), -1j * math.sin(b / 2)], [-1j * math.sin(b / 2), math.cos(b / 2)]])
    a = cmath.phase(v[1, 0] / v[0, 0]) - cmath.phase(r[1, 0] / r[0, 0])
    after = [("h",), ("rz", b), ("h",), ("rz", a)]
    return [("rz", -a), ("h",), ("rz", -b), ("h",)], angle, after


def read(block):
    """[("gate", name, params, qubits) or ("core", {parity mask of the block's qubits: angle}, None)], or None. Only cores are conditional."""
    n, one, out = block.num_qubits, {}, []

    def flush(q):
        u = one.pop(q, None)
        if u is None or _phase_like(u, np.eye(2)):
            return
        before, angle, after = _eigen(u)
        out.extend(("gate", g[0], g[1:], (q,)) for g in before)
        out.append(("core", {1 << q: angle}))
        out.extend(("gate", g[0], g[1:], (q,)) for g in after)

    for inst in block.data:
        op, qs = inst.operation, [block.find_bit(q).index for q in inst.qubits]
        if op.name in ("barrier", "id"):
            continue
        if inst.clbits or isinstance(op, IfElseOp) or not hasattr(op, "to_matrix") or op.name in ("measure", "reset"):
            return None
        if len(qs) == 1:
            try:
                one[qs[0]] = op.to_matrix() @ one.get(qs[0], np.eye(2))
            except Exception:                                   # noqa: BLE001  a gate with a free parameter
                return None
            continue
        if op.name not in _TWO:
            return None
        a, b = qs
        both = 1 << a | 1 << b
        if op.name == "cx":                                     # the same h around it, taken out of the condition if the block has it too
            if b in one and np.allclose(one[b], one[b].conj().T, atol=CLOSE) and _phase_like(one[b], _H):
                one[b] = np.eye(2)
                flush(a)
                out.append(("core", {1 << a: math.pi / 2, 1 << b: math.pi / 2, both: -math.pi / 2}))
                one[b] = _H
                continue
            flush(a)
            flush(b)
            out += [("gate", "h", (), (b,)), ("core", {1 << a: math.pi / 2, 1 << b: math.pi / 2, both: -math.pi / 2}), ("gate", "h", (), (b,))]
            continue
        flush(a)
        flush(b)
        x = math.pi if op.name == "cz" else float(op.params[0])
        out.append(("core", {"cz": {1 << a: x / 2, 1 << b: x / 2, both: -x / 2}, "cp": {1 << a: x / 2, 1 << b: x / 2, both: -x / 2},
                             "crz": {1 << b: x / 2, both: -x / 2}, "rzz": {both: x}}[op.name]))
        if op.name == "crz":                                    # diag(1, 1, e^{-ix/2}, e^{ix/2}): p_b x - ... in parities
            out[-1] = ("core", {1 << b: x / 2, both: -x / 2})
    for q in list(one):
        flush(q)
    return out


def condition(circuit, op, written):
    """(bits, truth table) of an if_else's condition over the bits written so far that it depends on, or None."""
    try:
        bits = [b for b in _bits_of(circuit, op.condition)]
        live = [b for b in dict.fromkeys(bits) if b in written]
        if len(live) > 6:
            return None
        truth = [int(bool(_value(circuit, op.condition, {**dict.fromkeys(bits, 0), **dict(zip(live, x[::-1]))}))) for x in itertools.product((0, 1), repeat=len(live))]
    except (Unsupported, KeyError, TypeError, ValueError, AttributeError):
        return None
    k = 0
    while k < len(live):                                        # drop the bits it does not depend on
        if all(truth[i] == truth[i ^ 1 << k] for i in range(len(truth))):
            truth = [truth[i] for i in range(len(truth)) if not i >> k & 1]
            live.pop(k)
        else:
            k += 1
    return live, tuple(truth)


def _linear(truth):
    """0 or 1: the constant of a condition that is the XOR of all of its bits and this constant; None if it is not one."""
    c = truth[0]
    return c if all(t == c ^ (i.bit_count() & 1) for i, t in enumerate(truth)) else None


def parts(circuit, op, written):
    """[(bits, truth, steps)] of an if_else, for its body and its else part, or None."""
    g = condition(circuit, op, written)
    if g is None:
        return None
    out = []
    for block, truth in zip(op.blocks, (g[1], tuple(1 - t for t in g[1]))):
        if block is None or not block.data:
            continue
        steps = read(block)
        if steps is None:
            return None
        out.append((g[0], truth, steps))
    return out


def writes(circuit, inst):
    """The bits that an instruction may write."""
    op = inst.operation
    if op.name == "store":
        v = op.lvalue.var
        return [circuit.find_bit(b).index for b in (v if hasattr(v, "__len__") else [v])]
    if isinstance(op, IfElseOp):
        return [circuit.find_bit(c).index for c in inst.clbits] if any(i.clbits for b in op.blocks if b is not None for i in b.data) else []
    return [circuit.find_bit(c).index for c in inst.clbits]


def _clean(core):
    out = {k: math.remainder(v, 2 * math.pi) for k, v in core.items()}
    return {k: v for k, v in out.items() if abs(v) > CLOSE}


def _put(out, name, params, qubits):
    if name == "rz":                                            # with the names the tables know
        k = params[0] / (math.pi / 4)
        if abs(k - round(k)) < CLOSE:
            named = {0: None, 1: "t", 2: "s", 3: "ts", 4: "z", 5: "tz", 6: "sdg", 7: "tdg"}[round(k) % 8]
            for g in {"ts": ("t", "s"), "tz": ("t", "z")}.get(named, (named,) if named else ()):
                getattr(out, g)(*qubits)
            return
    getattr(out, name)(*params, *qubits)


def simple(circuit, splits=None):
    """The circuit with split conditionals (module docstring); blocks that are not understood stay. splits: a dict that gets the hints for conversion_proof.check."""
    out, written = circuit.copy_empty_like(), set()
    for n, inst in enumerate(circuit.data):
        op = inst.operation
        found = parts(circuit, op, written) if isinstance(op, IfElseOp) else None
        plain = []
        ok = found is not None
        for bits, truth, steps in found or ():
            c = _linear(truth)
            for s in steps:
                if s[0] == "gate":
                    plain.append(s)
                    continue
                core = _clean(s[1])
                if not bits:
                    plain += [("always", core)] if truth[0] else []
                elif any(k.bit_count() > 1 for k in core):
                    cz = len(core) == 3 and all(abs(abs(v) - math.pi / 2) < CLOSE for v in core.values())
                    if c is None or len(bits) > 1 or c or not cz:
                        ok = False
                    plain.append(("cz", bits[0], [q for q in range(len(inst.qubits)) if 1 << q in core]))
                elif c is None or (len(bits) > 1 and any(abs(abs(v) - math.pi) > CLOSE for v in core.values())):
                    ok = False
                else:
                    if c:
                        plain.append(("always", core))
                    plain += [("if", b, {k: -v if c else v for k, v in core.items()}) for b in bits]
        written.update(writes(circuit, inst))
        if not ok or found is None:
            out.append(op, inst.qubits, inst.clbits)
            continue
        if splits is not None:
            splits[n] = found
        qs = [circuit.find_bit(q).index for q in inst.qubits]
        for s in plain:
            if s[0] == "gate":
                _put(out, s[1], s[2], [qs[q] for q in s[3]])
            elif s[0] == "always":
                for k, v in s[1].items():
                    ws = [qs[q] for q in range(len(qs)) if k >> q & 1]
                    for w in ws[:-1]:
                        out.cx(w, ws[-1])
                    _put(out, "rz", (v,), ws[-1:])
                    for w in reversed(ws[:-1]):
                        out.cx(w, ws[-1])
            elif s[0] == "cz":
                with out.if_test((out.clbits[s[1]], 1)):
                    out.cz(*[qs[q] for q in s[2]])
            else:
                for k, v in s[2].items():
                    q = qs[k.bit_length() - 1]
                    with out.if_test((out.clbits[s[1]], 1)):
                        _put(out, "rz", (v,), [q])
    return _paulis(out)


def _paulis(circuit):
    """h ; if c: z ; h on one qubit as if c: x, the form that the tables' rules start from."""
    data, last, drop, swap = list(circuit.data), {}, set(), {}
    for i, inst in enumerate(data):
        for q in inst.qubits:
            seq = last.setdefault(q, [])
            seq.append(i)
            if len(seq) >= 3:
                a, b, c = (data[j] for j in seq[-3:])
                if a.operation.name == c.operation.name == "h" and isinstance(b.operation, IfElseOp) and len(b.qubits) == 1 and len(b.operation.blocks) == 1 \
                        and [x.operation.name for x in b.operation.blocks[0].data] == ["z"] and not {seq[-3], seq[-1]} & drop:
                    drop |= {seq[-3], seq[-1]}
                    swap[seq[-2]] = True
                    del seq[-3:]
    out = circuit.copy_empty_like()
    for i, inst in enumerate(data):
        if i in drop:
            continue
        if i in swap:
            body = QuantumCircuit(inst.operation.blocks[0].qubits, inst.operation.blocks[0].clbits)
            body.x(0)
            out.append(IfElseOp(inst.operation.condition, body), inst.qubits, inst.clbits)
        else:
            out.append(inst)
    return out


# ---------- gates in place of feed-forward ----------

class Writer(_Writer):
    def __init__(self, circuit, window, reuse, most_bits=MAX_BITS):
        self.most_bits, self.terms = most_bits, {}
        super().__init__(circuit, window, reuse)

    def _plan(self, window):
        src, group, count = self.src, {}, 0
        index = lambda bits: [src.find_bit(b).index for b in bits]              # noqa: E731
        for i, inst in enumerate(src.data):
            if inst.operation.name == "measure":
                group[i] = 0 if window is None else count // window
                count += 1
        last, coming, target_group = max(group.values(), default=0), {}, {}
        for i in range(len(src.data) - 1, -1, -1):
            inst = src.data[i]
            if i in group:
                coming[index(inst.qubits)[0]] = group[i]
            elif isinstance(inst.operation, IfElseOp):
                target_group[i] = min(coming.get(q, last) for q in index(inst.qubits))
        self.plan, self.uses, written, seen = {}, {}, {}, set()
        for i, inst in enumerate(src.data):
            if isinstance(inst.operation, IfElseOp):
                found = parts(src, inst.operation, seen)
                if found and all(len(g[0]) <= self.most_bits or _linear(g[1]) is not None for g in found) and \
                        all(written.get(c) == target_group[i] for g in found for c in g[0]):
                    self.plan[i] = found
                    for c in {c for g in found for c in g[0]}:
                        self.uses.setdefault(c, []).append(i)
            for c in writes(src, inst):
                written[c] = group.get(i)
                seen.add(c)

    # phases are collected as long as nothing on their wires gets in between
    def flush(self, wires=None):
        touched = [k for k in self.terms if wires is None or k & set(wires)]
        while touched:                                                          # all terms that share a wire with these
            have = frozenset().union(*touched)
            more = [k for k in self.terms if k & have]
            if len(more) == len(touched):
                break
            touched = more
        if touched:
            f = {k: self.terms.pop(k) for k in touched}
            self._network({k: math.remainder(v, 2 * math.pi) for k, v in f.items()})

    def _network(self, f):
        f = {k: v for k, v in f.items() if abs(v) > CLOSE}
        groups = []                                                             # terms on at most four wires together
        for k in sorted(f, key=lambda k: (-len(k), sorted(k))):
            for g in groups:
                if len(g[0] | k) <= 4:
                    g[0] |= k
                    g[1].append(k)
                    break
            else:
                groups.append([set(k), [k]])
        for wires, ks in groups:
            wires = sorted(wires)
            if len(wires) > 4:
                self._chain(wires, {k: f[k] for k in ks})
                continue
            masks = {sum(1 << wires.index(w) for w in k): f[k] for k in ks}
            for op in free_phases.network(len(wires), masks):
                if op[0] == "cx":
                    self.ops.append(("cx", (), (wires[op[1]], wires[op[2]]), ()))
                else:
                    self.ops.append(("rz", (op[2],), (wires[op[1]],), ()))

    def _chain(self, wires, f):
        for k, x in f.items():
            ws = sorted(k)
            steps = [("cx", (), (w, ws[-1]), ()) for w in ws[:-1]]
            self.ops += steps + [("rz", (x,), (ws[-1],), ())] + steps[::-1]

    def gate(self, name, params, wires):
        self.flush(wires)
        self.ops.append((name, params, wires, ()))

    def measured(self, bits):
        bits = [c for c in bits if c in self.pending]
        super().measured(bits)                                                  # diagonal gates on the wire commute with it, terms wait

    def disturb(self, w):
        self.flush([w])
        super().disturb(w)

    def leave(self, q, i):
        super().leave(q, i)

    def _held(self):
        return {self.holds[c] for c in self.holds}

    def core(self, bits, truth, core, qs):
        """The diagonal gate {mask over qs: angle} if truth(bits)."""
        core = _clean(core)
        if not bits:
            for k, v in core.items() if truth[0] else ():
                key = frozenset(self.wire[q] for i, q in enumerate(qs) if k >> i & 1)
                self.terms[key] = self.terms.get(key, 0.0) + v
            return
        hold = [self.holds[c] for c in bits]
        c0 = _linear(truth)
        single = [k for k in core if k.bit_count() == 1]
        if c0 is not None and len(single) == len(core) and all(abs(abs(v) - math.pi) < CLOSE for v in core.values()):
            for k in core:                                                      # a Pauli on an XOR: one cz per bit, no phases needed
                t = self.wire[qs[k.bit_length() - 1]]
                if c0:
                    self.terms[frozenset([t])] = self.terms.get(frozenset([t]), 0.0) + math.pi
                for w in hold:
                    if w != t:
                        self.flush([w, t])
                        self.ops.append(("cz", (), (w, t), ()))
            return
        split = [([b], (0, 1)) for b in bits] if c0 is not None and len(bits) > 1 and self._involution(core) else [(bits, truth)]
        if c0 and len(split) > 1:
            self.core([], (1,), core, qs)
        for some, table in split:
            wires = sorted({self.holds[c] for c in some} | {self.wire[q] for q in qs})
            at = {w: 1 << i for i, w in enumerate(wires)}
            measured = sum(at[self.holds[c]] for c in dict.fromkeys(some) if self.holds[c] in at)
            measured = sum({at[self.holds[c]] for c in some})
            for k, v in core.items():
                mask = 0
                for i, q in enumerate(qs):
                    if k >> i & 1:
                        mask ^= at[self.wire[q]]
                for p, x in free_phases.terms(table, [at[self.holds[c]] for c in some], {mask: Fraction(1)}, measured).items():
                    key = frozenset(w for w in wires if p & at[w])
                    self.terms[key] = self.terms.get(key, 0.0) + float(x) * v

    @staticmethod
    def _involution(core):
        """Whether the diagonal gate is its own inverse (a cz, say): then an XOR of bits is one after the other."""
        ks = list(core)
        n = max(k.bit_length() for k in ks)
        return all(abs(math.remainder(2 * sum(core[k] * ((x & k).bit_count() & 1) for k in ks), 2 * math.pi)) < CLOSE for x in range(1 << n))

    def _apply(self, i, found, qs):
        for bits, truth, steps in found:
            for s in steps:
                if s[0] == "core":
                    self.core(bits, truth, s[1], [qs[q] for q in range(len(qs))])
                    continue
                name, params, targets = s[1], s[2], [qs[q] for q in s[3]]
                for q in targets:
                    w = self.wire[q]
                    if name == "rz":
                        key = frozenset([w])
                        self.terms[key] = self.terms.get(key, 0.0) + params[0]
                        continue
                    needed = [c for c, x in self.holds.items() if x == w and (any(c in g[0] for g in found) or any(k > i for k in self.uses.get(c, ())))]
                    if needed:                                                  # its value goes on, on a new wire
                        self.flush([w])
                        new = self.new_wire(i - 1)                                 # not a wire that this conditional still reads
                        if new == w:
                            raise AssertionError("a wire in use was given out")
                        self.ops.append(("cx", (), (w, new), ()))
                        for c in [c for c, x in self.holds.items() if x == w]:
                            self.holds[c] = new
                        self.free.append(new)
                    self.disturb(w)
                    self.gate(name, params, (w,))

    def run(self):
        from .feedforward import _is_diagonal
        src = self.src
        for i, inst in enumerate(src.data):
            op, name = inst.operation, inst.operation.name
            qs = [src.find_bit(q).index for q in inst.qubits]
            cs = [src.find_bit(c).index for c in inst.clbits]
            if name == "measure":
                self.measured(cs)
                w = self.wire[qs[0]]
                self.holds[cs[0]] = w
                self.pending.add(cs[0])
                continue
            if name == "reset" and self.needed(self.wire[qs[0]], i):
                self.leave(qs[0], i)
                continue
            if i in self.plan and all(c in self.holds for g in self.plan[i] for c in g[0]):
                found = self.plan[i]
                if len(found) == 1 and len(found[0][0]) == 1 and found[0][1] == (0, 1) and self.holds[found[0][0][0]] == self.wire[qs[0]] and len(qs) == 1 \
                        and _is_x(found[0][2]):
                    self.leave(qs[0], i)                                        # an active reset
                    continue
                self.splits[i] = found
                self._apply(i, found, qs)
                self.replaced += 1
                continue
            reads = []
            if isinstance(op, IfElseOp):
                reads = _bits_of(src, op.condition)
            elif name == "store":
                reads = _bits_of(src, op.rvalue) + writes(src, inst)
            self.flush([self.wire[q] for q in qs])
            self.measured(set(reads) | set(cs))
            for k, q in enumerate(qs):
                if not _is_diagonal(op, k):
                    self.disturb(self.wire[q])
            for c in writes(src, inst):                                         # these bits no longer match a wire
                self.holds.pop(c, None)
            self.ops.append((op, (), tuple(self.wire[q] for q in qs), tuple(cs)))
        self.flush()
        self.measured(sorted(self.pending))


def _is_x(steps):
    kinds = [s[1] if s[0] == "gate" else "core" for s in steps]
    return kinds == ["h", "core", "h"] and abs(abs(math.remainder(steps[1][1].get(1, 0.0), 2 * math.pi)) - math.pi) < CLOSE


def replace(circuit, window=None, reuse=False, most_bits=MAX_BITS, splits=None):
    """(circuit with gates in place of feed-forward, where each program qubit ends, number of conditionals replaced). splits: as for `simple`."""
    w = Writer(circuit, window, reuse, most_bits)
    w.run()
    if splits is not None:
        splits.update(w.splits)
    out = QuantumCircuit(w.n, global_phase=circuit.global_phase)
    out.add_bits(circuit.clbits)
    for reg in circuit.cregs:
        out.add_register(reg)
    for op, params, wires, bits in w.ops:
        if op == "rz":
            _put(out, "rz", (math.remainder(params[0], 2 * math.pi),), list(wires))
        elif isinstance(op, str):
            getattr(out, op)(*params, *wires, *bits)
        else:
            out.append(op, list(wires), list(bits))
    return out, w.wire, w.replaced


def versions(circuit, max_qubits, proofs=None):
    """As feedforward.gate_versions."""
    if not any(isinstance(i.operation, IfElseOp) for i in circuit.data):
        return []
    measures, out = circuit.count_ops().get("measure", 0), []
    for window in [None] + [2 ** k for k in range(0, 12) if 2 ** k < measures]:
        for reuse in (False, True):
            for most in (MAX_BITS, 1):
                splits = {}
                new, where, replaced = replace(circuit, window, reuse, most, splits)
                if replaced and new.num_qubits <= max_qubits and not any(new == c for _, c in out):
                    out.append((f"rules {window or 'all'}{' reuse' if reuse else ''}{' xor' if most == 1 else ''}", new))
                    if proofs is not None:
                        proofs[out[-1][0]] = (circuit, new, where, splits)
    return out
