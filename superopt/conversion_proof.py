"""Proof that a circuit with gates in place of feed-forward is the program it came from: the same channel, at any width, from any start state.

check(source, target, where, splits) proves one conversion of conditionals.replace or feedforward.replace_feedforward, or raises NotProved. It does not
trust the converter and shares no code with it: `where` (the target's wire that each qubit of the source ends on), `splits` and `zs` are only hints, and a wrong
hint can make the proof fail but not succeed.

Path sums
---------
Both circuits are run once on symbols. A wire or a bit holds an XOR of path variables and a constant. X, CX and an X on an XOR of bits change these values; a
gate that is diagonal only adds a phase, a real function of the variables; every other operation ("opaque": H, a conditional that cannot be split, ...) is a factor
A(outputs, inputs) of the amplitude, and gives its outputs new variables. A measurement writes the wire's value v into the bit and into the environment; a reset
gives v to the environment and leaves 0. At the end the bits and the wires that are not returned belong to the environment too. So each circuit is an operator

    sum over v of  prod_k A_k(v) e^{i F(v)} |qubits(v)> |bits(v)> |E(v)>_env <inputs(v)|,        E(v) a list of XORs,

and its channel, after the environment is traced out, sums over the pairs (v, v') with E(v) = E(v').

Theorem. Let S and T have the same factors in the same order, A_k with the same matrix and the same inputs (the new variables are then the same too), the same final
qubits and bits, the same span of E without constants, and F_S - F_T equal, mod 2 pi, to a function of E alone. Then they are the same channel.
Proof. The channel's entry for (v, v') is prod A_k(v) conj A_k(v') e^{i (F(v) - F(v'))} times output and input labels, and it occurs iff E(v) = E(v'). Equal spans
mean that E_S(v) = E_S(v') iff E_T(v) = E_T(v'), so the same pairs occur. For such a pair F_S(v) - F_T(v) = F_S(v') - F_T(v'), so the phases agree. QED
This is where deferred measurement is proved: a phase that depends on a measured value alone, a second copy of it, and the moment at which it is read do not matter.

Splits
------
splits[i] says how the converter read the conditional at position i of the source: [(bits, truth, steps)] with steps ("gate", name, params, qubits) for everybody or
("core", {parity mask: angle}) under the condition. Before the source is run, `_local` multiplies the steps for every value of the condition and compares them with the
block that the program runs then. They must agree up to a phase, which depends on measured bits alone.
zs lists (i, j) where the target has H, CX's onto the same wire and H again at positions i to j; this is a Z on the XOR of the controls, and is read as one.

Conditions: a condition is read as its truth table over the XORs that it depends on, at most MOST_BITS of them. If there are more, it has to be one XOR (`_as_parity`),
as in a dynamic GHZ program; then the table has that XOR as its only argument.

Numbers: XORs, conditions and spans are exact. Angles and matrices are floats, compared to TOL; the result is the sum of all differences that were accepted.
"""
import math
from collections import deque
from fractions import Fraction

import numpy as np
from qiskit.circuit import Clbit, IfElseOp
from qiskit.circuit.classical import expr

TOL, MOST_BITS, MOST_RANK = 1e-8, 10, 16
_PHASE = {"z": math.pi, "s": math.pi / 2, "sdg": -math.pi / 2, "t": math.pi / 4, "tdg": -math.pi / 4}
_IGNORED = ("barrier", "id", "delay")


class NotProved(ValueError):
    """No proof was found. That does not say that the circuits differ."""


# ---------- conditions ----------

def _evaluate(e, value):
    """A condition's or an expression's value, with value(clbit) in {0, 1}."""
    number = lambda v: value(v) if isinstance(v, Clbit) else sum(value(b) << k for k, b in enumerate(v))      # noqa: E731
    if isinstance(e, tuple):
        return int(number(e[0]) == int(e[1]))
    if isinstance(e, expr.Var):
        return number(e.var)
    if isinstance(e, expr.Value):
        return int(e.value)
    if isinstance(e, expr.Cast):
        x = _evaluate(e.operand, value)
        return int(x != 0) if e.type.kind.__name__ == "Bool" else x
    if isinstance(e, expr.Unary):
        x = _evaluate(e.operand, value)
        if e.op.name == "LOGIC_NOT" or e.type.kind.__name__ == "Bool":
            return int(not x)
        if e.op.name == "BIT_NOT":
            return ~x & ((1 << e.type.width) - 1)
    if isinstance(e, expr.Binary):
        x, y, name = _evaluate(e.left, value), _evaluate(e.right, value), e.op.name
        if name in ("BIT_AND", "BIT_OR", "BIT_XOR"):
            return x & y if name == "BIT_AND" else x | y if name == "BIT_OR" else x ^ y
        if name in ("LOGIC_AND", "LOGIC_OR"):
            return int(bool(x) and bool(y)) if name == "LOGIC_AND" else int(bool(x) or bool(y))
        if name in ("EQUAL", "NOT_EQUAL"):
            return int((x == y) == (name == "EQUAL"))
    raise NotProved(f"an expression that is not understood: {e!r}")


def _as_parity(e, value):
    """The XOR that a condition or a Boolean expression is, with value(clbit) as an XOR (bit 0: the constant 1); None if it is not seen to be one."""
    if isinstance(e, tuple):
        return value(e[0]) ^ (not int(e[1])) if isinstance(e[0], Clbit) else None
    if e.type.kind.__name__ != "Bool":
        return None
    if isinstance(e, expr.Var):
        return value(e.var) if isinstance(e.var, Clbit) else None
    if isinstance(e, expr.Value):
        return int(bool(e.value))
    if isinstance(e, expr.Cast):
        return _as_parity(e.operand, value)
    if isinstance(e, expr.Unary):                               # of a Bool, LOGIC_NOT and BIT_NOT are the same
        x = _as_parity(e.operand, value) if e.op.name in ("LOGIC_NOT", "BIT_NOT") else None
        return None if x is None else x ^ 1
    if isinstance(e, expr.Binary) and e.op.name in ("BIT_XOR", "EQUAL", "NOT_EQUAL"):
        x, y = _as_parity(e.left, value), _as_parity(e.right, value)
        return None if x is None or y is None else x ^ y ^ (e.op.name == "EQUAL")
    return None


def _reads(e):
    """The bits that a condition or an expression reads."""
    found = [e[0]] if isinstance(e, tuple) else [v.var for v in expr.iter_vars(e)]
    out = {}
    for v in found:
        if not isinstance(v, Clbit) and not hasattr(v, "__len__"):
            raise NotProved("a classical variable that is not made of bits")
        out.update(dict.fromkeys([v] if isinstance(v, Clbit) else v))
    return list(out)


# ---------- real functions as sums of parities: {XOR of variables (an int, bit 0 is the constant 1): coefficient}, key 0 for the constant function 1 ----------

def _parity(p, x=1):
    """x * (the value 0 or 1 of the XOR p)"""
    if p == 0:
        return {}
    if p == 1:
        return {0: x}
    return {0: x, p ^ 1: -x} if p & 1 else {p: x}


def _add(f, g, x=1):
    for k, v in g.items():
        f[k] = f.get(k, 0) + x * v


def _times(f, g):
    """p q = (p + q - (p xor q)) / 2 for two parities"""
    out = {}
    for p, x in f.items():
        for q, y in g.items():
            if not p or not q:
                _add(out, {p | q: x * y})
            else:
                _add(out, {p: x * y / 2})
                _add(out, {q: x * y / 2})
                if p != q:
                    _add(out, {p ^ q: -x * y / 2})
    return out


def _function(truth, args):
    """truth[index of the values of args] as a sum of parities of XORs of args; exact"""
    n = len(truth)
    a = np.array([int(t) for t in truth], dtype=object)
    step = 1
    while step < n:                                             # Walsh-Hadamard, integers
        for i in range(0, n, 2 * step):
            x, y = a[i:i + step].copy(), a[i + step:i + 2 * step].copy()
            a[i:i + step], a[i + step:i + 2 * step] = x + y, x - y
        step *= 2
    out = {}
    for s in range(n):
        if a[s]:                                                # (-1)^parity = 1 - 2 parity
            x, p = Fraction(int(a[s]), n), 0
            for i, arg in enumerate(args):
                p ^= arg if s >> i & 1 else 0
            _add(out, {0: x})
            _add(out, _parity(p, -2 * x))
    return {k: v for k, v in out.items() if v}


def _as_xor(f):
    """The XOR that the 0/1 function f is, or None."""
    rest = {k: v for k, v in f.items() if v}
    if set(rest) <= {0}:
        return {0: 0, 1: 1}.get(rest.get(0, 0))
    keys = [k for k in rest if k]
    if len(keys) != 1 or abs(rest[keys[0]]) != 1:
        return None
    return keys[0] if rest[keys[0]] == 1 and not rest.get(0) else keys[0] ^ 1 if rest[keys[0]] == -1 and rest.get(0) == 1 else None


def _sorted(args, truth):
    """The same truth table with its arguments in increasing order."""
    order = sorted(range(len(args)), key=lambda k: args[k])
    return tuple(args[k] for k in order), tuple(truth[sum((x >> i & 1) << k for i, k in enumerate(order))] for x in range(len(truth)))


# ---------- linear algebra over XORs ----------

class _Span:
    """Span of XORs, constants left out."""

    def __init__(self, masks=()):
        self.rows = {}                                          # leading bit -> (vector, which kept vectors it is made of)
        self.kept = 0
        for m in masks:
            self.add(m)

    def reduce(self, m):
        """(m without the leading bits of the rows, the same for all m that differ by the span; which kept vectors were taken off)"""
        m, made, todo = m & ~1, 0, m & ~1
        while todo:
            k = todo.bit_length()
            row = self.rows.get(k)
            if row is not None:
                m, made = m ^ row[0], made ^ row[1]
            todo = m & (1 << k - 1) - 1
        return m, made

    def add(self, m):
        left, made = self.reduce(m)
        if left:
            self.rows[left.bit_length()] = (left, made ^ 1 << self.kept)
            self.kept += 1
        return left

    def has(self, m):
        return not self.reduce(m)[0]


# ---------- matrices ----------

def _matrix(name, params):
    from qiskit.circuit.library import get_standard_gate_name_mapping
    gate = get_standard_gate_name_mapping()[name]
    return (gate.base_class(*params) if params else gate).to_matrix()


def _embed(u, qubits, n):
    """u on `qubits` (first the least significant) of n qubits"""
    k, out = len(qubits), np.zeros((1 << n, 1 << n), complex)
    rest = [sum((x >> i & 1) << q for i, q in enumerate(set(range(n)) - set(qubits))) for x in range(1 << n - k)]
    at = [sum((x >> i & 1) << q for i, q in enumerate(qubits)) for x in range(1 << k)]
    for r in rest:
        out[np.ix_([r | a for a in at], [r | a for a in at])] = u
    return out


def _gates(block):
    """[(operation, qubits)] of an if_else's block; None is the empty block."""
    out = [(i.operation, [block.find_bit(q).index for q in i.qubits]) for i in (block.data if block is not None else ()) if i.operation.name not in _IGNORED]
    if any(i.clbits for i in (block.data if block is not None else ())) or not all(hasattr(op, "to_matrix") for op, _ in out):
        raise NotProved("an operation in a conditional that is not a gate")
    return out


def _parts(sets, n):
    """The qubits 0 to n - 1 in groups such that every one of the sets lies in one group. Each group is a tensor factor of what acts on the sets."""
    groups = [{q} for q in range(n)]
    for s in sets:
        hit = [g for g in groups if g & set(s)]
        groups = [g for g in groups if not g & set(s)] + ([set().union(*hit)] if hit else [])
    if max(map(len, groups)) > 5:
        raise NotProved("a conditional that ties too many qubits together")
    return sorted(sorted(g) for g in groups)


def _block(gates, group):
    """The unitary of the gates on the qubits of one group"""
    u = np.eye(1 << len(group), dtype=complex)
    for op, qs in gates:
        if qs[0] in group:
            u = _embed(op.to_matrix(), [group.index(q) for q in qs], len(group)) @ u
    return u


def _apart(u, v):
    """Largest difference of two unitaries, up to a phase"""
    k = np.unravel_index(np.argmax(abs(v)), v.shape)
    if abs(u[k]) < 1e-3:
        return 2.0
    phase = u[k] / v[k]
    return float(np.abs(u - v * phase / abs(phase)).max())


# ---------- one circuit on symbols ----------

class _Run:
    def __init__(self, circuit, inputs, variables, spread=False):
        self.circuit, self.spread, self.on = circuit, spread, []                  # on: the wires of each factor
        self.wire = [2 << q if q < inputs else 0 for q in range(circuit.num_qubits)]      # variable k is bit k + 1; the first ones are the inputs
        self.bit = dict.fromkeys(range(circuit.num_clbits), 0)
        self.inputs, self.made = inputs, {}                      # variable -> its factor
        self.count, self.phase, self.env, self.factors, self.error = variables, {}, [], [], 0.0

    def new(self):
        self.count += 1
        return 1 << self.count

    def truth(self, e, table=None):
        """The condition (or a truth table over the bits `e`) as a real function of the variables, and what it is as (live XORs, truth table)."""
        index = lambda c: self.circuit.find_bit(c).index        # noqa: E731
        reads = _reads(e) if table is None else [self.circuit.clbits[b] for b in e]
        live = sorted({self.bit[index(c)] & ~1 for c in reads} - {0})
        if len(live) > MOST_BITS:                               # too many for a table, unless the condition is one XOR: then that is the only thing it depends on
            p = _as_parity(e, lambda c: self.bit[index(c)]) if table is None else None
            if p is None:
                raise NotProved("a condition on too many bits")
            return [p & 1, 1 ^ p & 1] if p & ~1 else [p & 1], [p & ~1] if p & ~1 else []
        out = []
        for x in range(1 << len(live)):
            at = dict(zip(live, (x >> i & 1 for i in range(len(live)))))
            value = lambda c: at.get(self.bit[index(c)] & ~1, 0) ^ (self.bit[index(c)] & 1)       # noqa: E731, B023
            out.append(_evaluate(e, value) if table is None else table[sum(value(c) << i for i, c in enumerate(reads))])
        return out, live

    def condition(self, op, table=None):
        truth, live = self.truth(op, table)
        return _function([int(bool(t)) for t in truth], live), (tuple(live), tuple(int(bool(t)) for t in truth))

    # g: the 0/1 function under which the gate runs, None for always
    def diagonal(self, terms, g=None):
        """phase of sum of angle * parity, (XOR, angle) each"""
        for p, angle in terms:
            f = _parity(p) if g is None else _times(g, _parity(p, Fraction(1)))
            _add(self.phase, f, angle)

    def native(self, name, params, qs, g=None, xor=1):
        """Whether the gate was done by changing values and the phase. xor: g as an XOR, if it is one."""
        w = self.wire
        if name in _IGNORED:
            return True
        if name in _PHASE or name in ("rz", "p", "u1"):
            self.diagonal([(w[qs[0]], _PHASE[name] if name in _PHASE else float(params[0]))], g)
        elif name in ("cz", "cp", "crz", "rzz"):
            a, b = (w[q] for q in qs)
            x = math.pi if name == "cz" else float(params[0])
            self.diagonal({"cz": ((a, x / 2), (b, x / 2), (a ^ b, -x / 2)), "cp": ((a, x / 2), (b, x / 2), (a ^ b, -x / 2)),
                           "crz": ((b, x / 2), (a ^ b, -x / 2)), "rzz": ((a ^ b, x),)}[name], g)
        elif name in ("x", "y") and xor is not None:            # y = x z up to a phase
            if name == "y":
                self.diagonal([(w[qs[0]], math.pi)], g)
            w[qs[0]] ^= xor
        elif name == "cx" and g is None:
            w[qs[1]] ^= w[qs[0]]
        elif name == "swap" and g is None:
            w[qs[0]], w[qs[1]] = w[qs[1]], w[qs[0]]
        else:
            return False
        return True

    def opaque(self, matrices, qs, when=()):
        """A factor of the amplitude. matrices: one for each value of the condition `when`. A qubit on which all are diagonal keeps its value."""
        n = len(qs)
        keeps = [all(np.abs(u[np.array([[(r ^ c) >> k & 1 for c in range(1 << n)] for r in range(1 << n)], bool)]).max(initial=0) < 1e-12 for u in matrices) for k in range(n)]
        self.factors.append((matrices, tuple(self.wire[q] for q in qs), when, tuple(keeps)))
        self.on.append(tuple(qs))
        for q, keep in zip(qs, keeps):
            if not keep:
                self.wire[q] = self.new()
                self.made[self.wire[q]] = self.factors[-1]

    def names(self):
        """The factors by their wires, and on the same wires by their order, with the variables named in that order: a product may be written in any order."""
        self.factors = [self.factors[k] for k in sorted(range(len(self.factors)), key=lambda k: self.on[k])]
        new, n = {1 << k: 1 << k for k in range(self.inputs + 1)}, self.inputs
        order = {id(f): [y for y, m in self.made.items() if m is f] for f in self.factors}
        for f in self.factors:
            for y in sorted(order[id(f)]):
                n += 1
                new[y] = 1 << n

        def to(x):
            out = 0
            while x:
                low = x & -x
                out, x = out ^ new[low], x ^ low
            return out
        self.wire, self.env = [to(w) for w in self.wire], [to(e) for e in self.env]
        self.bit, self.phase = {k: to(b) for k, b in self.bit.items()}, {to(p): x for p, x in self.phase.items()}
        self.factors = [(u, tuple(map(to, a)), when and _sorted(tuple(map(to, when[0])), when[1]), keep) for u, a, when, keep in self.factors]
        return self

    def gate(self, op, qs):
        if not self.native(op.name, op.params, qs):
            if not hasattr(op, "to_matrix") or len(qs) > 5:
                raise NotProved(f"unknown operation {op.name}")
            self.opaque((op.to_matrix(),), qs)

    def conditional(self, op, qs):
        g, when = self.condition(op.condition)
        blocks = [b for b in op.blocks if b is not None and any(i.operation.name not in _IGNORED for i in b.data)]
        xor = _as_xor(g)
        names = {i.operation.name for b in blocks for i in b.data}
        if blocks == [op.blocks[0]] and names <= {*_IGNORED, *_PHASE, "rz", "p", "u1", "cz", "cp", "crz", "rzz", *(("x", "y") if xor is not None else ())}:
            for i in blocks[0].data:
                if self.spread and i.operation.name == "x":      # as H Z^g H
                    q = qs[blocks[0].find_bit(i.qubits[0]).index]
                    self.opaque((_matrix("h", []),), [q])
                    self.native("z", [], [q], g)
                    self.opaque((_matrix("h", []),), [q])
                    continue
                self.native(i.operation.name, i.operation.params, [qs[blocks[0].find_bit(q).index] for q in i.qubits], g, xor)
            return
        if not blocks:
            return
        both = [_gates(op.blocks[1] if len(op.blocks) > 1 else None), _gates(op.blocks[0])]
        used = [q for _, q in both[0] + both[1]]
        for group in _parts(used, len(qs)):
            if any(set(q) & set(group) for q in used):
                self.opaque(tuple(_block(b, group) for b in both), [qs[q] for q in group], when)

    def split(self, op, qs, found):
        """A conditional by the converter's steps, after `_local` has proved them."""
        truth, live = self.truth(op.condition)
        self._local(op, len(qs), found, [int(bool(t)) for t in truth], live)
        for bits, table, steps in found:
            g = self.condition(bits, table)[0]
            for s in steps:
                if s[0] == "gate":
                    if not self.native(s[1], s[2], [qs[q] for q in s[3]]):
                        self.opaque((_matrix(s[1], s[2]),), [qs[q] for q in s[3]])
                else:
                    terms = []
                    for mask, angle in s[1].items():
                        p = 0
                        for i, q in enumerate(qs):
                            p ^= self.wire[q] if mask >> i & 1 else 0
                        terms.append((p, angle))
                    self.diagonal(terms, g)

    def _local(self, op, n, found, truth, live):
        """The steps are the program's block for every value of the condition's bits (up to a phase)."""
        tables = [self.truth(bits, table) for bits, table, _ in found]
        cases = set()
        for x in range(1 << len(live)):
            on = []
            for t, l in tables:
                if not set(l) <= set(live):
                    raise NotProved("a split reads another bit than its conditional")
                on.append(int(t[sum((x >> live.index(b) & 1) << i for i, b in enumerate(l))]))
            cases.add((truth[x], tuple(on)))
        both = [_gates(op.blocks[1] if len(op.blocks) > 1 else None), _gates(op.blocks[0])]
        steps = [(k, s) for k, (_, _, steps) in enumerate(found) for s in steps]
        wires = [list(s[3]) if s[0] == "gate" else [q for q in range(n) if m >> q & 1] for _, s in steps for m in (s[1] if s[0] == "core" else (0,))]
        for group in _parts([q for _, q in both[0] + both[1]] + [w for w in wires if w], n):
            here = sum(1 << q for q in group)
            for taken, on in cases:
                got = np.eye(1 << len(group), dtype=complex)
                for k, s in steps:
                    if s[0] == "gate":
                        if s[3][0] in group:
                            got = _embed(_matrix(s[1], s[2]), [group.index(q) for q in s[3]], len(group)) @ got
                    elif on[k]:
                        at = [sum((x >> i & 1) << q for i, q in enumerate(group)) for x in range(1 << len(group))]
                        got = np.exp([1j * sum(a * ((x & m).bit_count() & 1) for m, a in s[1].items() if m & here) for x in at])[:, None] * got
                d = _apart(got, _block(both[taken], group))
                if d > TOL:
                    raise NotProved(f"the steps of a conditional differ from its block by {d:.1e}")
                self.error += d

    def controlled_z(self, i, j):
        ops = [(x.operation.name, [self.circuit.find_bit(q).index for q in x.qubits]) for x in self.circuit.data[i:j + 1]]
        t = ops[0][1][0]
        if j <= i or any(o != ("h", [t]) for o in (ops[0], ops[-1])) or any(name != "cx" or q[1] != t for name, q in ops[1:-1]):
            raise NotProved("a wrong hint")
        for _, q in ops[1:-1]:
            self.native("cz", [], q)

    def run(self, splits, zs=()):
        c, zs, skip = self.circuit, dict(zs), -1
        for n, i in enumerate(c.data):
            if n <= skip:
                continue
            if n in zs:
                skip = zs[n]
                self.controlled_z(n, skip)
                continue
            op, name = i.operation, i.operation.name
            qs, cs = [c.find_bit(q).index for q in i.qubits], [c.find_bit(b).index for b in i.clbits]
            if name in _IGNORED:
                continue
            if name == "measure":
                self.bit[cs[0]] = self.wire[qs[0]]
                self.env.append(self.wire[qs[0]])
            elif name == "reset":
                self.env.append(self.wire[qs[0]])
                self.wire[qs[0]] = 0
            elif name == "store":
                if not isinstance(op.lvalue, expr.Var) or not isinstance(op.lvalue.var, Clbit):
                    raise NotProved("a store to more than one bit")
                v = _as_xor(self.condition(op.rvalue)[0])
                if v is None:
                    raise NotProved("a store of something that is not an XOR of bits")
                self.bit[c.find_bit(op.lvalue.var).index] = v
            elif isinstance(op, IfElseOp):
                self.split(op, qs, splits[n]) if n in splits else self.conditional(op, qs)
            elif i.clbits or getattr(op, "condition", None) is not None:
                raise NotProved(f"unknown operation {name}")
            else:
                self.gate(op, qs)
        return self


# ---------- the comparison ----------

def _only_environment(f, span):
    """Largest distance, mod 2 pi, of the real function f from a function of the environment's XORs alone."""
    f = {p: math.remainder(float(x), 2 * math.pi) for p, x in f.items() if p}
    small = sum(abs(x) for x in f.values() if abs(x) <= 1e-10)
    f = {p: x for p, x in f.items() if abs(x) > 1e-10 and not span.has(p)}
    if not f:
        return small
    base = _Span()                                              # coordinates: first the environment's directions that occur, then the others
    inside, outside = [], _Span()
    for p in f:
        left = span.reduce(p)[0]
        if outside.add(left):
            base_vector = left
            inside.append(base_vector)
    others = [p ^ q for p in f for q in [_combine(p, inside, span)]]
    env = _Span()
    axes = list(inside)
    for e in others:
        if env.add(e):
            axes.append(e & ~1)
    for a in axes:
        base.add(a)
    at = {p: base.reduce(p) for p in f}
    if any(left for left, _ in at.values()):
        raise NotProved("internal: a parity outside its own basis")
    groups = []                                                 # parities that share a coordinate
    for p in f:
        m, ps = at[p][1], [p]
        for g in [g for g in groups if g[0] & m]:
            groups.remove(g)
            m, ps = m | g[0], ps + g[1]
        groups.append((m, ps))
    worst, free = small, (1 << len(inside)) - 1
    for m, ps in groups:
        axis = [k for k in range(m.bit_length()) if m >> k & 1]
        if len(axis) > MOST_RANK:
            raise NotProved("a phase over too many variables")
        x = np.arange(1 << len(axis))
        total = np.zeros(len(x))
        for p in ps:
            bits = np.zeros(len(x), dtype=int)
            for j, k in enumerate(axis):
                if at[p][1] >> k & 1:
                    bits ^= x >> j & 1
            total += f[p] * bits
        ours = sum(1 << j for j, k in enumerate(axis) if free >> k & 1)
        off = total - total[x & ~ours]
        worst += float(np.abs(np.remainder(off + math.pi, 2 * math.pi) - math.pi).max())
    return worst


def _combine(p, inside, span):
    """The XOR of vectors of `inside` that equals p up to the environment's span."""
    target = span.reduce(p)[0]
    s = _Span()
    for v in inside:
        s.add(v)
    left, made = s.reduce(target)
    out = 0
    for k, v in enumerate(inside):
        out ^= v if made >> k & 1 else 0
    return out


def check(source, target, where=None, splits=None, spread=False, zs=()):
    """Prove that `target` is `source`, with qubit q of the source on wire where[q] at the end. Returns the sum of the rounding differences that were accepted.
    spread: a conditional X is taken as H Z^g H in both circuits, which conditionals.simple turns into it. Only for circuits that keep every qubit on its wire."""
    n = source.num_qubits
    where = range(n) if where is None else where
    if len(set(where)) != n or target.num_clbits != source.num_clbits or target.num_qubits < n:
        raise NotProved("the circuits do not fit together")
    s, t = _Run(source, n, n, spread).run(splits or {}), _Run(target, n, n, spread).run({}, zs)
    if spread:                                                  # the same program may lose its variables in another order
        s, t = s.names(), t.names()
    if len(s.factors) != len(t.factors):
        raise NotProved("a different number of operations that are not permutations or phases")
    error = s.error + t.error
    for k, ((u, a, g, keep), (v, b, h, keep2)) in enumerate(zip(s.factors, t.factors)):
        if a != b or g != h or keep != keep2 or len(u) != len(v) or any(x.shape != y.shape for x, y in zip(u, v)):
            raise NotProved(f"operation {k} acts on other values")
        d = max(float(np.abs(x - y).max()) for x, y in zip(u, v))
        if d > TOL:
            raise NotProved(f"operation {k} is another one")
        error += d
    if [s.wire[q] for q in range(n)] != [t.wire[w] for w in where]:
        raise NotProved("a qubit ends with another value")
    if s.bit != t.bit:
        raise NotProved("a bit ends with another value")
    left = set(range(target.num_qubits)) - set(where)
    one, two = _Span([*s.env, *s.bit.values()]), _Span([*t.env, *t.bit.values(), *(t.wire[w] for w in left)])
    if not all(two.has(r[0]) for r in one.rows.values()) or not all(one.has(r[0]) for r in two.rows.values()):
        raise NotProved("the environment learns something else")
    differ = dict(s.phase)
    _add(differ, t.phase, -1)
    phase = _only_environment(differ, one)
    if phase > TOL:
        raise NotProved(f"the phases differ by {phase:.1e}")
    return error + phase


def check_separate(source, target):
    """Prove feedforward.one_qubit_conditionals: every instruction of the source is in the target, a conditional perhaps as several with the same condition."""
    place = lambda c, i: ([c.find_bit(q).index for q in i.qubits], [c.find_bit(b).index for b in i.clbits])        # noqa: E731
    rest, error = deque(target.data), 0.0
    for i in source.data:
        qs, cs = place(source, i)
        if rest and place(target, rest[0]) == (qs, cs) and rest[0].operation == i.operation:
            rest.popleft()
            continue
        if not isinstance(i.operation, IfElseOp) or len(i.operation.blocks) > 1:
            raise NotProved("an instruction is missing")
        gates, todo, got = _gates(i.operation.blocks[0]), set(qs), {}
        if any(len(q) > 1 for _, q in gates):
            raise NotProved("a conditional was changed")
        while rest and isinstance(rest[0].operation, IfElseOp) and rest[0].operation.condition == i.operation.condition and len(rest[0].operation.blocks) == 1:
            at = place(target, rest[0])[0]
            if len(at) != 1 or at[0] not in todo:
                break
            todo.discard(at[0])
            got[qs.index(at[0])] = _gates(rest.popleft().operation.blocks[0])
        for q in range(len(qs)):
            d = _apart(_block(got.get(q) and [(op, [q]) for op, _ in got[q]] or [], [q]), _block([g for g in gates if g[1] == [q]], [q]))
            if d > TOL:
                raise NotProved("a conditional was not separated correctly")
            error += d
    if rest:
        raise NotProved("instructions were added")
    return error
