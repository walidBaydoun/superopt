"""Rules for rotations by any angle: rz(theta), and rz(theta) conditioned on a measured bit.

The rule tables know the phases T, T^dagger and S. A rotation by another angle was opaque to
them, so it blocked every rule around it. Here such a rotation takes part in rules, with its
angle kept as a symbol, and a rule is used only when it is proved for every value of its symbols.

Ops
---
("rz", q, form) and ("if_rz", c, q, form): diag(1, e^{i a}) on q, always or when bit c is 1. As
channels they equal Qiskit's rz (the phase it adds depends at most on classical bits). `form` is
the angle a, a sorted tuple of (symbol, coefficient). Every rotation of the input circuit is a symbol
of its own (0, 1, ...); the symbol PI4 is the constant pi/4. Coefficients are dyadic floats, so sums
and halves are exact.

Inside a rule the symbols are the positions of the left side's rotations: a rule never uses that
two angles happen to be equal, or that an angle is itself a sum.

Where the rules come from
-------------------------
1. From the table. Put T in place of each rotation (Z in place of each conditional one), look the
   piece up, and try to put the symbols back into the phases of what the table gives: every symbol
   goes to one phase, with sign + or -, or is dropped, and a constant makes up the rest. T T = S gives
   rz(a) rz(b) = rz(a + b) this way, and a rotation in front of a measurement goes away. Assignments
   that hold only at the angles of T are rejected (`assign`).
2. Two rules with conditional rotations that no table entry can suggest (`_templates`): two of
   them on the same bit and qubit add up, and
       measure q -> c; if c: rz(a) r   =   rz(a/2) r; cx q r; rz(-a/2) r; cx q r; measure q -> c.

Proof for every angle
---------------------
Let x = e^{i s} for a symbol s whose coefficients are integers (else take s over their common
denominator). A gate diag(1, e^{i k s}) multiplies the entries of an operator by 1, x^k or x^-k, so
every entry of a circuit's channel is a Laurent polynomial in x with exponents between -m and m, m
the sum of |k| over the circuit's rotations. Two such polynomials that agree at 2m + 1 different x are
equal, and for several symbols the same holds on the grid of all combinations (fix all but one).
`equivalent` checks a grid of eighth roots of unity, where every rotation is a power of T, with the
exact prover of kraus.py. No numerical angle is used. The finite check is known for unitary circuits
(Miller-Bakewell 2020; arXiv 2506.20985); the argument above is the same for channels, because
measurement, reset and feed-forward do not depend on the angle.
"""
import functools
import itertools
import math

import numpy as np

from .circuit import ALL_ARGS, ANGLE_ARGS
from .kraus import equivalent as kraus_equivalent

PI4 = -1                                # the constant symbol: pi/4
CONSTANT = {"s": 2, "sdg": 6, "z": 4, "t": 1, "tdg": 7}        # phases in units of pi/4
NAMED = {1: "t", 2: "s", 7: "tdg"}      # the table's own phases
MAX_SYMBOLS = 3                         # rotations in one left side
UNIT = {"t": 1, "tdg": 7, "s": 2}


def make(name, wires, form):
    """The op for a phase, as the table's own op where there is one; None when the angle is 0."""
    if not form:
        return None
    if len(form) == 1 and form[0][0] == PI4 and float(form[0][1]).is_integer():
        k = int(form[0][1]) % 8
        if k == 0:
            return None
        if name == "rz" and k in NAMED:
            return (NAMED[k], *wires)
        if name == "if_rz" and k == 4:
            return ("if_z", *wires)
        form = ((PI4, float(k)),)
    return (name, *wires, form)


def add_forms(terms):
    """The sum of coefficient * form over (form, coefficient) pairs."""
    total = {}
    for form, x in terms:
        for s, c in form:
            total[s] = total.get(s, 0.0) + c * x
    return tuple(sorted((s, c) for s, c in total.items() if c))


def instantiate(window, rule):
    """The right side `rule`, whose angles are over positions of `window`, with the window's angles."""
    out = []
    for op in rule:
        if op[0] in ANGLE_ARGS:
            form = add_forms([(((PI4, 1.0),) if i == PI4 else window[i][-1], x) for i, x in op[-1]])
            op = make(op[0], op[1:-1], form)
            if op is None:
                continue
        out.append(tuple(op))
    return out


def strip(ops):
    """ops without their angles: rotations are (name, wires...)."""
    return tuple([op[:-1] if op[0] in ANGLE_ARGS else op for op in ops])


def symbolic(ops):
    """Stripped ops with every rotation's angle the symbol of its position."""
    return tuple([(*op, ((i, 1.0),)) if op[0] in ANGLE_ARGS else tuple(op) for i, op in enumerate(ops)])


# ---------- proof ----------

_PROVED = {}


def _at(circuit, scale, point):
    """The Clifford+T circuit with symbol s at point[s] * scale[s] * pi/4."""
    out = []
    for op in circuit:
        if op[0] in ANGLE_ARGS:
            k = 0
            for s, c in op[-1]:
                k += c if s == PI4 else c * scale[s] * point[s]
            if k != int(k):
                raise ValueError(f"angle off the grid: {op!r}")
            k = int(k) % 8
            if k:
                out.append(("phase" if op[0] == "rz" else "if_phase", *op[1:-1], k))
        else:
            out.append(op)
    return tuple(out)


def equivalent(a, b, discard=None):
    """Whether two circuits are the same channel for every value of their symbols, exactly."""
    a, b = tuple(map(_tuples, a)), tuple(map(_tuples, b))
    key = (a, b, discard)
    hit = _PROVED.get(key)
    if hit is None:
        if len(_PROVED) > 1_000_000:
            _PROVED.clear()
        hit = _PROVED[key] = _equivalent(a, b, discard)
    return hit


def _tuples(op):
    return (*op[:-1], tuple((s, c) for s, c in op[-1])) if op[0] in ANGLE_ARGS else tuple(op)


def _equivalent(a, b, discard):
    coefficients = [{}, {}]
    for side, circuit in zip(coefficients, (a, b)):
        for op in circuit:
            if op[0] in ANGLE_ARGS:
                for s, c in op[-1]:
                    if s != PI4:
                        side.setdefault(s, []).append(c)
    symbols = sorted(set(coefficients[0]) | set(coefficients[1]))
    scale, points = {}, []
    for s in symbols:
        cs = coefficients[0].get(s, []) + coefficients[1].get(s, [])
        scale[s] = math.lcm(*[float(c).as_integer_ratio()[1] for c in cs])
        degree = max(sum(abs(c) for c in side.get(s, [])) for side in coefficients) * scale[s]
        n = int(2 * degree) + 1
        if n > 8:
            return False                # more points needed than eighth roots: not used
        points.append((2, 4, 0, 6, 1, 3, 5, 7)[:n])     # quarter turns first: Clifford circuits
    return all(kraus_equivalent(_at(a, scale, dict(zip(symbols, p))), _at(b, scale, dict(zip(symbols, p))), discard)
               for p in itertools.product(*points))


# ---------- numerical filter ----------
# Most ways to put symbols back are wrong, and most lookups are never applied. One evaluation in floating
# point at fixed generic angles picks the candidates; the optimizers prove a rule exactly the first time
# they apply it (graph_rewrite.py: _best, search_rewrite.py: _same_window) and never apply an unproved one.

_GENERIC = (0.7390851332, 1.9034827115, 2.8167530927, 0.3183098862)     # radians, no simple relations


def _numbers(n):
    """A fixed input state and a fixed observable on n qubits."""
    rng = np.random.default_rng(n)
    psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    m = rng.normal(size=(1 << n, 1 << n)) + 1j * rng.normal(size=(1 << n, 1 << n))
    return psi / np.linalg.norm(psi), m + m.conj().T


@functools.lru_cache(maxsize=None)
def _tables(n):
    index = np.arange(1 << n)
    ones = [(index >> q & 1).astype(bool) for q in range(n)]
    return _numbers(n), index, ones


def _fingerprint(circuit, n, m, discard):
    """Expectation of a fixed observable for every (bits before, bits after) at the generic angles."""
    (psi, observable), index, ones = _tables(n)
    out = {}
    for start in range(1 << m):
        runs = [(start, psi)]
        for op in circuit:
            name, new = op[0], []
            for bits, v in runs:
                if name in ("rz", "t", "tdg", "s"):
                    v = np.where(ones[op[1]], v * _turn(op), v)
                elif name in ("if_rz", "if_z"):
                    if bits >> op[1] & 1:
                        v = np.where(ones[op[2]], v * _turn(op), v)
                elif name == "x" or name == "if_x":
                    if name == "x" or bits >> op[1] & 1:
                        v = v[index ^ (1 << op[-1])]
                elif name == "cx":
                    v = np.where(ones[op[1]], v[index ^ (1 << op[2])], v)
                elif name == "h":
                    w = v[index ^ (1 << op[1])]
                    v = np.where(ones[op[1]], w - v, v + w) * _HALF
                elif name == "measure":
                    q, c = op[1:]
                    new.append((bits & ~(1 << c), np.where(ones[q], 0, v)))
                    bits, v = bits | 1 << c, np.where(ones[q], v, 0)
                elif name == "reset":
                    new.append((bits, np.where(ones[op[1]], 0, v)))
                    v = np.where(ones[op[1]], 0, v[index ^ (1 << op[1])])
                elif name == "copy":
                    a, b = op[1:]
                    bits = bits & ~(1 << b) | (bits >> a & 1) << b
                else:
                    raise ValueError(op)
                new.append((bits, v))
            runs = new
        for bits, v in runs:
            key = (start, bits if discard is None else bits & ~(1 << discard))
            out[key] = out.get(key, 0.0) + np.vdot(v, observable @ v).real
    return out


_HALF = math.sqrt(0.5)


def _turn(op):
    if op[0] in ANGLE_ARGS:
        a = sum(c * (math.pi / 4 if s == PI4 else _GENERIC[s % len(_GENERIC)] + s) for s, c in op[-1])
    else:
        a = math.pi / 4 * (4 if op[0] == "if_z" else UNIT[op[0]])
    return complex(math.cos(a), math.sin(a))


def _close(x, y):
    return all(abs(x.get(k, 0.0) - y.get(k, 0.0)) < 1e-7 for k in x.keys() | y.keys())


# ---------- rules ----------

def assign(lhs, rhs, discard=None):
    """The table's right side rhs with the symbols of lhs (`symbolic`) put into its phases, or None.

    rhs equals lhs with T (or Z on a conditional) in place of the rotations. The result is a candidate:
    it passed the numerical filter, and whoever applies it must prove it first (`equivalent`)."""
    symbols = [(i, op[0]) for i, op in enumerate(lhs) if op[0] in ANGLE_ARGS]
    phases = [i for i, op in enumerate(rhs) if op[0] in UNIT]
    flips = [i for i, op in enumerate(rhs) if op[0] == "if_z"]
    choices = [[(p, x) for p in (phases if name == "rz" else flips) for x in (1.0, -1.0)] + [None] for _, name in symbols]
    size = {"q": 0, "c": 0}
    for op in (*lhs, *rhs):
        for kind, x in wires(op):
            size[kind] = max(size[kind], x + 1)
    want = _fingerprint(lhs, size["q"], size["c"], discard)
    # dropped symbols last: a rotation seldom vanishes
    for choice in sorted(itertools.product(*choices), key=lambda c: sum(x is None for x in c)):
        put = {}
        for (i, _), at in zip(symbols, choice):
            if at is not None:
                put.setdefault(at[0], []).append((i, at[1]))
        out = []
        for i, op in enumerate(rhs):
            if i in put:
                name, unit = ("if_rz", 4) if op[0] == "if_z" else ("rz", 1)
                total = 4 if op[0] == "if_z" else UNIT[op[0]]
                rest = (total - unit * sum(x for _, x in put[i])) % 8
                op = (name, *op[1:], tuple(sorted(put[i] + ([(PI4, float(rest))] if rest else []))))
            out.append(op)
        if _close(want, _fingerprint(out, size["q"], size["c"], discard)):
            return tuple(out)
    return None


def _templates(local):
    """Right sides for the conditional rotations' own rules (module docstring)."""
    if len(local) != 2 or local[1][0] != "if_rz":
        return
    first, (_, c, r) = local
    if first == local[1]:
        yield (("if_rz", c, r, ((0, 1.0), (1, 1.0))),)
    elif first[0] == "measure" and first[2] == c and first[1] != r:
        q = first[1]
        yield (("rz", r, ((1, 0.5),)), ("cx", q, r), ("rz", r, ((1, -0.5),)), ("cx", q, r), first)


def options(local, lookup):
    """What the table gives for a stripped local piece with rotations: [(right side over the symbols
    of its positions, discarded bit, alternative)]. lookup(piece) does the same for the table's ops."""
    if sum(op[0] in ANGLE_ARGS for op in local) > MAX_SYMBOLS:
        return []
    lhs = symbolic(local)
    out = [(rhs, None, False) for rhs in _templates(local) if equivalent(lhs, rhs)]
    probe = tuple([("t", *op[1:]) if op[0] == "rz" else ("if_z", *op[1:]) if op[0] == "if_rz" else op for op in local])
    for rhs, dead, alt in lookup(probe):
        new = assign(lhs, rhs, dead)
        if new is not None and not any(new == o[0] and dead == o[1] for o in out):
            out.append((new, dead, alt))
    return out


# ---------- circuits ----------

class Angles:
    """The rotations of one input circuit: symbol -> angle in radians."""

    def __init__(self):
        self.values = []

    def op(self, instruction, wires, conditional=None):
        """The op of a one-qubit phase gate the table lacks (or, conditional on a bit, of any phase),
        else None."""
        name = instruction.name
        if name in CONSTANT:
            form = ((PI4, float(CONSTANT[name])),)
        elif name in ("rz", "p", "u1"):
            try:
                value = float(instruction.params[0])
            except TypeError:
                return None                     # an unbound parameter
            form = ((len(self.values), 1.0),)
            self.values.append(value)
        else:
            return None
        return make("rz", wires, form) if conditional is None else make("if_rz", (conditional, *wires), form)

    def radians(self, form):
        return math.fsum(c * (math.pi / 4 if s == PI4 else self.values[s]) for s, c in form)


def wires(op):
    """[(kind, wire)] of an op."""
    return list(zip(ALL_ARGS[op[0]], op[1:]))
