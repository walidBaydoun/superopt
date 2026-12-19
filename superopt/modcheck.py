"""Exact randomized equivalence check of two whole dynamic circuits (arithmetic mod a prime).

An independent check of benchmark outputs, sharing no code with the rule tables, the
matchers, space.py or kraus.py. It reads Qiskit circuits directly.

Method
------
Every gate the benchmarks use has entries in Z[w, 1/sqrt2] (w = e^{i pi/4}), except
rz(theta) for general theta. Up to a global phase, which a channel does not see,
rz(theta) = diag(1, z) with z = e^{i theta}. Map

    w -> a primitive 8th root of unity mod p,   1/sqrt2 -> (w + w^7)^{-1} mod p,
    z_theta -> an independent random r_theta mod p (one per distinct angle),

and conjugates to the inverses (conj w = w^7, conj z = z^{-1}). The channel output for a
probe input X and read-outs Y_b,

    f = sum_b < Y_b, Phi(X)_b >,

is then a polynomial in the entries of X, Y and the r's, evaluated at random points. If
the two circuits are equal as polynomial identities (which they are when a rewrite only
touches Clifford+T parts and keeps every rz), their values agree; if the channels differ
at the actual angles, the polynomials differ and a random evaluation detects it except
with probability at most deg / p (Schwartz-Zippel), here below 1e-6 per probe; two
independent probes are used. Angles that are multiples of pi/4 are mapped exactly to
powers of w, so identities among Clifford+T gates are respected.

The classical register starts at 0, as when the circuits run; the quantum input is a
random operator X (all quantum inputs at once). Cost: 4**n per classical value reached,
so this is for logical circuits of up to about 11 qubits.
"""
import math

import numpy as np
from qiskit.circuit import ClassicalRegister, Clbit, IfElseOp
from qiskit.circuit.classical import expr, types

P = 2013265921                     # 15 * 2**27 + 1, prime, = 1 (mod 8); P**2 * 2 < 2**63


def _root8():
    for g in range(2, 100):
        w = pow(g, (P - 1) // 8, P)
        if pow(w, 4, P) == P - 1:
            return w
    raise ValueError


W = _root8()
W7 = pow(W, 7, P)
INV_SQRT2 = pow((W + W7) % P, P - 2, P)       # (w + w^-1)^2 = 2
assert INV_SQRT2 * INV_SQRT2 * 2 % P == 1


class TooLarge(Exception):
    pass


def _wpow(k):
    return pow(W, k % 8, P)


class _Gates:
    """2x2 gate matrices mod P and their conjugates, with random values for rz angles.

    The value for an angle depends only on (seed, angle), so two circuits compared with
    the same seed see the same value for the same angle; -theta gets the inverse of the
    value for theta, as e^{-i theta} = conj e^{i theta}.
    """

    def __init__(self, seed):
        self.seed = seed
        self.angles = set()

    def _phase(self, theta):
        k = theta / (math.pi / 4)
        if abs(k - round(k)) < 1e-9:
            e = int(round(k))
            return _wpow(e), _wpow(-e)
        t = math.remainder(theta, 2 * math.pi)            # in [-pi, pi]
        key = round(abs(t), 12)
        self.angles.add(key)
        r = int(np.random.default_rng([self.seed, int(key * 10 ** 12)]).integers(2, P - 1))
        rinv = pow(r, P - 2, P)
        return (r, rinv) if t > 0 else (rinv, r)

    def matrix(self, name, params):
        """(U, conj U) as 2x2 integer arrays mod P."""
        if name == "h":
            u = np.array([[1, 1], [1, P - 1]], dtype=np.int64) * INV_SQRT2 % P
            return u, u
        if name == "x":
            u = np.array([[0, 1], [1, 0]], dtype=np.int64)
            return u, u
        if name in ("s", "sdg", "t", "tdg", "z", "rz", "p"):
            e = {"s": 2, "sdg": -2, "t": 1, "tdg": -1, "z": 4}.get(name)
            if e is not None:
                d, dc = _wpow(e), _wpow(-e)
            else:
                d, dc = self._phase(float(params[0]))
            return (np.array([[1, 0], [0, d]], dtype=np.int64), np.array([[1, 0], [0, dc]], dtype=np.int64))
        if name == "y":                     # y = i x z ~ x z up to phase
            u = np.array([[0, P - 1], [1, 0]], dtype=np.int64)
            return u, u
        if name == "sx":                    # sx = (1/2)[[1+i, 1-i], [1-i, 1+i]]
            i = _wpow(2)
            half = pow(2, P - 2, P)
            u = np.array([[(1 + i) % P, (1 - i) % P], [(1 - i) % P, (1 + i) % P]], dtype=np.int64) * half % P
            ic = _wpow(-2)
            uc = np.array([[(1 + ic) % P, (1 - ic) % P], [(1 - ic) % P, (1 + ic) % P]], dtype=np.int64) * half % P
            return u, uc
        raise ValueError(f"unsupported gate {name}")


def _apply_left(X, u, q, n):
    """u (2x2) on qubit q of the row index of X (2^n x 2^n), qubit 0 = least significant."""
    V = X.reshape(1 << (n - q - 1), 2, 1 << q, -1)
    a, b = V[:, 0], V[:, 1]
    out = np.empty_like(V)
    out[:, 0] = (u[0, 0] * a + u[0, 1] * b) % P
    out[:, 1] = (u[1, 0] * a + u[1, 1] * b) % P
    return out.reshape(X.shape)


def _apply(X, u, uc, q, n):
    """X -> U X U^dagger, with U^dagger = (conj U)^T."""
    X = _apply_left(X, u, q, n)
    return _apply_left(X.T, uc, q, n).T.copy()


def _bits(n):
    return np.arange(1 << n)


class _Sim:
    def __init__(self, n, m, gates, max_states):  # noqa: D401
        self.n, self.m, self.g, self.max_states = n, m, gates, max_states

    def run(self, circuit, states, qmap, cmap):
        for inst in circuit.data:
            op = inst.operation
            qs = [qmap[circuit.find_bit(q).index] for q in inst.qubits]
            cs = [cmap[circuit.find_bit(c).index] for c in inst.clbits]
            name = op.name
            if name in ("barrier", "delay", "id"):
                continue
            if isinstance(op, IfElseOp):
                states = self._if_else(circuit, inst, op, states, qmap, cmap)
            elif name == "measure":
                states = self._measure(states, qs[0], cs[0])
            elif name == "reset":
                states = self._reset(states, qs[0])
            elif name == "cx":
                states = {b: self._cx(X, qs[0], qs[1]) for b, X in states.items()}
            elif name == "cz":
                states = {b: self._cz(X, qs[0], qs[1]) for b, X in states.items()}
            elif name == "store":
                states = self._store(circuit, op, states, cmap)
            else:
                u, uc = self.g.matrix(name, op.params)
                states = {b: _apply(X, u, uc, qs[0], self.n) for b, X in states.items()}
            if len(states) > self.max_states:
                raise TooLarge(f"more than {self.max_states} classical values")
        return states

    def _cx(self, X, c, t):
        r = _bits(self.n)
        perm = r ^ (((r >> c) & 1) << t)
        return X[perm][:, perm]

    def _cz(self, X, a, b):
        r = _bits(self.n)
        sign = np.where(((r >> a) & 1) & ((r >> b) & 1), P - 1, 1)
        return X * sign[:, None] % P * sign[None, :] % P

    def _measure(self, states, q, c):
        out = {}
        r = _bits(self.n)
        for b, X in states.items():
            for bit in (0, 1):
                keep = ((r >> q) & 1) == bit
                Y = np.where(keep[:, None] & keep[None, :], X, 0)
                if Y.any():
                    nb = (b & ~(1 << c)) | (bit << c)
                    out[nb] = (out[nb] + Y) % P if nb in out else Y
        return out

    def _reset(self, states, q):
        r = _bits(self.n)
        zero = ((r >> q) & 1) == 0
        out = {}
        for b, X in states.items():
            Y = np.where(zero[:, None] & zero[None, :], X, 0)
            idx = np.flatnonzero(zero)
            Y[np.ix_(idx, idx)] = (Y[np.ix_(idx, idx)] + X[np.ix_(idx | (1 << q), idx | (1 << q))]) % P
            out[b] = Y
        return out

    def _cond_value(self, circuit, cond, b, cmap):
        if isinstance(cond, expr.Expr):
            return bool(self._eval(circuit, cond, b, cmap))
        target, val = cond
        if isinstance(target, Clbit):
            return ((b >> cmap[circuit.find_bit(target).index]) & 1) == int(val)
        if isinstance(target, ClassicalRegister):
            bits = [cmap[circuit.find_bit(x).index] for x in target]
            return sum(((b >> i) & 1) << k for k, i in enumerate(bits)) == int(val)
        raise ValueError(f"unsupported condition {cond!r}")

    def _eval(self, circuit, e, b, cmap):
        """Value of a classical expression for the classical state b (bools and unsigned ints)."""
        if isinstance(e, expr.Var):
            v = e.var
            if isinstance(v, Clbit):
                return bool((b >> cmap[circuit.find_bit(v).index]) & 1)
            if isinstance(v, ClassicalRegister):
                return sum(((b >> cmap[circuit.find_bit(x).index]) & 1) << k for k, x in enumerate(v))
            raise ValueError(f"unsupported variable {v!r}")
        if isinstance(e, expr.Value):
            return e.value
        if isinstance(e, expr.Cast):
            x = self._eval(circuit, e.operand, b, cmap)
            return bool(x) if e.type.kind is types.Bool else int(x)
        if isinstance(e, expr.Unary):
            x = self._eval(circuit, e.operand, b, cmap)
            if e.op is expr.Unary.Op.LOGIC_NOT:
                return not x
            if e.op is expr.Unary.Op.BIT_NOT:
                return (not x) if isinstance(x, bool) else (~x) & ((1 << e.type.width) - 1)
            raise ValueError(f"unsupported unary {e.op}")
        if isinstance(e, expr.Binary):
            x = self._eval(circuit, e.left, b, cmap)
            y = self._eval(circuit, e.right, b, cmap)
            O = expr.Binary.Op
            table = {O.BIT_AND: lambda: x & y, O.BIT_OR: lambda: x | y, O.BIT_XOR: lambda: x ^ y,
                     O.LOGIC_AND: lambda: bool(x) and bool(y), O.LOGIC_OR: lambda: bool(x) or bool(y),
                     O.EQUAL: lambda: x == y, O.NOT_EQUAL: lambda: x != y, O.LESS: lambda: x < y,
                     O.LESS_EQUAL: lambda: x <= y, O.GREATER: lambda: x > y, O.GREATER_EQUAL: lambda: x >= y}
            if e.op not in table:
                raise ValueError(f"unsupported binary {e.op}")
            return table[e.op]()
        raise ValueError(f"unsupported expression {e!r}")

    def _if_else(self, circuit, inst, op, states, qmap, cmap):
        cond = op.condition
        true_body, false_body = op.blocks[0], op.blocks[1] if len(op.blocks) > 1 else None
        bq = [qmap[circuit.find_bit(q).index] for q in inst.qubits]
        bc = [cmap[circuit.find_bit(c).index] for c in inst.clbits]
        out = {}
        for b, X in states.items():
            body = true_body if self._cond_value(circuit, cond, b, cmap) else false_body
            if body is None:
                res = {b: X}
            else:
                res = self.run(body, {b: X}, dict(enumerate(bq)), dict(enumerate(bc)))
            for nb, Y in res.items():
                out[nb] = (out[nb] + Y) % P if nb in out else Y
        return out

    def _store(self, circuit, op, states, cmap):
        lv = op.lvalue
        if not (isinstance(lv, expr.Var) and isinstance(lv.var, Clbit)):
            raise ValueError("only stores into a single bit are supported")
        dst = cmap[circuit.find_bit(lv.var).index]
        out = {}
        for b, X in states.items():
            v = int(bool(self._eval(circuit, op.rvalue, b, cmap)))
            nb = (b & ~(1 << dst)) | (v << dst)
            out[nb] = (out[nb] + X) % P if nb in out else X
        return out


class _VecSim(_Sim):
    """Rank-one probes X = x y^T, Y_b = s_b t_b^T: each Kraus branch is a pair of vectors
    (K x, conj(K) y) and contributes (s_b . K x)(t_b . conj(K) y). Cost 2 * 2**n per branch,
    for circuits whose classical values are too many for the operator probe."""

    def __init__(self, n, m, gates, max_branches):
        super().__init__(n, m, gates, None)
        self.max_branches = max_branches

    def run(self, circuit, st, qmap, cmap):
        for inst in circuit.data:
            op = inst.operation
            qs = [qmap[circuit.find_bit(q).index] for q in inst.qubits]
            cs = [cmap[circuit.find_bit(c).index] for c in inst.clbits]
            name = op.name
            V, Vc, B = st
            if name in ("barrier", "delay", "id") or len(B) == 0:
                continue
            if isinstance(op, IfElseOp):
                st = self._if_else_v(circuit, inst, op, st, qmap, cmap)
            elif name == "measure":
                q, c = qs[0], cs[0]
                parts = []
                for bit in (0, 1):
                    keep = ((_bits(self.n) >> q) & 1) == bit
                    v, vc = V * keep, Vc * keep
                    nz = v.any(axis=1) & vc.any(axis=1)
                    parts.append((v[nz], vc[nz], (B[nz] & ~(1 << c)) | (bit << c)))
                st = tuple(np.concatenate(x) for x in zip(*parts))
            elif name == "reset":
                q = qs[0]
                r = _bits(self.n)
                zero = np.flatnonzero(((r >> q) & 1) == 0)
                parts = []
                for src in (zero, zero | (1 << q)):          # |0><0| and |0><1|
                    v, vc = np.zeros_like(V), np.zeros_like(Vc)
                    v[:, zero], vc[:, zero] = V[:, src], Vc[:, src]
                    nz = v.any(axis=1) & vc.any(axis=1)
                    parts.append((v[nz], vc[nz], B[nz]))
                st = tuple(np.concatenate(x) for x in zip(*parts))
            elif name in ("cx", "cz"):
                r = _bits(self.n)
                if name == "cx":
                    perm = r ^ (((r >> qs[0]) & 1) << qs[1])
                    st = (V[:, perm], Vc[:, perm], B)
                else:
                    sign = np.where(((r >> qs[0]) & 1) & ((r >> qs[1]) & 1), P - 1, 1)
                    st = (V * sign % P, Vc * sign % P, B)
            elif name == "store":
                lv = op.lvalue
                dst = cmap[circuit.find_bit(lv.var).index]
                vals = np.array([int(bool(self._eval(circuit, op.rvalue, int(b), cmap))) for b in B], dtype=np.int64)
                st = (V, Vc, (B & ~(1 << dst)) | (vals << dst))
            else:
                u, uc = self.g.matrix(name, op.params)
                st = (self._left(V, u, qs[0]), self._left(Vc, uc, qs[0]), B)
            if len(st[2]) > self.max_branches:
                raise TooLarge(f"more than {self.max_branches} branches")
        return st

    def _left(self, V, u, q):
        W_ = V.reshape(len(V), 1 << (self.n - q - 1), 2, 1 << q)
        a, b = W_[:, :, 0], W_[:, :, 1]
        out = np.empty_like(W_)
        out[:, :, 0] = (u[0, 0] * a + u[0, 1] * b) % P
        out[:, :, 1] = (u[1, 0] * a + u[1, 1] * b) % P
        return out.reshape(V.shape)

    def _if_else_v(self, circuit, inst, op, st, qmap, cmap):
        V, Vc, B = st
        bq = [qmap[circuit.find_bit(q).index] for q in inst.qubits]
        bc = [cmap[circuit.find_bit(c).index] for c in inst.clbits]
        take = np.array([self._cond_value(circuit, op.condition, int(b), cmap) for b in B], dtype=bool)
        parts = []
        for mask, body in ((take, op.blocks[0]), (~take, op.blocks[1] if len(op.blocks) > 1 else None)):
            sub = (V[mask], Vc[mask], B[mask])
            if body is not None and len(sub[2]):
                sub = self.run(body, sub, dict(enumerate(bq)), dict(enumerate(bc)))
            parts.append(sub)
        return tuple(np.concatenate(x) for x in zip(*parts))


MEMORY = 2e9          # bytes for the probe states


def fingerprint(circuit, seed, mode="operator"):
    """Probe value of one circuit (compare two circuits with the same seed and mode)."""
    n, m = circuit.num_qubits, circuit.num_clbits
    rng = np.random.default_rng(seed)
    if mode == "operator":
        X = rng.integers(0, P, size=(1 << n, 1 << n), dtype=np.int64)
        sim = _Sim(n, m, _Gates(seed), max(1, int(MEMORY // (8 * 4 ** n))))
        states = sim.run(circuit, {0: X}, {i: i for i in range(n)}, {i: i for i in range(m)})
        total = 0
        for b in sorted(states):
            Y = np.random.default_rng([seed, 7, b]).integers(0, P, size=(1 << n, 1 << n), dtype=np.int64)
            total = (total + int(((states[b] * Y) % P).sum() % P)) % P
        return total
    x = rng.integers(0, P, size=(1, 1 << n), dtype=np.int64)
    y = rng.integers(0, P, size=(1, 1 << n), dtype=np.int64)
    if mode == "zero_input":              # only the input the circuits run on, |0...0>
        x[:], y[:] = 0, 0
        x[0, 0] = y[0, 0] = 1
    sim = _VecSim(n, m, _Gates(seed), max(1, int(MEMORY // (24 * 2 ** n))))
    V, Vc, B = sim.run(circuit, (x, y, np.zeros(1, dtype=np.int64)), {i: i for i in range(n)},
                       {i: i for i in range(m)})
    total = 0
    for b in np.unique(B):
        st = np.random.default_rng([seed, 11, int(b)]).integers(0, P, size=(2, 1 << n), dtype=np.int64)
        sel = B == b
        left = (V[sel] * st[0] % P).sum(axis=1) % P
        right = (Vc[sel] * st[1] % P).sum(axis=1) % P
        total = (total + int((left * right % P).sum() % P)) % P
    return total


def equivalent(a, b, probes=2, seed=435):
    """'equivalent', 'not_equivalent' or 'too_large' for two circuits on the same wires.

    Uses operator probes (cost 4**n per classical value) and falls back to rank-one
    probes (cost 2**n per Kraus branch) when the classical values are too many. When the
    branches are too many as well, compares the circuits on the input they run on,
    |0...0> (all of the output state, coherences included), and says so:
    'equivalent_on_zero_input'.
    """
    if (a.num_qubits, a.num_clbits) != (b.num_qubits, b.num_clbits):
        return "not_equivalent"
    for mode, verdict in (("operator", "equivalent"), ("vector", "equivalent"),
                          ("zero_input", "equivalent_on_zero_input")):
        try:
            for k in range(probes):
                if fingerprint(a, seed + k, mode) != fingerprint(b, seed + k, mode):
                    return "not_equivalent"
            return verdict
        except TooLarge:
            continue
    return "too_large"
