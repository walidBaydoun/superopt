"""Exact equivalence of dynamic Clifford+T circuits by Kraus-Gram certificates.

``space.py`` proves equivalence by forming the whole channel, a matrix of side
2**m * 4**n: 16 times larger per qubit. This module never forms the channel. It is an
independent second implementation (it shares no code with space.py or semantics.py),
used to re-prove every applied rewrite and to prove rules wider than the enumerated
universe.

Method
------
Run a circuit on each classical input a, branch by branch, in exact Z[w] arithmetic
(w = e^{i pi/4}, unnormalized H = [[1, 1], [1, -1]]): a branch is a classical value b
and a Kraus operator K (a 2**k x 2**k matrix on the circuit's own k qubits). A
measurement splits a branch into two (outcome written to the bit), a reset gives two
Kraus operators |0><0| K and |0><1| K, a conditional acts or not according to b, a
copy rewrites b. With h Hadamards, sum_K vec(K) vec(K)^dagger over the branches ending
in (a, b) is 2**h times the Choi matrix of the channel's (a -> b) block, and the
channel is determined by these blocks (its inputs and outputs are classical on the bits).

Two circuits with Kraus families K_1..K_r and L_1..L_s on (a, b) agree there iff

    2**h2 sum_i vec K_i vec K_i^+  =  2**h1 sum_j vec L_j vec L_j^+,   i.e.  W D W^+ = 0,

with W = [vec K_1 .. vec K_r, vec L_1 .. vec L_s] and D = diag(2**h2 (r times),
-2**h1 (s times)). With W = QR (Q an isometry, R of full row rank), W D W^+ = 0 iff
R D R^+ = 0 iff G D G = 0 for the Gram matrix G = W^+ W (entries Tr(K_i^+ L_j)). So the
proof is an (r + s) x (r + s) computation over Z[w]: exact integers, no floating point,
cost 4**k per Kraus operator for a rule on k qubits, independent of any enumeration width.
Discarding a classical bit c merges the families of b and b with c flipped.

By locality (a rule holds on its own wires, so it holds on any wider register with the
identity elsewhere), ``equivalent`` relabels the circuits onto the wires they touch.
"""
from functools import lru_cache

import numpy as np

from .circuit import ALL_ARGS

# 2x2 gates over Z[w] as 4-tuples (a0, a1, a2, a3) = a0 + a1 w + a2 w^2 + a3 w^3
_0, _1, _M1 = (0, 0, 0, 0), (1, 0, 0, 0), (-1, 0, 0, 0)
GATES = {
    "h": ((_1, _1), (_1, _M1)),
    "s": ((_1, _0), (_0, (0, 0, 1, 0))),
    "x": ((_0, _1), (_1, _0)),
    "z": ((_1, _0), (_0, _M1)),
    "t": ((_1, _0), (_0, (0, 1, 0, 0))),
    "tdg": ((_1, _0), (_0, (0, 0, 0, -1))),          # w^7 = -w^3
}
LIMIT = 2 ** 62


def _smul(e, X):
    """Element e (4-tuple) times a component array X of shape (4, ...)."""
    if e == _1:
        return X
    out = np.zeros_like(X)
    for i in range(4):
        if e[i] == 0:
            continue
        for j in range(4):
            k = i + j
            if k < 4:
                out[k] += e[i] * X[j]
            else:
                out[k - 4] -= e[i] * X[j]
    return out


def _gate(K, g, q, k):
    """Left-multiply every Kraus operator K (4, D, D) by gate g on qubit q (qubit 0 = LSB)."""
    D = 1 << k
    V = K.reshape(4, D >> (q + 1), 2, 1 << q, D)
    a, b = V[:, :, 0], V[:, :, 1]
    new0 = _add(_smul(g[0][0], a), _smul(g[0][1], b))
    new1 = _add(_smul(g[1][0], a), _smul(g[1][1], b))
    out = np.stack([new0, new1], axis=2).reshape(4, D, D)
    if np.abs(out).max(initial=0) >= LIMIT >> 8:
        raise OverflowError("Kraus entries too large for exact int64 arithmetic")
    return out


def _add(x, y):
    if x is None or not x.any():
        return y.copy()
    return x + y


def _phase(K, q, j, k):
    """diag(1, w^j) on qubit q: multiplying by w moves the coefficients of 1, w, w^2, w^3 up by one,
    and w^4 = -1."""
    on = _rows(k, q, 1)
    out = K.copy()
    for i in range(4):
        n = i + j
        out[n % 4][on] = K[i][on] * (-1 if (n // 4) % 2 else 1)
    return out


def _rows(k, q, bit):
    r = np.arange(1 << k)
    return ((r >> q) & 1) == bit


@lru_cache(maxsize=None)
def _cx_perm(k, c, t):
    r = np.arange(1 << k)
    return r ^ (((r >> c) & 1) << t)


def branches(circuit, a, k, m):
    """{b: [Kraus operators]} for classical input a; circuit on k qubits and m bits."""
    D = 1 << k
    K0 = np.zeros((4, D, D), dtype=np.int64)
    K0[0] = np.eye(D, dtype=np.int64)
    state = [(a, K0)]
    for op in circuit:
        name = op[0]
        new = []
        for b, K in state:
            if name in GATES:
                new.append((b, _gate(K, GATES[name], op[1], k)))
            elif name == "cx":
                new.append((b, K[:, _cx_perm(k, op[1], op[2]), :]))
            elif name == "measure":
                q, c = op[1], op[2]
                for bit in (0, 1):
                    P = K.copy()
                    P[:, ~_rows(k, q, bit), :] = 0
                    if P.any():
                        new.append(((b & ~(1 << c)) | (bit << c), P))
            elif name == "reset":
                q = op[1]
                keep = K.copy()
                keep[:, _rows(k, q, 1), :] = 0               # |0><0| K
                flip = np.zeros_like(K)
                zero = _rows(k, q, 0)
                flip[:, zero, :] = K[:, np.flatnonzero(zero) | (1 << q), :]   # |0><1| K
                new += [(b, P) for P in (keep, flip) if P.any()]
            elif name in ("if_x", "if_z"):
                c, q = op[1], op[2]
                new.append((b, _gate(K, GATES[name[3:]], q, k) if (b >> c) & 1 else K))
            elif name == "phase":
                new.append((b, _phase(K, op[1], op[2], k)))
            elif name == "if_phase":
                c, q, j = op[1:]
                new.append((b, _phase(K, q, j, k) if (b >> c) & 1 else K))
            elif name == "copy":
                src, dst = op[1], op[2]
                new.append(((b & ~(1 << dst)) | (((b >> src) & 1) << dst), K))
            else:
                raise ValueError(f"unknown op {op!r}")
        state = new
    out = {}
    for b, K in state:
        out.setdefault(b, []).append(K)
    return out


def _gram(vecs):
    """Exact Gram matrix G[i][j] = <v_i, v_j> over Z[w], entries as Python-int 4-tuples."""
    n = len(vecs)
    if n == 0:
        return []
    mx = max(int(np.abs(v).max(initial=0)) for v in vecs)
    if mx * mx * 4 * vecs[0].shape[1] >= LIMIT:
        raise OverflowError("Gram entries too large for exact int64 arithmetic")
    conj = [np.stack([v[0], -v[3], -v[2], -v[1]]) for v in vecs]
    G = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            out = [0, 0, 0, 0]
            for p in range(4):
                for q in range(4):
                    d = int(np.dot(conj[i][p], vecs[j][q]))
                    if p + q < 4:
                        out[p + q] += d
                    else:
                        out[p + q - 4] -= d
            G[i][j] = tuple(out)
    return G


def _mul(x, y):
    out = [0, 0, 0, 0]
    for i in range(4):
        if x[i]:
            for j in range(4):
                if i + j < 4:
                    out[i + j] += x[i] * y[j]
                else:
                    out[i + j - 4] -= x[i] * y[j]
    return out


def families_equal(F1, h1, F2, h2):
    """Exact test of 2**h2 sum_{K in F1} vec K vec K^+ == 2**h1 sum_{L in F2} vec L vec L^+."""
    if not F1 and not F2:
        return True
    vecs = [K.reshape(4, -1) for K in F1 + F2]
    G = _gram(vecs)
    d = [2 ** h2] * len(F1) + [-(2 ** h1)] * len(F2)
    n = len(vecs)
    for i in range(n):
        for k in range(n):
            acc = [0, 0, 0, 0]
            for j in range(n):
                t = _mul(G[i][j], G[j][k])
                for c in range(4):
                    acc[c] += d[j] * t[c]
            if any(acc):
                return False
    return True


def _wires(circuits):
    qs, cs = [], []
    for c in circuits:
        for op in c:
            for kind, x in zip(ALL_ARGS[op[0]], op[1:]):
                (qs if kind == "q" else cs).append(x)
    return sorted(set(qs)), sorted(set(cs))


def relabel(circuit, qmap, cmap):
    out = []
    for op in circuit:
        kinds = ALL_ARGS[op[0]]                      # an op's angle, if any, follows its wires
        out.append((op[0], *[(qmap if kind == "q" else cmap)[x] for kind, x in zip(kinds, op[1:])], *op[1 + len(kinds):]))
    return tuple(out)


def equivalent(c1, c2, discard=None):
    """Exact equivalence of two circuits (op tuples), optionally after discarding bit `discard`.

    Works on the wires the two circuits touch, whatever their indices: a rule proved
    here holds on any register that contains those wires.
    """
    c1, c2 = tuple(map(tuple, c1)), tuple(map(tuple, c2))
    qs, cs = _wires([c1, c2])
    qmap = {q: i for i, q in enumerate(qs)}
    cmap = {c: i for i, c in enumerate(cs)}
    k, m = len(qs), len(cs)
    a1, a2 = relabel(c1, qmap, cmap), relabel(c2, qmap, cmap)
    d = cmap.get(discard)                        # an untouched bit: discarding it changes nothing
    h1 = sum(op[0] == "h" for op in c1)
    h2 = sum(op[0] == "h" for op in c2)
    for a in range(1 << m):
        B1, B2 = branches(a1, a, k, m), branches(a2, a, k, m)
        if d is not None:
            B1, B2 = _merge(B1, d), _merge(B2, d)
        for b in set(B1) | set(B2):
            if not families_equal(B1.get(b, []), h1, B2.get(b, []), h2):
                return False
    return True


def _merge(B, d):
    out = {}
    for b, Ks in B.items():
        out.setdefault(b & ~(1 << d), []).extend(Ks)
    return out
