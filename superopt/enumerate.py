"""Enumeration of all small circuits, relabeling, and fingerprints. Owner: Walid.

Encoding
--------
Ops are numbered by their position in ``alphabet(n_qubits)`` (38 ops on 3 qubits, including 2 classical copies).
A circuit of length L is a row of L op indices, first op first. All circuits of
length L form an array of shape (n_ops**L, L).

Relabeling
----------
Renaming the qubits (3! ways) and the classical bits (2! ways) gives 12 circuits
that are equivalent up to labels. A circuit is *canonical* when its index row is
the lexicographically smallest of its 12 relabelings. Rules are reported once
per relabeling orbit, so the left side of every rule is canonical.

Fingerprints (exact)
--------------------
The fingerprint of circuit C on probe p is the number  w_p^T M_C s_p,  where
M_C is the exact channel (unnormalized H, Gaussian-integer entries) and s_p, w_p
are fixed random vectors of small Gaussian integers. Because channels are linear,
probing with arbitrary vectors (not only physical states) is valid, and the
whole computation stays in exact integer arithmetic (all values far below 2**53,
so float64 is exact). Each fingerprint is rescaled by 2**(L_max - nH) so that
circuits with different numbers of H gates are comparable.

Equivalent circuits always get equal fingerprints. Different circuits almost
never do; when they do, the exact verifier separates them. There is no rounding,
so, unlike floating-point fingerprints, equivalent circuits can never be split
into different groups.

Speed: meet in the middle
-------------------------
For a circuit of length L = a + b, w^T M_C s = (w^T E_L ... E_{a+1}) . (E_a ... E_1 s).
The right factors for all 38**a prefixes and the left factors for all 38**b
suffixes are computed once, and one matrix product gives all 38**L fingerprints.
Length 4 on 3 qubits (1.68 million circuits) takes seconds.
"""
from itertools import permutations

import numpy as np

from .circuit import N_CLBITS, N_QUBITS, OP_ARGS, all_ops
from .semantics import SIZE, op_channel

# Primary costs answer the research question; secondary costs refine it.
PRIMARY = ("cx", "meas", "cond")          # two-qubit gates, mid-circuit measurements, conditional ops
SECONDARY = ("oneq", "reset", "copy")     # single-qubit gates (h, s, x), resets, classical copies
COST_KEYS = PRIMARY + SECONDARY


# ---------- alphabet and costs ----------

def alphabet(n_qubits=N_QUBITS):
    """The ops on qubits 0..n_qubits-1 and both classical bits, in all_ops() order."""
    out = []
    for op in all_ops():
        qubits = [a for kind, a in zip(OP_ARGS[op[0]], op[1:]) if kind == "q"]
        if all(q < n_qubits for q in qubits):
            out.append(op)
    return out


def op_cost(op):
    """(cx, meas, cond, oneq, reset, copy) counts of one op."""
    name = op[0]
    return (int(name == "cx"), int(name == "measure"), int(name in ("if_x", "if_z")),
            int(name in ("h", "s", "x")), int(name == "reset"), int(name == "copy"))


def circuit_cost(circuit):
    c = np.zeros(len(COST_KEYS), dtype=int)
    for op in circuit:
        c += op_cost(op)
    return tuple(int(x) for x in c)


def circuit_depth(circuit):
    """Number of layers: each op waits for every qubit and classical bit it touches."""
    busy = {}
    depth = 0
    for op in circuit:
        wires = [(kind, a) for kind, a in zip(OP_ARGS[op[0]], op[1:])]
        layer = 1 + max((busy.get(w, 0) for w in wires), default=0)
        for w in wires:
            busy[w] = layer
        depth = max(depth, layer)
    return depth


# ---------- relabeling ----------

def relabel_op(op, qperm, cperm):
    args = []
    for kind, a in zip(OP_ARGS[op[0]], op[1:]):
        args.append(qperm[a] if kind == "q" else cperm[a])
    return (op[0], *args)


def relabelings(n_qubits=N_QUBITS):
    """All (qubit permutation, bit permutation) pairs; qubits >= n_qubits stay fixed."""
    out = []
    for qp in permutations(range(n_qubits)):
        qperm = list(qp) + list(range(n_qubits, N_QUBITS))
        for cp in permutations(range(N_CLBITS)):
            out.append((tuple(qperm), tuple(cp)))
    return out


class Alphabet:
    """Op alphabet with index maps, relabeling tables and per-op data."""

    def __init__(self, n_qubits=N_QUBITS):
        self.n_qubits = n_qubits
        self.ops = alphabet(n_qubits)
        self.n = len(self.ops)
        self.index = {op: i for i, op in enumerate(self.ops)}
        self.relabels = relabelings(n_qubits)
        # table[k, i] = index of op i after relabeling k
        self.table = np.array([[self.index[relabel_op(op, qp, cp)] for op in self.ops]
                               for qp, cp in self.relabels], dtype=np.int64)
        self.cost = np.array([op_cost(op) for op in self.ops], dtype=np.int64)
        self.is_h = np.array([op[0] == "h" for op in self.ops], dtype=np.int64)

    def decode(self, row):
        return tuple(self.ops[int(i)] for i in row if i >= 0)

    def encode(self, circuit):
        return np.array([self.index[op] for op in circuit], dtype=np.int64)

    def all_circuits(self, length):
        """All circuits of a given length as an (n**L, L) array; row r is r written in base n."""
        if length == 0:
            return np.zeros((1, 0), dtype=np.int64)
        idx = np.arange(self.n ** length, dtype=np.int64)
        cols = []
        for j in range(length):
            cols.append((idx // self.n ** (length - 1 - j)) % self.n)
        return np.stack(cols, axis=1)

    def keys(self, rows):
        """Lexicographic integer key of each row (rows of equal length)."""
        key = np.zeros(len(rows), dtype=np.int64)
        for j in range(rows.shape[1]):
            key = key * self.n + rows[:, j]
        return key

    def canonical_mask(self, rows):
        """True where a row is the smallest of its relabelings."""
        own = self.keys(rows)
        best = own.copy()
        for k in range(len(self.relabels)):
            best = np.minimum(best, self.keys(self.table[k][rows]))
        return own == best

    def canonical(self, circuit, discard=None):
        """Canonical (circuit, discard) of a circuit's relabeling orbit, and the relabeling used."""
        row = self.encode(circuit)
        best = None
        for k, (qp, cp) in enumerate(self.relabels):
            r = tuple(int(x) for x in self.table[k][row])
            d = None if discard is None else cp[discard]
            cand = (r, -1 if d is None else d)
            if best is None or cand < best[0]:
                best = (cand, k)
        (r, d), k = best
        return self.decode(r), (None if d < 0 else d), self.relabels[k]


# ---------- exact fingerprints ----------

def _exact_ops(alpha):
    return np.stack([op_channel(op, exact=True) for op in alpha.ops])  # (n, 256, 256)


def probes(n_probes=4, seed=435, bound=1000):
    """Fixed random Gaussian-integer vectors s_p (inputs) and w_p (read-outs)."""
    rng = np.random.default_rng(seed)
    def draw():
        return (rng.integers(-bound, bound + 1, size=(n_probes, SIZE))
                + 1j * rng.integers(-bound, bound + 1, size=(n_probes, SIZE)))
    return draw(), draw()


def _prefix_vectors(E, s, a):
    """R[p, r] = E_{o_a} ... E_{o_1} s_p for every prefix r = (o_1..o_a), shape (P, n**a, 256)."""
    R = s[:, None, :]
    for _ in range(a):
        # new[p, r * n + o] = E[o] @ R[p, r]
        new = np.tensordot(R, E, axes=([2], [2]))                         # (P, r, n, 256)
        R = new.reshape(new.shape[0], -1, SIZE)
    return R


def _suffix_vectors(E, w, b):
    """L[p, t] = w_p^T E_{o_L} ... E_{o_(a+1)} for every suffix t = (o_(a+1)..o_L), shape (P, n**b, 256)."""
    L = w[:, None, :]
    for _ in range(b):
        # new[p, o * n**k + t] = L[p, t] @ E[o]   (the new op comes first in the suffix)
        new = np.tensordot(L, E, axes=([2], [1])).transpose(0, 2, 1, 3)  # (P, n, t, 256)
        L = np.ascontiguousarray(new).reshape(new.shape[0], -1, SIZE)
    return L


def fingerprints(alpha, max_len=4, discard_matrix=None, n_probes=4, seed=435):
    """Exact fingerprints of every circuit of length 0..max_len.

    Returns rows (N, max_len) padded with -1, lengths (N,), fp (N, 2 * n_probes) int64.
    With discard_matrix D (256x256), fingerprints are taken after D (forgetting a bit).
    """
    E = _exact_ops(alpha)
    s, w = probes(n_probes, seed)
    if discard_matrix is not None:
        w = w @ discard_matrix              # w^T D
    all_rows, all_len, all_fp = [], [], []
    for L in range(max_len + 1):
        a = (L + 1) // 2
        b = L - a
        R = _prefix_vectors(E, s, a)        # (P, n**a, 256)
        Lv = _suffix_vectors(E, w, b)       # (P, n**b, 256)
        F = np.matmul(R, Lv.transpose(0, 2, 1)).reshape(n_probes, -1)   # circuit index r * n**b + t
        rows = alpha.all_circuits(L)
        nh = alpha.is_h[rows].sum(axis=1) if L else np.zeros(1, dtype=np.int64)
        scale = 2.0 ** (max_len - nh)
        F = F * scale[None, :]
        fp = np.concatenate([F.real, F.imag], axis=0).T
        assert np.all(np.abs(fp) < 2.0**52), "fingerprint too large to be exact"
        padded = np.full((len(rows), max_len), -1, dtype=np.int64)
        padded[:, :L] = rows
        all_rows.append(padded)
        all_len.append(np.full(len(rows), L, dtype=np.int64))
        all_fp.append(np.round(fp).astype(np.int64))
    return np.concatenate(all_rows), np.concatenate(all_len), np.concatenate(all_fp)


def group_ids(fp):
    """Group index of each fingerprint (equal fingerprints share a group)."""
    _, inverse = np.unique(fp, axis=0, return_inverse=True)
    return inverse.ravel()
