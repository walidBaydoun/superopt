"""Enumeration of all small circuits, relabeling, and fingerprints.

Encoding
--------
Ops are numbered by their position in ``alphabet(n_qubits, gates)`` (38 ops on 3 qubits with
the published Clifford gate set, including 2 classical copies; 44 with gates="clifford+t").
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
circuits with different numbers of H gates are comparable. With T gates the channel
is A + B w over Z[w] (zeta8.py); the fingerprint is then the pair (w^T A s, w^T B s),
still exact integers.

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

from .circuit import CLIFFORD_GATES, N_CLBITS, N_QUBITS, OP_ARGS, all_ops
from .semantics import SIZE, op_channel

# Primary costs answer the research question; secondary costs refine it.
PRIMARY = ("cx", "meas", "cond")          # two-qubit gates, mid-circuit measurements, conditional ops
SECONDARY = ("oneq", "reset", "copy")     # single-qubit gates (h, s, x, t, tdg), resets, classical copies
COST_KEYS = PRIMARY + SECONDARY
CANON_CACHE_MAX = 300_000     # canonical forms cached per alphabet (cleared when full)


# ---------- alphabet and costs ----------

def alphabet(n_qubits=N_QUBITS, gates=CLIFFORD_GATES):
    """The ops on qubits 0..n_qubits-1 and both classical bits, in all_ops() order.

    For more than 3 qubits this is all_ops(n_qubits, 2, gates) (used for the scaling study).
    """
    if n_qubits > N_QUBITS:
        return all_ops(n_qubits, N_CLBITS, gates)
    out = []
    for op in all_ops(gates=gates):
        qubits = [a for kind, a in zip(OP_ARGS[op[0]], op[1:]) if kind == "q"]
        if all(q < n_qubits for q in qubits):
            out.append(op)
    return out


def op_cost(op):
    """(cx, meas, cond, oneq, reset, copy) counts of one op."""
    name = op[0]
    return (int(name == "cx"), int(name == "measure"), int(name in ("if_x", "if_z")),
            int(name in ("h", "s", "x", "t", "tdg")), int(name == "reset"), int(name == "copy"))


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

    def __init__(self, n_qubits=N_QUBITS, gates=CLIFFORD_GATES):
        self.n_qubits = n_qubits
        self.ops = alphabet(n_qubits, gates)
        self.has_t = any(op[0] in ("t", "tdg") for op in self.ops)
        self.n = len(self.ops)
        self.index = {op: i for i, op in enumerate(self.ops)}
        self.relabels = relabelings(n_qubits)
        # table[k, i] = index of op i after relabeling k
        self.table = np.array([[self.index[relabel_op(op, qp, cp)] for op in self.ops]
                               for qp, cp in self.relabels], dtype=np.int64)
        self.cost = np.array([op_cost(op) for op in self.ops], dtype=np.int64)
        self.is_h = np.array([op[0] == "h" for op in self.ops], dtype=np.int64)
        # for canonical(): the image of each bit under each relabeling, and the relabelings' order
        self._bit_images = [np.array([cp[c] for _, cp in self.relabels], dtype=np.int64)
                            for c in range(N_CLBITS)]
        self._relabel_index = np.arange(len(self.relabels))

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

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_canon", None)                 # the cache is not part of the alphabet
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def canonical(self, circuit, discard=None):
        """Canonical (circuit, discard) of a circuit's relabeling orbit, and the relabeling used.

        The smallest relabeled row (rows compared as tuples, i.e. as base-n integers since they
        have equal length), then the smallest discarded bit, then the first relabeling; results
        are cached on the alphabet."""
        key = (tuple(circuit), discard)
        cache = self.__dict__.get("_canon")
        if cache is None:
            cache = self._canon = {}
        hit = cache.get(key)
        if hit is not None:
            return hit
        row = self.encode(circuit)
        if self.n ** len(row) < 2 ** 62:
            rel = self.table[:, row]                                  # every relabeling of the row
            keys = np.zeros(len(rel), dtype=np.int64)
            for j in range(rel.shape[1]):
                keys = keys * self.n + rel[:, j]
            if discard is None:
                k, d = int(np.argmin(keys)), None                     # argmin: the first smallest
            else:
                ds = self._bit_images[discard]
                k = int(np.lexsort((self._relabel_index, ds, keys))[0])
                d = int(ds[k])
            out = (self.decode(rel[k]), d, self.relabels[k])
        else:
            out = self._canonical_loop(row, discard)
        if len(cache) >= CANON_CACHE_MAX:
            cache.clear()
        cache[key] = out
        return out

    def _canonical_loop(self, row, discard):
        best = None
        for k, (qp, cp) in enumerate(self.relabels):
            r = tuple(int(x) for x in self.table[k][row])
            d = None if discard is None else cp[discard]
            cand = (r, -1 if d is None else d)
            if best is None or cand < best[0]:
                best = (cand, k)
        (r, d), k = best
        return self.decode(r), (None if d < 0 else d), self.relabels[k]


_SHARED = {}


def shared_alphabet(n_qubits=N_QUBITS, gates=CLIFFORD_GATES):
    """One Alphabet per (n_qubits, gates) in a process, so that every rewriter shares its cache of
    canonical forms (a rule pass is often built anew for each circuit)."""
    key = (n_qubits, gates if isinstance(gates, str) else tuple(gates))
    a = _SHARED.get(key)
    if a is None:
        a = _SHARED[key] = Alphabet(n_qubits, gates)
    return a


# ---------- exact fingerprints ----------

def _exact_ops(alpha):
    return np.stack([op_channel(op, exact=True) for op in alpha.ops])  # (n, 256, 256)


def _exact_op_pairs(alpha):
    """(Ea, Eb), each (n, 256, 256): op o's exact channel is Ea[o] + Eb[o] w (Clifford+T)."""
    from .verifier import _op_pair
    ea, eb = [], []
    for op in alpha.ops:
        a, b = _op_pair(op)
        ea.append(a.toarray())
        eb.append(np.zeros((SIZE, SIZE), dtype=complex) if b is None else b.toarray())
    return np.stack(ea), np.stack(eb)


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


def _prefix_pairs(Ea, Eb, s, a):
    """Pair version of _prefix_vectors: R = Ra + Rb w, applying E = Ea + Eb w."""
    Ra, Rb = s[:, None, :], np.zeros_like(s[:, None, :])
    for _ in range(a):
        na = np.tensordot(Ra, Ea, axes=([2], [2])) + 1j * np.tensordot(Rb, Eb, axes=([2], [2]))
        nb = np.tensordot(Rb, Ea, axes=([2], [2])) + np.tensordot(Ra, Eb, axes=([2], [2]))
        Ra, Rb = na.reshape(na.shape[0], -1, SIZE), nb.reshape(nb.shape[0], -1, SIZE)
    return Ra, Rb


def _suffix_pairs(Ea, Eb, w, b):
    """Pair version of _suffix_vectors: L = La + Lb w, multiplying E = Ea + Eb w on the right."""
    La, Lb = w[:, None, :], np.zeros_like(w[:, None, :])
    for _ in range(b):
        na = np.tensordot(La, Ea, axes=([2], [1])) + 1j * np.tensordot(Lb, Eb, axes=([2], [1]))
        nb = np.tensordot(La, Eb, axes=([2], [1])) + np.tensordot(Lb, Ea, axes=([2], [1]))
        La = np.ascontiguousarray(na.transpose(0, 2, 1, 3)).reshape(na.shape[0], -1, SIZE)
        Lb = np.ascontiguousarray(nb.transpose(0, 2, 1, 3)).reshape(nb.shape[0], -1, SIZE)
    return La, Lb


def fingerprints(alpha, max_len=4, discard_matrix=None, n_probes=4, seed=435):
    """Exact fingerprints of every circuit of length 0..max_len.

    Returns rows (N, max_len) padded with -1, lengths (N,), fp (N, 2 * n_probes) int64
    (N, 4 * n_probes with T gates: the w-part is appended).
    With discard_matrix D (256x256), fingerprints are taken after D (forgetting a bit).
    """
    if alpha.has_t:
        return _fingerprints_t(alpha, max_len, discard_matrix, n_probes, seed)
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


def _fingerprints_t(alpha, max_len, discard_matrix, n_probes, seed):
    """fingerprints() for an alphabet with T: exact over Z[w] in pair form."""
    Ea, Eb = _exact_op_pairs(alpha)
    s, w = probes(n_probes, seed)
    if discard_matrix is not None:
        w = w @ discard_matrix
    all_rows, all_len, all_fp = [], [], []
    for L in range(max_len + 1):
        a = (L + 1) // 2
        b = L - a
        Ra, Rb = _prefix_pairs(Ea, Eb, s, a)
        La, Lb = _suffix_pairs(Ea, Eb, w, b)
        Fa = (np.matmul(Ra, La.transpose(0, 2, 1)) + 1j * np.matmul(Rb, Lb.transpose(0, 2, 1))).reshape(n_probes, -1)
        Fb = (np.matmul(Rb, La.transpose(0, 2, 1)) + np.matmul(Ra, Lb.transpose(0, 2, 1))).reshape(n_probes, -1)
        rows = alpha.all_circuits(L)
        nh = alpha.is_h[rows].sum(axis=1) if L else np.zeros(1, dtype=np.int64)
        scale = 2.0 ** (max_len - nh)
        fp = np.concatenate([(Fa * scale).real, (Fa * scale).imag, (Fb * scale).real, (Fb * scale).imag], axis=0).T
        assert np.all(np.abs(fp) < 2.0**52), "fingerprint too large to be exact"
        assert np.array_equal(fp, np.round(fp)), "fingerprint not integral"
        padded = np.full((len(rows), max_len), -1, dtype=np.int64)
        padded[:, :L] = rows
        all_rows.append(padded)
        all_len.append(np.full(len(rows), L, dtype=np.int64))
        all_fp.append(fp.astype(np.int64))
    return np.concatenate(all_rows), np.concatenate(all_len), np.concatenate(all_fp)


def group_ids(fp):
    """Group index of each fingerprint (equal fingerprints share a group)."""
    _, inverse = np.unique(fp, axis=0, return_inverse=True)
    return inverse.ravel()
