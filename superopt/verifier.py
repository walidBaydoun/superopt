"""Equivalence of dynamic circuits as quantum channels.

Two circuits are equivalent when they define the same channel on 3 qubits and
2 classical bits: the same 256x256 matrix (see semantics.py). Equality of the
matrices means equal outcome probabilities and equal post-measurement states
for every input, not just |000>.

Exact check
-----------
With the unnormalized H = [[1, 1], [1, -1]], every op's channel has entries in
{0, 1, -1, i, -i}, so a circuit's channel M_exact = 2**nH * M holds Gaussian
integers, where nH is its number of H gates. Two circuits a, b are equivalent iff

    M_exact(a) * 2**nH(b) == M_exact(b) * 2**nH(a)

entry by entry. The entries are small integers stored exactly in complex128,
and the matrices are very sparse (at most 4 nonzeros per column per H), so
the check is exact and fast.

Clifford+T
----------
T = diag(1, w), w = e^{i pi/4}, puts w into the channel, which is then not a Gaussian
integer matrix. Every exact channel is therefore kept as a pair (A, B) of
Gaussian-integer matrices meaning A + B w (zeta8.py), and both parts are compared by
the same cross-multiplication. {1, w} is a basis of Q(zeta_8) over Q(i), so this is
still an exact equality test. Without T, B = 0 and the test is the one above.

Context-dependent rules
-----------------------
equivalent(a, b, discard=c) compares the channels after forgetting classical
bit c at the output. Such a rule may only be applied where bit c is never read
again before being overwritten.
"""
from functools import lru_cache

import numpy as np
from scipy import sparse

from . import zeta8
from .semantics import NCL, SIZE, channel, count_h, op_channel

T_GATES = ("t", "tdg")

BLOCK = SIZE // NCL  # 64 entries per classical block


@lru_cache(maxsize=None)
def _op_sparse(op):
    """Exact (unnormalized-H) channel of one op as a sparse matrix."""
    m = sparse.csr_matrix(op_channel(op, exact=True))
    m.eliminate_zeros()
    return m


def has_t(circuit):
    return any(op[0] in T_GATES for op in circuit)


def exact_channel(circuit):
    """Exact channel of a T-free circuit (scaled by 2**count_h), as a sparse matrix.

    Circuits with T are not Gaussian-integer; use exact_channel_pair.
    """
    if has_t(circuit):
        raise ValueError("circuit has T gates: use exact_channel_pair (exact over Z[w])")
    m = sparse.identity(SIZE, dtype=complex, format="csr")
    for op in circuit:
        m = _op_sparse(op) @ m
    return m


@lru_cache(maxsize=None)
def _op_pair(op):
    """Exact channel of one op as (A, B) = A + B w; B is None except for T and T^dagger."""
    if op[0] in T_GATES:
        from .space import get_space        # 3 qubits, 2 bits: same layout as semantics.py
        return get_space(3, 2, "clifford+t").op_pair(op)
    return _op_sparse(op), None


def exact_channel_pair(circuit):
    """Exact channel (A, B) of any circuit over the Clifford+T alphabet: A + B w, scaled by 2**count_h."""
    p = (sparse.identity(SIZE, dtype=complex, format="csr"), None)
    for op in circuit:
        p = zeta8.pair_matmul(_op_pair(tuple(op)), p)
    return p


@lru_cache(maxsize=None)
def discard_matrix(c):
    """256x256 0/1 matrix that forgets classical bit c (merges the two blocks)."""
    rows, cols = [], []
    for v in range(NCL):
        w = v & ~(1 << c)
        for k in range(BLOCK):
            rows.append(w * BLOCK + k)
            cols.append(v * BLOCK + k)
    return sparse.csr_matrix((np.ones(len(rows), dtype=complex), (rows, cols)), shape=(SIZE, SIZE))


def _with_discard(m, discard):
    return m if discard is None else discard_matrix(discard) @ m


def equal_exact(ma, na, mb, nb):
    """Exact equality of two exact channels with na, nb H gates."""
    diff = ma * (2 ** nb) - mb * (2 ** na)
    diff.eliminate_zeros()
    return diff.nnz == 0


def equivalent(a, b, discard=None, method="exact"):
    """Do circuits a and b define the same channel (optionally forgetting bit `discard`)?

    method="exact"  : exact comparison over Z[w] (Gaussian integers without T); default, a proof.
    method="numeric": floating-point comparison of the normalized channels (np.allclose).
    method="both"   : numeric first as a quick filter, then exact to confirm.
    """
    if method in ("numeric", "both"):
        ma = channel(a)
        mb = channel(b)
        if discard is not None:
            d = discard_matrix(discard).toarray()
            ma, mb = d @ ma, d @ mb
        if not np.allclose(ma, mb, atol=1e-9):
            return False
        if method == "numeric":
            return True
    ea = tuple(None if m is None else _with_discard(m, discard) for m in exact_channel_pair(a))
    eb = tuple(None if m is None else _with_discard(m, discard) for m in exact_channel_pair(b))
    return zeta8.pair_equal(ea, count_h(a), eb, count_h(b))
