"""Exact arithmetic in Z[w], w = exp(i pi / 4), for Clifford+T channels.

With T = diag(1, w) the channel entries are no longer Gaussian integers. They lie in
Z[w], the ring of integers of the cyclotomic field Q(zeta_8):

    a0 + a1 w + a2 w^2 + a3 w^3,   a_k integers,   w^2 = i,   w^4 = -1.

Pair form
---------
Since w^2 = i, every element is alpha + beta w with Gaussian integers
alpha = a0 + a2 i and beta = a1 + a3 i. {1, w} is a basis of Q(zeta_8) over Q(i)
(w is not in Q(i)), so the pair (alpha, beta) is unique:

    alpha + beta w == gamma + delta w   <=>   alpha == gamma and beta == delta.

A matrix over Z[w] is stored as two Gaussian-integer matrices (A, B) meaning A + B w.
Gaussian integers are stored exactly in complex128 as long as their parts stay below
2**53 (checked by ``assert_exact``), so the existing exact verifier carries over with
no floating-point rounding anywhere. Products follow from w^2 = i:

    (A + B w)(C + D w) = (AC + i BD) + (AD + BC) w.

Circuits without T have B = 0 and reduce to plain Gaussian-integer arithmetic.
"""
import numpy as np
from scipy import sparse

W_FLOAT = np.exp(1j * np.pi / 4)
EXACT_LIMIT = 2.0 ** 52

# Elements as integer 4-tuples (a0, a1, a2, a3) = a0 + a1 w + a2 w^2 + a3 w^3.
ZERO = (0, 0, 0, 0)
ONE = (1, 0, 0, 0)
W = (0, 1, 0, 0)
I = (0, 0, 1, 0)


def mul(a, b):
    """Product of two elements given as 4-tuples (w^4 = -1)."""
    out = [0, 0, 0, 0]
    for i in range(4):
        for j in range(4):
            k = i + j
            if k < 4:
                out[k] += a[i] * b[j]
            else:
                out[k - 4] -= a[i] * b[j]
    return tuple(out)


def conj(a):
    """Complex conjugate: w -> w^7 = -w^3, w^2 -> w^6 = -w^2, w^3 -> w^5 = -w."""
    return (a[0], -a[3], -a[2], -a[1])


def neg(a):
    return tuple(-x for x in a)


def to_pair(a):
    """(alpha, beta) Gaussian integers with a = alpha + beta w."""
    return complex(a[0], a[2]), complex(a[1], a[3])


def to_complex(a):
    """Floating-point value (for numerical cross-checks only)."""
    return a[0] + a[1] * W_FLOAT + a[2] * 1j + a[3] * W_FLOAT ** 3


# ---------- matrices in pair form (A, B) = A + B w; B may be None for 0 ----------

def _add(x, y):
    if x is None:
        return y
    if y is None:
        return x
    return x + y


def _prod(x, y):
    return None if x is None or y is None else x @ y


def pair_matmul(e, p):
    """(Ea + Eb w)(Pa + Pb w) for pairs of sparse (or dense) matrices; None means 0."""
    ea, eb = e
    pa, pb = p
    a = _add(_prod(ea, pa), _prod(eb, pb) * 1j if eb is not None and pb is not None else None)
    b = _add(_prod(ea, pb), _prod(eb, pa))
    return a, b


def assert_exact(m):
    """All entries are Gaussian integers whose parts are below 2**52 (exact in float64)."""
    d = m.data if sparse.issparse(m) else np.asarray(m)
    if d.size:
        assert np.all(np.abs(d.real) < EXACT_LIMIT) and np.all(np.abs(d.imag) < EXACT_LIMIT), \
            "entry too large to be exact in float64"
        assert np.array_equal(d.real, np.round(d.real)) and np.array_equal(d.imag, np.round(d.imag)), \
            "non-integer entry: arithmetic is no longer exact"


def is_zero(m):
    if m is None:
        return True
    if sparse.issparse(m):
        m = m.tocsr(copy=True)
        m.eliminate_zeros()
        return m.nnz == 0
    return not np.any(m)


def pair_equal(x, sx, y, sy):
    """Exact test of x / 2**sx == y / 2**sy for pairs x = (A, B), y = (C, D).

    Cross-multiplies by powers of two (as the Gaussian-integer verifier does) and
    compares both components exactly.
    """
    for u, v in zip(x, y):
        if u is None and v is None:
            continue
        if u is None:
            if not is_zero(v):
                return False
            continue
        if v is None:
            if not is_zero(u):
                return False
            continue
        diff = u * (2 ** sy) - v * (2 ** sx)
        assert_exact(u * (2 ** sy))
        assert_exact(v * (2 ** sx))
        if not is_zero(diff):
            return False
    return True


def pair_to_float(p, scale_pow2=0):
    """A + B w as a floating-point matrix, divided by 2**scale_pow2 (cross-checks only)."""
    a, b = p
    out = a.toarray() if sparse.issparse(a) else np.array(a, dtype=complex)
    if b is not None:
        out = out + (b.toarray() if sparse.issparse(b) else b) * W_FLOAT
    return out / 2.0 ** scale_pow2
