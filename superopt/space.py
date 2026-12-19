"""Exact channel semantics for any number of qubits and classical bits.

``semantics.py`` fixes 3 qubits and 2 bits (a 256x256 channel). ``Space(n, m, gates)``
builds the same channels for n qubits and m classical bits, for the Clifford or the
Clifford+T gate set, so the search can grow beyond three qubits.

Layout (identical to semantics.py when n = 3, m = 2)
------------------------------------------------------
The classical-quantum state is an array (2**m, 2**n, 2**n); block v is the unnormalized
density matrix of the branch where the bits read v = c0 + 2 c1 + ... . Flattened in C
order, basis element (v, r, c) = |v><v| (x) |r><c| has index v * 4**n + r * 2**n + c.
Qubit q is bit q of r and c (qubit 0 least significant, as in Qiskit).

Exact form
----------
Each op's channel is built column by column from its action on the basis elements,
with entries in Z[w] (``zeta8.py``) and the unnormalized H = [[1, 1], [1, -1]]. A
circuit with h Hadamards has exact channel 2**h times its true channel. Nothing here
reuses semantics.py: tests check that both constructions give identical channels for
every op of the published alphabet, and that the floating-point form matches Qiskit's
own gate matrices (benchmarks/program_sim.py).
"""
from functools import lru_cache

import numpy as np
from scipy import sparse

from . import zeta8 as z
from .circuit import CLIFFORD_GATES, OP_ARGS, all_ops, gate_set, is_valid_op

# Exact 2x2 gate matrices over Z[w], entries as 4-tuples; H is unnormalized.
_W7 = z.conj(z.W)                              # w^7 = conj(w) = -w^3
GATES = {
    "h": ((z.ONE, z.ONE), (z.ONE, z.neg(z.ONE))),
    "s": ((z.ONE, z.ZERO), (z.ZERO, z.I)),
    "x": ((z.ZERO, z.ONE), (z.ONE, z.ZERO)),
    "z": ((z.ONE, z.ZERO), (z.ZERO, z.neg(z.ONE))),
    "t": ((z.ONE, z.ZERO), (z.ZERO, z.W)),
    "tdg": ((z.ONE, z.ZERO), (z.ZERO, _W7)),
}
SCALE_POW2 = {"h": 1}      # exact channel = 2**SCALE_POW2 * true channel


def _bit(x, k):
    return (x >> k) & 1


def _setbit(x, k, b):
    return (x & ~(1 << k)) | (b << k)


class Space:
    """Channels of dynamic circuits on n_qubits qubits and n_clbits classical bits."""

    def __init__(self, n_qubits=3, n_clbits=2, gates=CLIFFORD_GATES):
        self.n_qubits, self.n_clbits = n_qubits, n_clbits
        self.gates = gate_set(gates)
        self.dim = 2 ** n_qubits
        self.ncl = 2 ** n_clbits
        self.size = self.ncl * self.dim * self.dim
        self.ops = all_ops(n_qubits, n_clbits, self.gates)
        idx = np.arange(self.size, dtype=np.int64)
        self._v = idx // (self.dim * self.dim)
        self._r = (idx // self.dim) % self.dim
        self._c = idx % self.dim

    def __repr__(self):
        return f"Space(n_qubits={self.n_qubits}, n_clbits={self.n_clbits}, gates={self.gates})"

    def index(self, v, r, c):
        return (v * self.dim + r) * self.dim + c

    # ---------- exact single-op channels ----------

    def _gate_terms(self, g, q, sel):
        """(columns, rows, coefficient 4-tuples) of rho -> U rho U^dagger on qubit q,
        for the basis elements selected by the boolean mask sel."""
        cols = np.flatnonzero(sel)
        v, r, c = self._v[cols], self._r[cols], self._c[cols]
        rq, cq = _bit(r, q), _bit(c, q)
        out_cols, out_rows, out_coef = [], [], []
        for a in (0, 1):
            for b in (0, 1):
                # coefficient U[a, rq] * conj(U[b, cq]) depends only on (rq, cq)
                for x in (0, 1):
                    for y in (0, 1):
                        coef = z.mul(g[a][x], z.conj(g[b][y]))
                        if coef == z.ZERO:
                            continue
                        m = (rq == x) & (cq == y)
                        if not m.any():
                            continue
                        out_cols.append(cols[m])
                        out_rows.append(self.index(v[m], _setbit(r[m], q, a), _setbit(c[m], q, b)))
                        out_coef.append(np.tile(np.array(coef, dtype=np.int64), (int(m.sum()), 1)))
        return out_cols, out_rows, out_coef

    @lru_cache(maxsize=None)
    def op_pair(self, op):
        """Exact channel of one op as a pair (A, B) of sparse matrices: A + B w.

        B is None when the op's channel is Gaussian-integer (every op except T, T^dagger).
        """
        op = tuple(op)
        if not is_valid_op(op, self.n_qubits, self.n_clbits):
            raise ValueError(f"invalid op for {self}: {op!r}")
        name = op[0]
        v, r, c = self._v, self._r, self._c
        allcols = np.arange(self.size, dtype=np.int64)
        cols, rows, coefs = [], [], []

        def add(cc, rr):
            cols.append(cc)
            rows.append(rr)
            coefs.append(np.tile(np.array(z.ONE, dtype=np.int64), (len(cc), 1)))

        if name in GATES and OP_ARGS[name] == ("q",):
            cc, rr, kk = self._gate_terms(GATES[name], op[1], np.ones(self.size, dtype=bool))
            cols += cc
            rows += rr
            coefs += kk
        elif name == "cx":
            ctl, tgt = op[1], op[2]
            add(allcols, self.index(v, r ^ (_bit(r, ctl) << tgt), c ^ (_bit(c, ctl) << tgt)))
        elif name == "measure":
            # keep the diagonal part on qubit q and write the outcome into bit cb
            q, cb = op[1], op[2]
            keep = _bit(r, q) == _bit(c, q)
            add(allcols[keep], self.index(_setbit(v[keep], cb, _bit(r[keep], q)), r[keep], c[keep]))
        elif name == "reset":
            # Kraus |0><0| and |0><1|: |r><c| -> |r'><c'| with bit q cleared if r_q == c_q, else 0
            q = op[1]
            keep = _bit(r, q) == _bit(c, q)
            add(allcols[keep], self.index(v[keep], _setbit(r[keep], q, 0), _setbit(c[keep], q, 0)))
        elif name in ("if_x", "if_z"):
            cb, q = op[1], op[2]
            on = _bit(v, cb) == 1
            add(allcols[~on], allcols[~on])                       # bit is 0: identity
            cc, rr, kk = self._gate_terms(GATES[name[3:]], q, on)
            cols += cc
            rows += rr
            coefs += kk
        elif name == "copy":
            src, dst = op[1], op[2]
            add(allcols, self.index(_setbit(v, dst, _bit(v, src)), r, c))
        else:
            raise ValueError(f"unknown op: {op!r}")

        cols, rows = np.concatenate(cols), np.concatenate(rows)
        coef = np.concatenate(coefs)
        alpha = coef[:, 0] + 1j * coef[:, 2]
        beta = coef[:, 1] + 1j * coef[:, 3]
        shape = (self.size, self.size)
        a = sparse.csr_matrix((alpha.astype(complex), (rows, cols)), shape=shape)
        a.eliminate_zeros()
        a.sort_indices()
        b = sparse.csr_matrix((beta.astype(complex), (rows, cols)), shape=shape)
        b.eliminate_zeros()
        b.sort_indices()
        a.data.setflags(write=False)
        if b.nnz == 0:
            return a, None
        b.data.setflags(write=False)
        return a, b

    def op_scale(self, op):
        """Power of two by which op_pair(op) exceeds the true channel."""
        return SCALE_POW2.get(op[0], 0)

    def op_float(self, op):
        """The true (normalized) channel of one op as a dense complex matrix (checks only)."""
        return z.pair_to_float(self.op_pair(op), self.op_scale(op))

    # ---------- circuits ----------

    def exact(self, circuit):
        """Exact channel (A, B) of a circuit and its power-of-two scale (number of H)."""
        a = sparse.identity(self.size, dtype=complex, format="csr")
        p = (a, None)
        s = 0
        for op in circuit:
            p = z.pair_matmul(self.op_pair(tuple(op)), p)
            s += self.op_scale(op)
        return p, s

    @lru_cache(maxsize=None)
    def discard_matrix(self, cb):
        """0/1 matrix that forgets classical bit cb (adds the two blocks that differ in it)."""
        idx = np.arange(self.size, dtype=np.int64)
        v = idx // (self.dim * self.dim)
        rest = idx % (self.dim * self.dim)
        rows = _setbit(v, cb, 0) * self.dim * self.dim + rest
        m = sparse.csr_matrix((np.ones(self.size, dtype=complex), (rows, idx)), shape=(self.size, self.size))
        m.data.setflags(write=False)
        return m

    def equivalent(self, a, b, discard=None):
        """Exact equivalence of two circuits (optionally after forgetting bit `discard`)."""
        pa, sa = self.exact(a)
        pb, sb = self.exact(b)
        if discard is not None:
            d = self.discard_matrix(discard)
            pa = tuple(None if x is None else d @ x for x in pa)
            pb = tuple(None if x is None else d @ x for x in pb)
        return z.pair_equal(pa, sa, pb, sb)


@lru_cache(maxsize=None)
def get_space(n_qubits=3, n_clbits=2, gates="clifford+t"):
    return Space(n_qubits, n_clbits, gates)
