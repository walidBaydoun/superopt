"""Complete exact equivalence classes of every enumerated circuit.

rules.py proves one best rewrite per canonical circuit. This module goes further and
assigns *every* circuit of length <= L over the alphabet (all relabelings, all
lengths) to its exact equivalence class, i.e. to its channel.

Method: breadth-first search over the channel monoid
----------------------------------------------------
A circuit c_1 ... c_L has channel E_{c_L} ... E_{c_1}. If the prefix c_1 ... c_{L-1}
has the same channel as a representative circuit R, then the whole circuit has the
channel of R c_L. So it suffices to know, for every distinct channel K reachable with
fewer than L ops and every op o, which channel E_o K is:

    class(c_1 ... c_L) = step[class(c_1 ... c_{L-1}), c_L].

Level by level, every new channel E_o K is put in canonical form
Psi = 2**L * (true channel), an integer matrix over Z[w] (zeta8.py; L is the length
bound, so Psi is integral for every circuit), and looked up by the 128-bit BLAKE2b
digest of its canonical bytes. The digest only *proposes* a match: every merge is
then checked by exact comparison of the full canonical arrays (immediately when the
target channel is stored, otherwise in a final pass that recomputes it). Two
different digests always mean two different channels, because the canonical form is a
deterministic, injective encoding of the channel. The resulting partition is therefore
exact: no rounding and no reliance on hashing.

Cost: one sparse product per (class with fewer than L ops, op) pair, instead of one
exact channel per circuit. The class of each of the n**L circuits of length L is then
a table lookup, vectorized over all circuits (``circuit_classes``).

Discard contexts: two circuits are equivalent with classical bit c discarded when
Tr_c Psi_A = Tr_c Psi_B. This is a coarser partition of the classes, computed the same
way (digest proposes, exact comparison decides).
"""
import hashlib
import time

import numpy as np
from scipy import sparse

from . import zeta8 as z
from .space import Space


# ---------- canonical exact form ----------

def _canon(m):
    """CSR, sorted indices, no explicit zeros, integral entries (asserted); None if zero."""
    if m is None:
        return None
    m = m.tocsr()
    m.sum_duplicates()
    m.eliminate_zeros()
    if m.nnz == 0:
        return None
    m.sort_indices()
    z.assert_exact(m)
    return m


def _arrays(m):
    """Canonical integer arrays of a canonical CSR matrix (or None)."""
    if m is None:
        return None
    return (m.indptr.astype(np.int64), m.indices.astype(np.int64),
            m.data.real.astype(np.int64), m.data.imag.astype(np.int64))


def canonical_bytes(p):
    """Injective byte encoding of a canonical pair (A, B)."""
    parts = []
    for m in p:
        arr = _arrays(m)
        if arr is None:
            parts.append(b"\x00")
        else:
            parts.append(b"\x01" + np.int64(len(arr[1])).tobytes() + b"".join(a.tobytes() for a in arr))
    return b"".join(parts)


def digest(p):
    return hashlib.blake2b(canonical_bytes(p), digest_size=16).digest()


def pairs_equal(p, q):
    """Exact equality of two canonical pairs (compares every array element)."""
    for x, y in zip(p, q):
        ax, ay = _arrays(x), _arrays(y)
        if (ax is None) != (ay is None):
            return False
        if ax is not None and not all(np.array_equal(u, v) for u, v in zip(ax, ay)):
            return False
    return True


# ---------- the search ----------

class Partition:
    """Exact classes of all circuits of length <= max_len over space.ops.

    Attributes
    ----------
    parent, op, level : per class, the defining transition (class = parent then op)
                        and the length of its shortest circuit. Class 0 is the identity.
    step              : (n_expandable, n_ops) int32; step[k, o] = class of (rep(k), o),
                        defined for every class with level < max_len.
    stats             : counts and timings per level.
    """

    def __init__(self, space, max_len, log=print):
        self.space, self.max_len, self.log = space, max_len, log
        self.n_ops = len(space.ops)
        self._E = [space.op_pair(op) for op in space.ops]
        self._scale = [space.op_scale(op) for op in space.ops]
        self.stats = {"levels": []}
        self._run()

    # canonical channel Psi of rep(k) * op, given Psi of rep(k)
    def _apply(self, oi, p):
        a, b = z.pair_matmul(self._E[oi], p)
        if self._scale[oi]:
            div = 2 ** self._scale[oi]
            a = None if a is None else a / div
            b = None if b is None else b / div
        return _canon(a), _canon(b)

    def channel(self, k):
        """Canonical Psi of class k (recomputed from its parent if it is not stored)."""
        if k in self._store:
            return self._store[k]
        return self._apply(int(self.op[k]), self.channel(int(self.parent[k])))

    def _run(self):
        t0 = time.time()
        L = self.max_len
        ident = sparse.identity(self.space.size, dtype=complex, format="csr") * (2 ** L)
        root = (_canon(ident), None)
        parent, op, level = [-1], [-1], [0]
        index = {digest(root): 0}
        self._store = {0: root}
        steps = []
        deferred = []                      # (target, parent, op) to verify at the end
        inline = 0                         # merges verified immediately against a stored channel
        frontier = [0]
        for lev in range(1, L + 1):
            t = time.time()
            new = []
            checked_now = 0
            for k in frontier:
                pk = self._store[k]
                row = np.empty(self.n_ops, dtype=np.int64)
                for oi in range(self.n_ops):
                    p = self._apply(oi, pk)
                    key = digest(p)
                    hit = index.get(key)
                    if hit is None:
                        hit = len(parent)
                        index[key] = hit
                        parent.append(k)
                        op.append(oi)
                        level.append(lev)
                        new.append(hit)
                        if lev < L:
                            self._store[hit] = p
                    elif hit in self._store:
                        if not pairs_equal(p, self._store[hit]):
                            raise AssertionError(f"digest collision between classes (k={k}, op={oi}) and {hit}")
                        checked_now += 1
                    else:
                        deferred.append((hit, k, oi))
                    row[oi] = hit
                steps.append(row)
            inline += checked_now
            frontier = new if lev < L else []
            self.stats["levels"].append({"level": lev, "new_classes": len(new), "expanded": len(steps),
                                         "verified_merges_inline": checked_now,
                                         "seconds": round(time.time() - t, 1)})
            self.log(f"  level {lev}: {len(new):,} new channels ({time.time() - t:.1f}s)")
            if lev == L:
                break
        self.parent = np.array(parent, dtype=np.int64)
        self.op = np.array(op, dtype=np.int64)
        self.level = np.array(level, dtype=np.int64)
        self.n_classes = len(parent)
        n_exp = int(np.sum(self.level < L))
        # BFS creates classes level by level, so the expandable ones are 0 .. n_exp-1
        assert np.all(self.level[:n_exp] < L) and np.all(self.level[n_exp:] == L)
        self.step = np.stack(steps[:n_exp]).astype(np.int32) if n_exp else np.zeros((0, self.n_ops), np.int32)
        t = time.time()
        self._verify_deferred(deferred)
        self.stats.update({"n_classes": self.n_classes, "verified_merges_inline": inline,
                           "verified_merges_deferred": len(deferred),
                           "seconds_verify": round(time.time() - t, 1),
                           "seconds_total": round(time.time() - t0, 1)})
        self.log(f"  {self.n_classes:,} distinct channels; {len(deferred):,} deferred merges verified exactly "
                 f"({time.time() - t:.1f}s); total {time.time() - t0:.1f}s")

    def _verify_deferred(self, deferred):
        """Exactly compare every deferred merge with the target's recomputed channel."""
        if not deferred:
            return
        d = np.array(deferred, dtype=np.int64)
        d = d[np.argsort(d[:, 0], kind="stable")]
        cur, ref = -1, None
        for target, k, oi in d:
            if target != cur:
                cur, ref = target, self.channel(int(target))
            if not pairs_equal(self._apply(int(oi), self._store[int(k)]), ref):
                raise AssertionError(f"digest collision: ({k}, {oi}) is not class {target}")

    # ---------- per-circuit views ----------

    def circuit_classes(self, length):
        """Class of every circuit of the given length, indexed like Alphabet.all_circuits
        (circuit index = sum of op indices in base n_ops, first op most significant)."""
        ids = np.zeros(1, dtype=np.int64)
        for _ in range(length):
            ids = self.step[ids].astype(np.int64).ravel()
        return ids

    def class_of(self, circuit):
        k = 0
        index = {op: i for i, op in enumerate(self.space.ops)}
        for op in circuit:
            k = int(self.step[k, index[tuple(op)]])
        return k

    def discard_classes(self, cb):
        """Discard-context class of every channel class: equal ids <=> equal Tr_cb Psi (exact)."""
        D = self.space.discard_matrix(cb)
        index, first, out = {}, [], np.empty(self.n_classes, dtype=np.int64)
        claims = []
        for k in range(self.n_classes):
            p = self.channel(k)
            q = (_canon(None if p[0] is None else D @ p[0]), _canon(None if p[1] is None else D @ p[1]))
            key = digest(q)
            hit = index.get(key)
            if hit is None:
                hit = len(first)
                index[key] = hit
                first.append(k)
            else:
                claims.append((first[hit], k))
            out[k] = hit
        # exact check of every merge
        claims.sort()
        cur, ref = -1, None
        for f, k in claims:
            if f != cur:
                p = self.channel(f)
                cur, ref = f, (_canon(None if p[0] is None else D @ p[0]), _canon(None if p[1] is None else D @ p[1]))
            p = self.channel(k)
            q = (_canon(None if p[0] is None else D @ p[0]), _canon(None if p[1] is None else D @ p[1]))
            if not pairs_equal(q, ref):
                raise AssertionError(f"digest collision in discard context c{cb}: {k} vs {f}")
        return out, len(claims)

    def representative(self, k):
        """The defining (shortest, first-found) circuit of class k."""
        ops = []
        while k > 0:
            ops.append(self.space.ops[int(self.op[k])])
            k = int(self.parent[k])
        return tuple(reversed(ops))


def build(n_qubits=3, n_clbits=2, gates="clifford+t", max_len=4, log=print):
    return Partition(Space(n_qubits, n_clbits, gates), max_len, log)
