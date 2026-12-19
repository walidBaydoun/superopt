"""Grouping circuits by modular operator-probe fingerprints (any width, with or without T).

classes.Partition keeps every class's exact channel, a matrix of side 2**m 4**n (16
times larger per qubit); fine at 3 qubits, too large beyond. ModularPartition keeps
only the channel applied to a few random probes, reduced modulo a prime: 4 times larger
per qubit.

Fingerprint
-----------
Every entry of a Clifford+T dynamic channel (unnormalized H) lies in Z[w], w = e^{i pi/4}.
Reduction modulo a prime p = 1 (mod 8) that sends w to a primitive 8th root of unity mod
p is a ring homomorphism, so channel identities survive it exactly. For a probe X (a
random vector over the cq-state space, mod p) and read-outs Y, the fingerprint of a
circuit with h Hadamards is

    f = 2**(-h) * Y . Phi(X)   (mod p),

computed by applying the ops to X one at a time. Equal channels always give equal
fingerprints, so a class is never split. Two different channels whose difference
survives reduction collide with probability at most 2/p per probe (the fingerprint is
bilinear in the random entries of X and Y; Schwartz-Zippel). With P = 23,068,673 and 4
independent probes that is < 6e-29 per pair of classes. Grouping is therefore only a
proposal: every rule taken from it is proved exactly (kraus.py), as rules.py does.

The discard context of bit c uses a read-out that does not depend on c, from the same
forward pass.

ModularPartition has the attributes Universe (complete.py) needs: space, max_len,
step, parent, op, level, n_classes, stats.
"""
import time

import numpy as np
from scipy import sparse

from .space import Space

P = 23068673                    # 11 * 2**21 + 1, prime, = 1 (mod 8); P**2 * 4096 < 2**63


def _is_prime(n):
    if n < 2:
        return False
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def root_of_unity_8(p=P):
    """A primitive 8th root of unity modulo p (p = 1 mod 8)."""
    assert _is_prime(p) and p % 8 == 1
    for g in range(2, p):
        w = pow(g, (p - 1) // 8, p)
        if pow(w, 4, p) == p - 1:
            return w
    raise ValueError(p)


W_P = root_of_unity_8()
I_P = W_P * W_P % P
INV2 = pow(2, P - 2, P)


def _mod(m):
    """Gaussian-integer sparse matrix -> integer sparse matrix mod P (i -> w**2)."""
    m = m.tocsr()
    re = np.rint(m.data.real).astype(np.int64)
    im = np.rint(m.data.imag).astype(np.int64)
    assert np.array_equal(re, m.data.real) and np.array_equal(im, m.data.imag)
    data = (re % P + (im % P) * I_P) % P
    return sparse.csr_matrix((data, m.indices, m.indptr), shape=m.shape)


def op_matrix(space, op):
    """True channel of one op as an integer sparse matrix mod P (1/2 per unnormalized H)."""
    a, b = space.op_pair(op)
    M = _mod(a)
    if b is not None:
        M = M + _mod(b) * W_P
        M.data %= P
    for _ in range(space.op_scale(op)):
        M = M * INV2
        M.data %= P
    M = M.tocsr()
    M.sum_duplicates()
    M.data %= P
    M.eliminate_zeros()
    assert M.data.min(initial=0) >= 0 and M.data.max(initial=0) < P
    return M


def _dot(Y, V):
    """(Y . V) mod P for Y (size,), V (size, k), both reduced, without int64 overflow."""
    out = np.zeros(V.shape[1], dtype=np.int64)
    step = 4096
    for s in range(0, len(Y), step):
        out = (out + (Y[s:s + step, None] * V[s:s + step]).sum(axis=0)) % P
    return out


class ModularPartition:
    """Classes of all circuits of length <= max_len over space.ops, by modular fingerprints."""

    def __init__(self, space, max_len, n_probes=4, seed=2027, log=print, batch=None, keep=False):
        t0 = time.time()
        self.space, self.max_len, self.log = space, max_len, log
        self.keep = keep        # keep what deep.py needs to go one level further
        self.n_ops = len(space.ops)
        self.n_probes = n_probes
        rng = np.random.default_rng(seed)
        size = space.size
        self.X = rng.integers(0, P, size=(size, n_probes), dtype=np.int64)
        self.Y = rng.integers(0, P, size=(n_probes, size), dtype=np.int64)
        # read-outs blind to bit c: Y[v] = Y[v with bit c cleared]
        v = np.arange(size) // (space.dim * space.dim)
        rest = np.arange(size) % (space.dim * space.dim)
        self.Yd = []
        for c in range(space.n_clbits):
            src = ((v & ~(1 << c)) * space.dim * space.dim) + rest
            self.Yd.append(self.Y[:, src])
        mats = [op_matrix(space, op) for op in space.ops]
        self.M = sparse.vstack(mats).tocsr()          # (n_ops * size, size)
        assert int(np.diff(self.M.indptr).max()) * (P - 1) ** 2 < 2 ** 63
        self.stats = {"levels": [], "prime": P, "probes": n_probes, "seed": seed,
                      "seconds_setup": round(time.time() - t0, 1)}
        self._run(batch)
        self.stats["seconds_total"] = round(time.time() - t0, 1)

    def _keys(self, V, Ys):
        """Fingerprint tuples of states V (size, n_probes * k) -> list of k tuples."""
        k = V.shape[1] // self.n_probes
        out = np.empty((k, self.n_probes), dtype=np.int64)
        for j in range(self.n_probes):
            out[:, j] = _dot(Ys[j], V[:, j::self.n_probes])
        return [tuple(r) for r in out.tolist()]

    def _run(self, batch):
        L, size, n_ops, npr = self.max_len, self.space.size, self.n_ops, self.n_probes
        if batch is None:      # about 200 MB for the children of one batch
            batch = max(1, int(2e8 // (n_ops * size * npr * 8)))
        parent, op, level = [-1], [-1], [0]
        root = self.X % P
        index = {self._keys(root, list(self.Y))[0]: 0}
        self.discard_keys = [[self._keys(root, list(Yd))[0]] for Yd in self.Yd]
        store = {0: root.astype(np.int32)}          # states of the classes still to expand (< 2**25)
        steps = []
        frontier = [0]
        for lev in range(1, L + 1):
            t = time.time()
            new, new_store = [], {}
            for s in range(0, len(frontier), batch):
                ks = frontier[s:s + batch]
                V = np.concatenate([store[k] for k in ks], axis=1).astype(np.int64)   # (size, npr * b)
                out = ((self.M @ V) % P).reshape(n_ops, size, len(ks) * npr)
                rows = np.empty((len(ks), n_ops), dtype=np.int64)
                for oi in range(n_ops):
                    keys = self._keys(out[oi], list(self.Y))
                    dkeys = [self._keys(out[oi], list(Yd)) for Yd in self.Yd]
                    for b, k in enumerate(ks):
                        hit = index.get(keys[b])
                        if hit is None:
                            hit = len(parent)
                            index[keys[b]] = hit
                            parent.append(k)
                            op.append(oi)
                            level.append(lev)
                            new.append(hit)
                            for c in range(len(self.Yd)):
                                self.discard_keys[c].append(dkeys[c][b])
                            if lev < L:
                                new_store[hit] = out[oi][:, b * npr:(b + 1) * npr].astype(np.int32)
                        rows[b, oi] = hit
                steps.extend(rows)
            if lev == L and self.keep:
                self.last_store = store          # states of the classes first reached at length L - 1
            store = new_store
            frontier = new if lev < L else []
            self.stats["levels"].append({"level": lev, "new_classes": len(new), "expanded": len(steps),
                                         "seconds": round(time.time() - t, 1)})
            self.log(f"  level {lev}: {len(new):,} new classes ({time.time() - t:.1f}s)")
        self.parent = np.array(parent, dtype=np.int64)
        self.op = np.array(op, dtype=np.int64)
        self.level = np.array(level, dtype=np.int64)
        self.n_classes = len(parent)
        n_exp = int(np.sum(self.level < L))
        assert len(steps) == n_exp
        assert np.all(self.level[:n_exp] < L) and np.all(self.level[n_exp:] == L)
        self.step = np.stack(steps).astype(np.int32) if n_exp else np.zeros((0, n_ops), np.int32)
        self.stats["n_classes"] = self.n_classes
        if self.keep:
            keys = [None] * len(parent)
            for key, k in index.items():
                keys[k] = key
            self.plain_keys = np.array(keys, dtype=np.int64)           # (n_classes, n_probes)

    def discard_classes(self, cb):
        """Discard-context class of every class (equal fingerprints after forgetting bit cb)."""
        index, out = {}, np.empty(self.n_classes, dtype=np.int64)
        for k, key in enumerate(self.discard_keys[cb]):
            out[k] = index.setdefault(key, len(index))
        return out, self.n_classes - len(index)

    def circuit_classes(self, length):
        ids = np.zeros(1, dtype=np.int64)
        for _ in range(length):
            ids = self.step[ids].astype(np.int64).ravel()
        return ids

    def representative(self, k):
        ops = []
        while k > 0:
            ops.append(self.space.ops[int(self.op[k])])
            k = int(self.parent[k])
        return tuple(reversed(ops))


def build(n_qubits, n_clbits=2, gates="clifford+t", max_len=4, **kw):
    return ModularPartition(Space(n_qubits, n_clbits, gates), max_len, **kw)
