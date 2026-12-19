"""Classes of every circuit of length <= L, one level past what ModularPartition can hold.

ModularPartition keeps the probe states of the classes it still has to expand. At 4 qubits
the 1.1 million classes first reached at length 4 would need 18 GB of states for a fifth
level, so DeepPartition runs ModularPartition to length L - 1, keeps the states of the
classes first reached at length L - 2, recomputes each length-(L - 1) state from its parent
on the fly and fingerprints its children in worker processes. The fingerprints and the
grouping are those of modular.py (4 probes modulo P, every discard context from the same
forward pass); grouping is by exact equality of the fingerprint, with sorts instead of a
dictionary. The classes are exactly those of ModularPartition(space, L); new classes are
numbered by their first child in (class, op) order, so the numbers of the last level
differ (tests/test_deep.py checks both).

Nothing is stored per circuit of length L: a circuit of length L is a prefix of length
L - 1 and a last op, and its class is step[class(prefix), op] (``Stream`` below).
"""
import math
import time
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np

from .circuit import OP_ARGS
from .enumerate import COST_KEYS
from .modular import P, ModularPartition

_X = {}


def _init_ext(M, Ys, n_ops, size):
    M = M.tocsr()
    _X.update(M=M, Ys=Ys, n_ops=n_ops, size=size,
              opM=[M[o * size:(o + 1) * size].tocsr() for o in range(n_ops)])


def _ext_job(job):
    """Fingerprints of the children of a batch of classes.

    job = (states (n_par, size, 4) int32 of the parents, parent position and op of each
    class) -> keys (n_classes, n_ops, n_contexts, 2) int64: the 4 probe values of each child
    as two exact integers (k0 * P + k1, k2 * P + k3)."""
    states, ppos, ops = job
    M, Ys, n_ops, size = _X["M"], _X["Ys"], _X["n_ops"], _X["size"]
    b = len(ppos)
    out = np.empty((b, n_ops, len(Ys), 2), dtype=np.int64)
    step = max(1, int(2e8 // (n_ops * size * 4 * 8)))
    for s in range(0, b, step):
        e = min(b, s + step)
        V = np.empty((size, (e - s) * 4), dtype=np.int64)
        for i in range(s, e):
            V[:, (i - s) * 4:(i - s + 1) * 4] = (_X["opM"][ops[i]] @ states[ppos[i]].astype(np.int64)) % P
        C = ((M @ V) % P).reshape(n_ops, size, e - s, 4)
        for ci, Y in enumerate(Ys):                       # Y (4, size); size * P**2 < 2**63
            k = np.einsum("js,osbj->obj", Y, C) % P       # (n_ops, b, 4)
            out[s:e, :, ci, 0] = (k[:, :, 0] * P + k[:, :, 1]).T
            out[s:e, :, ci, 1] = (k[:, :, 2] * P + k[:, :, 3]).T
    return out


def _pair(keys4):
    """(n, 4) probe values -> (n, 2) exact pairs, as _ext_job builds them."""
    keys4 = np.asarray(keys4, dtype=np.int64)
    return np.stack([keys4[:, 0] * P + keys4[:, 1], keys4[:, 2] * P + keys4[:, 3]], axis=1)


def group_rows(k):
    """Group equal rows of k (n, 2): (group of each row, first row of each group), groups
    numbered in order of their first row."""
    order = np.lexsort((k[:, 1], k[:, 0]))                # stable: the first row of a group leads
    a = k[order]
    new = np.empty(len(k), dtype=bool)
    new[0] = True
    np.not_equal(a[1:, 0], a[:-1, 0], out=new[1:])
    new[1:] |= a[1:, 1] != a[:-1, 1]
    del a
    gid_sorted = np.cumsum(new) - 1
    first = order[new]
    renum = np.empty(len(first), dtype=np.int64)
    renum[np.argsort(first, kind="stable")] = np.arange(len(first))
    gid = np.empty(len(k), dtype=np.int64)
    gid[order] = renum[gid_sorted]
    return gid, np.sort(first)


class DeepPartition:
    """Classes of all circuits of length <= max_len over space.ops (modular fingerprints).

    Attributes as ModularPartition: space, max_len, n_ops, parent, op, level, n_classes,
    step (one row per class of level < max_len), stats, discard_classes(c).
    """

    def __init__(self, space, max_len=5, n_probes=4, seed=2027, workers=8, log=print, chunk=4096):
        t0 = time.time()
        assert n_probes == 4 and max_len >= 2
        base = ModularPartition(space, max_len - 1, n_probes, seed, log=log, keep=True)
        self.space, self.max_len, self.n_ops, self.log = space, max_len, base.n_ops, log
        n_ops, size, L1 = base.n_ops, space.size, max_len - 1
        assert size * (P - 1) ** 2 < 2 ** 63
        n_old = base.n_classes
        last = np.flatnonzero(base.level == L1)
        assert len(last) and last[0] == n_old - len(last) and np.all(np.diff(last) == 1)
        Ys = [base.Y] + list(base.Yd)

        t = time.time()
        par, ops = base.parent[last], base.op[last]
        jobs = []
        for s in range(0, len(last), chunk):
            p = par[s:s + chunk]
            up, pp = np.unique(p, return_inverse=True)
            states = np.stack([base.last_store[int(x)] for x in up])
            jobs.append((states, pp, ops[s:s + chunk]))
        del base.last_store
        K = np.empty((len(last), n_ops, len(Ys), 2), dtype=np.int64)
        with get_context("spawn").Pool(workers, initializer=_init_ext,
                                       initargs=(base.M, Ys, n_ops, size)) as pool:
            pos = 0
            for res in pool.imap(_ext_job, jobs):
                K[pos:pos + len(res)] = res
                pos += len(res)
        assert pos == len(last)
        del jobs
        t_fp = time.time() - t

        # plain classes: an old class keeps its number, new ones follow in order of first child
        old_plain = _pair(base.plain_keys)
        allk = np.concatenate([old_plain, K[:, :, 0, :].reshape(-1, 2)])
        gid, first = group_rows(allk)
        del allk
        n_old_groups = int(np.sum(first < n_old))
        assert n_old_groups == n_old and np.array_equal(gid[:n_old], np.arange(n_old)), "old keys not distinct"
        cls = gid[n_old:]
        del gid
        new_child = first[n_old:] - n_old                 # child positions of the new classes, in order
        self.n_classes = n_old + len(new_child)
        self.parent = np.concatenate([base.parent, last[new_child // n_ops]])
        self.op = np.concatenate([base.op, new_child % n_ops])
        self.level = np.concatenate([base.level, np.full(len(new_child), max_len, dtype=np.int64)])
        self.step = np.concatenate([base.step, cls.reshape(len(last), n_ops).astype(np.int32)])
        assert len(self.step) == int(np.sum(self.level < max_len))
        del cls

        # discard contexts: equal fingerprints after forgetting bit c
        self._dk = []
        for c in range(len(base.Yd)):
            old = _pair(np.array(base.discard_keys[c], dtype=np.int64))
            new = K[new_child // n_ops, new_child % n_ops, 1 + c, :]
            self._dk.append(np.concatenate([old, new]))
        del K
        self.stats = dict(base.stats)
        self.stats["levels"] = list(base.stats["levels"]) + [
            {"level": max_len, "new_classes": len(new_child), "expanded": len(last),
             "children_fingerprinted": len(last) * n_ops, "seconds": round(time.time() - t, 1),
             "seconds_fingerprints": round(t_fp, 1), "workers": workers}]
        self.stats["n_classes"] = self.n_classes
        self.stats["seconds_total"] = round(time.time() - t0, 1)
        log(f"  level {max_len}: {len(new_child):,} new classes from {len(last) * n_ops:,} children "
            f"({time.time() - t:.1f}s, fingerprints {t_fp:.1f}s)")

    def discard_classes(self, cb):
        """Discard-context class of every class, and the number of merges."""
        gid, first = group_rows(self._dk[cb])
        return gid, self.n_classes - len(first)

    def representative(self, k):
        ops = []
        while k > 0:
            ops.append(self.space.ops[int(self.op[k])])
            k = int(self.parent[k])
        return tuple(reversed(ops))

    def save(self, path, **extra):
        d0, _ = self.discard_classes(0)
        d1, _ = self.discard_classes(1)
        np.savez(path, parent=self.parent, op=self.op, level=self.level, step=self.step, d0=d0, d1=d1,
                 max_len=self.max_len, **extra)


class Loaded:
    """A DeepPartition read back from DeepPartition.save (no fingerprints)."""

    def __init__(self, space, path):
        z = np.load(path)
        self.space, self.max_len = space, int(z["max_len"])
        self.n_ops = len(space.ops)
        self.parent, self.op, self.level, self.step = z["parent"], z["op"], z["level"], z["step"]
        self.n_classes = len(self.parent)
        self._d = [z["d0"], z["d1"]]

    def discard_classes(self, cb):
        return self._d[cb], self.n_classes - (int(self._d[cb].max()) + 1)

    representative = DeepPartition.representative


# ---------- circuits of the last length, streamed by prefix ----------

def _wire_bit(kind, a, n_qubits):
    return 1 << (a if kind == "q" else n_qubits + a)


class Stream:
    """Per-circuit data: lengths < L from complete.Universe, length L streamed by prefix.

    Global index g of a circuit of length L: u.offsets[L] + local(prefix) * n_ops + last op,
    which continues complete.Universe's numbering. ``rank`` packs the duration ranking of
    complete.Universe.order(mode="duration"), (serial duration, integer weight, length,
    index), into one int64, so a minimum over ranks is the top-ranked member.
    """

    def __init__(self, partition, durations, int_weights):
        from .complete import Universe
        L = partition.max_len
        view = SimpleNamespace(space=partition.space, max_len=L - 1, step=partition.step)
        self.u = u = Universe(view, durations, int_weights)
        self.part, self.L, self.n_ops = partition, L, u.n_ops
        sp = partition.space
        self.n_masks = 1 << (sp.n_qubits + sp.n_clbits)
        self.opd = np.array([durations[op[0]] for op in u.ops], dtype=np.int64)
        self.opw = u.opcost @ np.array([int_weights[k] for k in COST_KEYS],
                                       dtype=np.int64)
        self.opmask = np.array([sum(_wire_bit(k, a, sp.n_qubits) for k, a in zip(OP_ARGS[op[0]], op[1:]))
                                for op in u.ops], dtype=np.int64)
        self.n_total = u.offsets[L] + u.n_ops ** L
        self.dq = math.gcd(*[int(x) for x in self.opd])
        self.bits_g = int(self.n_total - 1).bit_length()
        self.bits_w = int(L * self.opw.max()).bit_length()
        bits_d = int(L * self.opd.max() // self.dq).bit_length()
        assert bits_d + self.bits_w + self.bits_g <= 63
        self.shift_d = self.bits_w + self.bits_g
        self.off_prev = u.offsets[L - 1]               # first global index of length L - 1
        self.off_last = u.offsets[L]                   # first global index of length L
        self.rank_short = self.pack(u.d, u.w, np.arange(u.n, dtype=np.int64))

    def pack(self, d, w, g):
        return ((d // self.dq) << self.shift_d) | (w << self.bits_g) | g

    def rank_d(self, rank):
        """Serial duration (ps) of a packed rank."""
        return (rank >> self.shift_d) * self.dq

    def last(self, g_prev):
        """Arrays (len(g_prev), n_ops) for the circuits prefix + op, prefixes of length L - 1."""
        u = self.u
        cls = self.part.step[u.cls[g_prev]].astype(np.int64)
        d = u.d[g_prev][:, None] + self.opd[None, :]
        w = u.w[g_prev][:, None] + self.opw[None, :]
        mask = u.mask[g_prev].astype(np.int64)[:, None] | self.opmask[None, :]
        g = self.off_last + (g_prev - self.off_prev)[:, None] * self.n_ops + np.arange(self.n_ops)[None, :]
        return cls, d, w, mask, g

    def suffix(self, g_prev, o):
        """Global index of the last L - 1 ops of prefix + op (a circuit of length L - 1)."""
        n = self.n_ops
        return self.off_prev + ((g_prev - self.off_prev) % n ** (self.L - 2)) * n + o

    def decode(self, g):
        g = int(g)
        if g < self.off_last:
            return self.u.decode(g)
        i, L, n = g - self.off_last, self.L, self.n_ops
        return tuple(self.u.ops[(i // n ** (L - 1 - j)) % n] for j in range(L))

    def rows_last(self, g):
        """(len(g), L) op indices of circuits of length L."""
        i, L, n = np.asarray(g, dtype=np.int64) - self.off_last, self.L, self.n_ops
        return np.stack([(i // n ** (L - 1 - j)) % n for j in range(L)], axis=1)

    def class_of(self, circuit):
        """Class of an op-tuple circuit of length <= L (plain context)."""
        index = {op: i for i, op in enumerate(self.u.ops)}
        k = 0
        for op in circuit:
            k = int(self.part.step[k, index[tuple(op)]])
        return k


def best_under_masks(n_masks, cls, mask, rank, n_cls):
    """B[c, m] = the smallest rank of a member of class c whose wires are a subset of mask m
    (sum over subsets); classes are 0..n_cls-1."""
    big = np.iinfo(np.int64).max
    B = np.full((n_cls, n_masks), big, dtype=np.int64)
    np.minimum.at(B, (cls, mask), rank)
    for b in range(n_masks.bit_length() - 1):
        bit = 1 << b
        hi = np.array([m for m in range(n_masks) if m & bit])
        B[:, hi] = np.minimum(B[:, hi], B[:, hi ^ bit])
    return B


def canonical_extensions(alpha, rows, own_canonical=True):
    """For canonical rows (n, k) of op indices: which one-op extensions are canonical, and
    the stabilizer size of each extension (orbit size = len(alpha.relabels) / stabilizer).

    A prefix of a canonical circuit is canonical (the key is lexicographic, first op most
    significant), and a relabeling that moves the prefix makes it larger, so only the
    relabelings that fix the prefix are compared. Returns (ok (n, n_ops), stab (n, n_ops),
    ok_discard[c] (n, n_ops) for the discard-canonical pairs (circuit, bit c))."""
    n_ops = alpha.n
    T = alpha.table                                        # (n_relabel, n_ops)
    o = np.arange(n_ops)
    ok = np.ones((len(rows), n_ops), dtype=bool)
    okd = [np.ones((len(rows), n_ops), dtype=bool) for _ in range(2)]
    stab = np.zeros((len(rows), n_ops), dtype=np.int64)
    for k, (_, cp) in enumerate(alpha.relabels):
        fix = np.all(T[k][rows] == rows, axis=1) if rows.shape[1] else np.ones(len(rows), dtype=bool)
        if not fix.any():
            continue
        img = T[k][None, :]                                # image of the last op
        less = fix[:, None] & (img < o[None, :])
        same = fix[:, None] & (img == o[None, :])
        ok &= ~less
        stab += same
        for c in range(2):
            okd[c] &= ~(less | (same & (cp[c] < c)))
    return ok, stab, okd


def connected_rows(opmask, rows):
    """True where the ops of a row form one connected set (shared wires)."""
    m = opmask[rows]                                       # (n, L)
    comp = m[:, 0].copy()
    union = np.bitwise_or.reduce(m, axis=1)
    for _ in range(rows.shape[1] - 1):
        for j in range(1, rows.shape[1]):
            comp |= np.where((comp & m[:, j]) != 0, m[:, j], 0)
    return comp == union
