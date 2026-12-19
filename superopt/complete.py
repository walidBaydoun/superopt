"""Whole-universe analysis on top of the exact class partition (classes.py).

Every circuit of length <= L is identified by (length, index), index = its op indices
read in base n_ops (first op most significant), exactly as Alphabet.all_circuits
enumerates them. ``Universe`` holds per-circuit arrays (class, costs, wires, canonical
flag) for all lengths at once, built by broadcasting instead of decoding circuits.

On top of it:
  * ``optimum``    the best member of every class under a ranking (lexicographic keys);
  * ``ecc_table``  the complete version of ecc_dual.compile_ecc: for every canonical
                   left side, the best strictly improving member of its *complete* class
                   that uses only the left side's wires.
"""
import numpy as np

from .circuit import OP_ARGS
from .enumerate import COST_KEYS, Alphabet, op_cost
from .rules import WEIGHTS, classify


TCOUNT_SCALE = 10 ** 9


def _wire_bit(kind, a, n_qubits):
    return 1 << (a if kind == "q" else n_qubits + a)


class Universe:
    """Per-circuit arrays for all circuits of length 0..max_len over partition.space.ops."""

    def __init__(self, partition, durations, int_weights):
        sp = partition.space
        self.partition, self.space, self.max_len = partition, sp, partition.max_len
        self.ops = sp.ops
        self.n_ops = len(self.ops)
        self.alpha = Alphabet(sp.n_qubits, sp.gates) if sp.n_clbits == 2 else None
        n = self.n_ops
        opcost = np.array([op_cost(op) for op in self.ops], dtype=np.int64)        # (n, 6)
        opw = opcost @ np.array([int_weights[k] for k in COST_KEYS], dtype=np.int64)
        opwf = opcost @ np.array([WEIGHTS[k] for k in COST_KEYS])
        opd = np.array([durations[op[0]] for op in self.ops], dtype=np.int64)
        opt = np.array([op[0] in ("t", "tdg") for op in self.ops], dtype=np.int64)
        opmask = np.array([sum(_wire_bit(k, a, sp.n_qubits) for k, a in zip(OP_ARGS[op[0]], op[1:]))
                           for op in self.ops], dtype=np.int64)
        self.opcost = opcost
        cls, cost, w, wf, d, tc, mask, length = [], [], [], [], [], [], [], []
        c_cls = np.zeros(1, dtype=np.int64)
        c_cost = np.zeros((1, len(COST_KEYS)), dtype=np.int64)
        c_w = np.zeros(1, dtype=np.int64)
        c_d = np.zeros(1, dtype=np.int64)
        c_t = np.zeros(1, dtype=np.int64)
        c_mask = np.zeros(1, dtype=np.int64)
        self.offsets = [0]
        for L in range(self.max_len + 1):
            if L > 0:
                c_cls = partition.step[c_cls].astype(np.int64).ravel()
                c_cost = (c_cost[:, None, :] + opcost[None, :, :]).reshape(-1, len(COST_KEYS))
                c_w = (c_w[:, None] + opw[None, :]).ravel()
                c_d = (c_d[:, None] + opd[None, :]).ravel()
                c_t = (c_t[:, None] + opt[None, :]).ravel()
                c_mask = (c_mask[:, None] | opmask[None, :]).ravel()
            cls.append(c_cls)
            cost.append(c_cost.astype(np.int8))
            w.append(c_w)
            d.append(c_d)
            tc.append(c_t.astype(np.int8))
            mask.append(c_mask.astype(np.int16))
            length.append(np.full(len(c_cls), L, dtype=np.int8))
            self.offsets.append(self.offsets[-1] + len(c_cls))
        self.cls = np.concatenate(cls)
        self.cost = np.concatenate(cost)
        self.w = np.concatenate(w)               # integer error weight (ecc_dual.W units)
        self.d = np.concatenate(d)               # serial duration in ps (ecc_dual.D)
        self.tcount = np.concatenate(tc)
        self.mask = np.concatenate(mask)
        self.length = np.concatenate(length)
        # float weighted cost exactly as rules.py computes it (costs @ weights), for comparisons
        self.wf = self.cost.astype(np.int64) @ np.array([WEIGHTS[k] for k in COST_KEYS])
        self.n = len(self.cls)
        self.local = np.arange(self.n, dtype=np.int64) - np.repeat(np.array(self.offsets[:-1]),
                                                                    np.diff(self.offsets))

    def rows(self, L):
        """(n_ops**L, L) op-index rows of all circuits of length L."""
        idx = np.arange(self.n_ops ** L, dtype=np.int64)
        return np.stack([(idx // self.n_ops ** (L - 1 - j)) % self.n_ops for j in range(L)], axis=1) \
            if L else np.zeros((1, 0), dtype=np.int64)

    def decode(self, g):
        L = int(self.length[g])
        i = int(self.local[g])
        out = []
        for j in range(L):
            out.append(self.ops[(i // self.n_ops ** (L - 1 - j)) % self.n_ops])
        return tuple(out)

    def global_index(self, circuit):
        index = {op: i for i, op in enumerate(self.ops)}
        i = 0
        for op in circuit:
            i = i * self.n_ops + index[tuple(op)]
        return self.offsets[len(circuit)] + i

    def canonical(self, discard=None):
        """Boolean mask: circuit (with discarded bit) is the smallest of its relabeling orbit."""
        assert self.alpha is not None, "canonical forms need 2 classical bits"
        out = np.zeros(self.n, dtype=bool)
        a = self.alpha
        for L in range(self.max_len + 1):
            lo, hi = self.offsets[L], self.offsets[L + 1]
            if L == 0:
                out[lo:hi] = True
                continue
            rows = self.rows(L)
            own = a.keys(rows)
            ok = np.ones(len(rows), dtype=bool)
            for k, (_, cp) in enumerate(a.relabels):
                other = a.keys(a.table[k][rows])
                if discard is None:
                    ok &= other >= own
                else:
                    d2 = cp[discard]
                    ok &= (other > own) | ((other == own) & (d2 >= discard))
            out[lo:hi] = ok
        return out

    def order(self, classes, mode):
        """Rank of every circuit inside its class (lower is better), as a sort permutation.

        mode "weight":   (integer weight, duration, length, index)   [ECC-W ranking]
        mode "duration": (duration, integer weight, length, index)   [ECC-K ranking]
        mode "legacy":   (float weight, length, index)               [rules.py ranking]
        mode "tcount":   (T-count, integer weight, duration, length, index)  [fault-tolerant]
        """
        gidx = np.arange(self.n, dtype=np.int64)
        if mode == "weight":
            keys = (gidx, self.length, self.d, self.w, classes)
        elif mode == "duration":
            keys = (gidx, self.length, self.w, self.d, classes)
        elif mode == "tcount":
            keys = (gidx, self.length, self.d, self.w, self.tcount, classes)
        elif mode == "legacy":
            keys = (gidx, self.length, self.wf, classes)
        else:
            raise ValueError(mode)
        return np.lexsort(keys)

    def optimum(self, classes, mode):
        """best[g] = the top-ranked member of g's class (a global circuit index)."""
        perm = self.order(classes, mode)
        cs = classes[perm]
        starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
        first = np.empty(int(classes.max()) + 1, dtype=np.int64)
        first[cs[starts]] = perm[starts]
        return first[classes]

    def primary(self, mode):
        """The cost a rewrite must lower strictly; for "tcount" the pair (T-count, weight) as one integer."""
        if mode == "tcount":
            assert int(self.w.max()) < TCOUNT_SCALE
            return self.tcount.astype(np.int64) * TCOUNT_SCALE + self.w
        return self.w if mode == "weight" else self.d if mode == "duration" else self.wf


def ecc_table(u, classes, mode, discard=None, canonical=None, min_len=2):
    """Complete ECC runtime table for one objective and context.

    For every canonical left side of length min_len..max_len (that touches the discarded
    bit, in a discard context), the best member of its complete class whose wires are a
    subset of the left side's and whose primary cost is strictly lower. Returns
    (lhs global indices, rhs global indices).
    """
    n_bits = u.space.n_qubits + u.space.n_clbits
    n_masks = 1 << n_bits
    perm = u.order(classes, mode)
    pos = np.empty(u.n, dtype=np.int64)
    pos[perm] = np.arange(u.n)
    n_cls = int(classes.max()) + 1
    big = np.iinfo(np.int64).max
    best = np.full((n_cls, n_masks), big, dtype=np.int64)
    np.minimum.at(best, (classes, u.mask.astype(np.int64)), pos)
    for b in range(n_bits):                      # min over all sub-masks (sum over subsets DP)
        bit = 1 << b
        hi = np.array([m for m in range(n_masks) if m & bit])
        best[:, hi] = np.minimum(best[:, hi], best[:, hi ^ bit])
    if canonical is None:
        canonical = u.canonical(discard)
    lhs = canonical & (u.length >= min_len)
    if discard is not None:
        lhs &= (u.mask.astype(np.int64) >> (u.space.n_qubits + discard)) & 1 == 1
    lhs = np.flatnonzero(lhs)
    cand = best[classes[lhs], u.mask[lhs].astype(np.int64)]
    rhs = perm[cand]                              # cand always exists: lhs is in its own class
    prim = u.primary(mode)
    ok = prim[rhs] < prim[lhs]
    return lhs[ok], rhs[ok]


def table_entries(u, lhs, rhs, mode, discard, classes, int_weights):
    """Rows in the format of ecc_dual.compile_ecc (lhs, rhs, discard, kind, costs, ...)."""
    out = []
    for i, j in zip(lhs.tolist(), rhs.tolist()):
        lc = tuple(int(x) for x in u.cost[i])
        rc = tuple(int(x) for x in u.cost[j])
        a, b = u.decode(i), u.decode(j)
        out.append({"lhs": a, "rhs": b, "discard": discard, "kind": classify(rc, lc), "size": len(a),
                    "cost_lhs": dict(zip(COST_KEYS, lc)), "cost_rhs": dict(zip(COST_KEYS, rc)),
                    "weighted_lhs": int(u.w[i]) / 10000, "weighted_rhs": int(u.w[j]) / 10000,
                    "serial_ns_lhs": int(u.d[i]) / 1000, "serial_ns_rhs": int(u.d[j]) / 1000,
                    "objective": mode, "ecc_group_id": int(classes[i])})
    return out
