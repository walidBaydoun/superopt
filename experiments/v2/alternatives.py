"""Alternative equal pieces for the search mode: more than the fastest-by-sum member of a class.

The duration table maps a piece to the member of its exact class with the lowest serial
duration (the sum of its gate times). On the schedule, another member can be better: one
that costs as much or a little more in total but puts its work on other wires, or finishes
one wire earlier. This script lists such members for every canonical circuit of 2 to 4
operations on 4 qubits and 2 bits (Clifford+T), from the complete exact partition
(classes.py; every circuit of at most 4 operations, 15,018,571 circuits).

Shape of a circuit: its finish profile, the time at which each of its 6 wires (4 qubits,
2 bits) is ready when every wire starts at 0, under the schedule rules of
search_rewrite.plan (a reset is charged in full: whether it is free depends on context).

For a left side l on wires m, the candidates are the members of l's class that use only
wires in m and come first under one of these rankings (ties: serial duration, error
weight, length, index):
  * serial duration (the table's own choice; it is listed when l itself is not a key);
  * makespan (the largest finish time);
  * the sum of the finish times;
  * the finish time of each single wire (6 rankings).
A candidate is kept if it differs from l and l does not dominate it (l finishes no wire
later and costs no more serial duration and error weight), and no other kept candidate
dominates it. Members of a class are exactly equal as channels (classes.py decides every
merge by exact comparison); every rewrite the search applies is proved again by
certify.Checker.

Output: experiments/checkpoints/v2/alternatives_clifford_t_4q.npz (keys = left-side codes
in PackedTable/Universe numbering, CSR start offsets, values = alternative codes) and
results/alternatives.json (counts).

    python experiments/v2/alternatives.py
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
RESULTS = os.path.join(HERE, "results")
CKPT = os.path.join(ROOT, "experiments", "checkpoints", "v2")
OUT = os.path.join(CKPT, "alternatives_clifford_t_4q.npz")
N_CLBITS = 2


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def profiles(u):
    """(n, n_qubits + 2) int32 finish profile of every circuit (Universe numbering)."""
    from superopt.graph_rewrite import _item_from_op
    from superopt.search_rewrite import plan
    nq = u.space.n_qubits
    col = {("q", i): i for i in range(nq)}
    col.update({("c", j): nq + j for j in range(N_CLBITS)})
    plans = []
    for op in u.ops:
        waits, upd, ps = plan(_item_from_op(tuple(op)))
        plans.append(([(col[w], x) for w, x in waits], [col[w] for w in upd], ps))
    n_w = nq + N_CLBITS
    out = [np.zeros((1, n_w), dtype=np.int32)]
    for L in range(1, u.max_len + 1):
        prev = out[-1]
        cur = np.empty((len(prev), u.n_ops, n_w), dtype=np.int32)
        for j, (waits, upd, ps) in enumerate(plans):
            t = np.max(np.stack([prev[:, w] + x for w, x in waits], axis=1), axis=1) + ps
            cur[:, j, :] = prev
            for w in upd:
                cur[:, j, w] = t
        out.append(cur.reshape(-1, n_w))
    P = np.concatenate(out)
    assert len(P) == u.n
    return P


def best_by(u, primary, masks_all):
    """For every circuit g: the top member, under (primary, serial, weight, length, index), of
    g's class among the members whose wires are a subset of g's."""
    gidx = np.arange(u.n, dtype=np.int64)
    perm = np.lexsort((gidx, u.length, u.w, u.d, primary, u.cls))
    pos = np.empty(u.n, dtype=np.int64)
    pos[perm] = np.arange(u.n)
    n_bits = u.space.n_qubits + N_CLBITS
    n_masks = 1 << n_bits
    n_cls = int(u.cls.max()) + 1
    best = np.full((n_cls, n_masks), np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(best, (u.cls, masks_all), pos)
    for b in range(n_bits):
        bit = 1 << b
        hi = np.array([m for m in range(n_masks) if m & bit])
        best[:, hi] = np.minimum(best[:, hi], best[:, hi ^ bit])
    return best, perm


def build_index(n_qubits=4, max_len=4, out=OUT, log=log):
    """Build the alternatives file for n qubits, 2 bits, circuits of at most max_len operations;
    returns its summary."""
    from superopt.classes import build
    from superopt.complete import Universe
    from superopt.ecc_dual import D, W
    from superopt.enumerate import Alphabet
    t0 = time.time()
    part = build(n_qubits, N_CLBITS, "clifford+t", max_len, log=log)
    u = Universe(part, D, W)
    assert [tuple(op) for op in Alphabet(n_qubits, "clifford+t").ops] == [tuple(op) for op in u.ops]
    log(f"universe: {u.n:,} circuits, {int(u.cls.max()) + 1:,} classes ({time.time() - t0:.0f}s)")
    P = profiles(u)
    log(f"profiles ({time.time() - t0:.0f}s)")
    masks = u.mask.astype(np.int64)
    lhs = np.flatnonzero(u.canonical() & (u.length >= 2))
    lm = masks[lhs]
    lc = u.cls[lhs]
    log(f"{len(lhs):,} canonical left sides of 2 to 4 operations ({time.time() - t0:.0f}s)")
    rankings = {"serial": np.zeros(u.n, dtype=np.int64), "makespan": P.max(axis=1).astype(np.int64),
                "sum": P.sum(axis=1, dtype=np.int64)}
    for k in range(P.shape[1]):
        rankings[f"wire{k}"] = P[:, k].astype(np.int64)
    cand = []
    for name, primary in rankings.items():
        best, perm = best_by(u, primary, masks)
        cand.append(perm[best[lc, lm]])
        del best, perm
        log(f"  ranking {name} ({time.time() - t0:.0f}s)")
    cand = np.stack(cand, axis=1)                       # (n_lhs, n_rankings)
    Pl = P[lhs]

    def dominated(a, b):
        """b dominates a (elementwise over rows): no later on any wire, no more serial/weight."""
        return (np.all(P[b] <= P[a], axis=1) & (u.d[b] <= u.d[a]) & (u.w[b] <= u.w[a]))

    keep = np.ones(cand.shape, dtype=bool)
    for r in range(cand.shape[1]):
        c = cand[:, r]
        keep[:, r] &= c != lhs
        keep[:, r] &= ~(np.all(Pl <= P[c], axis=1) & (u.d[lhs] <= u.d[c]) & (u.w[lhs] <= u.w[c]))
        for s in range(r):                               # duplicates: keep the first
            keep[:, r] &= cand[:, s] != c
    for r in range(cand.shape[1]):                       # drop candidates another kept one dominates
        for s in range(cand.shape[1]):
            if r == s:
                continue
            other = cand[:, s]
            strict = dominated(cand[:, r], other) & ~(np.all(P[other] == P[cand[:, r]], axis=1)
                                                      & (u.d[other] == u.d[cand[:, r]])
                                                      & (u.w[other] == u.w[cand[:, r]]))
            keep[:, r] &= ~(keep[:, s] & strict)
    counts = keep.sum(axis=1)
    has = counts > 0
    keys = lhs[has]
    start = np.concatenate([[0], np.cumsum(counts[has])]).astype(np.int64)
    values = cand[has][keep[has]].astype(np.int64)
    order = np.argsort(keys)
    assert np.all(order == np.arange(len(keys)))         # lhs came sorted
    assert np.all(u.cls[np.repeat(keys, counts[has])] == u.cls[values])
    np.savez_compressed(out, keys=keys, start=start, values=values, n_qubits=n_qubits)
    dd = u.d[values] - u.d[np.repeat(keys, counts[has])]
    summary = {"space": f"{n_qubits} qubits, 2 bits, Clifford+T, every circuit of at most {max_len} operations",
               "circuits": int(u.n), "classes": int(u.cls.max()) + 1,
               "canonical_left_sides": int(len(lhs)), "left_sides_with_alternatives": int(has.sum()),
               "alternatives": int(len(values)),
               "alternatives_per_left_side": {int(k): int(v) for k, v in zip(*np.unique(counts[has], return_counts=True))},
               "serial_vs_left_side_ns": {"lower": int((dd < 0).sum()), "same": int((dd == 0).sum()),
                                          "higher": int((dd > 0).sum())},
               "by_ranking": {name: int(keep[:, r].sum()) for r, name in enumerate(rankings)},
               "file": os.path.relpath(out, ROOT).replace("\\", "/"),
               "seconds": round(time.time() - t0, 1)}
    return summary


def main():
    summary = build_index()
    with open(os.path.join(RESULTS, "alternatives.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    log(json.dumps(summary))


if __name__ == "__main__":
    main()
