"""deep.py: one level past ModularPartition, streamed circuits of the last length."""
import itertools
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from superopt.complete import Universe  # noqa: E402
from superopt.deep import (DeepPartition, Stream, best_under_masks, canonical_extensions,  # noqa: E402
                           connected_rows)
from superopt.ecc_dual import D, W  # noqa: E402
from superopt.modular import ModularPartition  # noqa: E402
from superopt.space import Space  # noqa: E402

QUIET = dict(log=lambda *a: None)


@pytest.fixture(scope="module")
def pair():
    sp = Space(2, 2, "clifford+t")
    return sp, ModularPartition(sp, 3, **QUIET), DeepPartition(sp, 3, workers=2, chunk=300, **QUIET)


def same_partition(a, b):
    """The two partitions have the same classes: identical below the last level, and a
    bijection of the last-level numbers that carries one step table and discard grouping
    onto the other."""
    assert a.n_classes == b.n_classes
    last = int(np.sum(a.level < a.max_len))
    for name in ("parent", "op", "level"):
        assert np.array_equal(getattr(a, name)[:last], getattr(b, name)[:last]), name
    assert np.array_equal(np.sort(a.level), np.sort(b.level))
    pi = np.full(a.n_classes, -1, dtype=np.int64)
    pi[:last] = np.arange(last)
    sa, sb = a.step.ravel().astype(np.int64), b.step.ravel().astype(np.int64)
    assert a.step.shape == b.step.shape
    pi[sa] = sb
    assert np.all(pi >= 0) and len(np.unique(pi)) == a.n_classes, "not a bijection"
    assert np.array_equal(pi[sa], sb)
    for k in range(last, b.n_classes):                    # b's representatives land in their own class
        rep = b.representative(k)
        x = 0
        for op in rep:
            x = int(b.step[x, b.space.ops.index(op)])
        assert x == k
    for c in (0, 1):
        ia, ma = a.discard_classes(c)
        ib, mb = b.discard_classes(c)
        assert ma == mb
        # same grouping: ia[x] == ia[y] iff ib[pi x] == ib[pi y]
        both = np.unique(np.stack([ia, ib[pi]], axis=1), axis=0)
        assert len(both) == ia.max() + 1 == ib.max() + 1


def test_same_classes_as_modular_partition(pair):
    _, a, b = pair
    same_partition(a, b)


def test_one_qubit_three_levels():
    sp = Space(1, 2, "clifford+t")
    a = ModularPartition(sp, 3, **QUIET)
    b = DeepPartition(sp, 3, workers=2, chunk=50, **QUIET)
    same_partition(a, b)


def test_stream_matches_universe(pair):
    sp, a, b = pair
    full = Universe(b, D, W)            # every circuit of length <= 3 at once, in b's numbering
    s = Stream(b, D, W)
    L = 3
    g_prev = np.arange(s.off_prev, s.off_last)
    cls, d, w, mask, g = s.last(g_prev)
    lo = full.offsets[L]
    assert s.off_last == lo and s.n_total == full.n
    assert np.array_equal(cls.ravel(), full.cls[lo:])
    assert np.array_equal(d.ravel(), full.d[lo:]) and np.array_equal(w.ravel(), full.w[lo:])
    assert np.array_equal(mask.ravel(), full.mask[lo:].astype(np.int64))
    assert np.array_equal(g.ravel(), np.arange(lo, full.n))
    # suffix index and decoding
    for gp, o in [(g_prev[5], 3), (g_prev[-1], 0), (g_prev[777], 27)]:
        whole = s.decode(s.off_last + (gp - s.off_prev) * s.n_ops + o)
        assert s.u.decode(int(s.suffix(gp, o))) == whole[1:]
        assert whole == full.decode(int(s.off_last + (gp - s.off_prev) * s.n_ops + o))
        assert s.class_of(whole) == full.cls[s.off_last + (gp - s.off_prev) * s.n_ops + o]
    # the packed rank orders like Universe.order("duration")
    rank = np.concatenate([s.rank_short, s.pack(d.ravel(), w.ravel(), g.ravel())])
    perm = full.order(np.zeros(full.n, dtype=np.int64), "duration")
    assert np.all(np.diff(rank[perm]) > 0)


def test_canonical_extensions_and_orbits(pair):
    sp, a, _ = pair
    full = Universe(a, D, W)
    alpha = full.alpha
    canon = {c: full.canonical(c) for c in (None, 0, 1)}
    L = 3
    lo, hi = full.offsets[L - 1], full.offsets[L]
    pre = np.flatnonzero(canon[None][lo:hi]) + lo
    rows = full.rows(L - 1)[full.local[pre]]
    ok, stab, okd = canonical_extensions(alpha, rows)
    g = full.offsets[L] + full.local[pre][:, None] * full.n_ops + np.arange(full.n_ops)[None, :]
    want = canon[None][full.offsets[L]:]
    assert ok.sum() == want.sum() and np.all(canon[None][g[ok]])
    for c in (0, 1):
        assert okd[c].sum() == canon[c][full.offsets[L]:].sum() and np.all(canon[c][g[okd[c]]])
    size = len(alpha.relabels) // stab[ok]
    assert np.all(len(alpha.relabels) % stab[ok] == 0)
    assert size.sum() == full.n_ops ** L
    sys.path.insert(0, os.path.join(ROOT, "experiments", "v2"))
    from population import orbit_data
    _, size2 = orbit_data(full, g[ok])
    assert np.array_equal(size, size2)


def test_best_under_masks_brute_force():
    rng = np.random.default_rng(1)
    cls = rng.integers(0, 5, 300)
    mask = rng.integers(0, 16, 300)
    rank = rng.permutation(10_000)[:300].astype(np.int64)
    B = best_under_masks(16, cls, mask, rank, 5)
    for c in range(5):
        for m in range(16):
            sel = (cls == c) & ((mask & ~m) == 0)
            assert B[c, m] == (rank[sel].min() if sel.any() else np.iinfo(np.int64).max)


def test_connected_rows():
    opmask = np.array([0b0001, 0b0010, 0b0011, 0b0100, 0b1100, 0b1000])
    rows = np.array(list(itertools.product(range(6), repeat=3)))

    def slow(r):
        sets = [opmask[i] for i in r]
        comp, changed = sets[0], True
        while changed:
            changed = False
            for s in sets:
                if s & comp and s | comp != comp:
                    comp |= s
                    changed = True
        return comp == np.bitwise_or.reduce(sets)

    assert np.array_equal(connected_rows(opmask, rows), np.array([slow(r) for r in rows]))


@pytest.mark.parametrize("n,L", [(1, 4), (2, 3)])
def test_rule_search_matches_brute_force(n, L):
    """five_ops.search against the definition, evaluated on every circuit at once."""
    sys.path.insert(0, os.path.join(ROOT, "experiments", "v2"))
    import five_ops
    sp = Space(n, 2, "clifford+t")
    deep = DeepPartition(sp, L, workers=2, chunk=200, **QUIET)
    s = Stream(deep, D, W)
    dmap = {c: deep.discard_classes(c)[0] for c in (0, 1)}
    found, _, _ = five_ops.search(s, deep, dmap)
    got = set()
    gmask = (1 << s.bits_g) - 1
    for c, (rows, best, _) in found.items():
        for r, b in zip(rows.tolist(), best.tolist()):
            got.add((s.decode(r[0]), s.decode(b & gmask), c))

    U = Universe(deep, D, W)                        # every circuit of length <= L, deep's numbering
    perm = U.order(np.zeros(U.n, dtype=np.int64), "duration")
    rnk = np.empty(U.n, dtype=np.int64)
    rnk[perm] = np.arange(U.n)
    mask = U.mask.astype(np.int64)
    nm = s.n_masks
    short = U.length < L

    def table(cc, members):
        uq, pos = np.unique(cc, return_inverse=True)
        r = np.where(members, rnk, np.iinfo(np.int64).max)
        B = best_under_masks(nm, pos, mask, r, len(uq))
        return B[pos, mask]

    ctxcls = {None: U.cls, 0: dmap[0][U.cls], 1: dmap[1][U.cls]}
    best_all = {c: table(cc, np.ones(U.n, dtype=bool)) for c, cc in ctxcls.items()}
    best_short = {c: table(cc, short) for c, cc in ctxcls.items()}
    canon = {c: U.canonical(c) for c in ctxcls}
    reducible = {c: U.d[perm[np.minimum(best_short[c], U.n - 1)]] < U.d for c in ctxcls}
    lo = U.offsets[L]
    want = set()
    for g in range(lo, U.n):
        i = U.local[g]
        rows = [(i // U.n_ops ** (L - 1 - j)) % U.n_ops for j in range(L)]
        if not connected_rows(s.opmask, np.array([rows]))[0]:
            continue
        pre = U.offsets[L - 1] + i // U.n_ops
        suf = U.offsets[L - 1] + i % U.n_ops ** (L - 1)
        for c in ctxcls:
            if not canon[c][g] or reducible[None][pre] or reducible[c][suf]:
                continue
            if c is not None and not (mask[g] >> (n + c)) & 1:
                continue
            j = perm[best_all[c][g]]
            bar = U.d[g] if c is None else U.d[perm[best_all[None][g]]]
            if U.d[j] < bar:
                want.add((U.decode(g), U.decode(j), c))
    assert got == want and len(want) > 0


def test_packed_table_same_lookups_as_dictionary():
    import gzip
    import json
    from superopt.packed_table import PackedTable
    from superopt.rewrite_pass import load_rules
    path = os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_kingston_rules.json.gz")
    with gzip.open(path, "rt") as fh:
        rules = json.load(fh)[::50]
    d = load_rules(rules)
    p = PackedTable.from_rules(rules, 3)
    assert len(p) == len(d)
    for key, (rhs, _) in d.items():
        got = p.get(key)
        assert got is not None and got[0] == rhs
    for lhs, _ in list(d)[:300]:                      # keys that are absent agree too
        for bit in (None, 0, 1):
            a, b = d.get((lhs, bit)), p.get((lhs, bit))
            assert (a is None) == (b is None) and (a is None or a[0] == b[0])
    assert p.get((tuple(lhs) + (("h", 0),) * 7, None)) is None
