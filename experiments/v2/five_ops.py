"""Rules with five operations: the complete duration (ECC-K) table extended by every minimal
5-operation rewrite, on 3 and on 4 qubits (2 classical bits, Clifford+T).

Space and classes: every circuit of length <= 5 (168.7 million at 3 qubits, 931 million at
4), grouped by modular fingerprints one level past ModularPartition (superopt/deep.py:
classes are expanded, not circuits, so 4 qubits needs 68 million fingerprints). Nothing
is stored per circuit of length 5; every pass streams over prefixes of length 4.

Ranking (complete.Universe.order, mode "duration"): serial Kingston duration, then integer
error weight, then length, then index. A rule must lower the duration strictly.

New rules. A left side is a canonical circuit of exactly 5 operations (one per relabeling
orbit) that is
  * connected (its operations share wires: the graph matcher only matches connected sets);
  * minimal: neither its first 4 nor its last 4 operations can be shortened in duration by
    a circuit of at most 4 operations on their own wires (otherwise a 4-operation rule
    already applies to it), the last 4 judged in the rule's context;
  * strictly improvable: some circuit of at most 5 operations, on a subset of its wires and
    equivalent in its context, is shorter. In a discard context the plain best must be
    beaten strictly, as for the 4-operation tables (the pass tries plain rules first).
The right side is the top-ranked such circuit. Candidates for it of length 5 are only the
circuits whose first and last 4 operations are each top-ranked among the circuits of at
most 4 operations on their wires (an optimum with an improvable window is not an optimum),
so the search never holds all 931 million circuits.

Every new rule is proved exactly (Kraus-Gram certificates, kraus.py); the classes only
propose. At 4 qubits, the new rules that use at most 3 qubits must be exactly the
3-qubit new rules with the same optimal durations (Lemma 1).

    python experiments/v2/five_ops.py --qubits 3 --workers 12
    python experiments/v2/five_ops.py --qubits 4 --workers 12
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

RESULTS = os.path.join(HERE, "results")
CKPT = os.path.join(ROOT, "experiments", "checkpoints", "v2")
TAG = {3: "clifford_t", 4: "clifford_t_4q"}
OLD_TABLE = {n: os.path.join(HERE, "rules", TAG[n], "ecc_kingston_rules.json.gz") for n in TAG}
NEW_TABLE = {n: os.path.join(HERE, "rules", TAG[n], "ecc_kingston5_rules.json.gz") for n in TAG}
L = 5


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def deep_partition(n, workers):
    """DeepPartition of n qubits at length 5, from the checkpoint when there is one."""
    from superopt.deep import DeepPartition, Loaded
    from superopt.space import Space
    sp = Space(n, 2, "clifford+t")
    path = os.path.join(CKPT, f"deep5_{TAG.get(n, f'clifford_t_{n}q')}.npz")
    if os.path.exists(path):
        log(f"partition from {os.path.relpath(path, ROOT)}")
        part = Loaded(sp, path)
        stats = json.loads(str(np.load(path)["stats"]))
        return part, stats
    log(f"partition: {n} qubits, length <= {L}")
    part = DeepPartition(sp, L, workers=workers, log=log)
    os.makedirs(CKPT, exist_ok=True)
    part.save(path, stats=json.dumps(part.stats))
    return part, part.stats


def _rows(local, k, n_ops):
    return np.stack([(local // n_ops ** (k - 1 - j)) % n_ops for j in range(k)], axis=1)


def short_tables(s, ctx_of):
    """Per context: (self-best, duration-reducible) flags of every circuit of length <= 4,
    judged among the circuits of length <= 4 on a subset of its wires."""
    from superopt.deep import best_under_masks
    u = s.u
    mask = u.mask.astype(np.int64)
    out = {}
    for c, f in ctx_of.items():
        cc = f(u.cls)
        uq, pos = np.unique(cc, return_inverse=True)
        B = best_under_masks(s.n_masks, pos, mask, s.rank_short, len(uq))
        b = B[pos, mask]
        del B
        out[c] = (b == s.rank_short, s.rank_d(b) < u.d)
    return out


def lhs_candidates(s, flags, log):
    """Canonical, connected, minimal circuits of length 5, per context, with their data."""
    from superopt.deep import canonical_extensions, connected_rows
    u, n_ops = s.u, s.n_ops
    alpha = u.alpha
    assert tuple(alpha.ops) == tuple(u.ops)
    lo, hi = s.off_prev, s.off_last
    rows4 = _rows(np.arange(hi - lo), s.L - 1, n_ops)
    pre = np.flatnonzero(alpha.canonical_mask(rows4)) + lo
    rows4 = rows4[pre - lo]
    _, red_plain = flags[None]
    keep = ~red_plain[pre]                        # the first 4 ops cannot be shortened
    pre, rows4 = pre[keep], rows4[keep]
    out = {c: [] for c in flags}
    n_q = s.part.space.n_qubits
    stats = {"canonical_prefixes_minimal": int(len(pre))}
    for a in range(0, len(pre), 50_000):
        p, r = pre[a:a + 50_000], rows4[a:a + 50_000]
        ok, _, okd = canonical_extensions(alpha, r)
        cls, d, w, mask, g = s.last(p)
        suf = s.suffix(p[:, None], np.arange(n_ops)[None, :])
        for c in flags:
            sel = ok if c is None else okd[c]
            sel = sel & ~flags[c][1][suf]
            if c is not None:
                sel &= (mask >> (n_q + c)) & 1 == 1
            i, o = np.nonzero(sel)
            rows5 = np.concatenate([r[i], o[:, None]], axis=1)
            con = connected_rows(s.opmask, rows5)
            i, o = i[con], o[con]
            out[c].append(np.stack([g[i, o], cls[i, o], mask[i, o], d[i, o], w[i, o]], axis=1))
    out = {c: np.concatenate(v) if v else np.zeros((0, 5), np.int64) for c, v in out.items()}
    for c, v in out.items():
        stats[f"lhs_candidates_{'plain' if c is None else f'discard_c{c}'}"] = int(len(v))
    log(f"  left-side candidates: {stats}")
    return out, stats


def long_candidates(s, flags, ctx, qset):
    """Circuits of length 5 that can be a right side in context ctx, restricted to classes in
    qset (a boolean array over context classes): (context class, mask, rank)."""
    u, n_ops = s.u, s.n_ops
    lo, hi = s.off_prev, s.off_last
    sb_plain = flags[None][0]
    sb_ctx = flags[ctx[0]][0]
    pre = np.flatnonzero(sb_plain[lo:hi]) + lo
    parts = []
    for a in range(0, len(pre), 200_000):
        p = pre[a:a + 200_000]
        cls, d, w, mask, g = s.last(p)
        sel = sb_ctx[s.suffix(p[:, None], np.arange(n_ops)[None, :])]
        cc = ctx[1](cls)
        sel &= qset[cc]
        parts.append(np.stack([cc[sel], mask[sel], s.pack(d[sel], w[sel], g[sel])], axis=1))
    return np.concatenate(parts) if parts else np.zeros((0, 3), np.int64), int(len(pre))


def best_for(s, short_cc, long_cand, lhs_cc, lhs_mask, block=1_500_000):
    """Top rank among members (length <= 5) of each left side's context class on a subset
    of its wires."""
    from superopt.deep import best_under_masks
    u = s.u
    Q = np.unique(lhs_cc)
    out = np.empty(len(lhs_cc), dtype=np.int64)
    smask = u.mask.astype(np.int64)
    qi_short = np.searchsorted(Q, short_cc)
    in_short = (qi_short < len(Q)) & (Q[np.minimum(qi_short, len(Q) - 1)] == short_cc)
    qi_long = np.searchsorted(Q, long_cand[:, 0])
    qi_lhs = np.searchsorted(Q, lhs_cc)
    for a in range(0, len(Q), block):
        b = min(len(Q), a + block)
        ss = in_short & (qi_short >= a) & (qi_short < b)
        ls = (qi_long >= a) & (qi_long < b)
        B = best_under_masks(s.n_masks,
                             np.concatenate([qi_short[ss], qi_long[ls]]) - a,
                             np.concatenate([smask[ss], long_cand[ls, 1]]),
                             np.concatenate([s.rank_short[ss], long_cand[ls, 2]]), b - a)
        hit = (qi_lhs >= a) & (qi_lhs < b)
        out[hit] = B[qi_lhs[hit] - a, lhs_mask[hit]]
        del B
    return out


def search(s, part, dmap, log=lambda *a: None):
    """The new rules: per context, (left-side rows (g, class, mask, d, w), packed rank of the
    right side, context class)."""
    ctx = {None: (None, lambda x: x), 0: (0, lambda x: dmap[0][x]), 1: (1, lambda x: dmap[1][x])}
    t = time.time()
    flags = short_tables(s, {c: f for c, (_, f) in ctx.items()})
    log(f"  short-circuit tables ({time.time() - t:.0f}s)")
    lhs, lstats = lhs_candidates(s, flags, log)
    all_lhs = np.concatenate(list(lhs.values()))
    sizes = np.cumsum([0] + [len(v) for v in lhs.values()])
    found, per_ctx, pb = {}, {}, None
    for c in (None, 0, 1):
        f = ctx[c][1]
        q_cc = all_lhs[:, 1] if c is None else f(lhs[c][:, 1])
        qset = np.zeros(int(part.n_classes if c is None else dmap[c].max() + 1), dtype=bool)
        qset[q_cc] = True
        long_c, n_pre = long_candidates(s, flags, ctx[c], qset)
        if c is None:
            plain_best_all = best_for(s, s.u.cls, long_c, q_cc, all_lhs[:, 2])
            pb = {k: plain_best_all[sizes[i]:sizes[i + 1]] for i, k in enumerate(lhs)}
            best, bar = pb[None], lhs[None][:, 3]
        else:
            best = best_for(s, f(s.u.cls), long_c, q_cc, lhs[c][:, 2])
            bar = s.rank_d(pb[c])
        keep = s.rank_d(best) < bar
        name = "plain" if c is None else f"discard_c{c}"
        per_ctx[name] = {"right_side_candidates_last_length": int(len(long_c)), "self_best_prefixes": n_pre,
                         "new_rules": int(keep.sum())}
        log(f"  {name}: {int(keep.sum()):,} new rules ({len(long_c):,} long right-side candidates)")
        found[c] = (lhs[c][keep], best[keep], f(lhs[c][keep, 1]))
        del long_c
    return found, lstats, per_ctx


def entries_for(s, lhs, best, discard, cls_ctx):
    from superopt.enumerate import COST_KEYS, op_cost
    from superopt.rules import classify
    from superopt.ecc_dual import W as INT_W, D as DUR
    gmask = (1 << s.bits_g) - 1
    out = []
    for row, b, k in zip(lhs.tolist(), best.tolist(), cls_ctx.tolist()):
        a_ops = s.decode(row[0])
        b_ops = s.decode(b & gmask)
        lc = tuple(int(x) for x in np.sum([op_cost(op) for op in a_ops], axis=0))
        rc = tuple(int(x) for x in np.sum([op_cost(op) for op in b_ops], axis=0)) if b_ops else (0,) * len(COST_KEYS)
        wl = sum(INT_W[kk] * v for kk, v in zip(COST_KEYS, lc))
        wr = sum(INT_W[kk] * v for kk, v in zip(COST_KEYS, rc))
        dl = sum(DUR[op[0]] for op in a_ops)
        dr = sum(DUR[op[0]] for op in b_ops)
        assert dl == row[3] and dr == s.rank_d(b) and dr < dl
        out.append({"lhs": [list(op) for op in a_ops], "rhs": [list(op) for op in b_ops], "discard": discard,
                    "kind": classify(rc, lc), "size": len(a_ops),
                    "cost_lhs": dict(zip(COST_KEYS, lc)), "cost_rhs": dict(zip(COST_KEYS, rc)),
                    "weighted_lhs": wl / 10000, "weighted_rhs": wr / 10000,
                    "serial_ns_lhs": dl / 1000, "serial_ns_rhs": dr / 1000,
                    "objective": "duration", "ecc_group_id": int(k)})
    return out


def part_rules(args):
    from complete_coverage import certify, orbit_key, table_summary
    from superopt.deep import Stream
    from superopt.ecc_dual import D, W
    from superopt.enumerate import Alphabet

    n = args.qubits
    t0 = time.time()
    res = {"gates": "clifford+t", "n_qubits": n, "n_clbits": 2, "max_len": L, "objective": "duration (ECC-K)"}
    part, pstats = deep_partition(n, args.workers)
    res["partition"] = pstats
    t = time.time()
    s = Stream(part, D, W)
    res["circuits"] = int(s.n_total)
    log(f"stream: {s.n_total:,} circuits, {part.n_classes:,} classes ({time.time() - t:.0f}s)")
    dmap = {c: part.discard_classes(c)[0] for c in (0, 1)}
    res["classes"] = {"plain": int(part.n_classes),
                      **{f"discard_c{c}": int(dmap[c].max()) + 1 for c in (0, 1)}}
    t = time.time()
    found, lstats, per_ctx = search(s, part, dmap, log)
    res["search"] = lstats
    entries = []
    for c, (rows, best, k) in found.items():
        entries += entries_for(s, rows, best, c, k)
    res["contexts"] = per_ctx
    res["seconds_search"] = round(time.time() - t, 1)
    res["new_rules"] = table_summary(entries)
    res["new_rules"]["serial_duration_saved_ns"] = {
        "mean": round(float(np.mean([e["serial_ns_lhs"] - e["serial_ns_rhs"] for e in entries])), 1) if entries else 0,
        "rhs_length": dict(Counter(len(e["rhs"]) for e in entries))}
    log(f"  new rules: {res['new_rules']}")

    triples = {(tuple(map(tuple, e["lhs"])), tuple(map(tuple, e["rhs"])), e["discard"]) for e in entries}
    res["certificates"] = certify(triples, args.workers, log)
    assert res["certificates"]["refuted"] == 0, "a new rule failed its exact proof"

    if n == 4 and os.path.exists(os.path.join(RESULTS, "five_ops_rules_clifford_t.json")):
        alpha3 = Alphabet(3, "clifford+t")
        with gzip.open(NEW_TABLE[3], "rt") as fh:
            narrow = {orbit_key(alpha3, e["lhs"], e["discard"]): e for e in json.load(fh) if e["size"] == L}
        wide = {orbit_key(alpha3, e["lhs"], e["discard"]): e for e in entries
                if len({op[i] for op in e["lhs"] for i, kind in enumerate(_kinds(op), 1) if kind == "q"}) < 4}
        res["vs_3_qubits"] = {
            "three_qubit_new_rules": len(narrow), "new_rules_using_at_most_3_qubits": len(wide),
            "same_left_sides": set(narrow) == set(wide),
            "same_optimal_duration": sum(narrow[k]["serial_ns_rhs"] == wide[k]["serial_ns_rhs"]
                                         for k in narrow.keys() & wide.keys())}
        log(f"  vs 3 qubits: {res['vs_3_qubits']}")

    with gzip.open(OLD_TABLE[n], "rt") as fh:
        old = json.load(fh)
    assert all(e["size"] <= 4 for e in old)
    with gzip.GzipFile(NEW_TABLE[n], "wb", mtime=0) as gz, io.TextIOWrapper(gz, encoding="utf-8") as fh:
        json.dump(old + entries, fh, separators=(",", ":"))
    res["table"] = {"path": os.path.relpath(NEW_TABLE[n], ROOT).replace("\\", "/"),
                    "entries": len(old) + len(entries), "from_4_operation_table": len(old), "new": len(entries)}
    res["seconds_total"] = round(time.time() - t0, 1)
    with open(os.path.join(RESULTS, f"five_ops_rules_{TAG[n]}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"done: {len(entries):,} new rules, table {len(old) + len(entries):,} entries ({res['seconds_total']}s)")


def _kinds(op):
    from superopt.circuit import OP_ARGS
    return OP_ARGS[op[0]]


# ---------- packed tables (shared by the benchmark and census parts) ----------

def packed(path, n_qubits):
    """The rule table at path as a PackedTable file (made once, in the checkpoint folder)."""
    from superopt.packed_table import PackedTable
    out = os.path.join(CKPT, "packed_" + os.path.basename(os.path.dirname(path)) + "_"
                       + os.path.basename(path).replace(".json.gz", ".npz"))
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(path):
        os.makedirs(CKPT, exist_ok=True)
        PackedTable.from_file(path, n_qubits).save(out)
    return out


# ---------- step 1c: the 100 benchmarks with the new tables ----------

PUBLISHED_K = os.path.join(ROOT, "experiments", "rules", "copy_aware", "ecc_kingston_rules.json")
BENCH = {   # label: (table, width of its alphabet, matchers)
    "ecc_kingston": (PUBLISHED_K, 3, ("window",)),
    "ecc_kingston_complete_t": (OLD_TABLE[3], 3, ("window", "graph")),
    "ecc_kingston5_complete_t": (NEW_TABLE[3], 3, ("graph",)),
    "ecc_kingston_complete_t_4q": (OLD_TABLE[4], 4, ("graph",)),
    "ecc_kingston5_complete_t_4q": (NEW_TABLE[4], 4, ("graph",)),
}


def _init_bench(spec):
    import rerun_100 as R
    from superopt.packed_table import PackedTable
    from superopt.rewrite_pass import DynamicRulesPass, load_rules, rules_objective
    R._PASSES = {}
    R.WHOLE = ()
    for label, (path, nq, matchers) in spec.items():
        if path.endswith(".npz"):
            table, objective = PackedTable.from_file(path, nq), "duration"
        else:
            with open(path) as fh:
                rules = json.load(fh)
            table, objective = load_rules(rules), rules_objective(rules)
        for m in matchers:
            R._PASSES[label if m == "window" else f"{label}_graph"] = (label, DynamicRulesPass(
                table, matcher=m, objective=objective))


def part_benchmarks(args):
    import csv
    from multiprocessing import get_context
    import rerun_100 as R
    t0 = time.time()
    spec = {k: (p if p.endswith(".json") else packed(p, nq), nq, m) for k, (p, nq, m) in BENCH.items()}
    results = {}
    with get_context("spawn").Pool(args.workers, initializer=_init_bench, initargs=(spec,)) as pool:
        for i, rows in pool.imap_unordered(R._job, range(100)):
            results[i] = rows
            log(f"[{len(results):3}/100] {rows[0]['benchmark']}: "
                + ", ".join(f"{x['pipeline']}={x['duration_ns']:.0f}" for x in rows))
    rows = [row for i in sorted(results) for row in results[i]]
    with open(os.path.join(RESULTS, "five_ops_benchmarks.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault(r["benchmark"], {})[r["pipeline"]] = r
    pipes = [p for p in by[rows[0]["benchmark"]] if p != "matched_o3_dyn"]
    summary = {"benchmarks": len(by), "metric": "modeled Kingston duration of the mapped circuit (best of "
               "transpiler seeds 0-2), reduction vs the matched O3 dynamic baseline",
               "checks": "every output matches the ideal distribution; every rewrite window re-verified "
                         "exactly; every rule pass's record replayed by certify.py", "pipelines": {}}
    for p in pipes:
        red = np.array([100 * (1 - by[b][p]["duration_ns"] / by[b]["matched_o3_dyn"]["duration_ns"]) for b in by])
        summary["pipelines"][p] = {"mean_reduction_pct": round(float(red.mean()), 2),
                                   "median_reduction_pct": round(float(np.median(red)), 2),
                                   "shorter_same_longer": [int((red > 1e-9).sum()), int((abs(red) <= 1e-9).sum()),
                                                           int((red < -1e-9).sum())],
                                   "mean_compile_ms": round(float(np.mean([by[b][p]["compile_ms"] for b in by])), 1)}
    pairs = [("ecc_kingston_complete_t_graph", "ecc_kingston5_complete_t_graph"),
             ("ecc_kingston_complete_t_4q_graph", "ecc_kingston5_complete_t_4q_graph"),
             ("ecc_kingston", "ecc_kingston5_complete_t_4q_graph")]
    summary["new_vs_old"] = {}
    for a, b in pairs:
        da = np.array([by[x][a]["duration_ns"] for x in by])
        db = np.array([by[x][b]["duration_ns"] for x in by])
        summary["new_vs_old"][f"{b} vs {a}"] = {
            "shorter_same_longer": [int((db < da - 1e-6).sum()), int((abs(db - da) <= 1e-6).sum()),
                                    int((db > da + 1e-6).sum())],
            "mean_extra_reduction_pct": round(float(np.mean(100 * (da - db) / da)), 2),
            "total_duration_ratio": round(float(db.sum() / da.sum()), 4)}
    summary["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(RESULTS, "five_ops_benchmarks_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    log(json.dumps(summary, indent=1))


# ---------- step 2: every circuit of up to 5 operations ----------

_C = {}


def _init_census(tables, step_path, n_qubits):
    from superopt.ecc_dual import D
    from superopt.graph_rewrite import GraphRewriter
    from superopt.packed_table import PackedTable
    from superopt.rewrite_pass import Rewriter
    from superopt.space import Space
    ops = [tuple(op) for op in Space(n_qubits, 2, "clifford+t").ops]
    _C.update(step=np.load(step_path, mmap_mode="r"), ops=ops, index={op: i for i, op in enumerate(ops)},
              n_ops=len(ops), D=D, rw={})
    off = [0]
    for k in range(L + 1):
        off.append(off[-1] + len(ops) ** k)
    _C["offsets"] = off
    for label, (path, nq, matcher) in tables.items():
        t = PackedTable.from_file(path, nq)
        _C["rw"][label] = Rewriter(t) if matcher == "window" else GraphRewriter(t, objective="duration")


def _decode(g):
    off, n, ops = _C["offsets"], _C["n_ops"], _C["ops"]
    k = int(np.searchsorted(off, g, side="right")) - 1
    i = g - off[k]
    return tuple(ops[(i // n ** (k - 1 - j)) % n] for j in range(k))


def _cls(circ):
    step, index, x = _C["step"], _C["index"], 0
    for op in circ:
        x = int(step[x, index[op]])
    return x


def _census_job(job):
    """job = (global indices, optimum indices, probability of proving a long output)."""
    from population import schedule_ps
    from superopt import kraus
    from superopt.rewrite_pass import _item_from_op
    g_arr, og_arr, p_long, seed = job
    D = _C["D"]
    rng = np.random.default_rng(seed)
    m = len(g_arr)
    out = {"sched0": np.empty(m, np.int64), "sched_opt": np.empty(m, np.int64)}
    for label in _C["rw"]:
        for f in ("sched", "serial", "len"):
            out[f"{label}_{f}"] = np.empty(m, np.int64)
    checks = {"class_equal": 0, "long": 0, "long_proved": 0}
    for i, (g, og) in enumerate(zip(g_arr.tolist(), og_arr.tolist())):
        c = _decode(g)
        k = _cls(c)
        ser0 = sum(D[op[0]] for op in c)
        out["sched0"][i] = schedule_ps(c, D)
        out["sched_opt"][i] = schedule_ps(_decode(og), D) if og >= 0 else -1
        for label, rw in _C["rw"].items():
            items = [_item_from_op(op) for op in c]
            rw.rewrite_items(items, allow_discard=False)
            o = tuple(tuple(it.op) for it in items if it.op is not None)
            ser = sum(D[op[0]] for op in o)
            if ser > ser0:
                raise AssertionError(f"{label} lengthened {c} -> {o}")
            if len(o) <= L:
                if _cls(o) != k:
                    raise AssertionError(f"{label}: {c} -> {o} changed the class")
                checks["class_equal"] += 1
            else:
                checks["long"] += 1
                if rng.random() < p_long:
                    if not kraus.equivalent(c, o):
                        raise AssertionError(f"{label}: {c} -> {o} failed its proof")
                    checks["long_proved"] += 1
            out[f"{label}_sched"][i] = schedule_ps(o, D)
            out[f"{label}_serial"][i] = ser
            out[f"{label}_len"][i] = len(o)
    for rw in _C["rw"].values():
        rw.log.clear()
        rw.records.clear()
        if len(getattr(rw, "_canon", ())) > 100_000:
            rw._canon.clear()
    return out, checks


def _prove_pairs(pairs):
    from superopt import kraus
    return [kraus.equivalent(a, b) for a, b in pairs]


CENSUS_PIPES = (("four_window", "old", "window"), ("four_graph", "old", "graph"), ("five_graph", "new", "graph"))
CENSUS_NAMES = {"four_window": "4-op table, window", "four_graph": "4-op table, graph",
                "five_graph": "5-op table, graph", "optimum": "best <= 5-op equivalent (min serial duration)"}


def part_census(args):
    from multiprocessing import get_context
    import population as Pm
    from superopt.deep import Stream, canonical_extensions
    from superopt.ecc_dual import D, W

    t_all = time.time()
    path_out = os.path.join(RESULTS, "five_ops_census.json")
    report = json.load(open(path_out)) if os.path.exists(path_out) else {}
    report.update({
        "space": "n qubits, 2 classical bits, Clifford+T alphabet, every circuit of 1 to 5 operations",
        "metric": "modeled Kingston duration: ASAP schedule with the Kingston median gate times (population."
                  "schedule_ps); serial duration = sum of gate times",
        "optimizer": "rule pass alone, plain rules (rewrite_items, allow_discard=False)",
        "pipelines": CENSUS_NAMES,
        "tables": {"old": "complete Clifford+T ECC-K table, circuits of <= 4 operations (3-qubit table up to 3 "
                          "qubits, 4-qubit table at 4)",
                   "new": "the same plus every minimal 5-operation rule (five_ops.py)"}})
    report.setdefault("spaces", {})
    for n in args.qubits:
        t0 = time.time()
        part, _ = deep_partition(n, args.workers)
        s = Stream(part, D, W)
        u, n_ops, alpha = s.u, s.n_ops, s.u.alpha
        tag = TAG.get(n, f"clifford_t_{n}q")
        step_path = os.path.join(CKPT, f"deep5_{tag}_step.npy")
        np.save(step_path, part.step)
        # one circuit per relabeling orbit, with the orbit's size
        canon = u.canonical(None)
        gs = np.flatnonzero(canon & (u.length >= 1))
        _, size_s = Pm.orbit_data(u, gs)
        lo = s.off_prev
        pre = np.flatnonzero(canon[lo:s.off_last]) + lo
        rows4 = _rows(pre - lo, L - 1, n_ops)
        g5, size5 = [], []
        for a in range(0, len(pre), 50_000):
            ok, stab, _ = canonical_extensions(alpha, rows4[a:a + 50_000])
            i, o = np.nonzero(ok)
            g5.append(s.off_last + (pre[a:a + 50_000][i] - lo) * n_ops + o)
            size5.append(len(alpha.relabels) // stab[i, o])
        g = np.concatenate([gs] + g5)
        size = np.concatenate([size_s] + size5)
        length = np.concatenate([u.length[gs].astype(np.int64), np.full(len(g) - len(gs), L)])
        for k in range(1, L + 1):
            assert size[length == k].sum() == n_ops ** k, "orbit sizes do not add up"
        del rows4, g5, size5
        g5 = g[length == L]
        p5 = lo + (g5 - s.off_last) // n_ops
        cls = np.concatenate([u.cls[gs], part.step[u.cls[p5], (g5 - s.off_last) % n_ops]]).astype(np.int64)
        ser0 = np.concatenate([u.d[gs], u.d[p5] + s.opd[(g5 - s.off_last) % n_ops]])
        # optimum of every class (an optimum's windows are top-ranked on their own wires)
        flags = short_tables(s, {None: lambda x: x})
        long_c, _ = long_candidates(s, flags, (None, lambda x: x), np.ones(part.n_classes, dtype=bool))
        best = np.full(part.n_classes, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(best, u.cls, s.rank_short)
        np.minimum.at(best, long_c[:, 0], long_c[:, 2])
        del long_c, flags
        opt = best[cls]
        gmask = (1 << s.bits_g) - 1
        opt_g, ser_opt = opt & gmask, s.rank_d(opt)
        assert np.all(ser_opt <= ser0)
        red = np.flatnonzero(ser_opt < ser0)
        log(f"n={n}: {s.n_total:,} circuits, {part.n_classes:,} classes, {len(g):,} orbits, "
            f"{len(red):,} reducible orbits ({time.time() - t0:.0f}s)")
        rng = np.random.default_rng(435 + n)
        nq_tab = 4 if n == 4 else 3
        tables = {lab: (packed(OLD_TABLE[nq_tab] if which == "old" else NEW_TABLE[nq_tab], nq_tab), nq_tab, m)
                  for lab, which, m in CENSUS_PIPES}
        p_long = 1.0 if n <= 2 else args.prove_long
        chunk = 4000
        jobs = [(g[a:a + chunk], opt_g[a:a + chunk], p_long, int(rng.integers(2 ** 31)))
                for a in range(0, len(g), chunk)]
        res = {}
        checks = Counter()
        sample = rng.choice(red, min(len(red), args.prove), replace=False)
        lab_g = rng.integers(1, s.n_total, args.label_sample)
        with get_context("spawn").Pool(args.workers, initializer=_init_census,
                                       initargs=(tables, step_path, n)) as pool:
            t = time.time()
            proofs = sum(sum(r) for r in pool.imap(_prove_pairs, [
                [(s.decode(g[i]), s.decode(opt_g[i])) for i in sample[a:a + 500]]
                for a in range(0, len(sample), 500)]))
            assert proofs == len(sample), "an optimum failed its exact proof"
            log(f"  optima proved: {proofs:,} of {len(red):,} reducible orbits, a random sample "
                f"({time.time() - t:.0f}s)")
            t = time.time()
            parts = []
            for j, (o, ck) in enumerate(pool.imap(_census_job, jobs)):
                parts.append(o)
                checks.update(ck)
                if (j + 1) % 250 == 0:
                    log(f"  {min(len(g), (j + 1) * chunk):,}/{len(g):,} orbits ({time.time() - t:.0f}s)")
            res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            del parts
            log(f"  rewriting done ({time.time() - t:.0f}s), checks {dict(checks)}")
            # label independence: random circuits against their orbit's representative
            rows_by_len = {}
            canon_g = np.empty(len(lab_g), dtype=np.int64)
            lens = np.searchsorted(np.array(u.offsets[:L + 1] + [s.n_total]), lab_g, side="right") - 1
            for k in range(1, L + 1):
                sel = np.flatnonzero(lens == k)
                if not len(sel):
                    continue
                off_k = u.offsets[k] if k < L else s.off_last
                rows = _rows(lab_g[sel] - off_k, k, n_ops)
                keys = np.min(np.stack([alpha.keys(alpha.table[r][rows]) for r in range(len(alpha.relabels))]),
                              axis=0)
                canon_g[sel] = off_k + keys
                rows_by_len[k] = len(sel)
            pos = np.searchsorted(g, canon_g)
            assert np.array_equal(g[pos], canon_g)
            lab_jobs = [(lab_g[a:a + 2000], np.full(min(2000, len(lab_g) - a), -1), 0.0, 0)
                        for a in range(0, len(lab_g), 2000)]
            lab = [o for o, _ in pool.imap(_census_job, lab_jobs)]
        lab = {k: np.concatenate([p[k] for p in lab]) for k in lab[0]}
        mism = {lab_name: int(np.sum((lab[f"{lab_name}_sched"] != res[f"{lab_name}_sched"][pos])
                                     | (lab[f"{lab_name}_serial"] != res[f"{lab_name}_serial"][pos])))
                for lab_name, _, _ in CENSUS_PIPES}
        assert np.array_equal(lab["sched0"], res["sched0"][pos])
        log(f"  label independence: {args.label_sample:,} random circuits, mismatches {mism}")

        sched_after = {CENSUS_NAMES[lab_name]: res[f"{lab_name}_sched"] for lab_name, _, _ in CENSUS_PIPES}
        sched_after[CENSUS_NAMES["optimum"]] = res["sched_opt"]
        rows = []
        for name, sel in [("L=1..5", np.ones(len(g), dtype=bool)), ("L=1..4", length <= 4)] + \
                [(f"L={k}", length == k) for k in range(1, L + 1)]:
            r = {"subset": name, "circuits": int(size[sel].sum()), "orbits": int(sel.sum())}
            r["scheduled_duration"] = Pm.duration_stats(size, res["sched0"], sched_after, sel)
            Wt = size[sel].astype(float)
            pos0 = ser0[sel] > 0
            r["serial_duration_mean_gain_pct"] = {}
            for lab_name, _, _ in CENSUS_PIPES:
                a, b = ser0[sel].astype(float), res[f"{lab_name}_serial"][sel].astype(float)
                gain = np.where(pos0, (a - b) / np.where(pos0, a, 1), 0)
                r["serial_duration_mean_gain_pct"][CENSUS_NAMES[lab_name]] = round(
                    100 * float((Wt[pos0] * gain[pos0]).sum() / Wt[pos0].sum()), 3)
                r.setdefault("reaches_serial_optimum_pct", {})[CENSUS_NAMES[lab_name]] = round(
                    100 * float(Wt[b <= ser_opt[sel]].sum() / Wt.sum()), 4)
                r.setdefault("beats_serial_optimum_pct", {})[CENSUS_NAMES[lab_name]] = round(
                    100 * float(Wt[b < ser_opt[sel]].sum() / Wt.sum()), 4)
            a, b = ser0[sel].astype(float), ser_opt[sel].astype(float)
            gain = np.where(pos0, (a - b) / np.where(pos0, a, 1), 0)
            r["serial_duration_mean_gain_pct"][CENSUS_NAMES["optimum"]] = round(
                100 * float((Wt[pos0] * gain[pos0]).sum() / Wt[pos0].sum()), 3)
            r["reducible_pct"] = round(100 * float(Wt[b < a].sum() / Wt.sum()), 3)
            rows.append(r)
            if name in ("L=1..5", "L=5"):
                sd = r["scheduled_duration"]
                log(f"  {name}: " + ", ".join(f"{k} {v['mean_gain_pct']:.2f}%" for k, v in sd.items()
                                              if isinstance(v, dict)))
        report["spaces"][str(n)] = {
            "n_qubits": n, "n_ops": n_ops, "circuits": int(s.n_total - 1), "classes": int(part.n_classes),
            "orbits": int(len(g)), "reducible_orbits": int(len(red)),
            "optima_proved_random_sample": int(len(sample)),
            "outputs": {"class_checked": int(checks["class_equal"]), "longer_than_5": int(checks["long"]),
                        "longer_than_5_proved": int(checks["long_proved"]),
                        "proof_probability_for_longer_outputs": p_long},
            "label_independence": {"random_circuits": int(args.label_sample), "by_length": rows_by_len,
                                   "mismatches": mism},
            "rows": rows, "seconds": round(time.time() - t0, 1)}
        report["seconds_total"] = round(time.time() - t_all, 1)
        with open(path_out, "w") as fh:
            json.dump(report, fh, indent=1)
        log(f"n={n} done ({time.time() - t0:.0f}s)")


# ---------- step 3b: every circuit of up to 4 operations, each one rewritten ----------

def part_direct(args):
    """The census of population.py part exhaustive (circuits of 1 to 4 operations, 1 to 4
    qubits), duration only, with every circuit rewritten itself instead of one circuit per
    relabeling orbit. The ECC-K pipelines of that census (3-qubit tables) must give the
    same numbers; the new 5-operation table is added."""
    from multiprocessing import get_context
    import population as Pm
    from superopt.deep import Stream
    from superopt.ecc_dual import D, W

    t_all = time.time()
    path_out = os.path.join(RESULTS, "population_direct.json")
    report = json.load(open(path_out)) if os.path.exists(path_out) else {}
    report.update({"space": "n qubits, 2 classical bits, Clifford+T alphabet, every circuit of 1 to 4 operations",
                   "method": "every circuit rewritten itself (no relabeling orbits)",
                   "metric": "modeled Kingston duration, ASAP schedule (population.schedule_ps)",
                   "pipelines": {"3qK_window": "complete 3-qubit Clifford+T ECC-K table (<= 4 ops), window",
                                 "3qK_graph": "the same table, graph matcher",
                                 "five_graph": "complete ECC-K table plus every minimal 5-operation rule "
                                               "(3-qubit table up to 3 qubits, 4-qubit table at 4), graph matcher"}})
    report.setdefault("spaces", {})
    with open(os.path.join(RESULTS, "population_exhaustive.json")) as fh:
        orbit_census = {sp["qubits"]: sp for sp in json.load(fh)["spaces"]}
    for n in args.qubits:
        t0 = time.time()
        part, _ = deep_partition(n, args.workers)
        s = Stream(part, D, W)
        u = s.u
        tag = TAG.get(n, f"clifford_t_{n}q")
        step_path = os.path.join(CKPT, f"deep5_{tag}_step.npy")
        if not os.path.exists(step_path):
            np.save(step_path, part.step)
        nq = 4 if n == 4 else 3
        tables = {"3qK_window": (packed(OLD_TABLE[3], 3), 3, "window"),
                  "3qK_graph": (packed(OLD_TABLE[3], 3), 3, "graph"),
                  "five_graph": (packed(NEW_TABLE[nq], nq), nq, "graph")}
        g = np.arange(1, s.off_last, dtype=np.int64)        # every circuit of 1 to 4 operations
        length = u.length[g].astype(np.int64)
        p_long = 1.0 if n <= 2 else args.prove_long
        rng = np.random.default_rng(535 + n)
        chunk = 4000
        jobs = [(g[a:a + chunk], np.full(min(chunk, len(g) - a), -1), p_long, int(rng.integers(2 ** 31)))
                for a in range(0, len(g), chunk)]
        checks = Counter()
        parts = []
        with get_context("spawn").Pool(args.workers, initializer=_init_census,
                                       initargs=(tables, step_path, n)) as pool:
            for j, (o, ck) in enumerate(pool.imap(_census_job, jobs)):
                parts.append(o)
                checks.update(ck)
                if (j + 1) % 500 == 0:
                    log(f"  {min(len(g), (j + 1) * chunk):,}/{len(g):,} circuits ({time.time() - t0:.0f}s)")
        res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        del parts
        ones = np.ones(len(g), dtype=np.int64)
        after = {lab: res[f"{lab}_sched"] for lab in tables}
        rows = {}
        for name, sel in [("L=1..4", np.ones(len(g), dtype=bool))] + [(f"L={k}", length == k) for k in range(1, 5)]:
            rows[name] = Pm.duration_stats(ones, res["sched0"], after, sel)
        # against the orbit census (one circuit per orbit, weighted by orbit size)
        same = {}
        oc = orbit_census.get(n)
        if oc is not None:
            for k in range(1, 5):
                ref = oc["rows"][f"L={k}"]["scheduled_duration"]
                for lab in ("3qK_window", "3qK_graph"):
                    same[f"L={k} {lab}"] = {"orbits": ref[lab]["mean_gain_pct"],
                                           "direct": rows[f"L={k}"][lab]["mean_gain_pct"],
                                           "orbits_aggregate": ref[lab]["aggregate_gain_pct"],
                                           "direct_aggregate": rows[f"L={k}"][lab]["aggregate_gain_pct"]}
        report["spaces"][str(n)] = {
            "n_qubits": n, "circuits": int(len(g)), "seconds": round(time.time() - t0, 1),
            "outputs": {"class_checked": int(checks["class_equal"]), "longer_than_5": int(checks["long"]),
                        "longer_than_5_proved": int(checks["long_proved"]),
                        "proof_probability_for_longer_outputs": p_long},
            "rows": rows, "vs_orbit_census": same,
            "orbit_census_reproduced": all(abs(v["orbits"] - v["direct"]) < 1e-9 for v in same.values())}
        report["seconds_total"] = round(time.time() - t_all, 1)
        with open(path_out, "w") as fh:
            json.dump(report, fh, indent=1)
        r = rows["L=1..4"]
        log(f"n={n}: {len(g):,} circuits ({time.time() - t0:.0f}s): " + ", ".join(
            f"{lab} {r[lab]['mean_gain_pct']:.2f}%" for lab in tables)
            + f"; orbit census reproduced: {report['spaces'][str(n)]['orbit_census_reproduced']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="rules", choices=["rules", "benchmarks", "census", "direct"])
    ap.add_argument("--qubits", type=int, nargs="+", default=[3])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prove", type=int, default=20_000, help="census: optima proved, a random sample")
    ap.add_argument("--prove-long", type=float, default=0.05,
                    help="census at 3-4 qubits: probability of proving an output longer than 5 ops")
    ap.add_argument("--label-sample", type=int, default=20_000)
    args = ap.parse_args()
    if args.part == "rules":
        for n in args.qubits:
            args_n = argparse.Namespace(**{**vars(args), "qubits": n})
            part_rules(args_n)
    elif args.part == "benchmarks":
        part_benchmarks(args)
    elif args.part == "census":
        part_census(args)
    else:
        part_direct(args)


if __name__ == "__main__":
    main()
