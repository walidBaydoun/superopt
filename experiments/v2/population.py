"""How much better circuits get, over whole populations of circuits.

Part "exhaustive": every circuit, exact, no sampling.
    For n = 1..4 qubits (2 classical bits, Clifford+T alphabet) and every length
    L = 1..4: all n_ops**L circuits of the n-qubit space (circuits on fewer wires
    included). For each circuit: its error weight (sum of Kingston median error rates,
    ecc_dual.W), the optimum of its class (the cheapest equivalent circuit of at most 4
    operations; classes from modular.py, which never splits a class, and every
    reducible circuit proved equal to its optimum with kraus.py), and the optimizer's
    output: window and dependency-graph matcher with the complete 3-qubit Clifford+T
    ECC-W table, and at n = 4 also with the complete 4-qubit table; for duration, also the
    duration-first complete 3-qubit ECC-K table (modeled duration: ASAP schedule of the
    Kingston median gate times, schedule_ps). The optimizer runs
    alone (baseline: the circuit as written), in the plain context (every bit is an
    output, so only plain rules apply). Each relabeling orbit (qubit and bit
    permutations) is run once, on its canonical member, and counted with its size; a
    random sample of other members checks that the result does not depend on the
    labels. Outputs of at most 4 operations are checked to lie in their input's class,
    longer ones and a random sample of the rest are proved equal with kraus.py.

Part "random": thousands of random circuits per qubit count.
    Pool R(n) = benchmarks.random_dynamic(n, 6n, seed, m=2) for seeds 5000, 5001, ...
    (Clifford+T gates, mid-circuit measurements into 2 bits, resets and conditional
    gates, 6 instructions per qubit, final measurement of every qubit), n = 2..156.
    Baseline: Qiskit O3 onto Clifford+T (the report's matched logical circuit). Rule
    pipelines: the published ECC-W table (window matcher, as in the report), the
    complete Clifford+T ECC-W table (window and graph matcher) and the fault-tolerant
    table (graph). Every output's rewrite record is replayed by certify.py, which
    proves it equal to its input. Reported per n: mean per-circuit reduction of the
    error weight with a 95% t-interval, the aggregate reduction with a bootstrap
    interval and improved/tied/worse counts and the T-count; modeled Kingston duration
    (mapping and ASAP schedule as in the report) for the first 200 circuits at n <= 64.

Part "uniform": longer circuits of the enumeration space, sampled.
    Uniform random sequences of L operations from the n-qubit alphabet (n = 2..4,
    L = 8, 16, 32; 1000 each), through the full pass (DynamicRulesPass, which also uses
    context rules where a bit is overwritten later), certificates replayed; baseline:
    the circuit as written.

    python experiments/v2/population.py --part exhaustive [--workers 6]
    python experiments/v2/population.py --part random [--workers 6]
    python experiments/v2/population.py --part uniform [--workers 6]
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv
import gzip
import io
import json
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
RESULTS = os.path.join(HERE, "results")

TABLE3 = os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_weight_rules.json.gz")
TABLE4 = os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t_4q", "ecc_weight_rules.json.gz")
TABLE3K = os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_kingston_rules.json.gz")

POOL = {2: 1000, 3: 1000, 4: 1000, 6: 1000, 8: 1000, 12: 1000, 16: 1000,
        24: 400, 32: 400, 48: 400, 64: 200, 96: 200, 128: 200, 156: 200}
SEED0 = 5000
DEVICE_QUBITS = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
DEVICE_SAMPLE = 200
UNIFORM = {"qubits": (2, 3, 4), "lengths": (8, 16, 32), "samples": 1000, "seed": 2028}


def _load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        return json.load(fh)


def _gz_write(path, text):
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding="utf-8", newline="") as fh:
        fh.write(text)


# ---------------- statistics ----------------

def interval(x, conf=0.95):
    """Mean and half-width of the t-interval of the mean."""
    from scipy.stats import t
    x = np.asarray(x, dtype=float)
    n = len(x)
    half = float(t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return float(x.mean()), half


def bootstrap_ratio(before, after, reps=2000, seed=435):
    """Aggregate reduction 1 - sum(after)/sum(before) and its 95% percentile interval."""
    before, after = np.asarray(before, float), np.asarray(after, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(before), size=(reps, len(before)))
    boot = 1 - after[idx].sum(axis=1) / before[idx].sum(axis=1)
    return (float(1 - after.sum() / before.sum()),
            float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))


def sample_summary(before, after):
    """Per-circuit and aggregate reduction of a cost (percent), with 95% intervals."""
    before, after = np.asarray(before, float), np.asarray(after, float)
    gain = (before - after) / before * 100
    mean, half = interval(gain)
    agg, lo, hi = bootstrap_ratio(before, after)
    return {"n": int(len(before)), "mean_gain_pct": round(mean, 3), "ci95_pct": round(half, 3),
            "median_gain_pct": round(float(np.median(gain)), 3),
            "aggregate_gain_pct": round(agg * 100, 3),
            "aggregate_ci95_pct": [round(lo * 100, 3), round(hi * 100, 3)],
            "improved_tied_worse": [int(np.sum(after < before)), int(np.sum(after == before)),
                                    int(np.sum(after > before))]}


# ---------------- part 1: exhaustive ----------------

_RW = None


def _init_rw(paths):
    global _RW
    from superopt.graph_rewrite import GraphRewriter
    from superopt.rewrite_pass import Rewriter, load_rules, rules_objective
    _RW = {}
    for label, path in paths.items():
        rules = [r for r in _load(path) if r["discard"] is None]
        objective = rules_objective(rules)
        table = load_rules(rules)
        del rules
        _RW[f"{label}_window"] = Rewriter(table)
        _RW[f"{label}_graph"] = GraphRewriter(table, objective=objective)


def schedule_ps(circuit, durations):
    """Modeled duration (ps) of an op-tuple circuit: ASAP schedule with the Kingston median
    gate times of ecc_dual.D; an op waits for every qubit and bit it touches (a conditional
    gate for the bit it reads, a measurement for the bit it writes)."""
    free = {}
    end = 0
    for op in circuit:
        name = op[0]
        if name == "measure":
            res = (("q", op[1]), ("c", op[2]))
        elif name in ("if_x", "if_z"):
            res = (("c", op[1]), ("q", op[2]))
        elif name == "copy":
            res = (("c", op[1]), ("c", op[2]))
        elif name == "cx":
            res = (("q", op[1]), ("q", op[2]))
        else:
            res = (("q", op[1]),)
        t = max(free.get(r, 0) for r in res) + durations[name]
        for r in res:
            free[r] = t
        end = max(end, t)
    return end


def duration_stats(size, d0, dafter, mask):
    """Scheduled-duration reduction over the circuits selected by mask, each counted size times;
    the per-circuit mean is over circuits of nonzero duration (S and T alone take 0 ps)."""
    W = size[mask].astype(float)
    pos = d0[mask] > 0
    out = {"circuits_with_nonzero_duration": int(W[pos].sum())}
    for name, da in dafter.items():
        a, b = d0[mask].astype(float), da[mask].astype(float)
        gain = np.where(pos, (a - b) / np.where(pos, a, 1), 0.0)
        out[name] = {"mean_gain_pct": round(100 * float((W[pos] * gain[pos]).sum() / W[pos].sum()), 3),
                     "aggregate_gain_pct": round(100 * (1 - (W * b).sum() / (W * a).sum()), 3),
                     "shorter_same_longer_pct": [round(100 * float(W[b < a].sum() / W.sum()), 3),
                                                 round(100 * float(W[b == a].sum() / W.sum()), 3),
                                                 round(100 * float(W[b > a].sum() / W.sum()), 3)]}
    return out


def _rw_job(chunk):
    from superopt.rewrite_pass import _item_from_op
    out = {}
    for name, rw in _RW.items():
        res = []
        for circ in chunk:
            items = [_item_from_op(op) for op in circ]
            rw.rewrite_items(items, allow_discard=False)
            res.append(tuple(tuple(it.op) for it in items if it.op is not None))
        out[name] = res
    return out


def _prove_job(pairs):
    from superopt import kraus
    return [kraus.equivalent(a, b) for a, b in pairs]


def _rows(u, L, local):
    return np.stack([(local // u.n_ops ** (L - 1 - j)) % u.n_ops for j in range(L)], axis=1)


def orbit_data(u, g):
    """For circuits g (global indices): global index of the canonical member of each
    one's relabeling orbit, and the orbit's size."""
    a = u.alpha
    canon = np.empty(len(g), dtype=np.int64)
    size = np.empty(len(g), dtype=np.int64)
    for L in np.unique(u.length[g]):
        sel = np.flatnonzero(u.length[g] == L)
        rows = _rows(u, int(L), u.local[g[sel]])
        keys = np.stack([a.keys(a.table[k][rows]) for k in range(len(a.relabels))])
        keys.sort(axis=0)
        canon[sel] = u.offsets[int(L)] + keys[0]          # the key of a row is its local index
        size[sel] = 1 + (np.diff(keys, axis=0) != 0).sum(axis=0)
    return canon, size


def _pool_map(pool, fn, items, chunk):
    out = []
    for r in pool.imap(fn, [items[i:i + chunk] for i in range(0, len(items), chunk)]):
        out.append(r)
    return out


def exhaustive_stats(size, w0, wopt, after, t0, tafter, mask):
    """Population statistics over the circuits selected by mask, each counted size times."""
    W = size[mask].astype(float)
    N = W.sum()

    def mean(x):
        return float((W * x[mask]).sum() / N)

    red = wopt < w0
    W_red = (W * red[mask]).sum()
    out = {"circuits": int(N), "reducible_pct": round(100 * mean(red), 3),
           "optimum": {"mean_gain_pct": round(100 * mean((w0 - wopt) / w0), 3),
                       "aggregate_gain_pct": round(100 * (1 - (W * wopt[mask]).sum() / (W * w0[mask]).sum()), 3),
                       "mean_gain_among_reducible_pct": round(
                           100 * float((W * ((w0 - wopt) / w0)[mask]).sum() / W_red), 3) if W_red else 0.0}}
    tw = (W * t0[mask]).sum()
    out["with_t_pct"] = round(100 * mean(t0 > 0), 3)
    for name, wa in after.items():
        ta = tafter[name]
        gain = (w0 - wa) / w0
        opt_gain = (W * (w0 - wopt)[mask]).sum()
        out[name] = {
            "reaches_optimum_pct": round(100 * mean(wa <= wopt), 3),      # at or below the 4-op optimum
            "reaches_optimum_among_reducible_pct": round(
                100 * float((W * ((wa <= wopt) & red)[mask]).sum() / W_red), 3) if W_red else 100.0,
            "below_4_op_optimum": int((W * (wa < wopt)[mask]).sum()),
            "improved_pct": round(100 * mean(wa < w0), 3),
            "mean_gain_pct": round(100 * mean(gain), 3),
            "aggregate_gain_pct": round(100 * (1 - (W * wa[mask]).sum() / (W * w0[mask]).sum()), 3),
            "share_of_optimal_gain_pct": round(100 * float((W * (w0 - wa)[mask]).sum() / opt_gain), 3)
            if opt_gain else 100.0,
            "t_count_reduction_pct": round(100 * (1 - (W * ta[mask]).sum() / tw), 3) if tw else 0.0}
    return out


def part_exhaustive(args):
    from superopt.complete import Universe
    from superopt.ecc_dual import D, W
    from superopt.modular import ModularPartition
    from superopt.space import Space

    t_all = time.time()
    report = {"space": "n qubits, 2 classical bits, Clifford+T alphabet, every circuit of 1 to 4 operations",
              "cost": "integer error weight (ecc_dual.W: Kingston median error rates x 10^4)",
              "optimum": "cheapest equivalent circuit of at most 4 operations (modular classes, optima proved "
                         "with kraus.py)",
              "optimizer": "rule pass alone, plain rules (rewrite_items, allow_discard=False)",
              "tables": {"3q": "complete 3-qubit Clifford+T ECC-W", "4q": "complete 4-qubit Clifford+T ECC-W"},
              "spaces": []}
    for n in args.qubits:
        t0 = time.time()
        sp = Space(n, 2, "clifford+t")
        part = ModularPartition(sp, 4, log=lambda *a: None)
        u = Universe(part, D, W)
        best = u.optimum(u.cls, "weight")
        canonical = u.canonical(None)
        g = np.flatnonzero(canonical & (u.length >= 1))
        _, size = orbit_data(u, g)
        for L in range(1, 5):
            assert size[u.length[g] == L].sum() == u.n_ops ** L, "orbit sizes do not add up"
        circuits = [u.decode(x) for x in g]
        w0 = u.w[g].astype(np.int64)
        wopt = u.w[best[g]].astype(np.int64)
        red = np.flatnonzero(wopt < w0)
        print(f"n={n}: {u.n:,} circuits, {part.n_classes:,} classes, {len(g):,} orbits, "
              f"{len(red):,} reducible orbits ({time.time() - t0:.0f}s)", flush=True)
        opw = {tuple(op): int(u.w[u.offsets[1] + i]) for i, op in enumerate(u.ops)}
        paths = {"3q": TABLE3, "3qK": TABLE3K} if n < 4 else {"3q": TABLE3, "4q": TABLE4, "3qK": TABLE3K}
        weight_pipes = [p for p in (f"{t}_{m}" for t in paths for m in ("window", "graph")) if "K" not in p]
        with get_context("spawn").Pool(args.workers) as pool:
            pairs = [(circuits[i], u.decode(best[g[i]])) for i in red]
            proved = sum(_pool_map(pool, _prove_job, pairs, 2000), [])
        assert all(proved), "a fingerprint class was not a true class"
        with get_context("spawn").Pool(args.workers, initializer=_init_rw, initargs=(paths,)) as pool:
            parts = _pool_map(pool, _rw_job, circuits, 2000)
            outs = {name: sum((p[name] for p in parts), []) for name in parts[0]}
            # labels must not matter: rerun a random sample of non-canonical circuits
            rng = np.random.default_rng(435 + n)
            others = np.flatnonzero((u.length >= 2) & ~canonical)
            sample = np.sort(rng.choice(others, size=min(args.label_sample, len(others)), replace=False))
            canon_of, _ = orbit_data(u, sample)
            sparts = _pool_map(pool, _rw_job, [u.decode(x) for x in sample], 2000)
            sample_out = {name: sum((p[name] for p in sparts), []) for name in sparts[0]}
        pos = np.full(u.n, -1, dtype=np.int64)
        pos[g] = np.arange(len(g))
        after, tafter, dafter, checks = {}, {}, {}, {}
        tcount = u.tcount[g].astype(np.int64)
        d0 = np.array([schedule_ps(c, D) for c in circuits], dtype=np.int64)
        serial = {tuple(op): int(u.d[u.offsets[1] + i]) for i, op in enumerate(u.ops)}
        prove_pairs = []
        for name, res in outs.items():
            wa = np.array([sum(opw[op] for op in c) for c in res], dtype=np.int64)
            if name in weight_pipes:
                assert np.all(wa <= w0), f"{name}: a rewrite raised the cost"
            else:       # duration-first table: the serial duration never rises
                sd = np.array([sum(serial[op] for op in c) for c in res], dtype=np.int64)
                assert np.all(sd <= u.d[g]), f"{name}: a rewrite raised the cost"
            after[name] = wa
            dafter[name] = np.array([schedule_ps(c, D) for c in res], dtype=np.int64)
            tafter[name] = np.array([sum(op[0] in ("t", "tdg") for op in c) for c in res], dtype=np.int64)
            changed = [i for i, c in enumerate(res) if c != circuits[i]]
            short = [i for i in changed if len(res[i]) <= 4]
            same_class = all(u.cls[u.global_index(res[i])] == u.cls[g[i]] for i in short)
            assert same_class, f"{name}: an output left its input's class"
            long_ = [i for i in changed if len(res[i]) > 4]
            pick = list(rng.choice(changed, size=min(2000, len(changed)), replace=False)) if changed else []
            prove = sorted(set(long_) | set(int(i) for i in pick))
            prove_pairs += [(circuits[i], res[i]) for i in prove]
            checks[name] = {"changed": len(changed), "class_checked": len(short), "longer_than_4": len(long_),
                            "kraus_proved": len(prove)}
        # label independence
        mismatch = {}
        for name in outs:
            ws = np.array([sum(opw[op] for op in c) for c in sample_out[name]], dtype=np.int64)
            ds = np.array([schedule_ps(c, D) for c in sample_out[name]], dtype=np.int64)
            mismatch[name] = int(np.sum((ws != after[name][pos[canon_of]]) |
                                        (ds != dafter[name][pos[canon_of]])))
        with get_context("spawn").Pool(args.workers) as pool:
            proved = sum(_pool_map(pool, _prove_job, prove_pairs, 500), [])
        assert all(proved), "an output is not equal to its input"
        lengths = u.length[g]
        allq = (u.mask[g].astype(np.int64) & ((1 << n) - 1)) == (1 << n) - 1
        rows = {}
        wsel = {p: after[p] for p in weight_pipes}
        masks = {f"L={L}": lengths == L for L in range(1, 5)}
        masks.update({f"L={L}, all {n} qubits": (lengths == L) & allq for L in range(1, 5)})
        masks["L<=4"] = lengths >= 1
        masks[f"L<=4, all {n} qubits"] = (lengths >= 1) & allq
        for key, mask in masks.items():
            if not np.any(mask):        # e.g. one operation cannot touch 3 qubits
                continue
            rows[key] = exhaustive_stats(size, w0, wopt, wsel, tcount, tafter, mask)
            rows[key]["scheduled_duration"] = duration_stats(size, d0, dafter, mask)
        entry = {"qubits": n, "ops": u.n_ops, "circuits": int(u.n - 1), "classes": int(part.n_classes),
                 "orbits": int(len(g)), "reducible_orbits": int(len(red)), "optima_proved": int(len(red)),
                 "output_checks": checks, "label_sample": int(len(sample)), "label_mismatches": mismatch,
                 "rows": rows, "seconds": round(time.time() - t0, 1)}
        report["spaces"].append(entry)
        print(json.dumps({k: v for k, v in entry.items() if k != "rows"}), flush=True)
        for key in (f"L<=4", f"L<=4, all {n} qubits"):
            r = rows[key]
            print(f"  {key}: reducible {r['reducible_pct']}%, optimum mean gain {r['optimum']['mean_gain_pct']}%, "
                  + ", ".join(f"{p}: {r[p]['mean_gain_pct']}% (optimum on {r[p]['reaches_optimum_pct']}%)"
                              for p in weight_pipes) + "; duration: "
                  + ", ".join(f"{p}: {r['scheduled_duration'][p]['mean_gain_pct']}%" for p in outs), flush=True)
        del u, part, sp
    report["seconds"] = round(time.time() - t_all, 1)
    with open(os.path.join(RESULTS, "population_exhaustive.json"), "w") as fh:
        json.dump(report, fh, indent=1)


# ---------------- parts 2 and 3: sampled pools ----------------

PIPELINES = {   # label: (table, matcher)
    "ecc_w_published": ("ecc_w_published", "window"),
    "ecc_w_complete_t": ("ecc_w_complete_t", "window"),
    "ecc_w_complete_t_graph": ("ecc_w_complete_t", "graph"),
    "ecc_ft_complete_t_graph": ("ecc_ft_complete_t", "graph"),
}
UNIFORM_PIPELINES = ("ecc_w_complete_t", "ecc_w_complete_t_graph")

_PASSES = None


def _init_passes(labels):
    global _PASSES
    from large_circuits import TABLES
    from superopt.rewrite_pass import DynamicRulesPass, load_rules, rules_objective
    _PASSES = {}
    loaded = {}
    for label in labels:
        name, matcher = PIPELINES[label]
        if name not in loaded:
            rules = _load(TABLES[name])
            loaded[name] = (load_rules(rules), rules_objective(rules))
            del rules
        table, objective = loaded[name]
        _PASSES[label] = DynamicRulesPass(table, matcher=matcher, objective=objective)


def _run_passes(base, n, m):
    """Every pipeline on circuit base; each output's rewrite record is replayed."""
    from qiskit.transpiler import PassManager
    from large_circuits import _metrics
    from superopt.certify import Checker
    from superopt.reverify import check_windows
    rows, outs = {}, {}
    for label, rp in _PASSES.items():
        pm = PassManager([rp])
        t = time.perf_counter()
        out = pm.run(base.copy())
        ms = (time.perf_counter() - t) * 1000
        log = pm.property_set["dynamic_rules_log"] or []
        if not check_windows(log):
            raise AssertionError(f"{label}: a window failed exact re-verification")
        Checker().check(pm.property_set["dynamic_rules_certificate"])      # raises unless proved
        rows[label] = {"pass_ms": round(ms, 1), "rewrites": len(log), "certified": True, **_metrics(out)}
        outs[label] = out
    return rows, outs


def _random_job(args):
    n, seed, device = args
    from qiskit import transpile
    from benchmarks import random_dynamic
    from large_circuits import CLIFFORD_T, _metrics
    circ = random_dynamic(n, 6 * n, seed, m=2)
    pre = transpile(circ, basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=0)
    rows, outs = _run_passes(pre, n, circ.num_clbits)
    rows = {"matched": {"pass_ms": 0.0, "rewrites": 0, "certified": True, **_metrics(pre)}, **rows}
    if device:
        import hardware as hw
        outs["matched"] = pre
        for label, qc in outs.items():
            rows[label]["device_duration_ns"] = round(hw.duration(hw.to_device(qc)) * 1e9, 1)
    return [{"qubits": n, "seed": seed, "pipeline": k, **v} for k, v in rows.items()]


def _uniform_job(args):
    n, L, i, circuit = args
    from large_circuits import _metrics
    from superopt.qiskit_io import to_qiskit
    qc = to_qiskit(circuit, n, 2)
    rows, _ = _run_passes(qc, n, 2)
    rows = {"as_written": {"pass_ms": 0.0, "rewrites": 0, "certified": True, **_metrics(qc)}, **rows}
    return [{"qubits": n, "length": L, "sample": i, "pipeline": k, **v} for k, v in rows.items()]


def _summarize(rows, group_keys, base_label):
    """Per group: every pipeline against the base row of the same circuit."""
    by = {}
    for r in rows:
        key = tuple(r[k] for k in group_keys)
        cid = r["seed"] if "seed" in r else r["sample"]
        by.setdefault(key, {}).setdefault(r["pipeline"], {})[cid] = r
    out = []
    for key in sorted(by):
        pipes = by[key]
        ids = sorted(pipes[base_label])
        entry = dict(zip(group_keys, key))
        entry["circuits"] = len(ids)
        base = pipes[base_label]
        entry["base_mean_weight"] = round(float(np.mean([base[i]["weighted"] for i in ids])), 4)
        entry["base_t_count"] = int(sum(base[i]["t_count"] for i in ids))
        for label, rs in pipes.items():
            if label == base_label:
                continue
            assert sorted(rs) == ids and all(rs[i]["certified"] for i in ids)
            e = sample_summary([base[i]["weighted"] for i in ids], [rs[i]["weighted"] for i in ids])
            e["t_count"] = int(sum(rs[i]["t_count"] for i in ids))
            e["mean_pass_ms"] = round(float(np.mean([rs[i]["pass_ms"] for i in ids])), 1)
            dev = [i for i in ids if "device_duration_ns" in base[i]]
            if dev:
                e["device_duration"] = sample_summary([base[i]["device_duration_ns"] for i in dev],
                                                      [rs[i]["device_duration_ns"] for i in dev])
            entry[label] = e
        if "ecc_w_complete_t" in pipes and "ecc_w_complete_t_graph" in pipes:
            w = np.array([pipes["ecc_w_complete_t"][i]["weighted"] for i in ids])
            gph = np.array([pipes["ecc_w_complete_t_graph"][i]["weighted"] for i in ids])
            b = np.array([base[i]["weighted"] for i in ids])
            mean, half = interval((w - gph) / b * 100)
            entry["graph_minus_window_gain_pct"] = {"mean": round(mean, 3), "ci95": round(half, 3),
                                                    "graph_better_same_worse": [int(np.sum(gph < w)),
                                                                                int(np.sum(gph == w)),
                                                                                int(np.sum(gph > w))]}
        out.append(entry)
    return out


def _write_rows(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=keys)
    wr.writeheader()
    wr.writerows(rows)
    _gz_write(path, buf.getvalue())


def part_random(args):
    t0 = time.time()
    jobs = [(n, SEED0 + i, n in DEVICE_QUBITS and i < DEVICE_SAMPLE)
            for n in sorted(POOL, reverse=True) for i in range(POOL[n])]
    rows = []
    with get_context("spawn").Pool(args.workers, initializer=_init_passes, initargs=(list(PIPELINES),)) as pool:
        for k, r in enumerate(pool.imap_unordered(_random_job, jobs, chunksize=4)):
            rows += r
            if (k + 1) % 500 == 0:
                print(f"  {k + 1:,}/{len(jobs):,} circuits ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["qubits"], r["seed"], r["pipeline"]))
    _write_rows(rows, os.path.join(RESULTS, "population_random.csv.gz"))
    summary = {"pool": "benchmarks.random_dynamic(n, 6n, seed, m=2), seeds 5000 + i",
               "baseline": "Qiskit O3 onto Clifford+T (matched logical circuit)",
               "cost": "error weight: sum of Kingston median error rates (rules.WEIGHTS, %)",
               "interval": "95%: t-interval of the mean per-circuit gain; percentile bootstrap (2000) of the "
                           "aggregate gain",
               "device": f"Kingston mapping and modeled ASAP duration, first {DEVICE_SAMPLE} circuits at "
                         f"n in {list(DEVICE_QUBITS)}",
               "all_outputs_certified": all(r["certified"] for r in rows),
               "by_qubits": _summarize(rows, ("qubits",), "matched"), "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(RESULTS, "population_random.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    for e in summary["by_qubits"]:
        print(f"n={e['qubits']:3d} N={e['circuits']}: " + ", ".join(
            f"{p}: {e[p]['mean_gain_pct']}±{e[p]['ci95_pct']}%" for p in PIPELINES), flush=True)
    print(f"done in {time.time() - t0:.0f}s")


def part_uniform(args):
    from superopt.space import Space
    t0 = time.time()
    rng = np.random.default_rng(UNIFORM["seed"])
    jobs = []
    for n in UNIFORM["qubits"]:
        ops = Space(n, 2, "clifford+t").ops
        for L in UNIFORM["lengths"]:
            for i in range(UNIFORM["samples"]):
                jobs.append((n, L, i, tuple(tuple(ops[j]) for j in rng.integers(0, len(ops), size=L))))
    rows = []
    with get_context("spawn").Pool(args.workers, initializer=_init_passes, initargs=(UNIFORM_PIPELINES,)) as pool:
        for r in pool.imap_unordered(_uniform_job, jobs, chunksize=20):
            rows += r
    rows.sort(key=lambda r: (r["qubits"], r["length"], r["sample"], r["pipeline"]))
    _write_rows(rows, os.path.join(RESULTS, "population_uniform.csv.gz"))
    summary = {"pool": "uniform random sequences of L operations from the n-qubit, 2-bit Clifford+T alphabet "
                       f"(seed {UNIFORM['seed']})",
               "baseline": "the circuit as written",
               "all_outputs_certified": all(r["certified"] for r in rows),
               "by_size": _summarize(rows, ("qubits", "length"), "as_written"),
               "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(RESULTS, "population_uniform.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    for e in summary["by_size"]:
        print(f"n={e['qubits']} L={e['length']}: " + ", ".join(
            f"{p}: {e[p]['mean_gain_pct']}±{e[p]['ci95_pct']}%" for p in UNIFORM_PIPELINES), flush=True)
    print(f"done in {time.time() - t0:.0f}s")


# ---------------- part 4: duration only, every size up to 156 qubits ----------------

TIME_POOL = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 156)
TIME_PER_SIZE = 1000
TIME_SEED0 = 7000          # a fresh pool, apart from the seeds of part "random"
TIME_PIPELINES = {   # label: (table, width of its alphabet, matcher)
    "ecc_k_published": ("published", 3, "window"),
    "ecc_k_complete_t_4q_graph": ("old4", 4, "graph"),
    "ecc_k5_complete_t_4q_graph": ("new4", 4, "graph"),
}


def _time_tables():
    import five_ops as F
    return {"published": os.path.join(ROOT, "experiments", "rules", "copy_aware", "ecc_kingston_rules.json"),
            "old4": F.packed(F.OLD_TABLE[4], 4), "new4": F.packed(F.NEW_TABLE[4], 4)}


def _init_time(paths):
    global _PASSES
    from superopt.packed_table import PackedTable
    from superopt.rewrite_pass import DynamicRulesPass, load_rules, rules_objective
    _PASSES = {}
    for label, (name, nq, matcher) in TIME_PIPELINES.items():
        path = paths[name]
        if path.endswith(".npz"):
            table, objective = PackedTable.from_file(path, nq), "duration"
        else:
            rules = _load(path)
            table, objective = load_rules(rules), rules_objective(rules)
        _PASSES[label] = DynamicRulesPass(table, matcher=matcher, objective=objective)


def _time_job(args):
    n, seed = args
    import hardware as hw
    from qiskit import transpile
    from benchmarks import random_dynamic
    from large_circuits import CLIFFORD_T
    circ = random_dynamic(n, 6 * n, seed, m=2)
    t = time.perf_counter()
    pre = transpile(circ, basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=0)
    o3_ms = (time.perf_counter() - t) * 1000
    rows, outs = _run_passes(pre, n, circ.num_clbits)
    outs = {"matched": pre, **outs}
    out = []
    for label, qc in outs.items():
        r = rows.get(label, {"pass_ms": round(o3_ms, 1), "rewrites": 0, "certified": True})
        out.append({"qubits": n, "seed": seed, "pipeline": label, "pass_ms": r["pass_ms"],
                    "rewrites": r["rewrites"], "certified": r["certified"], "ops": qc.size(),
                    "device_duration_ns": round(hw.duration(hw.to_device(qc)) * 1e9, 1)})
    return out


def part_time(args):
    t0 = time.time()
    paths = _time_tables()
    jobs = [(n, TIME_SEED0 + i) for n in sorted(TIME_POOL, reverse=True) for i in range(TIME_PER_SIZE)]
    rows = []
    with get_context("spawn").Pool(args.workers, initializer=_init_time, initargs=(paths,)) as pool:
        for k, r in enumerate(pool.imap_unordered(_time_job, jobs, chunksize=2)):
            rows += r
            if (k + 1) % 500 == 0:
                print(f"  {k + 1:,}/{len(jobs):,} circuits ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["qubits"], r["seed"], r["pipeline"]))
    _write_rows(rows, os.path.join(RESULTS, "population_time.csv.gz"))
    by = {}
    for r in rows:
        by.setdefault(r["qubits"], {}).setdefault(r["pipeline"], {})[r["seed"]] = r
    out = []
    for n in sorted(by):
        pipes = by[n]
        ids = sorted(pipes["matched"])
        base = [pipes["matched"][i]["device_duration_ns"] for i in ids]
        e = {"qubits": n, "circuits": len(ids), "base_mean_duration_us": round(float(np.mean(base)) / 1000, 3)}
        for label in TIME_PIPELINES:
            rs = pipes[label]
            assert sorted(rs) == ids and all(rs[i]["certified"] for i in ids)
            e[label] = sample_summary(base, [rs[i]["device_duration_ns"] for i in ids])
            e[label]["mean_pass_ms"] = round(float(np.mean([rs[i]["pass_ms"] for i in ids])), 1)
        old = np.array([pipes["ecc_k_complete_t_4q_graph"][i]["device_duration_ns"] for i in ids])
        new = np.array([pipes["ecc_k5_complete_t_4q_graph"][i]["device_duration_ns"] for i in ids])
        mean, half = interval((old - new) / np.array(base) * 100)
        e["five_minus_four_gain_pct"] = {"mean": round(mean, 3), "ci95": round(half, 3),
                                         "five_shorter_same_longer": [int(np.sum(new < old)), int(np.sum(new == old)),
                                                                      int(np.sum(new > old))]}
        out.append(e)
    summary = {"pool": f"benchmarks.random_dynamic(n, 6n, seed, m=2), seeds {TIME_SEED0} + i, "
                       f"{TIME_PER_SIZE} circuits at each n",
               "baseline": "Qiskit O3 onto Clifford+T (matched logical circuit)",
               "metric": "modeled Kingston duration after mapping (hardware.to_device: Qiskit O3 onto Kingston, "
                         "best of transpiler seeds 0-2), for every circuit",
               "pipelines": {"ecc_k_published": "published ECC-K table, window matcher",
                             "ecc_k_complete_t_4q_graph": "complete 4-qubit Clifford+T ECC-K table (<= 4 ops), "
                                                          "graph matcher",
                             "ecc_k5_complete_t_4q_graph": "the same plus every minimal 5-operation rule, "
                                                           "graph matcher"},
               "interval": "95%: t-interval of the mean per-circuit gain; percentile bootstrap (2000) of the "
                           "aggregate gain",
               "checks": "every rewrite window re-verified exactly and every output's rewrite record replayed "
                         "by certify.py",
               "all_outputs_certified": all(r["certified"] for r in rows),
               "by_qubits": out, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(RESULTS, "population_time.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    for e in out:
        print(f"n={e['qubits']:3d} N={e['circuits']}: " + ", ".join(
            f"{p}: {e[p]['mean_gain_pct']}+-{e[p]['ci95_pct']}%" for p in TIME_PIPELINES), flush=True)
    print(f"done in {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["exhaustive", "random", "uniform", "time"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--qubits", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--label-sample", type=int, default=20000)
    args = ap.parse_args()
    import hardware
    hardware.share_threads(args.workers)      # Qiskit's threads split between the workers
    {"exhaustive": part_exhaustive, "random": part_random, "uniform": part_uniform,
     "time": part_time}[args.part](args)


if __name__ == "__main__":
    main()
