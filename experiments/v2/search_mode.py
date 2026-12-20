"""The search mode (superopt/search_rewrite.py) against the greedy 5-operation matcher.

Both use the same table: the complete 4-qubit Clifford+T ECC-K table with every minimal
5-operation rule (five_ops.py). The greedy matcher (graph_rewrite.GraphRewriter) applies
the rewrite that most lowers the serial duration, root by root; the search mode is a beam
search over window replacements on the modeled Kingston schedule; search_alt also moves to
alternative equal pieces (alternatives.py, which must be run first). Reported: the modeled
Kingston duration after mapping (hardware.to_device: Qiskit O3 onto Kingston, best of
transpiler seeds 0-2, the measure of every other experiment here) and the optimizer's run
time (the rule pass alone; mapping is the same final step for every pipeline and timed
separately). Durations only, no noise.

Checks on every output: every rewrite window is re-proved exactly (reverify.check_windows),
the rewrite record is replayed by certify.Checker, and for the 100 benchmarks the mapped
output's distribution equals the ideal one (atol 1e-9).

Parts
  --part tune         the defaults' choice: settings on random circuits whose seeds are
                      apart from every evaluation (9000 + i), modeled logical schedule only
  --part tune_alt     the same for how alternative pieces are allowed (search_alt's setting)
  --part benchmarks   the 100 benchmarks (rerun_100.py's suite and preprocessing)
  --part random       random_dynamic(n, 6n, seed, m=2), seeds 7000 + i, i < --per-size,
                      n in population.TIME_POOL (2 to 156 qubits): the circuits of
                      population.py --part time

    python experiments/v2/search_mode.py --part benchmarks --workers 12
    python experiments/v2/search_mode.py --part random --per-size 100 --workers 12
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
RESULTS = os.path.join(HERE, "results")
CKPT = os.path.join(ROOT, "experiments", "checkpoints", "v2")

PIPELINES = {   # label: (matcher, search options)
    "greedy5": ("graph", None),
    "search": ("search", None),
    "search_no_beam": ("search", {"beam": 1, "local_beam": 1, "children": 1}),
    # moves also to alternative equal pieces (experiments/v2/alternatives.py), taken only when they
    # shorten the local part; one candidate (the setting chosen by --part tune_alt)
    "search_alt": ("search", {"alternatives": os.path.join(CKPT, "alternatives_clifford_t_4q.npz"),
                              "alt_strict": True, "beam": 1, "local_beam": 1, "children": 1}),
}
TUNE = {"w4_r3": {"window": 4, "reopen": 3}, "w4_r5": {"window": 4, "reopen": 5},
        "w8_r5": {"window": 8, "reopen": 5},
        "w8_r5_no_beam": {"window": 8, "reopen": 5, "beam": 1, "local_beam": 1, "children": 1},
        "w8_r5_beam2": {"window": 8, "reopen": 5, "beam": 2, "local_beam": 2, "children": 2},
        "w8_r5_beam8": {"window": 8, "reopen": 5, "beam": 8}}
TUNE_SIZES, TUNE_PER_SIZE, TUNE_SEED0 = (3, 5, 8, 16, 32, 64, 128), 6, 9000
ALT_FILE = os.path.join(CKPT, "alternatives_clifford_t_4q.npz")
TUNE_ALT = {"search": {}, "alt": {"alternatives": ALT_FILE},
            "alt_strict": {"alternatives": ALT_FILE, "alt_strict": True},
            "alt_depth4": {"alternatives": ALT_FILE, "max_depth": 4},
            "alt_strict_no_beam": {"alternatives": ALT_FILE, "alt_strict": True, "beam": 1, "local_beam": 1,
                                   "children": 1}}
TUNE_ALT_SIZES, TUNE_ALT_PER_SIZE = (3, 8, 16, 32, 64), 4

_PASSES = None
_TABLE = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _table_path():
    import five_ops as F
    return F.packed(F.NEW_TABLE[4], 4)


def _init(path, pipelines):
    global _PASSES, _TABLE
    from superopt.packed_table import PackedTable
    from superopt.rewrite_pass import DynamicRulesPass
    from superopt.search_rewrite import Alternatives
    _TABLE = PackedTable.from_file(path, 4)
    alts = {}                                    # load each alternatives file once per worker
    _PASSES = {}
    for label, (matcher, opts) in pipelines.items():
        if opts and isinstance(opts.get("alternatives"), str):
            f = opts["alternatives"]
            if f not in alts:
                alts[f] = Alternatives(f)
            opts = dict(opts, alternatives=alts[f])
        _PASSES[label] = (matcher, opts)


def _make(label):
    from superopt.rewrite_pass import DynamicRulesPass
    matcher, opts = _PASSES[label]
    return DynamicRulesPass(_TABLE, matcher=matcher, objective="duration", search_options=opts)


def _logical(qc):
    from superopt.rewrite_pass import _GATES, T_GATES, _to_item
    from superopt.search_rewrite import schedule
    from superopt.ecc_dual import D
    its = [_to_item(i, qc, _GATES | T_GATES) for i in qc.data]
    return schedule(its)[0], sum(D[i.op[0]] for i in its if i.op is not None)


def _run_pipelines(pre, ideal=None, device=True):
    """Every pipeline on pre: pass time, checks, logical schedule, mapped duration."""
    import hardware as hw
    from qiskit.transpiler import PassManager
    from superopt.certify import Checker
    from superopt.reverify import check_windows
    out = {}
    t = time.perf_counter()
    mapped = hw.to_device(pre) if device else None
    map_ms = (time.perf_counter() - t) * 1000
    sched, serial = _logical(pre)
    out["matched"] = {"pass_ms": 0.0, "map_ms": round(map_ms, 1), "rewrites": 0, "replay_rejected": 0,
                      "ops": pre.size(),
                      "logical_ps": sched, "serial_ps": serial,
                      "device_ns": round(hw.duration(mapped) * 1e9, 1) if device else None,
                      "certified": True, "output_match": _match(mapped, ideal)}
    for label in _PASSES:
        rp = _make(label)
        pm = PassManager([rp])
        t = time.perf_counter()
        res = pm.run(pre.copy())
        ms = (time.perf_counter() - t) * 1000
        rlog = pm.property_set["dynamic_rules_log"] or []
        if not check_windows(rlog):
            raise AssertionError(f"{label}: a rewrite window failed exact re-verification")
        Checker().check(pm.property_set["dynamic_rules_certificate"])     # raises unless proved
        t = time.perf_counter()
        mapped = hw.to_device(res) if device else None
        map_ms = (time.perf_counter() - t) * 1000
        sched, serial = _logical(res)
        ok = _match(mapped, ideal)
        if ok is False:
            raise AssertionError(f"{label}: output distribution changed")
        out[label] = {"pass_ms": round(ms, 1), "map_ms": round(map_ms, 1), "rewrites": len(rlog),
                      "replay_rejected": getattr(rp.rewriter, "stats", {}).get("replay_rejected", 0),
                      "ops": res.size(), "logical_ps": sched, "serial_ps": serial,
                      "device_ns": round(hw.duration(mapped) * 1e9, 1) if device else None,
                      "certified": True, "output_match": ok}
    return out


def _match(mapped, ideal):
    if ideal is None or mapped is None:
        return None
    import run_extended_100 as r
    return r.distribution(mapped, None, ideal)


# ---------- benchmarks ----------

def _bench_job(index):
    import run_ecc_kingston as e
    name, original = e.suite_extended()[index]
    n, m = original.num_qubits, original.num_clbits
    ideal = e.output_distribution(original, n, m)
    pre = e.transpile(original, basis_gates=e.CLIFFORD_T, optimization_level=3, seed_transpiler=0)
    res = _run_pipelines(pre, ideal)
    return index, [{"benchmark": name, "qubits": n, "pipeline": k, **v} for k, v in res.items()]


def _compare(rows_by, labels, base="matched"):
    """Duration reduction vs the matched O3 circuit, and search vs greedy."""
    from population import interval, sample_summary
    out = {}
    keys = sorted(rows_by)
    b = np.array([rows_by[k][base]["device_ns"] for k in keys])
    for label in labels:
        d = np.array([rows_by[k][label]["device_ns"] for k in keys])
        ms = np.array([rows_by[k][label]["pass_ms"] for k in keys])
        lg = np.array([rows_by[k][label]["logical_ps"] for k in keys], float)
        lb = np.array([rows_by[k][base]["logical_ps"] for k in keys], float)
        s = sample_summary(b, d)
        s["mean_pass_ms"] = round(float(ms.mean()), 1)
        s["median_pass_ms"] = round(float(np.median(ms)), 1)
        s["max_pass_ms"] = round(float(ms.max()), 1)
        pos = lb > 0
        s["logical_mean_gain_pct"] = round(float(np.mean((lb[pos] - lg[pos]) / lb[pos] * 100)), 3)
        out[label] = s
    g = np.array([rows_by[k]["greedy5"]["device_ns"] for k in keys])
    vs = {}
    for label in labels:
        if label == "greedy5":
            continue
        d = np.array([rows_by[k][label]["device_ns"] for k in keys])
        mean, half = interval((g - d) / b * 100)
        vs[f"{label} vs greedy5"] = {
            "shorter_same_longer": [int(np.sum(d < g - 1e-6)), int(np.sum(abs(d - g) <= 1e-6)),
                                    int(np.sum(d > g + 1e-6))],
            "mean_extra_gain_pct": round(mean, 3), "ci95_pct": round(half, 3),
            "total_duration_ratio": round(float(d.sum() / g.sum()), 4),
            "run_time_ratio": round(float(np.mean([rows_by[k][label]["pass_ms"] for k in keys])
                                          / np.mean([rows_by[k]["greedy5"]["pass_ms"] for k in keys])), 2)}
    if "search_alt" in labels:                   # what the alternative pieces add to the search
        s_ = np.array([rows_by[k]["search"]["device_ns"] for k in keys])
        d = np.array([rows_by[k]["search_alt"]["device_ns"] for k in keys])
        mean, half = interval((s_ - d) / b * 100)
        vs["search_alt vs search"] = {
            "shorter_same_longer": [int(np.sum(d < s_ - 1e-6)), int(np.sum(abs(d - s_) <= 1e-6)),
                                    int(np.sum(d > s_ + 1e-6))],
            "mean_extra_gain_pct": round(mean, 3), "ci95_pct": round(half, 3),
            "total_duration_ratio": round(float(d.sum() / s_.sum()), 4),
            "run_time_ratio": round(float(np.mean([rows_by[k]["search_alt"]["pass_ms"] for k in keys])
                                          / np.mean([rows_by[k]["search"]["pass_ms"] for k in keys])), 2)}
    # best of the two on the device (one extra mapping)
    s_ = np.array([rows_by[k]["search"]["device_ns"] for k in keys])
    best = np.minimum(g, s_)
    vs["best of greedy5 and search on the device"] = sample_summary(b, best)
    return out, vs


def part_benchmarks(args):
    import csv
    t0 = time.time()
    path = _table_path()
    results = {}
    with get_context("spawn").Pool(args.workers, initializer=_init, initargs=(path, PIPELINES)) as pool:
        for i, rows in pool.imap_unordered(_bench_job, range(100)):
            results[i] = rows
            log(f"[{len(results):3}/100] {rows[0]['benchmark']}: "
                + ", ".join(f"{r['pipeline']}={r['device_ns']:.0f}" for r in rows))
    rows = [r for i in sorted(results) for r in results[i]]
    with open(os.path.join(RESULTS, "search_mode_benchmarks.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault(r["benchmark"], {})[r["pipeline"]] = r
    per, vs = _compare(by, list(PIPELINES))
    # the greedy rows must reproduce five_ops.py's run of the same pipeline
    earlier = {}
    with open(os.path.join(RESULTS, "five_ops_benchmarks.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["pipeline"] == "ecc_kingston5_complete_t_4q_graph":
                earlier[r["benchmark"]] = float(r["duration_ns"])
    same = sum(abs(by[k]["greedy5"]["device_ns"] - earlier[k]) < 1e-3 for k in by)
    longer = {lab: [k for k in by if by[k][lab]["device_ns"] > by[k]["matched"]["device_ns"] + 1e-6]
              for lab in PIPELINES}
    summary = {"benchmarks": len(by),
               "table": "complete 4-qubit Clifford+T ECC-K table + every minimal 5-operation rule",
               "metric": "modeled Kingston duration of the mapped circuit (hardware.to_device, best of "
                         "transpiler seeds 0-2), reduction vs the matched O3 circuit; run time of the rule "
                         "pass alone",
               "checks": "every rewrite window re-proved exactly, every record replayed by certify.py, every "
                         "mapped output's distribution equal to the ideal one",
               "all_certified": all(r["certified"] for r in rows),
               "all_outputs_match": all(r["output_match"] for r in rows),
               "greedy5_reproduces_five_ops_run": f"{same} / {len(by)}",
               "pipelines": per, "comparisons": vs,
               "longer_than_o3": longer,
               "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(RESULTS, "search_mode_benchmarks.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    log(json.dumps(summary, indent=1))


# ---------- random circuits ----------

def _random_job(job):
    n, seed = job
    from qiskit import transpile
    from benchmarks import random_dynamic
    from large_circuits import CLIFFORD_T
    circ = random_dynamic(n, 6 * n, seed, m=2)
    pre = transpile(circ, basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=0)
    res = _run_pipelines(pre)
    return [{"qubits": n, "seed": seed, "pipeline": k, **v} for k, v in res.items()]


def part_random(args):
    from population import TIME_POOL, TIME_SEED0, _write_rows, interval
    t0 = time.time()
    path = _table_path()
    ck = os.path.join(CKPT, f"search_mode_random_{args.per_size}_{len(PIPELINES)}pipelines.jsonl")
    done = {}
    if os.path.exists(ck):
        with open(ck) as fh:
            for line in fh:
                r = json.loads(line)
                done.setdefault((r["qubits"], r["seed"]), []).append(r)
    jobs = [(n, TIME_SEED0 + i) for n in sorted(TIME_POOL, reverse=True) for i in range(args.per_size)
            if (n, TIME_SEED0 + i) not in done]
    log(f"{len(done)} circuits from the checkpoint, {len(jobs)} to run")
    os.makedirs(CKPT, exist_ok=True)
    with get_context("spawn").Pool(args.workers, initializer=_init, initargs=(path, PIPELINES)) as pool, \
            open(ck, "a") as fh:
        for k, rows in enumerate(pool.imap_unordered(_random_job, jobs)):
            done[(rows[0]["qubits"], rows[0]["seed"])] = rows
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            if (k + 1) % 50 == 0 or k + 1 == len(jobs):
                log(f"  {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)")
    rows = sorted((r for rs in done.values() for r in rs), key=lambda r: (r["qubits"], r["seed"], r["pipeline"]))
    _write_rows(rows, os.path.join(RESULTS, "search_mode_random.csv.gz"))
    # the greedy rows must reproduce population.py --part time on the same circuits
    import csv
    import gzip
    earlier = {}
    with gzip.open(os.path.join(RESULTS, "population_time.csv.gz"), "rt") as fh:
        for r in csv.DictReader(fh):
            if r["pipeline"] == "ecc_k5_complete_t_4q_graph":
                earlier[(int(r["qubits"]), int(r["seed"]))] = float(r["device_duration_ns"])
    by_n = {}
    for (n, seed), rs in done.items():
        by_n.setdefault(n, {})[seed] = {r["pipeline"]: r for r in rs}
    same = sum(abs(by_n[n][s]["greedy5"]["device_ns"] - earlier[(n, s)]) < 1e-3
               for n in by_n for s in by_n[n] if (n, s) in earlier)
    out = []
    for n in sorted(by_n):
        per, vs = _compare(by_n[n], list(PIPELINES))
        out.append({"qubits": n, "circuits": len(by_n[n]), "pipelines": per, "comparisons": vs})
    allb = {(n, s): v for n in by_n for s, v in by_n[n].items()}
    per, vs = _compare(allb, list(PIPELINES))
    summary = {"pool": f"benchmarks.random_dynamic(n, 6n, seed, m=2), seeds {TIME_SEED0} + i, i < {args.per_size}, "
                       f"n in {list(TIME_POOL)}",
               "metric": "modeled Kingston duration after mapping (hardware.to_device, best of transpiler seeds "
                         "0-2) vs the matched O3 circuit; run time of the rule pass alone",
               "checks": "every rewrite window re-proved exactly and every record replayed by certify.py",
               "all_certified": all(r["certified"] for r in rows),
               "greedy5_reproduces_population_time": f"{same} / {len(allb)}",
               "all_sizes": {"pipelines": per, "comparisons": vs},
               "by_qubits": out, "seconds_this_run": round(time.time() - t0, 1)}
    with open(os.path.join(RESULTS, "search_mode_random.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    for e in out:
        c = e["comparisons"]["search vs greedy5"]
        log(f"n={e['qubits']:3d}: greedy {e['pipelines']['greedy5']['mean_gain_pct']}%, "
            f"search {e['pipelines']['search']['mean_gain_pct']}%, search-greedy {c['mean_extra_gain_pct']}"
            f"+-{c['ci95_pct']} ({c['shorter_same_longer']}), time x{c['run_time_ratio']}")


# ---------- tuning ----------

def _tune_job(job):
    n, seed = job
    from qiskit import transpile
    from benchmarks import random_dynamic
    from large_circuits import CLIFFORD_T
    from qiskit.transpiler import PassManager
    circ = random_dynamic(n, 6 * n, seed, m=2)
    pre = transpile(circ, basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=0)
    d0 = _logical(pre)[0]
    out = {}
    for label in _PASSES:
        rp = _make(label)
        t = time.perf_counter()
        res = PassManager([rp]).run(pre.copy())
        out[label] = (100 * (1 - _logical(res)[0] / d0) if d0 else 0.0, (time.perf_counter() - t) * 1000)
    return n, out


def part_tune(args):
    t0 = time.time()
    pipes = {"greedy5": ("graph", None), **{k: ("search", v) for k, v in TUNE.items()}}
    jobs = [(n, TUNE_SEED0 + i) for n in TUNE_SIZES for i in range(TUNE_PER_SIZE)]
    res = {}
    with get_context("spawn").Pool(args.workers, initializer=_init, initargs=(_table_path(), pipes)) as pool:
        for n, out in pool.imap_unordered(_tune_job, jobs):
            for k, v in out.items():
                res.setdefault(n, {}).setdefault(k, []).append(v)
    table = {n: {k: {"logical_gain_pct": round(float(np.mean([x[0] for x in v])), 2),
                     "pass_ms": round(float(np.mean([x[1] for x in v])), 1)} for k, v in res[n].items()}
             for n in sorted(res)}
    summary = {"pool": f"random_dynamic(n, 6n, seed, m=2), seeds {TUNE_SEED0} + i, i < {TUNE_PER_SIZE}",
               "metric": "modeled logical schedule (search_rewrite.schedule), mean reduction vs the O3 circuit",
               "settings": TUNE, "by_qubits": table, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(RESULTS, "search_mode_tune.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    for n, row in table.items():
        log(n, {k: (v["logical_gain_pct"], v["pass_ms"]) for k, v in row.items()})


def part_tune_alt(args):
    """How moves to alternative equal pieces are allowed: settings on the tuning seeds."""
    t0 = time.time()
    pipes = {k: ("search", v or None) for k, v in TUNE_ALT.items()}
    jobs = [(n, TUNE_SEED0 + i) for n in TUNE_ALT_SIZES for i in range(TUNE_ALT_PER_SIZE)]
    res = {}
    with get_context("spawn").Pool(args.workers, initializer=_init, initargs=(_table_path(), pipes)) as pool:
        for n, out in pool.imap_unordered(_tune_job, jobs):
            for k, v in out.items():
                res.setdefault(n, {}).setdefault(k, []).append(v)
            log(n, {k: v for k, v in out.items()})
    table = {n: {k: {"logical_gain_pct": round(float(np.mean([x[0] for x in v])), 2),
                     "pass_ms": round(float(np.mean([x[1] for x in v])), 1)} for k, v in res[n].items()}
             for n in sorted(res)}
    summary = {"pool": f"random_dynamic(n, 6n, seed, m=2), seeds {TUNE_SEED0} + i, i < {TUNE_ALT_PER_SIZE}",
               "metric": "modeled logical schedule (search_rewrite.schedule), mean reduction vs the O3 circuit",
               "settings": {k: {kk: (os.path.basename(vv) if kk == "alternatives" else vv) for kk, vv in v.items()}
                            for k, v in TUNE_ALT.items()},
               "by_qubits": table, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(RESULTS, "search_mode_tune_alt.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    for n, row in table.items():
        log(n, {k: (v["logical_gain_pct"], v["pass_ms"]) for k, v in row.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["tune", "tune_alt", "benchmarks", "random"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--per-size", type=int, default=100)
    args = ap.parse_args()
    {"tune": part_tune, "tune_alt": part_tune_alt, "benchmarks": part_benchmarks,
     "random": part_random}[args.part](args)


if __name__ == "__main__":
    main()
