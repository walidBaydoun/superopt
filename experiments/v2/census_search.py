"""The search and the search with alternative pieces on the census of every circuit of 1 to 4
operations on 1 to 4 qubits.

The census (population.py --part exhaustive, five_ops.py --part direct) covers all
19,532,620 circuits of 1 to 4 operations on n = 1..4 qubits and 2 classical bits (Clifford+T
alphabet). As there, each relabeling orbit (qubit and bit permutations) is run once, on its
canonical member (991,245 circuits), and counted with its size.

Pipelines (search_mode.PIPELINES, the same table for all three: the complete 4-qubit
Clifford+T ECC-K table with every minimal 5-operation rule): greedy5 (graph matcher), search,
search_alt (search with alternative equal pieces). Each runs on the circuit alone
(rewrite_items, allow_discard=False: every bit is an output), as in the census.

Metric, time only: the census's modeled Kingston duration (population.schedule_ps, ASAP with
the Kingston median gate times; a conditional holds its bit until it ends), and the search's
own schedule (search_rewrite.schedule: a conditional starts T_FF after its bit is ready and
frees the bit), which is what the search lowers.

Checks: every output of at most 5 operations must lie in its input's exact class (the step
table of the 5-operation partition); longer outputs are proved with kraus.py (all of them at
1 and 2 qubits, a --prove-long fraction at 3 and 4). The serial duration never rises for
greedy (its table order); the search's outputs are not required to keep it.

Labels: the orbit shortcut is exact only if relabeling a circuit's qubits and bits gives an
output of the same duration. A random sample of --label-sample non-canonical circuits per
qubit count is rewritten too and compared with its orbit's canonical member.

Load: --workers processes at below-normal priority; the run stops if a worker holds more
than --mem-gb of memory.

    python experiments/v2/census_search.py --qubits 1 2 3 4 --workers 4

Writes results/census_search.json.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from multiprocessing import get_context  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import search_mode as SM  # noqa: E402

RESULTS, CKPT = SM.RESULTS, SM.CKPT
LABELS = ("greedy5", "search", "search_alt")
L5 = 5                                   # the step table covers circuits of up to 5 operations
STEP_TAG = {1: "clifford_t_1q", 2: "clifford_t_2q", 3: "clifford_t", 4: "clifford_t_4q"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


_W = {}


def _init(table_path, step_path, n_qubits):
    try:
        import psutil                                  # leave the machine to its user first
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass
    from superopt.ecc_dual import D
    from superopt.space import Space
    SM._init(table_path, {k: SM.PIPELINES[k] for k in LABELS})
    ops = [tuple(op) for op in Space(n_qubits, 2, "clifford+t").ops]
    off = [0]
    for k in range(L5 + 1):
        off.append(off[-1] + len(ops) ** k)
    _W.update(rw={k: SM._make(k).rewriter for k in LABELS}, D=D, ops=ops,
              index={op: i for i, op in enumerate(ops)}, offsets=off,
              step=np.load(step_path, mmap_mode="r"))


def _cls(circ):
    step, index, x = _W["step"], _W["index"], 0
    for op in circ:
        x = int(step[x, index[op]])
    return x


def _job(job):
    """job = (circuits, probability of proving an output longer than 5 operations, seed)."""
    from population import schedule_ps
    from superopt import kraus
    from superopt.rewrite_pass import _item_from_op
    from superopt.search_rewrite import schedule
    circuits, p_long, seed = job
    D = _W["D"]
    rng = np.random.default_rng(seed)
    m = len(circuits)
    out = {"sched0": np.empty(m, np.int64), "dev0": np.empty(m, np.int64)}
    for label in LABELS:
        for f in ("sched", "dev", "serial", "len"):
            out[f"{label}_{f}"] = np.empty(m, np.int64)
    out["ms"] = {label: 0.0 for label in LABELS}
    checks = Counter()
    for i, c in enumerate(circuits):
        k = _cls(c)
        ser0 = sum(D[op[0]] for op in c)
        out["sched0"][i] = schedule_ps(c, D)
        out["dev0"][i] = schedule([_item_from_op(op) for op in c])[0]
        for label, rw in _W["rw"].items():
            items = [_item_from_op(op) for op in c]
            t = time.perf_counter()
            res = rw.rewrite_items(items, allow_discard=False)
            out["ms"][label] += (time.perf_counter() - t) * 1000
            res = items if res is None else res
            o = tuple(tuple(it.op) for it in res if it.op is not None)
            ser = sum(D[op[0]] for op in o)
            if label == "greedy5" and ser > ser0:
                raise AssertionError(f"{label} lengthened {c} -> {o}")
            if len(o) <= L5:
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
            out[f"{label}_dev"][i] = schedule([_item_from_op(op) for op in o])[0]
            out[f"{label}_serial"][i] = ser
            out[f"{label}_len"][i] = len(o)
    for rw in _W["rw"].values():                 # bounded memory over a million circuits
        for name in ("log", "records"):
            if isinstance(getattr(rw, name, None), list):
                getattr(rw, name).clear()
        for name in ("_canon", "_opts"):
            if len(getattr(rw, name, ())) > 200_000:
                getattr(rw, name).clear()
    return out, checks


def _watch(pool, mem_gb, stop):
    """Stop the run if a worker holds more than mem_gb."""
    import psutil
    while not stop.is_set():
        for p in getattr(pool, "_pool", []):
            try:
                if psutil.Process(p.pid).memory_info().rss / 2**30 > mem_gb:
                    log(f"worker {p.pid} above {mem_gb} GB: stopping")
                    pool.terminate()
                    stop.set()
                    return
            except Exception:
                pass
        stop.wait(2.0)


def _run(pool, jobs, mem_gb, t0, what):
    stop = threading.Event()
    th = threading.Thread(target=_watch, args=(pool, mem_gb, stop), daemon=True)
    th.start()
    parts, checks = [], Counter()
    try:
        for j, (o, ck) in enumerate(pool.imap(_job, jobs)):
            parts.append(o)
            checks.update(ck)
            if (j + 1) % 50 == 0 or j + 1 == len(jobs):
                log(f"  {what}: {j + 1}/{len(jobs)} chunks ({time.time() - t0:.0f}s)")
    finally:
        stop.set()
    ms = {label: sum(p["ms"][label] for p in parts) for label in LABELS}
    res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "ms"}
    return res, checks, ms


def stats(size, before, after, mask):
    """Duration reduction over the circuits of mask, each counted size times (population.duration_stats)."""
    from population import duration_stats
    return duration_stats(size, before, after, mask)


def vs(size, a, b, mask):
    """Share (%) of the circuits of mask, counted with their orbit sizes, where a is shorter /
    the same / longer than b."""
    W = size[mask].astype(float)
    x, y = a[mask], b[mask]
    return [round(100 * float(W[x < y].sum() / W.sum()), 3), round(100 * float(W[x == y].sum() / W.sum()), 3),
            round(100 * float(W[x > y].sum() / W.sum()), 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubits", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--label-sample", type=int, default=20_000)
    ap.add_argument("--prove-long", type=float, default=0.05)
    ap.add_argument("--mem-gb", type=float, default=2.0)
    args = ap.parse_args()
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass
    from population import orbit_data
    from superopt.complete import Universe
    from superopt.ecc_dual import D, W
    from superopt.modular import ModularPartition
    from superopt.space import Space

    path_out = os.path.join(RESULTS, "census_search.json")
    report = json.load(open(path_out)) if os.path.exists(path_out) else {}
    report.update({
        "space": "n qubits, 2 classical bits, Clifford+T alphabet, every circuit of 1 to 4 operations",
        "method": "one circuit per relabeling orbit (its canonical member), counted with the orbit's size",
        "pipelines": {"greedy5": "graph matcher", "search": "search (search_mode.PIPELINES)",
                      "search_alt": "search with alternative equal pieces (search_mode.PIPELINES)",
                      "table": "complete 4-qubit Clifford+T ECC-K table + every minimal 5-operation rule"},
        "metrics": {"census": "population.schedule_ps (ASAP, Kingston median gate times; a conditional holds "
                              "its bit until it ends)",
                    "search_model": "search_rewrite.schedule (a conditional starts T_FF after its bit is ready "
                                    "and frees the bit): what the search lowers"},
        "checks": "outputs of <= 5 operations in their input's exact class (5-operation partition step table); "
                  "longer outputs proved with kraus.py (all at 1-2 qubits, a sample at 3-4)"})
    report.setdefault("spaces", {})
    table = SM._table_path()
    t_all = time.time()
    for n in args.qubits:
        t0 = time.time()
        part = ModularPartition(Space(n, 2, "clifford+t"), 4, log=lambda *a: None)
        u = Universe(part, D, W)
        canonical = u.canonical(None)
        g = np.flatnonzero(canonical & (u.length >= 1))
        _, size = orbit_data(u, g)
        for k in range(1, 5):
            assert size[u.length[g] == k].sum() == u.n_ops ** k, "orbit sizes do not add up"
        circuits = [tuple(tuple(op) for op in u.decode(x)) for x in g]
        length = u.length[g].astype(np.int64)
        rng = np.random.default_rng(1435 + n)
        others = np.flatnonzero((u.length >= 2) & ~canonical)
        sample = np.sort(rng.choice(others, size=min(args.label_sample, len(others)), replace=False))
        canon_of, _ = orbit_data(u, sample)
        pos = np.full(u.n, -1, dtype=np.int64)
        pos[g] = np.arange(len(g))
        sample_pos = pos[canon_of]
        assert np.all(sample_pos >= 0)
        sample_circuits = [tuple(tuple(op) for op in u.decode(x)) for x in sample]
        del u, part, canonical, others
        log(f"n={n}: {len(g):,} orbits ({int(size.sum()):,} circuits), {len(sample):,} label checks "
            f"({time.time() - t0:.0f}s)")
        p_long = 1.0 if n <= 2 else args.prove_long
        chunk = 1000
        jobs = [(circuits[a:a + chunk], p_long, int(rng.integers(2 ** 31))) for a in range(0, len(circuits), chunk)]
        sjobs = [(sample_circuits[a:a + chunk], p_long, int(rng.integers(2 ** 31)))
                 for a in range(0, len(sample_circuits), chunk)]
        step = os.path.join(CKPT, f"deep5_{STEP_TAG[n]}_step.npy")
        with get_context("spawn").Pool(args.workers, initializer=_init, initargs=(table, step, n)) as pool:
            res, checks, ms = _run(pool, jobs, args.mem_gb, t0, "orbits")
            sres, schecks, _ = _run(pool, sjobs, args.mem_gb, t0, "label checks")
        checks.update(schecks)
        # labels must not matter: a relabeled circuit's output has its representative's durations
        mism = {f"{lab} {f}": int(np.sum(sres[f"{lab}_{f}"] != res[f"{lab}_{f}"][sample_pos]))
                for lab in LABELS for f in ("sched", "dev")}
        rows = {}
        for name, sel in [("L=1..4", np.ones(len(g), dtype=bool))] + [(f"L={k}", length == k) for k in range(1, 5)]:
            rows[name] = {
                "census_metric": stats(size, res["sched0"], {lab: res[f"{lab}_sched"] for lab in LABELS}, sel),
                "search_model": stats(size, res["dev0"], {lab: res[f"{lab}_dev"] for lab in LABELS}, sel),
                "vs_greedy5_census_metric": {lab: vs(size, res[f"{lab}_sched"], res["greedy5_sched"], sel)
                                             for lab in ("search", "search_alt")},
                "vs_greedy5_search_model": {lab: vs(size, res[f"{lab}_dev"], res["greedy5_dev"], sel)
                                            for lab in ("search", "search_alt")}}
        best = {f: np.minimum.reduce([res[f"{lab}_{f}"] for lab in LABELS]) for f in ("sched", "dev")}
        rows["L=1..4"]["best_of_three"] = {
            "census_metric": stats(size, res["sched0"], {"best": best["sched"]}, np.ones(len(g), bool))["best"],
            "search_model": stats(size, res["dev0"], {"best": best["dev"]}, np.ones(len(g), bool))["best"]}
        report["spaces"][str(n)] = {
            "n_qubits": n, "orbits": int(len(g)), "circuits": int(size.sum()),
            "seconds": round(time.time() - t0, 1),
            "pass_ms_per_circuit": {lab: round(ms[lab] / len(g), 3) for lab in LABELS},
            "outputs": {"class_checked": int(checks["class_equal"]), "longer_than_5": int(checks["long"]),
                        "longer_than_5_proved": int(checks["long_proved"]),
                        "proof_probability_for_longer_outputs": p_long},
            "label_sample": int(len(sample)), "label_mismatches": mism,
            "rows": rows}
        report["seconds_total"] = round(time.time() - t_all, 1)
        with open(path_out, "w") as fh:
            json.dump(report, fh, indent=1)
        r = rows["L=1..4"]
        log(f"n={n} ({time.time() - t0:.0f}s): census metric " + ", ".join(
            f"{lab} {r['census_metric'][lab]['mean_gain_pct']:.2f}%" for lab in LABELS)
            + "; search model " + ", ".join(f"{lab} {r['search_model'][lab]['mean_gain_pct']:.2f}%" for lab in LABELS)
            + f"; label mismatches {mism}")


if __name__ == "__main__":
    main()
