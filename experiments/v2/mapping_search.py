"""Joint search over circuit versions and mappings (superopt/mapping_search.py) on Kingston.

Every comparison is paired: for one circuit and one seed, all arms start from the same
O3-optimized circuit (physical_search.o3_circuit) and use the same seed. Arms:

  o3       Qiskit level 3
  pass     level 3 with the search after routing (physical_search.py, Section 13)
  mapping  the joint search's choice of mapping alone: no rules anywhere
  joint    the joint search
  o3_time  the fastest of as many level-3 runs as fit in the joint search's compile time
           (other seeds, at least one, at most 300; only for the first TIME_SEEDS seeds)

All end with the baseline's 4 extra passes (hardware._own_passes). Device time only.

  python experiments/v2/mapping_search.py --part develop     # the 60 circuits and the seed used to design it
  python experiments/v2/mapping_search.py --part seeds --seeds 10 --workers 4
  python experiments/v2/mapping_search.py --part verify      # exact simulation of small outputs
  python experiments/v2/mapping_search.py --part summary
"""
import argparse
import gzip
import json
import math
import os
import statistics as st
import sys
import time
import traceback

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import physical_search as P  # noqa: E402

DEVELOP_SEED = 1000
TIME_SEEDS = 3
MAX_O3 = 300
# the circuits the design was chosen on (seeds 1000 and up): two widths per family that needs SWAPs
DEVELOP = tuple("""
mqt_ae_16 mqt_ae_8 mqt_bv_128 mqt_bv_32 mqt_cdkm_ripple_carry_adder_16 mqt_cdkm_ripple_carry_adder_64
mqt_dj_128 mqt_dj_32 mqt_draper_qft_adder_16 mqt_draper_qft_adder_8 mqt_ghz_128 mqt_ghz_dynamic_128
mqt_ghz_dynamic_32 mqt_graphstate_128 mqt_graphstate_32 mqt_grover_4 mqt_hrs_cumulative_multiplier_9
mqt_iqpe_16 mqt_iqpe_32 mqt_modular_adder_16 mqt_modular_adder_64 mqt_multiplier_8 mqt_qaoa_16 mqt_qaoa_8
mqt_qft_16 mqt_qft_8 mqt_qftentangled_16 mqt_qftentangled_8 mqt_qpeexact_16 mqt_qpeexact_8 mqt_qpeinexact_16
mqt_qpeinexact_8 mqt_qwalk_4 mqt_randomcircuit_8 mqt_rg_qft_multiplier_16 mqt_rg_qft_multiplier_8
mqt_vbe_ripple_carry_adder_16 mqt_vbe_ripple_carry_adder_64 mqt_vqe_two_local_16 mqt_vqe_two_local_8
qasmbench_adder_64 qasmbench_bigadder_18 qasmbench_bv_140 qasmbench_bv_30 qasmbench_cat_130 qasmbench_cc_151
qasmbench_cc_64 qasmbench_dnn_33 qasmbench_knn_41 qasmbench_knn_67 qasmbench_multiplier_15
qasmbench_multiply_13 qasmbench_qec9xz_17 qasmbench_qf21_15 qasmbench_qft_18 qasmbench_qram_20
qasmbench_sat_11 qasmbench_seca_11 qasmbench_swap_test_41 qasmbench_swap_test_83
""".split())


def _joint(pre, seed, **kw):
    import hardware as hw
    from superopt.mapping_search import search_mappings
    g = P._setup()
    return search_mappings(pre, hw.TARGET, seed, g["table"], g["alts"], measure=hw._own_passes, **kw)


def compare(key, path, seed, with_time):
    pre = P.o3_circuit(key, path)
    ns = lambda s: round(s * 1e9, 1)                          # noqa: E731
    _, o3, o3_s = P.plain(pre, seed)
    _, one, _, pass_s = P.physical(pre, seed, *P.PHYS)
    t = time.perf_counter()
    _, mapping, _ = _joint(pre, seed, versions=("input",), physical=False)
    mapping_s = time.perf_counter() - t
    _, joint, rep = _joint(pre, seed)
    row = {"key": key, "seed": seed, "o3_ns": ns(o3), "pass_ns": ns(one), "mapping_ns": ns(mapping), "joint_ns": ns(joint),
           "o3_s": round(o3_s, 2), "pass_s": round(pass_s, 2), "mapping_s": round(mapping_s, 2), "joint_s": round(rep["seconds"], 2),
           "versions_s": round(rep["versions_s"], 2), "ranking_s": round(rep["ranking_s"], 2),
           "candidates": [[c["version"], c["mapping"], c["rules_after_routing"], ns(c["time"]),
                           c["routed_ps"] and c["routed_ps"] // 1000, round(c["seconds"], 2)] for c in rep["candidates"]]}
    if with_time:
        t, best, n = time.perf_counter(), math.inf, 0
        while n < 1 or (time.perf_counter() - t < rep["seconds"] and n < MAX_O3):
            n += 1
            best = min(best, P.plain(pre, 10**6 * (seed + 1) + n)[1])
        row.update(o3_time_ns=ns(best), o3_time_tries=n)
    return row


def _exact_distribution(circ, start=None, limit=18):
    """(bits, probabilities) of the final measurements, or None when the circuit has mid-circuit
    operations or more than `limit` qubits. start: {qubit: angles of a 1-qubit gate put first}."""
    import hardware as hw
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    c, used = hw.compact(circ)
    if c.num_qubits > limit:
        return None
    pos = {p: i for i, p in enumerate(used)}
    u, measured = QuantumCircuit(c.num_qubits), {}
    for q, angles in (start or {}).items():
        if q in pos:
            u.u(*angles, pos[q])
    for inst in c.data:
        qs, name = [c.find_bit(q).index for q in inst.qubits], inst.operation.name
        if name == "measure":
            measured[c.find_bit(inst.clbits[0]).index] = qs[0]
        elif name in ("reset", "if_else", "store"):
            return None
        elif name != "barrier":
            if any(q in measured.values() for q in qs):
                return None
            u.append(inst.operation, qs)
    if not measured:
        return None
    bits = sorted(measured)
    return bits, Statevector(u).probabilities([measured[b] for b in bits])


def verify(key, path, seed, with_time=None):
    """Total variation distance between the exact output distributions of the input and of the joint
    search's output, from the program's start and from a random product state on its qubits. This
    shares no code with the rule prover, and it also covers the mapping (which qubit is where)."""
    import hardware as hw
    import numpy as np
    from superopt.mapping_search import search_mappings
    pre = P.o3_circuit(key, path)
    if pre.num_qubits > 16 or _exact_distribution(pre) is None:
        return {"key": key, "seed": seed, "skipped": True}

    def measure(mapped):
        out, d = hw._own_passes(mapped)
        out._layout = mapped._layout                # these passes keep the qubits but drop the layout
        return out, d
    g = P._setup()
    out, _, rep = search_mappings(pre, hw.TARGET, seed, g["table"], g["alts"], measure=measure)
    where = out.layout.initial_index_layout(filter_ancillas=True)
    rng = np.random.default_rng(seed)
    row = {"key": key, "seed": seed, "rules": min(rep["candidates"], key=lambda c: c["time"])["rules_after_routing"]}
    for label in ("own", "random"):
        start = {i: rng.uniform(0, math.pi, 3) for i in range(pre.num_qubits)} if label == "random" else {}
        a, b = _exact_distribution(pre, start), _exact_distribution(out, {where[i]: v for i, v in start.items()})
        if b is None:
            return {"key": key, "seed": seed, "skipped": True}
        if a[0] != b[0]:
            raise AssertionError("different measured bits")
        row[label] = float(0.5 * np.abs(a[1] - b[1]).sum())
    return row


def _job(args):
    func, key, path, seed, with_time, mem_gb = args
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (int(mem_gb * 2**30), int(mem_gb * 2**30)))
    except (ImportError, ValueError):
        pass
    try:
        return func(key, path, seed, with_time)
    except Exception as e:
        return {"key": key, "seed": seed, "error": f"{type(e).__name__}: {e}"[:400], "traceback": traceback.format_exc()[-2000:]}


def _path(part):
    return os.path.join(P.CKPT, f"mapping_{part}.jsonl")


def _rows(part):
    if not os.path.exists(_path(part)):
        return []
    with open(_path(part)) as fh:
        return [r for r in map(json.loads, fh) if "error" not in r]


def run_part(part, seeds, workers, mem_gb, only=None):
    """Every (circuit, seed), one seed after the other, so a stopped run still has whole seeds."""
    import multiprocessing as mp
    import hardware
    hardware.share_threads(workers)
    P._setup()
    size = {k: r["ops"] for k, r in P._rows("evaluate").items()}      # largest first, if known
    pick = [(k, p) for k, p in P.circuits() if (not only or k in only) and (part != "develop" or k in DEVELOP)]
    pick.sort(key=lambda kp: -size.get(kp[0], 0))
    done = {(r["key"], r["seed"]) for r in _rows(part)}
    func = verify if part == "verify" else compare
    todo = [(func, k, p, s, s < TIME_SEEDS and part == "seeds", mem_gb) for s in seeds for k, p in pick if (k, s) not in done]
    print(f"{part}: {len(todo)} runs", flush=True)
    t0 = time.time()
    # forked workers share the tables; Windows has no fork, so there each worker loads them and is kept longer
    fork = "fork" in mp.get_all_start_methods()
    ctx = mp.get_context("fork" if fork else "spawn")
    with ctx.Pool(workers, maxtasksperchild=1 if fork else 40) as pool, open(_path(part), "a") as fh:
        for i, r in enumerate(pool.imap_unordered(_job, todo), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{time.time() - t0:7.0f} s  {i}/{len(todo)}  {r['key']} {r['seed']}  {r.get('error', 'ok')}", flush=True)


def _mean_ci(v):
    """Mean and the half-width of its 95% confidence interval (Student's t)."""
    from scipy.stats import t
    if len(v) < 2:
        return [round(v[0], 2), None]
    return [round(st.mean(v), 2), round(float(t.ppf(0.975, len(v) - 1)) * st.stdev(v) / math.sqrt(len(v)), 2)]


def summary():
    """results/mapping_search.json. A cut is (o3 - arm) / o3 in %, for one circuit and seed. Per
    circuit: mean over seeds, with the interval over seeds. Per group of circuits: mean of the
    circuits' means, with the interval over circuits. held_out: circuits not in DEVELOP."""
    stored = os.path.join(P.RESULTS, "mapping_search_rows.jsonl.gz")
    runs = _rows("seeds")
    if not runs:                                     # no checkpoint here: the published rows
        with gzip.open(stored, "rt") as fh:
            runs = [json.loads(line) for line in fh]
    rows = {}
    for r in runs:
        rows.setdefault(r["key"], {})[r["seed"]] = r
    arms = ("pass", "mapping", "joint")
    cut = lambda r, arm: (r["o3_ns"] - r[arm + "_ns"]) / r["o3_ns"] * 100                       # noqa: E731
    circuits = {}
    for key, by_seed in sorted(rows.items()):
        rs = list(by_seed.values())
        c = {"seeds": len(rs), "needs_swaps": all(any(x[4] for x in r["candidates"] if x[1] == "qiskit") for r in rs),
             "o3_us": round(st.mean(r["o3_ns"] for r in rs) / 1000, 2),
             "joint_us": round(st.mean(r["joint_ns"] for r in rs) / 1000, 2), "develop": key in DEVELOP}
        for arm in arms:
            c[arm] = _mean_ci([cut(r, arm) for r in rs])
        timed = [r for r in rs if "o3_time_ns" in r]
        if timed:
            c["joint_vs_o3_same_compile_time"] = _mean_ci([(r["o3_time_ns"] - r["joint_ns"]) / r["o3_time_ns"] * 100 for r in timed])
            c["o3_tries"] = round(st.mean(r["o3_time_tries"] for r in timed), 1)
        circuits[key] = c

    def group(keys):
        cs = [circuits[k] for k in keys]
        out = {"circuits": len(cs)}
        if not cs:
            return out
        for arm in arms:
            out[arm] = _mean_ci([c[arm][0] for c in cs])
        out["median_joint"] = round(st.median(c["joint"][0] for c in cs), 2)
        out["joint_shorter"] = sum(c["joint"][0] > 0.05 for c in cs)
        vs = [c["joint_vs_o3_same_compile_time"][0] for c in cs if "joint_vs_o3_same_compile_time" in c]
        if vs:
            out["joint_vs_o3_same_compile_time"] = _mean_ci(vs)
            out["longer_than_o3_same_compile_time"] = sum(v < -0.05 for v in vs)
        return out

    families = {}
    for k in circuits:
        families.setdefault("_".join(P._split(k)[:2]), []).append(k)
    every = [r for by in rows.values() for r in by.values()]
    res = {"runs": len(every), "runs_longer_than_o3": sum(r["joint_ns"] > r["o3_ns"] for r in every),
           "all": group(circuits), "held_out": group([k for k in circuits if not circuits[k]["develop"]]),
           "held_out_needing_swaps": group([k for k, c in circuits.items() if not c["develop"] and c["needs_swaps"]]),
           "held_out_without_swaps": group([k for k, c in circuits.items() if not c["develop"] and not c["needs_swaps"]]),
           "develop": group([k for k in circuits if circuits[k]["develop"]]),
           "families": {f: group(ks) for f, ks in sorted(families.items())}, "per_circuit": circuits,
           "by_seed": {s: round(st.mean(cut(r, "joint") for r in every if r["seed"] == s), 2) for s in sorted({r["seed"] for r in every})},
           # rows that ran on the laptop's slow cores (a background run Windows put there) are left out
           "compile_s": {a: [round(f(r[a + "_s"] for r in every if not r.get("slow_cores")), 2) for f in (st.mean, st.median)] for a in ("o3", *arms)}}
    out = os.path.join(P.RESULTS, "mapping_search.json")
    checked = [r for r in _rows("verify") if "own" in r]
    if checked:
        res["verify"] = {"circuits": len(checked), "with_rules": sum(r["rules"] for r in checked),
                         "distance": {r["key"]: max(r["own"], r["random"]) for r in checked}}
    elif os.path.exists(out):
        with open(out) as fh:
            res["verify"] = json.load(fh).get("verify")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    with open(stored, "wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as fh:
        for r in sorted(every, key=lambda r: (r["key"], r["seed"])):
            fh.write((json.dumps(r) + "\n").encode())
    return {k: v for k, v in res.items() if k != "per_circuit"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["develop", "seeds", "verify", "summary"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mem-gb", type=float, default=5.0)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    if args.part == "summary":
        print(json.dumps(summary(), indent=1))
        return
    seeds = {"develop": [DEVELOP_SEED], "verify": [0]}.get(args.part, range(args.seeds))
    run_part(args.part, seeds, args.workers, args.mem_gb, set(args.only) if args.only else None)


if __name__ == "__main__":
    main()
