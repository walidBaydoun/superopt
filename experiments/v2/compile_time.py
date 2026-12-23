"""Compile time and Kingston time of the joint search with any-angle rules, on the 180 suite circuits: the
code before the compiled search, the same settings now, and the quick mode (superopt/mapping_search.py, QUICK).

An arm is a checkout and a setting:
  before    the checkout given with --root (c3c378c: any-angle rules, all in Python), default settings
  default   this code, default settings: the same circuits as `before`, compiled faster
  quick     this code, quick=True: other circuits, for the shortest compile time
Arms run one after the other with the same number of processes on the same machine, the longest circuits
first; every circuit starts in a new process with the tables loaded and nothing looked up or proved yet.
Time is the process's CPU time, on one thread. Rows go to checkpoints, `summary` writes the results.

  python experiments/v2/compile_time.py --part run --arm quick --workers 4
  python experiments/v2/compile_time.py --part run --arm before --root ../superopt_c3c378c --workers 4
  python experiments/v2/compile_time.py --part verify --workers 4
  python experiments/v2/compile_time.py --part summary
"""
import argparse
import gzip
import json
import math
import os
import statistics as st
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[name] = "1"
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.abspath(sys.argv[sys.argv.index("--root") + 1]) if "--root" in sys.argv else HERE
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import mapping_search as M  # noqa: E402
import physical_search as P  # noqa: E402

ARMS = {"before": {}, "default": {}, "quick": {"quick": True}}
CKPT = os.path.join(HERE, "experiments", "checkpoints", "v2")
RESULTS = os.path.join(HERE, "experiments", "v2", "results")
ROWS = os.path.join(RESULTS, "compile_time_rows.jsonl.gz")
SUMMARY = os.path.join(RESULTS, "compile_time.json")
if ROOT != HERE:                                     # the other checkout has no tables of its own
    P.PRE, P.TABLE, P.ALT = os.path.join(CKPT, os.path.relpath(P.PRE, P.CKPT)), *(os.path.join(CKPT, os.path.basename(x)) for x in (P.TABLE, P.ALT))


def path_of(arm):
    return os.path.join(CKPT, f"compile_time_{arm}.jsonl")


def job(args):
    key, path, seed, arm = args
    import hardware as hw
    from superopt.mapping_search import __file__ as used, search_mappings
    assert os.path.realpath(used).startswith(os.path.realpath(ROOT) + os.sep), used
    circ = P.o3_circuit(key, path)
    g = P._setup()
    t = time.process_time()
    out, d, rep = search_mappings(circ, hw.TARGET, seed, g["table"], g["alts"], measure=hw._own_passes, angles=True, **ARMS[arm])
    cpu = time.process_time() - t
    best = min(rep["candidates"], key=lambda c: c["time"])
    return {"key": key, "seed": seed, "arm": arm, "ops": len(circ.data), "qubits": circ.num_qubits, "ns": round(d * 1e9, 1),
            "o3_ns": round(rep["candidates"][0]["time"] * 1e9, 1), "cpu_s": round(cpu, 3), "version": best["version"],
            "o3_s": round(rep["candidates"][0]["seconds"], 3),
            **{k: round(rep[k], 3) for k in ("versions_s", "ranking_s", "proof_s") if k in rep}}


def verify(args):
    """any_angle.verify's distance between the exact output distributions, for the quick mode."""
    import any_angle as A
    key, path, seed, arm = args
    A.ARMS["angles"] = {"angles": True, "quick": True}
    A.ARMS["both"] = A.ARMS["angles"]
    row = A.verify(key, path, seed)
    return {"key": key, "seed": seed, **({"distance": row["angles"]} if "angles" in row else row)}


def run(func, arm, out, seeds, workers, only):
    import multiprocessing as mp
    done = set()
    if os.path.exists(out):
        with open(out) as fh:
            done = {(r["key"], r["seed"]) for r in map(json.loads, fh)}
    pick = [kp for kp in P.circuits() if not only or kp[0] in only]
    size = {k: len(P.o3_circuit(k, p).data) for k, p in pick}
    todo = [(k, p, s, arm) for s in seeds for k, p in sorted(pick, key=lambda kp: -size[kp[0]]) if (k, s) not in done]
    print(f"{arm}: {len(todo)} runs, {workers} at once", flush=True)
    P._setup()                                       # with fork, the processes share the tables
    t0 = time.time()
    with mp.get_context("fork" if hasattr(os, "fork") else "spawn").Pool(workers, maxtasksperchild=1) as pool, open(out, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(func, todo, chunksize=1), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{time.time() - t0:6.0f} s  {i}/{len(todo)}  {r['key']}  {r.get('cpu_s', r.get('distance'))}", flush=True)


def summary():
    rows = []
    for arm in (*ARMS, "verify"):
        if os.path.exists(path_of(arm)):
            with open(path_of(arm)) as fh:
                rows += [{"arm": arm, **json.loads(x)} for x in fh]
    if rows:
        with open(ROWS, "wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as fh:
            for r in sorted(rows, key=lambda r: (r["arm"], r["key"], r["seed"])):
                fh.write((json.dumps(r) + "\n").encode())
    else:
        with gzip.open(ROWS, "rt") as fh:
            rows = [json.loads(x) for x in fh]
    by = {arm: {(r["key"], r["seed"]): r for r in rows if r["arm"] == arm} for arm in ARMS}
    keys = sorted(set.intersection(*[set(v) for v in by.values() if v]))
    arms = [a for a in ARMS if by[a]]
    groups = {"all": keys, "held_out": [k for k in keys if k[0] not in M.DEVELOP], "develop": [k for k in keys if k[0] in M.DEVELOP]}
    res = {"runs": len(keys)}
    for name, ks in groups.items():
        g = res[name] = {"runs": len(ks)}
        for a in arms:
            rs = [by[a][k] for k in ks]
            g[a] = {"mean_s": round(st.mean(r["cpu_s"] for r in rs), 2), "median_s": round(st.median(r["cpu_s"] for r in rs), 2),
                    "cut_vs_o3_percent": M._mean_ci([100 * (1 - by[a][k]["ns"] / by["before" if "before" in arms else a][k]["o3_ns"]) for k in ks])}
        if "before" in arms:
            for a in arms[1:]:
                x = [by["before"][k]["cpu_s"] / by[a][k]["cpu_s"] for k in ks]
                y = [by[a][k]["ns"] / by["before"][k]["ns"] for k in ks]
                g[a].update(times_faster_total=round(sum(by["before"][k]["cpu_s"] for k in ks) / sum(by[a][k]["cpu_s"] for k in ks), 2),
                            times_faster_typical=round(math.exp(st.mean(map(math.log, x))), 2),
                            circuit_time_vs_before_percent=M._mean_ci([100 * (r - 1) for r in y]), shorter=sum(r < 0.9995 for r in y),
                            longer=sum(r > 1.0005 for r in y), longest_percent=round(100 * (max(y) - 1), 1), same_time=sum(r == 1 for r in y))
    checked = [r["distance"] for r in rows if r["arm"] == "verify" and "distance" in r]
    if checked:
        res["verify"] = {"outputs": len(checked), "max_distance": max(checked), "over_1e-9": sum(d > 1e-9 for d in checked)}
    with open(SUMMARY, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["run", "verify", "summary"])
    ap.add_argument("--arm", choices=list(ARMS), default="quick")
    ap.add_argument("--root", help="another checkout, for the arm `before`")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    if (args.arm == "before") != (ROOT != HERE):
        ap.error("--root goes with --arm before")
    if args.part == "summary":
        print(json.dumps(summary(), indent=1))
    elif args.part == "verify":
        run(verify, "verify", path_of("verify"), [0], args.workers, args.only)
    else:
        run(job, args.arm, path_of(args.arm), range(args.seeds), args.workers, args.only)


if __name__ == "__main__":
    main()
