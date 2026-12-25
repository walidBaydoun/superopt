"""Our best version against Qiskit level 3, quspect, qlin and MIRAGE with many seeds, by Kingston time.

Ours is search_times (superopt/time_search.py: the router by device time with the any-angle rules) at its
default settings. All arms get the same input files and run on the same machine; the test's rules and the
tools' wrappers are those of compare_tools.py, whose settings are kept.

One job is one circuit and one seed; its arms run one after the other in one process:
  o3            level 3                                                     (all 180 suite circuits)
  ours          search_times                                                (all 180)
  ours_gates    with gates in place of feed-forward among the versions      (circuits with conditionals)
  tool          the 120 circuits not used for the joint search's design: quspect on the ordinary ones
                and qlin's programs on the dynamic ones, the faster of the inputs "pre" and "orig"
  o3_time, tool_time   (first TIME_SEEDS seeds) the fastest of as many runs with other seeds as fit in the compile
                time of ours (ours_gates where there is one), at most compare_tools.MAX_RUNS
MIRAGE's routed circuits are made on Linux (tools_mirage.py); --part mirage finishes and times them here.

Every output of ours is checked to use only Kingston's gates and couplers, and up to CHECK_QUBITS qubits its exact
output distribution is compared with the input's from a random product state ("distance", total variation).

Rows are appended to checkpoints/v2/final_compare.jsonl as they finish. A stopped run continues where it was; a job
that kills its process twice is written down as crashed and skipped.

  python experiments/v2/final_compare.py --part run --seeds 10 --workers 4
  python experiments/v2/final_compare.py --part mirage --workers 4
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import compare_tools as C  # noqa: E402
import mapping_search as M  # noqa: E402
import physical_search as P  # noqa: E402

GATES, TIME_SEEDS = 4, 5
CHECK_QUBITS, CHECK_BITS = 10, 12                 # up to these, our outputs are simulated exactly
OUT = {"run": os.path.join(P.CKPT, "final_compare.jsonl"), "mirage": os.path.join(P.CKPT, "final_compare_mirage.jsonl")}


def describe(circ, d, s):
    ops = circ.count_ops()
    return {"ns": round(d * 1e9, 1), "s": round(s, 3), "cz": ops.get("cz", 0), "if_else": ops.get("if_else", 0)}


def ours(pre, seed, gates=0):
    import any_angle as A
    import hardware as hw
    import time_search as T
    from superopt.time_search import search_times
    g = P._setup()
    A._forget()                                                    # no result cached by an earlier job
    out, d, rep = search_times(pre, hw.TARGET, seed, g["table"], g["alts"], measure=T._measure, gates=gates)
    row = {**describe(out, d, rep["seconds"]), "version": min(rep["candidates"], key=lambda c: c["time"])["version"], "legal": C.legal(out)}
    if pre.num_qubits <= CHECK_QUBITS and pre.num_clbits <= CHECK_BITS:
        row["distance"] = T.distance(pre, out, seed)
    return row


def warm():
    """Compile and load everything once per process, so that no job's compile time includes it."""
    if P._setup():
        ours(P.o3_circuit(*next(kp for kp in P.circuits() if kp[0] == "mqt_dynamic_qft_4")), 0, GATES)


def repeat(run, inputs, seed, budget):
    """The fastest of the runs with other seeds that fit in budget seconds."""
    t, best, n = time.perf_counter(), math.inf, 0
    while n < 1 or (time.perf_counter() - t < budget and n < C.MAX_RUNS):
        best = min(best, run(inputs[n % len(inputs)], 10**6 * (seed + 1) + n)[1])
        n += 1
    return {"ns": round(best * 1e9, 1), "runs": n, "budget_s": round(budget, 2)}


def keep(key, seed, arm, circ):
    """With KEEP_OUTPUTS set to a folder, the finished circuits of O3 and of the tool are kept there."""
    folder = os.environ.get("KEEP_OUTPUTS")
    if folder:
        from qiskit import qpy
        os.makedirs(folder, exist_ok=True)
        with gzip.open(os.path.join(folder, f"{key}.{seed}.{arm}.qpy.gz"), "wb") as fh:
            qpy.dump(circ, fh)


def run_job(key, path, seed):
    pre = P.o3_circuit(key, path)
    P._setup()
    out, d, s = P.plain(pre, seed)
    keep(key, seed, "o3", out)
    row = {"qubits": pre.num_qubits, "dynamic": C.is_dynamic(pre), "o3": describe(out, d, s), "ours": ours(pre, seed)}
    if "if_else" in pre.count_ops():
        row["ours_gates"] = ours(pre, seed, GATES)
    budget = row.get("ours_gates", row["ours"])["s"]
    circs, run = [], None
    if key not in M.DEVELOP:
        if row["dynamic"]:
            circs, run, row["tool_name"] = [c for n, c in C.qlin_programs(key).items() if "fast" not in n], P.plain, "qlin"
        else:
            circs, run, row["tool_name"] = list(C.inputs(key, path).values()), C.quspect, "quspect"
    if circs:
        found = [run(c, seed)[:3] for c in circs]
        keep(key, seed, "tool", min(found, key=lambda r: r[1])[0])
        runs = [describe(*f) for f in found]
        row["tool"] = {**min(runs, key=lambda r: r["ns"]), "s": round(sum(r["s"] for r in runs), 3), "each_ns": [r["ns"] for r in runs]}
    if seed < TIME_SEEDS:
        row["o3_time"] = repeat(P.plain, [pre], seed, budget)
        if circs:
            row["tool_time"] = repeat(run, circs, seed, budget)
    return row


def mirage_job(key, path, seed):
    return C.mirage_job(key, path, seed)


def _job(args):
    part, key, path, seed = args
    t = time.perf_counter()
    try:
        row = (run_job if part == "run" else mirage_job)(key, path, seed)
        return {"key": key, "seed": seed, **row, "wall_s": round(time.perf_counter() - t, 1)}
    except Exception as e:
        return {"key": key, "seed": seed, "error": f"{type(e).__name__}: {e}"[:400], "traceback": traceback.format_exc()[-1500:]}


def stay_awake():
    """Keep Windows from going to sleep while this process runs."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def batch(jobs, workers, write):
    """Run jobs and write their rows. If a process dies: (the jobs not started, the jobs that were running)."""
    import multiprocessing as mp
    jobs, running = list(jobs), {}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=warm) as pool:
        try:
            while jobs or running:
                while jobs and len(running) < workers:
                    running[pool.submit(_job, jobs[0])] = jobs[0]
                    jobs.pop(0)
                for f in wait(running, return_when=FIRST_COMPLETED).done:
                    write(f.result())
                    del running[f]
        except BrokenProcessPool:
            return jobs, list(running.values())
    return [], []


def run(part, seeds, workers, only=None):
    import hardware
    hardware.share_threads(workers)
    stay_awake()
    done = set()
    if os.path.exists(OUT[part]):
        with open(OUT[part]) as fh:
            done = {(r["key"], r["seed"]) for r in map(json.loads, fh) if "error" not in r or r["error"] == "crashed"}
    if part == "run":
        jobs = [(k, p, s) for s in range(seeds) for k, p in P.circuits()]
    else:
        jobs = [(k, p, s) for k, p in C.held_out() for s in sorted(C.mirage_files(k))]
    cost = {k: r["joint_s"] for (k, s), r in C.joint_rows().items() if s == 0}
    todo = [(part, *j) for j in sorted(jobs, key=lambda j: (j[2], -cost[j[0]])) if (j[0], j[2]) not in done and (not only or j[0] in only)]
    total, finished, t0 = len(todo), 0, time.time()
    print(f"{part}: {total} jobs, {workers} at once", flush=True)

    with open(OUT[part], "a") as fh:
        def write(r):
            nonlocal finished
            finished += 1
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{time.time() - t0:7.0f} s  {finished}/{total}  {r['key']} {r['seed']}  {r.get('error', r.get('wall_s'))}", flush=True)

        while todo:
            left, stopped = batch(todo[:200], workers, write)      # new processes now and then, for their memory
            todo = left + todo[200:]
            for job in stopped:                                    # one of these killed its process: each again, alone
                if batch([job], 1, write)[1]:
                    write({"key": job[1], "seed": job[3], "error": "crashed"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=list(OUT))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    run(args.part, args.seeds, args.workers, set(args.only) if args.only else None)


if __name__ == "__main__":
    main()
