"""What the limit of 300 runs costs O3 in the comparison at the same compile time (README Section 16.31).

final_21.py gives O3 the compile time of our final version and keeps its fastest circuit over many seeds, but at most 300 (compare_tools.MAX_RUNS). Here every run that reached the
limit gets the rest: as many more seeds (300, 301, ...) as fit in our compile time, by the median compile time of O3's three runs of that circuit in the same table. All of them, not a
sample. Written after the results were known, with no claim; O3 can only gain.

  python experiments/v2/cap_check.py --part run --workers 4       # about 11,000 processor seconds; can be stopped and started again
  python experiments/v2/cap_check.py --part summary
"""
import argparse
import collections
import gzip
import json
import math
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "benchmarks")]
RESULTS = os.path.join(HERE, "results")
RAW, OUT = os.path.join(ROOT, "experiments", "checkpoints", "v2", "cap_check.jsonl"), os.path.join(RESULTS, "cap_check.json")
LIMIT, CHUNK_S = 300, 40


def table():
    """(rows with a run at the same compile time, {(key, seed): (O3's seconds for one run, runs that fit)} of those at the limit, {key: info})"""
    rows = [json.loads(line) for line in gzip.open(os.path.join(RESULTS, "final_21_rows.jsonl.gz"), "rt")]
    with open(os.path.join(RESULTS, "final_21_circuits.json")) as f:
        info = {c["key"]: c for c in json.load(f)}
    each = collections.defaultdict(list)
    for r in rows:
        each[r["key"]].append(r["o3"]["s"])
    rows = [r for r in rows if "o3_time" in r]
    most = {(r["key"], r["seed"]): (st.median(each[r["key"]]), math.ceil(r["final"]["s"] / st.median(each[r["key"]]))) for r in rows if r["o3_time"]["runs"] >= LIMIT}
    return rows, most, info


def work(job):
    import physical_search as P
    from final_21 import level_3
    key, seed, a, b, ibm = job
    pre, start = P.load(os.path.join(P.PRE, key)), time.perf_counter()
    best = min(level_3(pre, 10**6 * (seed + 1) + n, ibm)[1] for n in range(a, b))
    return {"key": key, "seed": seed, "from": a, "to": b, "ns": round(best * 1e9, 1), "s": round(time.perf_counter() - start, 1)}


def run(workers):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    _, most, info = table()
    done = {(r["key"], r["seed"], r["from"], r["to"]) for r in map(json.loads, open(RAW))} if os.path.exists(RAW) else set()
    jobs = []
    for (key, seed), (s, runs) in most.items():
        step = max(1, int(CHUNK_S / s))
        jobs += [(key, seed, a, min(a + step, runs), info[key].get("clock") == "ibm") for a in range(LIMIT, runs, step)]
    jobs = [j for j in jobs if j[:4] not in done]
    print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(workers) as pool, open(RAW, "a") as f:
        for i, x in enumerate(as_completed([pool.submit(work, j) for j in jobs])):
            f.write(json.dumps(x.result()) + "\n")
            f.flush()
            print(i + 1, x.result(), flush=True)


def summary():
    rows, most, info = table()
    best, runs, seconds = {}, collections.Counter(), 0
    for x in map(json.loads, open(RAW)):
        k = x["key"], x["seed"]
        best[k] = min(best.get(k, math.inf), x["ns"])
        runs[k] += x["to"] - x["from"]
        seconds += x["s"]
    short = [k for k, (_, n) in most.items() if runs[k] != max(0, n - LIMIT)]
    assert not short, short
    new = {(r["key"], r["seed"]): min(r["o3_time"]["ns"], best.get((r["key"], r["seed"]), math.inf)) for r in rows}
    old = {(r["key"], r["seed"]): r["o3_time"]["ns"] for r in rows}

    def cuts(time_of, top, keys):
        """Mean cut in % of `top` against `time_of`, per circuit the mean over its seeds."""
        q = collections.defaultdict(list)
        for r in rows:
            if r["key"] in keys:
                q[r["key"]].append(1 - top(r) / time_of(r))
        return round(100 * st.mean(map(st.mean, q.values())), 2)
    at = lambda t: lambda r: t[r["key"], r["seed"]]  # noqa: E731
    res = {"runs_at_the_limit": len(most), "circuits_at_the_limit": len({k for k, _ in most}), "extra_runs": sum(runs.values()), "processor_s": round(seconds),
           "faster_with_more": sum(new[k] < old[k] - 0.05 for k in most), "largest_gain": max((round(1 - new[k] / old[k], 4), *k) for k in most),
           "ours_longer_than_it": sorted({r["key"] for r in rows if r["final"]["ns"] > new[r["key"], r["seed"]] + 0.05}), "cuts": {}}
    groups = {"suite": {k for k, c in info.items() if c["set"] == "suite"}, "blind": {k for k, c in info.items() if c["set"] == "blind"}, "circuits at the limit": {k for k, _ in most}}
    for name, keys in groups.items():
        res["cuts"][name] = {"o3_with_our_time_against_o3": [cuts(lambda r: r["o3"]["ns"], at(t), keys) for t in (old, new)], "ours_against_o3_with_our_time": [cuts(at(t), lambda r: r["final"]["ns"], keys) for t in (old, new)]}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("run", "summary"), required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(a.workers) if a.part == "run" else summary()
