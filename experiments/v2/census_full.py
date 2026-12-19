"""Qiskit census over the whole enumerated universe (extension 2).

The published census (experiments/qiskit_misses.py) compiles the left sides of 538
non-redundant, context-independent rules of size 2-3. Here every canonical circuit of
size 2-4 that has a strictly cheaper exact equivalent (complete partition, classes.py)
is compiled the same way: Qiskit 2.6.2 level 3 + the channel-preserving dynamic passes
(superopt.baseline.baseline_dynamic) into Clifford+T, seeds 0-2, best kept. Qiskit
"finds" the optimum if its output is at least as cheap as the class optimum under the
same metric as the published census (circuit_metrics + Kingston rule weights).

A circuit is "non-redundant" when no proper contiguous window of length >= 2 is itself
reducible (the report's redundancy notion, applied to circuits instead of rules); for the
Clifford alphabet, the non-redundant size-2/3 subset is the published census population.

    python experiments/v2/census_full.py --gates clifford   [--workers 16]
    python experiments/v2/census_full.py --gates clifford+t

Writes experiments/v2/results/census_<gates>.json (+ per-circuit .csv.gz).
"""
import os

# one BLAS thread per process: the pools run many processes (OpenBLAS otherwise reserves
# buffers for every hardware thread in every worker and can exhaust memory)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv
import gzip
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

CLIFFORD_T = ["h", "s", "sdg", "x", "z", "t", "tdg", "rz", "cx", "measure", "reset", "if_else"]
KEYS = {"cx": "cx", "meas": "meas", "cond": "cond", "oneq": "single_qubit", "reset": "reset", "copy": "copy"}
TAG = {"clifford": "clifford", "clifford+t": "clifford_t"}


def weighted(m, weights):
    return sum(weights[k] * m[v] for k, v in KEYS.items())


def _work(chunk):
    from superopt.baseline import baseline_dynamic
    from superopt.qiskit_io import circuit_metrics, to_qiskit
    from superopt.rules import WEIGHTS
    out = []
    for lhs, rhs in chunk:
        qc = to_qiskit(lhs)
        q = min(weighted(circuit_metrics(baseline_dynamic(qc, seed=s, basis_gates=CLIFFORD_T)), WEIGHTS)
                for s in range(3))
        target = weighted(circuit_metrics(to_qiskit(rhs)), WEIGHTS)
        out.append((q, target))
    return out


def reducible_windows(u, reducible):
    """non_redundant[g]: no proper contiguous window (length >= 2) of g is reducible."""
    ok = np.ones(u.n, dtype=bool)
    n = u.n_ops
    for L in range(3, u.max_len + 1):
        lo = u.offsets[L]
        rows = u.rows(L)
        bad = np.zeros(len(rows), dtype=bool)
        for wl in range(2, L):
            for start in range(L - wl + 1):
                idx = np.zeros(len(rows), dtype=np.int64)
                for j in range(start, start + wl):
                    idx = idx * n + rows[:, j]
                bad |= reducible[u.offsets[wl] + idx]
        ok[lo:lo + len(rows)] = ~bad
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", default="clifford+t", choices=["clifford", "clifford+t"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--limit", type=int, default=None, help="only the first N circuits (testing)")
    args = ap.parse_args()
    from superopt.classes import Partition
    from superopt.complete import Universe
    from superopt.ecc_dual import D, W
    from superopt.rules import classify
    from superopt.space import Space

    t0 = time.time()
    part = Partition(Space(3, 2, args.gates), 4, log=lambda *a: None)
    u = Universe(part, D, W)
    best = u.optimum(u.cls, "legacy")             # same ranking as the published rule extraction
    reducible = u.wf[best] < u.wf - 1e-12
    canon = u.canonical(None)
    nonred = reducible_windows(u, reducible)
    pick = np.flatnonzero(canon & reducible & (u.length >= 2))
    if args.limit:
        pick = pick[:args.limit]
    print(f"{args.gates}: {len(pick):,} canonical reducible circuits of size 2-4 "
          f"({time.time() - t0:.0f}s to build the partition)", flush=True)
    items = [(u.decode(g), u.decode(best[g])) for g in pick]
    chunks = [items[i:i + 400] for i in range(0, len(items), 400)]
    t = time.time()
    res = []
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap(_work, chunks)):
            res += r
            if (k + 1) % 50 == 0:
                print(f"  {len(res):,}/{len(items):,} compiled ({time.time() - t:.0f}s)", flush=True)
    rows, tally = [], Counter()
    for g, (lhs, rhs), (q, target) in zip(pick, items, res):
        found = q <= target + 1e-9
        kind = classify(tuple(int(x) for x in u.cost[best[g]]), tuple(int(x) for x in u.cost[g]))
        size = len(lhs)
        nr = bool(nonred[g])
        for key in [("all", size, kind), ("all", size, "any"), ("all", "any", "any"), ("all", "any", kind)] + \
                   ([("nonredundant", size, kind), ("nonredundant", size, "any"),
                     ("nonredundant", "any", "any")] if nr else []):
            tally[key + (found,)] += 1
        rows.append({"size": size, "kind": kind, "non_redundant": nr, "lhs": json.dumps(lhs), "rhs": json.dumps(rhs),
                     "qiskit_weighted": round(q, 4), "optimum_weighted": round(target, 4), "qiskit_finds": found})
    summary = []
    for key in sorted({k[:3] for k in tally}, key=str):
        n_found, n_miss = tally[key + (True,)], tally[key + (False,)]
        n = n_found + n_miss
        summary.append({"population": key[0], "size": key[1], "kind": key[2], "circuits": n,
                        "qiskit_misses": n_miss, "miss_rate_pct": round(100 * n_miss / n, 2)})
    out = {"gates": args.gates, "workers": args.workers, "seconds": round(time.time() - t0, 1),
           "seeds": [0, 1, 2], "basis": CLIFFORD_T, "circuits": len(rows), "summary": summary}
    if args.limit is None:
        tag = TAG[args.gates]
        with open(os.path.join(HERE, "results", f"census_{tag}.json"), "w") as fh:
            json.dump(out, fh, indent=1)
        with gzip.open(os.path.join(HERE, "results", f"census_{tag}.csv.gz"), "wt", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for s in summary:
        if s["kind"] == "any":
            print(f"  {s['population']:13} size {s['size']}: {s['circuits']:7,} circuits, Qiskit misses "
                  f"{s['qiskit_misses']:7,} ({s['miss_rate_pct']}%)")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
