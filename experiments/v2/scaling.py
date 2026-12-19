"""Beyond three qubits (extension 3): how the search scales, and what it adds.

Part "universe": the exact class partition (classes.py) for n = 1..4 qubits (and 5 up
to length 3), 2 classical bits, both gate sets. Per length: circuits enumerated,
distinct channels, time and peak memory. Each configuration runs in its own process
so the peak working set is measured cleanly.

Part "rules4": what 4-qubit rules add. For every canonical circuit of length <= 4 on
4 qubits that touches all 4 qubits and has a strictly cheaper exact equivalent, run
both matchers (window and dependency graph) with the complete 3-qubit Clifford+T table
(matches of at most 3 qubits, as on the benchmarks) and check whether they reach the
4-qubit optimum. The shortfall is exactly the value of going to 4-qubit rules at this
length.

    python experiments/v2/scaling.py --part universe
    python experiments/v2/scaling.py --part rules4 [--workers 16]
"""
import os

# one BLAS thread per process: the pools run many processes (OpenBLAS otherwise reserves
# buffers for every hardware thread in every worker and can exhaust memory)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import gzip
import json
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

RESULTS = os.path.join(HERE, "results")


# ---------------- part 1: universe scaling ----------------

def _universe_job(args):
    n, gates, max_len = args
    import psutil
    from superopt.classes import Partition
    from superopt.space import Space
    t = time.time()
    sp = Space(n, 2, gates)
    part = Partition(sp, max_len, log=lambda *a: None)
    n_ops = len(sp.ops)
    peak = psutil.Process().memory_info().peak_wset / 2**20
    rows, cum_t, cum_cls = [], 0.0, 1
    for lev in part.stats["levels"]:
        cum_t += lev["seconds"]
        cum_cls += lev["new_classes"]
        L = lev["level"]
        rows.append({"n_qubits": n, "n_clbits": 2, "gates": gates, "alphabet": n_ops, "length": L,
                     "channel_dim": sp.size, "circuits_up_to_length": sum(n_ops ** j for j in range(L + 1)),
                     "distinct_channels_up_to_length": cum_cls, "new_channels_at_length": lev["new_classes"],
                     "search_seconds_cumulative": round(cum_t, 1)})
    rows[-1]["verify_seconds"] = part.stats["seconds_verify"]
    rows[-1]["total_seconds"] = round(time.time() - t, 1)
    rows[-1]["peak_memory_mib"] = round(peak, 1)
    return rows


def part_universe(args):
    configs = [(n, g, 4) for n in (1, 2, 3, 4) for g in ("clifford", "clifford+t")]
    configs += [(5, g, 3) for g in ("clifford", "clifford+t")]
    out = []
    ctx = get_context("spawn")
    for cfg in configs:
        with ctx.Pool(1) as pool:                 # fresh process per configuration (clean peak memory)
            rows = pool.apply(_universe_job, (cfg,))
        out += rows
        last = rows[-1]
        print(f"n={cfg[0]} {cfg[1]:10} L<={cfg[2]}: {last['circuits_up_to_length']:>12,} circuits, "
              f"{last['distinct_channels_up_to_length']:>10,} channels, {last['total_seconds']:>8}s, "
              f"{last['peak_memory_mib']:>8} MiB", flush=True)
        with open(os.path.join(RESULTS, "scaling_universe.json"), "w") as fh:
            json.dump(out, fh, indent=1)


# ---------------- part 2: what 4-qubit rules add ----------------

_REWRITERS = None


def _init_rewriter(table_path):
    global _REWRITERS
    from superopt.graph_rewrite import GraphRewriter
    from superopt.rewrite_pass import Rewriter, load_rules
    with gzip.open(table_path, "rt") as fh:
        rules = [r for r in json.load(fh) if r["discard"] is None]
    table = load_rules(rules)
    _REWRITERS = {"window": Rewriter(table), "graph": GraphRewriter(table, objective="weight")}


def _rewrite_job(chunk):
    from superopt.rewrite_pass import _item_from_op
    out = {name: [] for name in _REWRITERS}
    for circ in chunk:
        for name, rw in _REWRITERS.items():
            items = [_item_from_op(op) for op in circ]
            rw.rewrite_items(items, allow_discard=False)
            out[name].append(tuple(it.op for it in items))
    return out


def part_rules4(args):
    from superopt.classes import Partition
    from superopt.complete import Universe
    from superopt.ecc_dual import D, W
    from superopt.enumerate import COST_KEYS, op_cost
    from superopt.space import Space

    t0 = time.time()
    sp = Space(4, 2, "clifford+t")
    part = Partition(sp, 4, log=lambda *a: print(*a, flush=True))
    u = Universe(part, D, W)
    print(f"universe: {u.n:,} circuits, {part.n_classes:,} channels ({time.time() - t0:.0f}s)", flush=True)
    best = u.optimum(u.cls, "weight")
    reducible = u.w[best] < u.w
    all_q = (u.mask.astype(np.int64) & 0b1111) == 0b1111
    canon = u.canonical(None)
    pick = np.flatnonzero(canon & reducible & all_q)
    print(f"canonical, reducible, touching all 4 qubits: {len(pick):,} ({time.time() - t0:.0f}s)", flush=True)
    circuits = [u.decode(g) for g in pick]
    table = os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_weight_rules.json.gz")
    chunks = [circuits[i:i + 2000] for i in range(0, len(circuits), 2000)]
    res = {"window": [], "graph": []}
    with get_context("spawn").Pool(args.workers, initializer=_init_rewriter, initargs=(table,)) as pool:
        for r in pool.imap(_rewrite_job, chunks):
            for name in res:
                res[name] += r[name]
    wvec = np.array([W[k] for k in COST_KEYS])
    w_opt = u.w[best[pick]]
    w_before = u.w[pick]
    lengths = u.length[pick]
    rng = np.random.default_rng(435)
    sample = rng.choice(len(pick), size=min(2000, len(pick)), replace=False)
    out = {"space": "4 qubits, 2 bits, Clifford+T, length <= 4", "circuits": int(u.n),
           "channels": int(part.n_classes), "canonical_reducible_all_4_qubits": int(len(pick)),
           "table": "complete 3-qubit Clifford+T ECC-W, plain entries", "matchers": {}}
    for name, after in res.items():
        # exact check on a sample: the 3-qubit pass output is equivalent to the input (4-qubit space)
        assert all(sp.equivalent(circuits[i], after[i]) for i in sample), f"{name}: rewrite changed a channel"
        w_after = np.array([sum(int(np.dot(op_cost(op), wvec)) for op in c) for c in after])
        reached = w_after <= w_opt
        improved = w_after < w_before
        gap = (w_after - w_opt)[~reached]
        out["matchers"][name] = {
            "optimum_reached_with_3q_rules": int(reached.sum()),
            "improved_but_not_optimal": int((improved & ~reached).sum()),
            "not_improved_by_3q_rules": int((~improved).sum()),
            "mean_remaining_gap_weight_pct": round(float(np.mean(gap / w_before[~reached]) * 100), 3) if gap.size else 0.0,
            "by_length": {int(L): {"circuits": int(np.sum(lengths == L)),
                                   "optimum_reached_with_3q_rules": int(np.sum(reached & (lengths == L))),
                                   "improved_but_not_optimal": int(np.sum(improved & ~reached & (lengths == L))),
                                   "not_improved": int(np.sum(~improved & (lengths == L)))}
                          for L in np.unique(lengths)},
            "exact_spot_check": int(len(sample)),
            "examples_needing_4q_rules": [[list(map(list, circuits[i])), list(map(list, u.decode(best[pick[i]])))]
                                          for i in np.flatnonzero(~improved)[:20]]}
    out["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(RESULTS, "scaling_rules4.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: ({m: {kk: vv for kk, vv in v.items() if kk != "examples_needing_4q_rules"}
                           for m, v in out[k].items()} if k == "matchers" else out[k]) for k in out}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["universe", "rules4"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    {"universe": part_universe, "rules4": part_rules4}[args.part](args)


if __name__ == "__main__":
    main()
