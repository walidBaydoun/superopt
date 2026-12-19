"""Beyond three qubits (extension 3): how the search scales, and what it adds.

Part "universe": the class partition for n = 1..4 qubits at length <= 4 (and 5 qubits
at length <= 3), 2 classical bits, both gate sets, with exact channels (classes.py, up
to 3 qubits) and with modular fingerprints (modular.py, any width). Per length:
circuits enumerated, distinct classes, time and peak memory; where both methods run,
they must give the same partition of every circuit. Each configuration runs in its own
process so the peak working set is measured cleanly.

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
    n, gates, max_len, method = args
    import psutil
    from superopt.space import Space
    t = time.time()
    sp = Space(n, 2, gates)
    if method == "exact":
        from superopt.classes import Partition
        part = Partition(sp, max_len, log=lambda *a: None)
    else:
        from superopt.modular import ModularPartition
        part = ModularPartition(sp, max_len, log=lambda *a: None)
    n_ops = len(sp.ops)
    peak = psutil.Process().memory_info().peak_wset / 2**20
    rows, cum_t, cum_cls = [], 0.0, 1
    for lev in part.stats["levels"]:
        cum_t += lev["seconds"]
        cum_cls += lev["new_classes"]
        L = lev["level"]
        rows.append({"method": method, "n_qubits": n, "n_clbits": 2, "gates": gates, "alphabet": n_ops,
                     "length": L, "state_dim": sp.size,
                     "circuits_up_to_length": sum(n_ops ** j for j in range(L + 1)),
                     "distinct_channels_up_to_length": cum_cls, "new_channels_at_length": lev["new_classes"],
                     "search_seconds_cumulative": round(cum_t, 1)})
    if method == "exact":
        rows[-1]["verify_seconds"] = part.stats["seconds_verify"]
    rows[-1]["total_seconds"] = round(time.time() - t, 1)
    rows[-1]["peak_memory_mib"] = round(peak, 1)
    # classes of every circuit, for the agreement check between the two methods
    sig = None
    if method == "exact" or n <= 3:
        sig = [part.circuit_classes(L) for L in range(max_len + 1)]
    return rows, sig


def part_universe(args):
    """Exact channels (classes.py) up to 3 qubits, modular fingerprints (modular.py) up to 5."""
    import numpy as np
    configs = []
    for n in (1, 2, 3):
        for g in ("clifford", "clifford+t"):
            configs += [(n, g, 4, "exact"), (n, g, 4, "modular")]
    for n in (4,):
        for g in ("clifford", "clifford+t"):
            configs.append((n, g, 4, "modular"))
    for g in ("clifford", "clifford+t"):
        configs.append((5, g, 3, "modular"))
    out, sigs, agree = [], {}, {}
    ctx = get_context("spawn")
    for cfg in configs:
        with ctx.Pool(1) as pool:                 # fresh process per configuration (clean peak memory)
            rows, sig = pool.apply(_universe_job, (cfg,))
        out += rows
        if sig is not None:
            key = cfg[:3]
            if key in sigs:                       # same partition of every circuit from both methods?
                same = True
                for a, b in zip(sigs[key], sig):
                    pairs = np.unique(np.stack([a, b], 1), axis=0)
                    same &= len(pairs) == len(np.unique(a)) == len(np.unique(b))
                agree[f"n={key[0]} {key[1]} L<={key[2]}"] = bool(same)
                assert same, f"exact and modular partitions differ for {key}"
            else:
                sigs[key] = sig
        last = rows[-1]
        print(f"n={cfg[0]} {cfg[1]:10} L<={cfg[2]} {cfg[3]:7}: {last['circuits_up_to_length']:>12,} circuits, "
              f"{last['distinct_channels_up_to_length']:>10,} channels, {last['total_seconds']:>8}s, "
              f"{last['peak_memory_mib']:>8} MiB", flush=True)
        with open(os.path.join(RESULTS, "scaling_universe.json"), "w") as fh:
            json.dump({"rows": out, "exact_equals_modular": agree}, fh, indent=1)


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
    """Rewrite each circuit with both matchers, and prove circuit == its 4-qubit optimum exactly."""
    from superopt import kraus
    from superopt.rewrite_pass import _item_from_op
    out = {name: [] for name in _REWRITERS}
    out["optimum_proved"] = []
    for circ, best in chunk:
        for name, rw in _REWRITERS.items():
            items = [_item_from_op(op) for op in circ]
            rw.rewrite_items(items, allow_discard=False)
            out[name].append(tuple(it.op for it in items))
        out["optimum_proved"].append(kraus.equivalent(circ, best))
    return out


def part_rules4(args):
    from superopt.complete import Universe
    from superopt.ecc_dual import D, W
    from superopt.enumerate import COST_KEYS, op_cost
    from superopt.modular import ModularPartition
    from superopt.space import Space

    t0 = time.time()
    sp = Space(4, 2, "clifford+t")
    part = ModularPartition(sp, 4, log=lambda *a: print(*a, flush=True))
    u = Universe(part, D, W)
    print(f"universe: {u.n:,} circuits, {part.n_classes:,} channels ({time.time() - t0:.0f}s)", flush=True)
    best = u.optimum(u.cls, "weight")
    reducible = u.w[best] < u.w
    all_q = (u.mask.astype(np.int64) & 0b1111) == 0b1111
    canon = u.canonical(None)
    pick = np.flatnonzero(canon & reducible & all_q)
    print(f"canonical, reducible, touching all 4 qubits: {len(pick):,} ({time.time() - t0:.0f}s)", flush=True)
    circuits = [u.decode(g) for g in pick]
    optima = [u.decode(g) for g in best[pick]]
    table = os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_weight_rules.json.gz")
    pairs = list(zip(circuits, optima))
    chunks = [pairs[i:i + 2000] for i in range(0, len(pairs), 2000)]
    res = {"window": [], "graph": [], "optimum_proved": []}
    with get_context("spawn").Pool(args.workers, initializer=_init_rewriter, initargs=(table,)) as pool:
        for r in pool.imap(_rewrite_job, chunks):
            for name in res:
                res[name] += r[name]
    # the optima come from fingerprint grouping; every one is proved exactly here
    assert all(res.pop("optimum_proved")), "a fingerprint class was not a true class"
    wvec = np.array([W[k] for k in COST_KEYS])
    w_opt = u.w[best[pick]]
    w_before = u.w[pick]
    lengths = u.length[pick]
    rng = np.random.default_rng(435)
    sample = rng.choice(len(pick), size=min(2000, len(pick)), replace=False)
    out = {"space": "4 qubits, 2 bits, Clifford+T, length <= 4", "circuits": int(u.n),
           "classes": int(part.n_classes), "grouping": "modular fingerprints (modular.py)",
           "canonical_reducible_all_4_qubits": int(len(pick)),
           "optimum_proved_exactly": int(len(pick)), "proof": "Kraus-Gram (kraus.py)",
           "table": "complete 3-qubit Clifford+T ECC-W, plain entries", "matchers": {}}
    for name, after in res.items():
        # exact check on a sample: the 3-qubit pass output is equivalent to the input (4-qubit space)
        assert all(sp.equivalent(circuits[i], after[i]) for i in sample), f"{name}: rewrite changed a channel"
        assert all(u.w[pick[i]] >= sum(int(np.dot(op_cost(op), wvec)) for op in after[i]) for i in sample)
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
