"""Complete coverage of the enumerated universe (extension 2).

The published pipeline proves one best rewrite per canonical circuit and builds ECC
groups from the rules found (union-find), which the report notes are "not complete
equivalence classes over the search universe". This script assigns every one of the
enumerated circuits (all lengths 0..4, all relabelings) to its exact class, then:

  1. counts distinct channels and how many circuits are already optimal, per length;
  2. (Clifford only) cross-checks the complete partition against the published
     database: every published rule must join two circuits of one exact class, and every
     published best rewrite must be the optimum of its class under the same ranking;
  3. builds complete ECC-W / ECC-K runtime tables (best strictly improving member of the
     complete class using only existing wires), and compares them with the published
     tables built from the incomplete groups.

    python experiments/v2/complete_coverage.py --gates clifford
    python experiments/v2/complete_coverage.py --gates clifford+t

Writes experiments/v2/results/coverage_<gates>.json, the complete runtime tables in
experiments/v2/rules/<gates>/ and per-circuit arrays in experiments/checkpoints/v2/.
"""
import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from superopt.classes import Partition  # noqa: E402
from superopt.complete import Universe, ecc_table, table_entries  # noqa: E402
from superopt.ecc_dual import D as DURATIONS, W as INT_WEIGHTS  # noqa: E402
from superopt.enumerate import COST_KEYS  # noqa: E402
from superopt.space import Space  # noqa: E402

TAG = {"clifford": "clifford", "clifford+t": "clifford_t"}


def log(*a):
    print(*a, flush=True)


def per_length_stats(u, classes, label):
    out = []
    best_w = u.optimum(classes, "weight")
    best_d = u.optimum(classes, "duration")
    for L in range(u.max_len + 1):
        lo, hi = u.offsets[L], u.offsets[L + 1]
        w, d = u.w[lo:hi], u.d[lo:hi]
        bw, bd = u.w[best_w[lo:hi]], u.d[best_d[lo:hi]]
        red_w, red_d = w > bw, d > bd
        row = {"context": label, "length": L, "circuits": int(hi - lo),
               "distinct_classes_hit": int(len(np.unique(classes[lo:hi]))),
               "weight_reducible": int(red_w.sum()), "duration_reducible": int(red_d.sum()),
               "weight_optimal_fraction": round(float(1 - red_w.mean()), 6),
               "duration_optimal_fraction": round(float(1 - red_d.mean()), 6)}
        if red_w.any():
            row["mean_weight_saving_pct_of_reducible"] = round(float(np.mean((w - bw)[red_w] / w[red_w]) * 100), 3)
        if red_d.any():
            row["mean_duration_saving_ns_of_reducible"] = round(float(np.mean((d - bd)[red_d]) / 1000), 3)
        out.append(row)
    return out


def t_stats(u, classes):
    """How often T can be removed or reduced (minimum T-count inside the exact class)."""
    perm = np.lexsort((u.tcount, classes))
    cs = classes[perm]
    starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
    min_t = np.empty(int(classes.max()) + 1, dtype=np.int64)
    min_t[cs[starts]] = u.tcount[perm[starts]]
    has_t = u.tcount > 0
    reducible = u.tcount > min_t[classes]
    return {"circuits_with_t": int(has_t.sum()),
            "t_count_reducible": int((has_t & reducible).sum()),
            "t_removable_entirely": int((has_t & (min_t[classes] == 0)).sum()),
            "classes_needing_t": int(np.sum(min_t > 0)),
            "classes_total": int(len(min_t))}


def compare_with_published(u, classes, dcls, log):
    """Every published rule joins one exact class; every best rewrite is its class optimum."""
    rules = json.load(open(os.path.join(ROOT, "experiments", "rules", "rules.json")))
    ctx_classes = {None: classes, 0: dcls[0], 1: dcls[1]}
    best_legacy = {c: u.optimum(ctx_classes[c], "legacy") for c in ctx_classes}
    same_class = 0
    first_seen = set()
    best_checked = best_match = 0
    mismatches = []
    for r in rules:
        i, j = u.global_index(r["lhs"]), u.global_index(r["rhs"])
        cl = ctx_classes[r["discard"]]
        if cl[i] == cl[j]:
            same_class += 1
        else:
            mismatches.append(("class", r["lhs"], r["rhs"], r["discard"]))
        key = (tuple(map(tuple, r["lhs"])), r["discard"])
        if key not in first_seen:            # the first rule of each (lhs, context) is its best rewrite
            first_seen.add(key)
            best_checked += 1
            b = best_legacy[r["discard"]][i]
            if r["discard"] is None:
                ok = b == j
            else:
                # discard rules were kept only when cheaper than the best plain rewrite, so the
                # published right side is the optimum of the discard class
                ok = b == j
            best_match += int(ok)
            if not ok:
                mismatches.append(("best", r["lhs"], r["rhs"], r["discard"], u.decode(b)))
    log(f"  published rules in one exact class: {same_class:,}/{len(rules):,}")
    log(f"  published best rewrites equal to the class optimum: {best_match:,}/{best_checked:,}")
    return {"published_rules": len(rules), "rules_within_one_exact_class": same_class,
            "best_rewrites_checked": best_checked, "best_rewrites_equal_to_class_optimum": best_match,
            "mismatches": [list(map(str, m)) for m in mismatches[:20]]}


def compare_ecc(u, entries, mode, log):
    """Published ECC table vs complete table: coverage and strict improvements."""
    name = "ecc_weight_rules.json" if mode == "weight" else "ecc_kingston_rules.json"
    pub = json.load(open(os.path.join(ROOT, "experiments", "rules", "copy_aware", name)))
    prim = "weighted_rhs" if mode == "weight" else "serial_ns_rhs"
    ours = {(tuple(map(tuple, e["lhs"])), e["discard"]): e for e in entries}
    covered = better = worse = 0
    for e in pub:
        k = (tuple(map(tuple, e["lhs"])), e["discard"])
        o = ours.get(k)
        if o is None:
            continue
        covered += 1
        pv = round(e[prim] * (10000 if mode == "weight" else 1000))
        ov = round(o[prim] * (10000 if mode == "weight" else 1000))
        better += int(ov < pv)
        worse += int(ov > pv)
    pub_keys = {(tuple(map(tuple, e["lhs"])), e["discard"]) for e in pub}
    new_keys = sum(1 for k in ours if k not in pub_keys)
    new_by_ctx = Counter(str(k[1]) for k in ours if k not in pub_keys)
    log(f"  {mode}: published {len(pub):,} entries, {covered:,} also in the complete table; "
        f"complete rhs strictly better on {better:,}, worse on {worse:,}; {new_keys:,} new left sides {dict(new_by_ctx)}")
    return {"published_entries": len(pub), "published_entries_in_complete_table": covered,
            "complete_strictly_better": better, "complete_worse": worse,
            "complete_entries": len(entries), "new_left_sides": new_keys,
            "new_left_sides_by_context": dict(new_by_ctx)}


def table_summary(entries):
    return {"entries": len(entries),
            "context_dependent": sum(e["discard"] is not None for e in entries),
            "copy_involving": sum(any(op[0] == "copy" for op in e["lhs"] + e["rhs"]) for e in entries),
            "t_involving": sum(any(op[0] in ("t", "tdg") for op in e["lhs"] + e["rhs"]) for e in entries),
            "by_kind": dict(Counter(e["kind"] for e in entries)),
            "by_size": {str(k): v for k, v in sorted(Counter(e["size"] for e in entries).items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", default="clifford+t", choices=["clifford", "clifford+t"])
    ap.add_argument("--max-len", type=int, default=4)
    args = ap.parse_args()
    tag = TAG[args.gates]
    t0 = time.time()
    res = {"gates": args.gates, "n_qubits": 3, "n_clbits": 2, "max_len": args.max_len}

    log(f"partition: {args.gates}, 3 qubits, 2 bits, length <= {args.max_len}")
    space = Space(3, 2, args.gates)
    part = Partition(space, args.max_len, log=log)
    res["alphabet_size"] = len(space.ops)
    res["partition"] = part.stats
    dcls, dstats = {}, {}
    for c in (0, 1):
        t = time.time()
        m, n_claims = part.discard_classes(c)
        dstats[c] = {"classes": int(m.max()) + 1, "merges_verified_exactly": n_claims,
                     "seconds": round(time.time() - t, 1)}
        dcls[c] = m
        log(f"  discard c{c}: {int(m.max()) + 1:,} classes ({n_claims:,} merges verified exactly)")
    res["discard_partition"] = {f"c{c}": v for c, v in dstats.items()}

    u = Universe(part, DURATIONS, INT_WEIGHTS)
    res["circuits"] = int(u.n)
    classes = u.cls
    ctx = {None: classes, 0: dcls[0][classes], 1: dcls[1][classes]}
    log(f"universe: {u.n:,} circuits, {part.n_classes:,} distinct channels")

    res["per_length"] = []
    for c, cl in ctx.items():
        res["per_length"] += per_length_stats(u, cl, "plain" if c is None else f"discard_c{c}")
    if args.gates == "clifford+t":
        res["t_gate"] = t_stats(u, classes)
        log(f"  T: {res['t_gate']}")

    if args.gates == "clifford" and args.max_len == 4:
        res["published_database_check"] = compare_with_published(u, classes, {0: ctx[0], 1: ctx[1]}, log)

    # complete runtime tables
    outdir = os.path.join(ROOT, "experiments", "v2", "rules", tag)
    os.makedirs(outdir, exist_ok=True)
    res["tables"] = {}
    canon = {c: u.canonical(c) for c in ctx}
    for mode in ("weight", "duration"):
        entries, compact = [], []
        prim = u.primary(mode)
        plain_best = {}
        for c, cl in ctx.items():
            lhs, rhs = ecc_table(u, cl, mode, discard=c, canonical=canon[c])
            if c is None:
                plain_best = dict(zip(lhs.tolist(), prim[rhs].tolist()))
            else:
                # the pass tries plain rules first, so a discard entry is only useful when it is
                # strictly better than the plain one (rules.py keeps discard rules on the same basis)
                keep = np.array([prim[j] < plain_best.get(i, prim[i]) for i, j in zip(lhs.tolist(), rhs.tolist())],
                                dtype=bool)
                lhs, rhs = lhs[keep], rhs[keep]
            entries += table_entries(u, lhs, rhs, mode, c, cl, INT_WEIGHTS)
            compact.append(np.stack([lhs, rhs, np.full(len(lhs), -1 if c is None else c)], axis=1))
        name = "ecc_weight_rules" if mode == "weight" else "ecc_kingston_rules"
        with gzip.open(os.path.join(outdir, name + ".json.gz"), "wt") as fh:
            json.dump(entries, fh, separators=(",", ":"))
        res["tables"][mode] = table_summary(entries)
        log(f"  complete {mode} table: {len(entries):,} entries {res['tables'][mode]['by_kind']}")
        if args.gates == "clifford" and args.max_len == 4:
            res["tables"][mode]["vs_published"] = compare_ecc(u, entries, mode, log)

    ck = os.path.join(ROOT, "experiments", "checkpoints", "v2")
    os.makedirs(ck, exist_ok=True)
    np.savez_compressed(os.path.join(ck, f"universe_{tag}.npz"), cls=classes, d0=dcls[0], d1=dcls[1],
                        offsets=np.array(u.offsets), parent=part.parent, op=part.op, level=part.level)
    res["seconds_total"] = round(time.time() - t0, 1)
    with open(os.path.join(HERE, "results", f"coverage_{tag}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"done in {res['seconds_total']}s")


if __name__ == "__main__":
    main()
