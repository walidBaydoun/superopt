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

  4. (Clifford+T) also a fault-tolerant table: T-count first, then weight;
  5. proves every entry of every table exactly and independently (Kraus-Gram
     certificates, kraus.py), so no table entry rests on the grouping alone.

    python experiments/v2/complete_coverage.py --gates clifford
    python experiments/v2/complete_coverage.py --gates clifford+t
    python experiments/v2/complete_coverage.py --gates clifford+t --n-qubits 4

Up to 3 qubits the classes come from exact channels (classes.py); from 4 qubits, where
an exact channel is 1024 x 1024, from modular fingerprints (modular.py), which never
split a class and are cross-checked against the exact partition at 3 qubits.

Writes experiments/v2/results/coverage_<gates>[_<n>q].json, the complete runtime tables
in experiments/v2/rules/<gates>[_<n>q]/ and per-circuit arrays in experiments/checkpoints/v2/.
"""
import argparse
import gzip
import io
from multiprocessing import get_context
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
from superopt.circuit import OP_ARGS  # noqa: E402
from superopt.complete import Universe, ecc_table, table_entries  # noqa: E402
from superopt.ecc_dual import D as DURATIONS, W as INT_WEIGHTS  # noqa: E402
from superopt.enumerate import COST_KEYS, Alphabet  # noqa: E402
from superopt.modular import ModularPartition  # noqa: E402
from superopt.space import Space  # noqa: E402

TABLE_NAME = {"weight": "ecc_weight_rules", "duration": "ecc_kingston_rules", "tcount": "ecc_ft_rules"}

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


def _wires(ops):
    qs, cs = set(), set()
    for op in ops:
        for kind, x in zip(OP_ARGS[op[0]], op[1:]):
            (qs if kind == "q" else cs).add(x)
    return qs, cs


def connected(ops):
    """True if the ops are linked through shared qubits and bits (one window's worth)."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for op in ops:
        ws = [(kind, x) for kind, x in zip(OP_ARGS[op[0]], op[1:])]
        for w in ws[1:]:
            parent[find(ws[0])] = find(w)
        find(ws[0])
    return len({find(w) for w in parent}) <= 1


def tcount(ops):
    return sum(op[0] in ("t", "tdg") for op in ops)


def width_summary(entries, n):
    """Entries whose left side uses all n qubits: the only ones width n adds (Lemma 1)."""
    full = [e for e in entries if len(_wires(e["lhs"])[0]) == n]
    return {"lhs_using_all_qubits": len(full),
            "of_which_connected": sum(connected(e["lhs"]) for e in full),
            "of_which_with_t": sum(any(op[0] in ("t", "tdg") for op in e["lhs"] + e["rhs"]) for e in full),
            "of_which_with_t_connected": sum(any(op[0] in ("t", "tdg") for op in e["lhs"] + e["rhs"])
                                             and connected(e["lhs"]) for e in full),
            "of_which_reduce_t_count": sum(tcount(e["rhs"]) < tcount(e["lhs"]) for e in full),
            "examples": [[e["lhs"], e["rhs"], e["discard"]] for e in full
                         if connected(e["lhs"])][:10] or [[e["lhs"], e["rhs"], e["discard"]] for e in full][:10]}


def orbit_key(alpha3, lhs, discard):
    """Relabeling-orbit key of a circuit on at most 3 qubits (to compare tables of two widths)."""
    qmap, cmap = {}, {}
    local = []
    for op in lhs:
        args = [(qmap if kind == "q" else cmap).setdefault(x, len(qmap if kind == "q" else cmap))
                for kind, x in zip(OP_ARGS[op[0]], op[1:])]
        local.append((op[0], *args))
    d = None if discard is None else cmap[discard]
    canon, dc, _ = alpha3.canonical(local, d)
    return tuple(canon), dc


def compare_narrower(entries, mode, gates, n, log):
    """Lemma 1 check: the entries of the width-n table whose left side uses < n qubits are
    exactly the (n-1)-qubit table, with the same optimal cost."""
    path = os.path.join(ROOT, "experiments", "v2", "rules", TAG[gates] + ("" if n - 1 == 3 else f"_{n - 1}q"),
                        TABLE_NAME[mode] + ".json.gz")
    if n - 1 != 3 or not os.path.exists(path):
        return None
    alpha3 = Alphabet(3, gates)
    prim = "weighted_rhs" if mode == "weight" else "serial_ns_rhs"
    with gzip.open(path, "rt") as fh:
        narrow = {orbit_key(alpha3, e["lhs"], e["discard"]): e for e in json.load(fh)}
    wide = {orbit_key(alpha3, e["lhs"], e["discard"]): e for e in entries if len(_wires(e["lhs"])[0]) < n}
    same_keys = set(narrow) == set(wide)
    cost_equal = sum(1 for k in narrow.keys() & wide.keys()
                     if (tcount(narrow[k]["rhs"]), narrow[k][prim]) == (tcount(wide[k]["rhs"]), wide[k][prim]))
    out = {"narrower_table_entries": len(narrow), "entries_using_fewer_qubits": len(wide),
           "same_left_sides": same_keys, "same_optimal_cost": cost_equal}
    log(f"  vs {n - 1}-qubit {mode} table: {out}")
    return out


def _certify_job(chunk):
    from superopt import kraus
    return [kraus.equivalent(a, b, d) for a, b, d in chunk]


def certify(triples, workers, log):
    """Prove every (lhs, rhs, discard) exactly with Kraus-Gram certificates."""
    t = time.time()
    triples = sorted(triples)
    chunks = [triples[i:i + 5000] for i in range(0, len(triples), 5000)]
    ok = 0
    refuted = []
    with get_context("spawn").Pool(workers) as pool:
        for chunk, res in zip(chunks, pool.imap(_certify_job, chunks)):
            for tr, r in zip(chunk, res):
                ok += r
                if not r:
                    refuted.append(tr)
    log(f"  Kraus-Gram certificates: {ok:,}/{len(triples):,} proved ({time.time() - t:.0f}s)")
    return {"distinct_rewrites": len(triples), "proved": ok, "refuted": len(refuted),
            "refuted_examples": [list(map(str, r)) for r in refuted[:10]], "seconds": round(time.time() - t, 1)}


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
    ap.add_argument("--n-qubits", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=4)
    ap.add_argument("--grouping", choices=["exact", "modular"], default=None,
                    help="default: exact up to 3 qubits, modular beyond")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    n = args.n_qubits
    grouping = args.grouping or ("exact" if n <= 3 else "modular")
    tag = TAG[args.gates] + ("" if n == 3 else f"_{n}q")
    t0 = time.time()
    res = {"gates": args.gates, "n_qubits": n, "n_clbits": 2, "max_len": args.max_len, "grouping": grouping}

    log(f"partition ({grouping}): {args.gates}, {n} qubits, 2 bits, length <= {args.max_len}")
    space = Space(n, 2, args.gates)
    part = (Partition if grouping == "exact" else ModularPartition)(space, args.max_len, log=log)
    res["alphabet_size"] = len(space.ops)
    res["partition"] = part.stats
    dcls, dstats = {}, {}
    for c in (0, 1):
        t = time.time()
        m, n_claims = part.discard_classes(c)
        dstats[c] = {"classes": int(m.max()) + 1, "merged_classes": n_claims,
                     "merges_verified_exactly": grouping == "exact", "seconds": round(time.time() - t, 1)}
        dcls[c] = m
        log(f"  discard c{c}: {int(m.max()) + 1:,} classes ({n_claims:,} merges)")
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

    if args.gates == "clifford" and args.max_len == 4 and n == 3:
        res["published_database_check"] = compare_with_published(u, classes, {0: ctx[0], 1: ctx[1]}, log)

    # complete runtime tables
    outdir = os.path.join(ROOT, "experiments", "v2", "rules", tag)
    os.makedirs(outdir, exist_ok=True)
    res["tables"] = {}
    canon = {c: u.canonical(c) for c in ctx}
    modes = ("weight", "duration") + (("tcount",) if args.gates == "clifford+t" else ())
    triples = set()
    for mode in modes:
        entries = []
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
        for e in entries:
            triples.add((tuple(e["lhs"]), tuple(e["rhs"]), e["discard"]))
        # mtime=0: the same table always gives the same bytes
        with gzip.GzipFile(os.path.join(outdir, TABLE_NAME[mode] + ".json.gz"), "wb", mtime=0) as gz, \
                io.TextIOWrapper(gz, encoding="utf-8") as fh:
            json.dump(entries, fh, separators=(",", ":"))
        res["tables"][mode] = table_summary(entries)
        res["tables"][mode]["using_all_qubits"] = width_summary(entries, n)
        log(f"  complete {mode} table: {len(entries):,} entries {res['tables'][mode]['by_kind']}; "
            f"left side uses all {n} qubits: {res['tables'][mode]['using_all_qubits']['lhs_using_all_qubits']:,}")
        if mode == "tcount":
            res["tables"][mode]["reduce_t_count"] = sum(tcount(e["rhs"]) < tcount(e["lhs"]) for e in entries)
        if args.gates == "clifford" and args.max_len == 4 and n == 3:
            res["tables"][mode]["vs_published"] = compare_ecc(u, entries, mode, log)
        if n > 3:
            res["tables"][mode]["vs_narrower"] = compare_narrower(entries, mode, args.gates, n, log)
    res["certificates"] = certify(triples, args.workers, log)
    assert res["certificates"]["refuted"] == 0, "a table entry failed its exact proof"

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
