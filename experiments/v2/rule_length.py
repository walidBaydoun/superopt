"""How much each rule length adds to the joint search, and what a slower feed-forward does to its gains.

Rule length: the joint search of Section 14 on the 180 suite circuits with smaller rule tables. Arms:
  o3       Qiskit O3 and the 4 passes
  none     no rules: the mapping with the shortest scheduled time
  le2..le5 rules, and alternative equal pieces, whose left side has at most 2..5 operations (le5: everything;
           the alternatives have 2 to 4 operations, so le4 and le5 use all of them)
  noalt    all rules, no alternatives
Feed-forward: on the dynamic circuits the outputs of o3, le5 and
  gates4   the joint search with gates in place of feed-forward (Section 16.1)
are scheduled again with a feed-forward of 0.6, 1.0, 2.0 and 3.45 us. They are not optimized again.
A cost that grows with the number of conditional blocks is not modeled.

  python experiments/v2/rule_length.py --part run --seeds 3 --workers 4
  python experiments/v2/rule_length.py --part summary

Seeds after the first run only on circuits whose joint search takes at most SLOW_S seconds in
results/mapping_search_rows.jsonl.gz. Needs the same inputs as mapping_search.py.
"""
import argparse
import gzip
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import mapping_search as M  # noqa: E402
import physical_search as P  # noqa: E402
from compare_tools import is_dynamic  # noqa: E402

RULES = ("none", "le2", "le3", "le4", "le5", "noalt")
DELAYS_US = (0.6, 1.0, 2.0, 3.45)
SLOW_S = 60
OUT = os.path.join(P.CKPT, "rule_length.jsonl")
ROWS = os.path.join(P.RESULTS, "rule_length_rows.jsonl.gz")
SUMMARY = os.path.join(P.RESULTS, "rule_length.json")
_TABLES = {}


class ShortAlternatives:
    """The alternatives of left sides with at most `length` operations."""

    def __init__(self, alternatives, length):
        self.alternatives, self.length, self.n_qubits = alternatives, length, alternatives.n_qubits

    def get(self, circuit):
        return self.alternatives.get(circuit) if len(circuit) <= self.length else []


def tables():
    """{arm: (rule table, alternatives)}."""
    if not _TABLES:
        import numpy as np
        from superopt.packed_table import PackedTable
        g = P._setup()
        full, alts = g["table"], g["alts"]
        length = np.searchsorted(np.array(full.offsets), full.keys // 3, side="right") - 1
        for n in (2, 3, 4):
            keep = length <= n
            _TABLES[f"le{n}"] = (PackedTable(full.keys[keep], full.values[keep], full.n_qubits),
                                 alts if n == 4 else ShortAlternatives(alts, n))
        _TABLES.update(le5=(full, alts), noalt=(full, None), none=(full, None))
    return _TABLES


def retimed(circ):
    """{feed-forward in us: duration in ns} of a compiled circuit."""
    import hardware as hw
    usual, out = hw.T_FF, {}
    try:
        for us in DELAYS_US:
            hw.T_FF = us * 1e-6
            out[str(us)] = round(hw.duration(circ) * 1e9, 1)
    finally:
        hw.T_FF = usual
    return out


def job(task):
    import hardware as hw
    from superopt.mapping_search import search_mappings
    key, path, seed, arm = task
    row, t = {"key": key, "seed": seed, "arm": arm}, time.time()
    try:
        pre = P.o3_circuit(key, path)
        if arm == "o3":
            out, d, _ = P.plain(pre, seed)
        elif arm == "gates4":
            out, d, _ = M._joint(pre, seed, gates=4)
        else:
            table, alts = tables()[arm]
            opts = {"versions": ("input",), "physical": False} if arm == "none" else {}
            out, d, _ = search_mappings(pre, hw.TARGET, seed, table, alts, measure=hw._own_passes, **opts)
        row["ns"] = round(d * 1e9, 1)
        if arm in ("o3", "le5", "gates4") and is_dynamic(pre):
            row.update(blocks=out.count_ops().get("if_else", 0), ff=retimed(out))
    except Exception as e:                                          # noqa: BLE001  (kept in the row)
        row["error"] = repr(e)[:300]
    row["s"] = round(time.time() - t, 1)
    return row


def run(seeds, workers, only=None):
    import multiprocessing as mp
    cost = {}
    with gzip.open(os.path.join(P.RESULTS, "mapping_search_rows.jsonl.gz"), "rt") as fh:
        for r in map(json.loads, fh):
            cost.setdefault(r["key"], []).append(r["joint_s"])
    cost = {k: sum(v) / len(v) for k, v in cost.items()}
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            done = {(r["key"], r["seed"], r["arm"]) for r in map(json.loads, fh) if "error" not in r}
    circuits = sorted((c for c in P.circuits() if not only or c[0] in only), key=lambda c: -cost[c[0]])
    dynamic = {k for k, p in circuits if is_dynamic(P.o3_circuit(k, p))}
    todo = [(k, p, s, arm) for s in seeds for k, p in circuits if s == 0 or cost[k] <= SLOW_S
            for arm in ("o3", *RULES, *(["gates4"] if k in dynamic else [])) if (k, s, arm) not in done]
    print(f"{len(todo)} runs, {workers} at once", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool, open(OUT, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(job, todo), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(i, r["key"], r["seed"], r["arm"], r.get("error", r.get("ns")), flush=True)


def family(key):
    return key.rsplit("_", 1)[0]


def interval(values, draws=100_000):
    """95% bootstrap interval of the mean of {circuit: value} when whole families are resampled."""
    import numpy as np
    groups = {}
    for key, v in values.items():
        groups.setdefault(family(key), []).append(v)
    total, size = np.array([sum(g) for g in groups.values()]), np.array([len(g) for g in groups.values()])
    pick = np.random.default_rng(0).integers(len(total), size=(draws, len(total)))
    return [round(float(x), 4) for x in np.percentile(total[pick].sum(1) / size[pick].sum(1), [2.5, 97.5])]


def describe(values):
    import statistics as st
    v = list(values.values())
    return {"circuits": len(v), "mean": round(st.mean(v), 4), "ci95_families": interval(values), "median": round(st.median(v), 4),
            "better_same_worse": [sum(x > .05 for x in v), sum(abs(x) <= .05 for x in v), sum(x < -.05 for x in v)]}


def summary():
    """Mean cut against O3 with the same seed: first over the seeds of a circuit, then over circuits."""
    if os.path.exists(OUT):
        with open(OUT) as fh:
            found = {(r["key"], r["seed"], r["arm"]): r for r in map(json.loads, fh) if "error" not in r}
        with gzip.GzipFile(ROWS, "wb", mtime=0) as fh:
            fh.write("".join(json.dumps(found[k]) + "\n" for k in sorted(found)).encode())
    with gzip.open(ROWS, "rt") as fh:
        rows = {(r["key"], r["seed"], r["arm"]): r for r in map(json.loads, fh)}
    seeds = {}
    for key, seed, arm in rows:
        if arm == "o3" and all((key, seed, a) in rows for a in RULES):
            seeds.setdefault(key, []).append(seed)

    def cuts(arm, keys, time_of=lambda r: r["ns"]):
        out = {}
        for k in keys:
            v = [100 * (1 - time_of(rows[k, s, arm]) / time_of(rows[k, s, "o3"])) for s in seeds[k] if (k, s, arm) in rows]
            out[k] = sum(v) / len(v)
        return out

    keys = sorted(seeds)
    dynamic = [k for k in keys if "ff" in rows[k, seeds[k][0], "o3"]]
    held_out = [k for k in keys if k not in M.DEVELOP]
    groups = {"all": keys, "held_out": held_out, "dynamic": dynamic, "not_dynamic": [k for k in keys if k not in dynamic]}
    out = {"runs": len(rows), "seeds_per_circuit": {str(n): sum(len(s) == n for s in seeds.values()) for n in sorted({len(s) for s in seeds.values()})},
           "rule_length": {}, "feed_forward": {}}
    for name, ks in groups.items():
        c = {arm: cuts(arm, ks) for arm in RULES}
        out["rule_length"][name] = {arm: describe(c[arm]) for arm in RULES}
        out["rule_length"][name]["steps"] = {f"{a}-{b}": describe({k: c[a][k] - c[b][k] for k in ks}) for a, b in
                                             (("le3", "le2"), ("le4", "le3"), ("le5", "le4"), ("le5", "noalt"), ("le5", "none"))}
    for name, ks in (("all", dynamic), ("held_out", [k for k in dynamic if k in held_out])):
        out["feed_forward"][name] = {arm: {str(us): describe(cuts(arm, ks, lambda r, us=us: r["ff"][str(us)])) for us in DELAYS_US}
                                     for arm in ("le5", "gates4")}
    out["conditional_blocks_seed_0"] = {k: {arm: rows[k, 0, arm]["blocks"] for arm in ("o3", "le5", "gates4")} for k in dynamic}
    out["dynamic_gain_us_seed_0"] = {k: round((rows[k, 0, "o3"]["ns"] - rows[k, 0, "le5"]["ns"]) / 1000, 3) for k in dynamic}
    with open(SUMMARY, "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["run", "summary"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    if args.part == "run":
        run(range(args.seeds), args.workers, args.only)
    else:
        print(json.dumps(summary(), indent=1))


if __name__ == "__main__":
    main()
