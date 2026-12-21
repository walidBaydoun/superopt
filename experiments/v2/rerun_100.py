"""The 100-benchmark evaluation with the superopt 2.0 rule tables and both matchers.

Same suite, same matched Clifford+T preprocessing, same Kingston mapping (best of seeds
0-2) and the same output check as benchmarks/run_extended_100.py; only the rule table
and the matcher change. Pipelines (TABLE x MATCHER):

  matched_o3_dyn, whole_only        references, recompiled (must reproduce the published numbers)
  ecc_weight, ecc_kingston          published Clifford tables, window matcher (must reproduce)
  ecc_kingston_complete             complete Clifford ECC-K table (complete classes, no T)
  ecc_weight_complete_t             complete Clifford+T ECC-W table
  ecc_kingston_complete_t           complete Clifford+T ECC-K table
  ecc_ft_complete_t                 complete Clifford+T fault-tolerant table (T-count first, then weight)
  <table>_graph                     the same table with the dependency-graph matcher
  ecc_kingston[_graph]_whole,       the ECC-K pipelines followed by the whole-program methods
  ecc_kingston_complete_t[_graph]_whole   (ecc_kingston_whole must reproduce ECC+WHOLE)

Every mapped output is checked against the ideal distribution (atol 1e-9), every
applied rewrite is re-verified exactly, and every rule pass's rewrite record is replayed
by the independent checker (certify.py), which proves the logical output equal to the
logical input. Two cost models are reported: the Kingston model (duration and error
weight; T is a virtual rz there, 0 ps) and a fault-tolerant one, the logical T-count
(t_count). Durations only; no noise simulation.

    python experiments/v2/rerun_100.py [--workers 4]      (about 1.4 GB per worker)
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(1, ROOT)

TABLES = {
    "ecc_weight": os.path.join(ROOT, "experiments", "rules", "copy_aware", "ecc_weight_rules.json"),
    "ecc_kingston": os.path.join(ROOT, "experiments", "rules", "copy_aware", "ecc_kingston_rules.json"),
    "ecc_kingston_complete": os.path.join(ROOT, "experiments", "v2", "rules", "clifford", "ecc_kingston_rules.json.gz"),
    "ecc_weight_complete_t": os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_weight_rules.json.gz"),
    "ecc_kingston_complete_t": os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_kingston_rules.json.gz"),
    "ecc_ft_complete_t": os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_ft_rules.json.gz"),
}
_PASSES = None


MATCHERS = ("window", "graph")
WHOLE = ("ecc_kingston", "ecc_kingston_complete_t")    # tables whose ECC-K output also gets WHOLE


def _init():
    global _PASSES
    from superopt.rewrite_pass import DynamicRulesPass, load_rules, rules_objective
    _PASSES = {}
    for name, path in TABLES.items():
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            rules = json.load(fh)
        objective = rules_objective(rules)
        table = load_rules(rules)
        del rules
        for matcher in MATCHERS:
            label = name if matcher == "window" else f"{name}_graph"
            _PASSES[label] = (name, DynamicRulesPass(table, matcher=matcher, objective=objective))


def _job(index):
    import hardware as hw
    import run_ecc_kingston as e
    import run_extended_100 as r
    from qiskit.transpiler import PassManager
    from superopt.certify import Checker
    from superopt.reverify import check_windows
    name, original = e.suite_extended()[index]
    n, m = original.num_qubits, original.num_clbits
    ideal = e.output_distribution(original, n, m)
    rows = []

    def tcount(circ):
        ops = circ.count_ops()
        return ops.get("t", 0) + ops.get("tdg", 0)

    def record(label, mapped, post, rewrites, ms, t_count, certified=None):
        ok = r.distribution(mapped, post, ideal)
        if not ok:
            raise AssertionError(f"{name}/{label}: output changed")
        counts = hw.counts_of(mapped)
        rows.append(dict(benchmark=name, pipeline=label, logical_qubits=n, classical_bits=m, **counts,
                         duration_ns=round(hw.duration(mapped) * 1e9, 3),
                         weighted_cost=e.weighted_physical_cost(counts), rule_rewrites=rewrites,
                         compile_ms=round(ms, 1), output_match=ok, post_processing=post is not None,
                         t_count=t_count, certified=certified))

    t = time.perf_counter()
    pre = e.transpile(original, basis_gates=e.CLIFFORD_T, optimization_level=3, seed_transpiler=0)
    matched = hw.to_device(pre)
    matched_ms = (time.perf_counter() - t) * 1000
    record("matched_o3_dyn", matched, None, 0, matched_ms, tcount(pre))
    t = time.perf_counter()
    _, mapped, post = r.whole(pre, matched)
    record("whole_only", mapped, post, 0, (time.perf_counter() - t) * 1000 + matched_ms, tcount(pre))
    checker = Checker()
    for label, (table, rp) in _PASSES.items():
        t = time.perf_counter()
        pm = PassManager([rp])
        logical = pm.run(pre.copy())
        log = pm.property_set["dynamic_rules_log"] or []
        if not check_windows(log):
            raise AssertionError(f"{name}/{label}: a rewrite window failed exact re-verification")
        physical = hw.to_device(logical)
        ms = (time.perf_counter() - t) * 1000
        cert = pm.property_set["dynamic_rules_certificate"]
        certified = checker.check(cert)            # raises CertificateError if the record is wrong
        record(label, physical, None, len(log), ms, tcount(logical), certified)
        if table in WHOLE:
            t = time.perf_counter()
            _, mapped, post = r.whole(logical, physical)
            record(f"{label}_whole", mapped, post, len(log), (time.perf_counter() - t) * 1000 + ms,
                   tcount(logical), certified)
    return index, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    args = ap.parse_args()
    import hardware
    hardware.share_threads(args.workers)      # Qiskit's threads split between the workers
    idx = args.only if args.only is not None else list(range(100))
    t0 = time.time()
    results = {}
    with get_context("spawn").Pool(args.workers, initializer=_init) as pool:
        for i, rows in pool.imap_unordered(_job, idx):
            results[i] = rows
            print(f"  [{len(results):3}/{len(idx)}] {rows[0]['benchmark']}: " +
                  ", ".join(f"{x['pipeline']}={x['duration_ns']:.0f}" for x in rows), flush=True)
    rows = [row for i in sorted(results) for row in results[i]]
    name = "rerun_100.csv" if args.only is None else "rerun_100_partial.csv"
    with open(os.path.join(HERE, "results", name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
