"""Independent verification of every benchmark output (logical input vs logical output).

For each of the 100 benchmarks and each rule pipeline of rerun_100.py (every table, both
matchers), the logical circuit after the rule pass is compared with the logical circuit
before it (the matched O3 Clifford+T circuit) by three methods that share no code:

  certificate  the pass's rewrite record, replayed by certify.Checker, with every
               rewrite window proved exactly by Kraus-Gram certificates (kraus.py);
               a proof by construction, at any width
  qcec         MQT QCEC with its dynamic-circuit transformation (all quantum inputs)
  modcheck     exact randomized check in arithmetic mod a prime (modcheck.py): all
               quantum inputs, classical register starting at 0, rz angles as random
               symbols; up to about 11 qubits

Feynman path sums (feynver) were planned as a second opinion where QCEC does not
decide; they are not used: feynver checks unitary Clifford+T circuits and has no
measurement, reset or feed-forward, which every one of these circuits has, and it needs
a Haskell toolchain that this machine does not have. modcheck takes that role.

Distinct outputs are checked once (many pipelines give the same circuit).

    python experiments/v2/verify_outputs.py [--workers 4]
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from multiprocessing import get_context  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(ROOT, "benchmarks"))
sys.path.insert(2, ROOT)

import rerun_100  # noqa: E402


def _key(circ):
    from qiskit import qasm3
    try:
        return qasm3.dumps(circ)
    except Exception:  # noqa: BLE001
        return repr([(i.operation.name, [circ.find_bit(q).index for q in i.qubits],
                      [circ.find_bit(c).index for c in i.clbits], i.operation.params) for i in circ.data])


def _job(args):
    index, qcec_timeout = args
    import run_ecc_kingston as e
    from qiskit.transpiler import PassManager
    from superopt import modcheck
    from superopt.certify import Checker
    from superopt.reverify import qcec_verdict
    name, original = e.suite_extended()[index]
    pre = e.transpile(original, basis_gates=e.CLIFFORD_T, optimization_level=3, seed_transpiler=0)
    checker = Checker()
    seen = {}
    rows = []
    for label, (_, rp) in rerun_100._PASSES.items():
        pm = PassManager([rp])
        logical = pm.run(pre.copy())
        cert = pm.property_set["dynamic_rules_certificate"]
        k = _key(logical)
        if k in seen:
            rows.append(dict(seen[k], pipeline=label, duplicate_of=seen[k]["pipeline"]))
            continue
        row = {"benchmark": name, "pipeline": label, "duplicate_of": "", "qubits": pre.num_qubits,
               "clbits": pre.num_clbits, "ops_in": len(pre.data), "ops_out": len(logical.data),
               "rewrites": len(cert["records"]), "changed": k != _key(pre)}
        t = time.perf_counter()
        try:
            row["certificate"] = "proved" if checker.check(cert) else "failed"
        except AssertionError as err:
            row["certificate"] = f"failed: {err}"
        row["certificate_s"] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        row["qcec"] = qcec_verdict(pre, logical, timeout=qcec_timeout)
        row["qcec_s"] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        try:
            row["modcheck"] = modcheck.equivalent(pre, logical)
        except Exception as err:  # noqa: BLE001
            row["modcheck"] = f"error: {type(err).__name__}: {err}"
        row["modcheck_s"] = round(time.perf_counter() - t, 3)
        seen[k] = row
        rows.append(row)
    return index, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--qcec-timeout", type=int, default=120)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    args = ap.parse_args()
    idx = args.only if args.only is not None else list(range(100))
    t0 = time.time()
    results = {}
    with get_context("spawn").Pool(args.workers, initializer=rerun_100._init) as pool:
        for i, rows in pool.imap_unordered(_job, [(i, args.qcec_timeout) for i in idx]):
            results[i] = rows
            u = [r for r in rows if not r["duplicate_of"]]
            print(f"  [{len(results):3}/{len(idx)}] {rows[0]['benchmark']}: {len(u)} distinct outputs; "
                  f"qcec {dict(Counter(r['qcec'] for r in u))}; modcheck {dict(Counter(r['modcheck'] for r in u))}",
                  flush=True)
    rows = [row for i in sorted(results) for row in results[i]]
    suffix = "" if args.only is None else "_partial"
    with open(os.path.join(HERE, "results", f"verify_outputs{suffix}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    distinct = [r for r in rows if not r["duplicate_of"]]
    changed = [r for r in distinct if r["changed"]]

    def tally(rs):
        qcec_ok = [r for r in rs if r["qcec"] == "equivalent"]
        mod_ok = [r for r in rs if r["modcheck"] == "equivalent"]
        return {"outputs": len(rs),
                "certificate_proved": sum(r["certificate"] == "proved" for r in rs),
                "qcec": dict(Counter(r["qcec"] for r in rs)),
                "modcheck": dict(Counter(r["modcheck"] for r in rs)),
                "qcec_equivalent": len(qcec_ok),
                "modcheck_equivalent": len(mod_ok),
                "qcec_undecided_but_modcheck_equivalent": sum(r["qcec"] != "equivalent" and r["modcheck"] == "equivalent"
                                                             for r in rs),
                "confirmed_by_qcec_or_modcheck": sum(r["qcec"] == "equivalent" or r["modcheck"] == "equivalent"
                                                    for r in rs),
                "any_not_equivalent": [(r["benchmark"], r["pipeline"]) for r in rs
                                       if "not_equivalent" in (r["qcec"], r["modcheck"])
                                       or r["certificate"] != "proved"]}
    summary = {"benchmarks": len(results), "pipelines": len(rerun_100.TABLES) * len(rerun_100.MATCHERS),
               "distinct_outputs": tally(distinct), "distinct_changed_outputs": tally(changed),
               "by_qubits": {q: tally([r for r in changed if r["qubits"] == q])
                             for q in sorted({r["qubits"] for r in changed})},
               "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(HERE, "results", f"verify_outputs_summary{suffix}.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_qubits"}, indent=1))


if __name__ == "__main__":
    main()
