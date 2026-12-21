"""Beyond three qubits, part 2: the rules on much larger circuits (extension 3).

Rules are proven on 3 qubits, but a rule is a channel identity, so it holds on any 3
qubits of any circuit (tensoring with the identity preserves equality). This script
measures how applying them scales from 4 to 128 qubits and to deep circuits, with both
matchers: the published window matcher (rewrite_pass.Rewriter, windows of <= 4 ops in
list order) and the dependency-graph matcher (graph_rewrite.GraphRewriter):

  * families: random dynamic circuits (n = 8..128 qubits, depth 6n), teleportation
    chains, dynamic GHZ, long-range CNOT (wide) and repetition-code memory (deep);
  * logical stage: matched Clifford+T preprocessing (as in the report), then the
    published Clifford ECC-W table and the complete Clifford+T ECC-W / ECC-K tables,
    each with both matchers;
  * every applied rewrite is re-verified exactly, and the pass's rewrite record is
    replayed by the independent checker (certify.py), which proves the output equal to
    the input at full width (T included); for circuits with at most 14 qubits the whole
    program's output distribution is also checked against the preprocessed circuit
    (branching statevector simulator, atol 1e-9, when the bits number at most 20), and
    for at most 11 qubits the exact randomized check modcheck.py compares output and
    input;
  * tables: published Clifford ECC-W; complete Clifford+T ECC-W, ECC-K and fault-tolerant
    (T-count first) at 3 qubits; complete Clifford+T ECC-W at 4 qubits;
  * device stage (--device): Kingston mapping and modeled ASAP duration for circuits
    that fit the 156-qubit device, best of seeds 0-2 as in the report.

    python experiments/v2/large_circuits.py [--device] [--workers 4]   (about 1 GB per worker)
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

CLIFFORD_T = ["h", "s", "sdg", "x", "z", "t", "tdg", "rz", "cx", "measure", "reset", "if_else"]
TABLES = {
    "ecc_w_published": os.path.join(ROOT, "experiments", "rules", "copy_aware", "ecc_weight_rules.json"),
    "ecc_w_complete_t": os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_weight_rules.json.gz"),
    "ecc_k_complete_t": os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_kingston_rules.json.gz"),
    "ecc_ft_complete_t": os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_ft_rules.json.gz"),
    "ecc_w_complete_t_4q": os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t_4q", "ecc_weight_rules.json.gz"),
}
SIM_MAX_QUBITS = 14
SIM_MAX_CLBITS = 20       # the simulator keeps a dense distribution over 2**m outcomes
MODCHECK_MAX_QUBITS = 11


def suite():
    from benchmarks import dynamic_ghz, long_range_cnot, random_dynamic, repetition_memory, teleport_chain
    out = []
    for n in (8, 16, 32, 64, 128, 156):
        for s in range(3):
            out.append((f"random_n{n}_d{6 * n}_s{s}", lambda n=n, s=s: random_dynamic(n, 6 * n, 200 + s, m=2)))
    out.append(("random_n156_d3600_s0", lambda: random_dynamic(156, 3600, 200, m=2)))      # deep, for pass time
    for h in (4, 8, 16, 32):
        out.append((f"teleport_chain_{h}", lambda h=h: teleport_chain(h, reuse=True)))
    for n in (4, 8, 16, 32):
        out.append((f"dynamic_ghz_{n}", lambda n=n: dynamic_ghz(n)))
    for n in (9, 17, 33, 65):                       # the builder needs an odd number of qubits
        out.append((f"long_range_cnot_{n}", lambda n=n: long_range_cnot(n)))
    for r in (8, 16, 32, 64):
        out.append((f"repetition_{r}rounds", lambda r=r: repetition_memory(r)))
    return out


def _load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        return json.load(fh)


_PASSES = None


MATCHERS = ("window", "graph")


def _init():
    global _PASSES
    from superopt.rewrite_pass import DynamicRulesPass, load_rules, rules_objective
    _PASSES = {}
    for name, path in TABLES.items():
        rules = _load(path)
        objective = rules_objective(rules)
        table = load_rules(rules)
        del rules
        for matcher in MATCHERS:
            label = name if matcher == "window" else f"{name}_graph"
            _PASSES[label] = DynamicRulesPass(table, matcher=matcher, objective=objective)


def _metrics(qc):
    from superopt.qiskit_io import circuit_metrics
    from superopt.rules import WEIGHTS
    m = circuit_metrics(qc)
    ops = qc.count_ops()
    keys = {"cx": "cx", "meas": "meas", "cond": "cond", "oneq": "single_qubit", "reset": "reset", "copy": "copy"}
    return {"cx": m["cx"], "meas": m["meas"], "reset": m["reset"], "cond": m["cond"], "copy": m["copy"],
            "oneq": m["single_qubit"], "t_count": int(ops.get("t", 0) + ops.get("tdg", 0)),
            "weighted": round(sum(WEIGHTS[k] * m[v] for k, v in keys.items()), 4), "ops": m["total_ops"]}


def _job(args):
    index, device = args
    import numpy as np
    from qiskit import transpile
    from qiskit.transpiler import PassManager
    from superopt.certify import Checker
    from superopt.reverify import check_windows
    name, build = suite()[index]
    circ = build()
    n, m = circ.num_qubits, circ.num_clbits
    t = time.perf_counter()
    pre = transpile(circ, basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=0)
    pre_ms = (time.perf_counter() - t) * 1000
    rows = [{"benchmark": name, "qubits": n, "clbits": m, "pipeline": "matched_logical",
             "pass_ms": 0.0, "preprocess_ms": round(pre_ms, 1), "rewrites": 0, **_metrics(pre)}]
    outs = {"matched_logical": pre}
    ideal = None
    if n <= SIM_MAX_QUBITS and m <= SIM_MAX_CLBITS:
        from program_sim_lowmem import output_distribution
        ideal = output_distribution(pre, n, m)
    for label, rp in _PASSES.items():
        pm = PassManager([rp])
        t = time.perf_counter()
        out = pm.run(pre.copy())
        ms = (time.perf_counter() - t) * 1000
        log = pm.property_set["dynamic_rules_log"] or []
        windows_ok = check_windows(log)
        t = time.perf_counter()
        certified = Checker().check(pm.property_set["dynamic_rules_certificate"])   # raises if wrong
        cert_ms = (time.perf_counter() - t) * 1000
        sim_ok = None
        if ideal is not None:
            from program_sim_lowmem import output_distribution
            sim_ok = bool(np.allclose(output_distribution(out, n, m), ideal, rtol=0, atol=1e-9))
        mod = None
        if n <= MODCHECK_MAX_QUBITS:
            from superopt import modcheck
            mod = modcheck.equivalent(pre, out)
        if not windows_ok or sim_ok is False or mod == "not_equivalent":
            raise AssertionError(f"{name}/{label}: verification failed")
        rows.append({"benchmark": name, "qubits": n, "clbits": m, "pipeline": label, "pass_ms": round(ms, 1),
                     "preprocess_ms": round(pre_ms, 1), "rewrites": len(log), "windows_verified": windows_ok,
                     "certified": certified, "certificate_check_ms": round(cert_ms, 1),
                     "output_distribution_checked": sim_ok, "modcheck": mod, **_metrics(out)})
        outs[label] = out
    if device and n <= 128:
        import hardware as hw
        for label, qc in outs.items():
            t = time.perf_counter()
            mapped = hw.to_device(qc)
            for r in rows:
                if r["pipeline"] == label:
                    r["device_duration_ns"] = round(hw.duration(mapped) * 1e9, 1)
                    r["device_compile_ms"] = round((time.perf_counter() - t) * 1000, 1)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    args = ap.parse_args()
    import hardware
    hardware.share_threads(args.workers)      # Qiskit's threads split between the workers
    idx = args.only if args.only is not None else list(range(len(suite())))
    rows = []
    t0 = time.time()
    with get_context("spawn").Pool(args.workers, initializer=_init) as pool:
        for r in pool.imap_unordered(_job, [(i, args.device) for i in idx]):
            rows += r
            print(f"  {r[0]['benchmark']}: " + ", ".join(
                f"{x['pipeline']} w={x['weighted']} rw={x['rewrites']} {x['pass_ms']}ms"
                + (f" dur={x['device_duration_ns']}" if 'device_duration_ns' in x else "") for x in r), flush=True)
    order = {name: i for i, (name, _) in enumerate(suite())}
    rows.sort(key=lambda r: (order[r["benchmark"]], r["pipeline"]))
    out = os.path.join(HERE, "results", "large_circuits.json" if args.only is None else "large_circuits_partial.json")
    with open(out, "w") as fh:
        json.dump({"rows": rows, "seconds": round(time.time() - t0, 1), "device": args.device}, fh, indent=1)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
