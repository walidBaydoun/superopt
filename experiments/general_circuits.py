"""Do the rules and the whole-program methods help on circuits we did not design?

The circuits come from Qiskit's own generator, qiskit.circuit.random.random_circuit, with
mid-circuit measurement, conditionals and resets switched on (measure=True,
conditional=True, reset=True, default gate set and max_operands=4): 3 to 7 qubits, depth 4 to
16, seeds 0..N-1. Each one goes through exactly the pipelines of benchmarks/run_benchmarks.py
(o3, o3_4, o3_4_rules, full) on IBM Kingston, and every final circuit is checked exactly
against the original program. No noisy simulation: durations and operation counts only.

    python experiments/general_circuits.py            # 120 circuits, ~25 min on 2 cores
    PART=0/2 python experiments/general_circuits.py   # half of them (run 0/2 and 1/2 in parallel)
    SEEDS=64,80 PART=0/1 python experiments/general_circuits.py   # only these seeds
    python experiments/general_circuits.py --merge    # -> experiments/general_circuits.csv + summary
"""
import csv
import os
import statistics as st
import sys
import traceback
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402
from qiskit.circuit.random import random_circuit  # noqa: E402

import hardware as hw  # noqa: E402
import run_benchmarks as rb  # noqa: E402
import program_sim  # noqa: E402
import program_sim_lowmem  # noqa: E402


def output_distribution(circ, n, m):
    """The generator measures every qubit at each conditional, so these circuits have dozens of
    measurements: the density-matrix simulator merges branches with equal bits and stays small,
    the state-vector one (one vector per branch) does not. Same results where both run."""
    if n <= 8:
        return program_sim.output_distribution(circ, n, m)
    return program_sim_lowmem.output_distribution(circ, n, m)


rb.output_distribution = output_distribution        # used by rb.exact_ok

N = 120
OUT = os.path.join(ROOT, "experiments", "general_circuits.csv")
PIPES = ("o3", "o3_4", "o3_4_rules", "full")


def circuit(seed):
    rng = np.random.default_rng(seed)
    n = 3 + seed % 5
    depth = int(rng.integers(4, 17))
    return n, depth, random_circuit(n, depth, measure=True, conditional=True, reset=True, seed=seed)


def run(part):
    k, parts = (int(x) for x in part.split("/"))
    rule_pass = rb.DynamicRulesPass(rb.RULES)
    passes = {"all": rule_pass, "no_trades": rb.DynamicRulesPass(rb.RULES, kinds=("pure", "secondary"))}
    rows = []
    only = os.environ.get("SEEDS")                  # e.g. SEEDS=64,80 reruns just those
    for seed in range(N):
        if seed % parts != k or (only and str(seed) not in only.split(",")):
            continue
        n, depth, circ = circuit(seed)
        ops = circ.count_ops()
        row = dict(seed=seed, qubits=n, depth=depth, if_blocks=ops.get("if_else", 0),
                   resets=ops.get("reset", 0), status="ok", winning_order="")
        try:
            ideal = output_distribution(circ, n, circ.num_clbits)
            variants, info = rb.build_variants(circ, rule_pass, passes, hw.T_COPY)
            for label, mapped, post in variants:
                assert rb.exact_ok(mapped, post, ideal), f"{label}: output changed"
                c = hw.counts_of(mapped)
                row[f"{label}_ns"] = round(hw.duration(mapped) * 1e9)
                for key in ("cz", "meas", "mid_meas", "cond_ops"):
                    row[f"{label}_{key}"] = c[key]
            row["rule_rewrites"] = info["n_rules"]
            row["rules_kept"] = info["kept"]
            row["winning_order"] = info["order"]
        except Exception as e:  # noqa: BLE001  record and go on; reported in the summary
            row["status"] = f"error: {type(e).__name__}: {str(e)[:80]}"
            traceback.print_exc()
        rows.append(row)
        print(seed, n, depth, row["status"], {p: row.get(f"{p}_ns") for p in PIPES}, row["winning_order"], flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda x: (x not in ("seed", "qubits", "depth"), x))
    with open(OUT.replace(".csv", f"_part{k}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def merge():
    parts = [f for f in sorted(os.listdir(os.path.dirname(OUT))) if f.startswith("general_circuits_part")]
    rows = []
    for f in parts:
        rows += list(csv.DictReader(open(os.path.join(os.path.dirname(OUT), f))))
    rows.sort(key=lambda r: int(r["seed"]))
    keys = sorted({k for r in rows for k in r}, key=lambda x: (x not in ("seed", "qubits", "depth"), x))
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["status"] == "ok"]
    print(f"{len(rows)} circuits, {len(ok)} checked exactly, {len(rows) - len(ok)} not handled")
    for r in rows:
        if r["status"] != "ok":
            print("  not handled:", r["seed"], r["status"])
    base = [int(r["o3_4_ns"]) for r in ok]
    for p in ("o3", "o3_4_rules", "full"):
        v = [int(r[f"{p}_ns"]) for r in ok]
        gain = [100 * (1 - a / b) for a, b in zip(v, base)]
        print(f"{p:11} total {sum(v) / 1000:8.1f} us vs o3_4 {sum(base) / 1000:8.1f} us "
              f"({100 * (1 - sum(v) / sum(base)):+.1f}% shorter) | per circuit: mean {st.mean(gain):.1f}%, "
              f"median {st.median(gain):.1f}%, faster on {sum(g > 0.05 for g in gain)}, "
              f"equal on {sum(abs(g) <= 0.05 for g in gain)}, slower on {sum(g < -0.05 for g in gain)}")
    for key in ("cz", "meas", "mid_meas", "cond_ops"):
        print(f"  {key:9} o3_4 {sum(int(r[f'o3_4_{key}']) for r in ok):5}  rules {sum(int(r[f'o3_4_rules_{key}']) for r in ok):5}"
              f"  full {sum(int(r[f'full_{key}']) for r in ok):5}")
    full_gain = sorted(((100 * (1 - int(r["full_ns"]) / int(r["o3_4_ns"])), r) for r in ok), key=lambda x: x[0])
    bins = [(-1e9, 0.05), (0.05, 10), (10, 25), (25, 50), (50, 101)]
    print("full vs o3_4, per circuit:",
          ", ".join(f"{lo:g}-{hi:g}%: {sum(lo < g <= hi for g, _ in full_gain)}" if lo > -1e9 else
                    f"no gain: {sum(g <= hi for g, _ in full_gain)}" for lo, hi in bins))
    methods = {"methods": 0, "rules": 0, "copy": 0}
    for g, r in full_gain:
        if g > 0.05:
            for m in methods:
                methods[m] += m in r["winning_order"]
    print("among circuits that got faster, winning order used:", methods)


if __name__ == "__main__":
    if "--merge" in sys.argv:
        merge()
    else:
        run(os.environ.get("PART", "0/1"))
