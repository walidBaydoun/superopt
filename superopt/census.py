"""Isolated rule census with matched compilation controls on IBM Kingston.

The "ibm_*" stages compile onto IBM Kingston (superopt/kingston.py: Heron r2, calibration
snapshot 2026-04-15): layout, routing and the cz gate set; durations are the ASAP schedule
on that snapshot (benchmarks/hardware.py). Logical stages use Clifford+T.

Run from the repo root: python -m superopt.census --max-size 2
The comparison uses arbitrary quantum inputs, not known-zero initialization.
Each seed is a separate observation. No rules database is modified.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from qiskit import QuantumRegister
from qiskit.transpiler import PassManager

from .baseline import baseline_o3, baseline_dynamic
from .qiskit_io import to_qiskit, circuit_metrics
from .rewrite_pass import DynamicRulesPass
from .verifier import equivalent

ROOT = Path(__file__).resolve().parents[1]
CLIFFORD_T = ["h", "s", "sdg", "x", "z", "t", "tdg", "rz", "cx",
              "measure", "reset", "if_else"]
IBM = None            # None = compile onto the Kingston target (superopt.baseline)
PRIMARY = ("cx", "meas", "reset", "cond")
METRICS = PRIMARY + ("single_qubit", "copy")
STAGES = (
    "original", "rhs",
    "logical_o3", "logical_dyn", "logical_rules", "logical_dyn_rules",
    "ibm_o3", "ibm_dyn", "ibm_matched", "ibm_rules",
    "ibm_matched_dyn", "ibm_dyn_rules",
)
PAIRS = {
    "logical_vs_o3": ("logical_o3", "logical_rules"),
    "logical_vs_dyn": ("logical_dyn", "logical_dyn_rules"),
    "ibm_vs_o3": ("ibm_o3", "ibm_rules"),
    "ibm_vs_dyn": ("ibm_dyn", "ibm_rules"),
    "ibm_ablation": ("ibm_matched", "ibm_rules"),
    "ibm_dyn_ablation": ("ibm_matched_dyn", "ibm_dyn_rules"),
}

# Durations: the Kingston schedule from benchmarks/hardware.py; never invent durations.
DURATION = None
DURATION_MODEL = "unavailable"
bench_dir = ROOT / "benchmarks"
if (bench_dir / "hardware.py").is_file():
    sys.path.insert(0, str(bench_dir))
    try:
        from hardware import SNAPSHOT, duration as _kingston_duration

        def DURATION(qc):                                  # seconds -> ns
            return 1e9 * _kingston_duration(qc)
        DURATION_MODEL = f"benchmarks.hardware.duration (IBM Kingston, snapshot {SNAPSHOT})"
    except Exception as exc:
        DURATION_MODEL = f"unavailable: {type(exc).__name__}: {exc}"
    finally:
        sys.path.pop(0)


def make_circuit(ops, discard=None):
    qc = to_qiskit(ops)
    if discard is not None:
        ancilla = QuantumRegister(1, "context")
        qc.add_register(ancilla)
        qc.measure(ancilla[0], qc.clbits[discard])
    return qc


def compare(before, after, keys=PRIMARY):
    down = any(after[k] < before[k] for k in keys)
    up = any(after[k] > before[k] for k in keys)
    if down and up:
        return "tradeoff"
    if down:
        return "improved"
    if up:
        return "worse"
    return "unchanged"


def compile_o3(qc, seed, basis):
    # Every stage must avoid assuming the unknown input qubits are zero.
    return baseline_o3(qc, seed=seed, initially_zero=False, basis_gates=basis)


def compile_dynamic(qc, seed, basis):
    # Channel-preserving passes only (whole_program=False): the census compares rules
    # that hold for arbitrary inputs and keep the final quantum state.
    return baseline_dynamic(qc, seed=seed, initially_zero=False, basis_gates=basis, whole_program=False)


@lru_cache(maxsize=128)
def compile_baselines(lhs, discard, seed):
    original = make_circuit(lhs, discard)
    logical_o3 = compile_o3(original, seed, CLIFFORD_T)
    logical_dyn = compile_dynamic(original, seed, CLIFFORD_T)

    # Normal benchmark-style baselines and matched no-rule controls.
    ibm_o3 = compile_o3(original, seed, IBM)
    ibm_dyn = compile_o3(compile_dynamic(original, seed, IBM), seed, IBM)
    ibm_matched = compile_o3(logical_o3, seed, IBM)
    ibm_matched_dyn = compile_o3(logical_dyn, seed, IBM)
    return (original, logical_o3, logical_dyn, ibm_o3, ibm_dyn,
            ibm_matched, ibm_matched_dyn)


def apply_rule(qc, rule):
    pm = PassManager([DynamicRulesPass([rule])])
    out = pm.run(qc.copy())
    log = pm.property_set["dynamic_rules_log"] or []
    if not all(equivalent(a, b, discard=d) for a, b, d in log):
        raise ValueError("An applied rewrite failed exact local verification")
    return out, len(log)


def measure(qc, duration_enabled=False):
    result = circuit_metrics(qc)
    result["duration_ns"] = None
    result["duration_error"] = ""
    if duration_enabled and DURATION is not None:
        try:
            result["duration_ns"] = float(DURATION(qc))
        except Exception as exc:
            result["duration_error"] = f"{type(exc).__name__}: {exc}"
    return result


def test_rule(rule, rule_id, seed, exact=None):
    lhs, rhs = tuple(map(tuple, rule["lhs"])), tuple(map(tuple, rule["rhs"]))
    discard = rule["discard"]
    row = metadata(rule, rule_id, seed)
    row["exact"] = equivalent(lhs, rhs, discard=discard) if exact is None else exact
    if not row["exact"]:
        raise ValueError("Rule failed exact verification")

    (original, logical_o3, logical_dyn, ibm_o3, ibm_dyn,
     ibm_matched, ibm_matched_dyn) = compile_baselines(lhs, discard, seed)
    logical_rules, hits_o3 = apply_rule(logical_o3, rule)
    logical_dyn_rules, hits_dyn = apply_rule(logical_dyn, rule)

    # Same final compilation function, basis and seed as the controls.
    ibm_rules = compile_o3(logical_rules, seed, IBM)
    ibm_dyn_rules = compile_o3(logical_dyn_rules, seed, IBM)
    circuits = dict(original=original, rhs=make_circuit(rhs, discard),
                    logical_o3=logical_o3, logical_dyn=logical_dyn,
                    logical_rules=logical_rules, logical_dyn_rules=logical_dyn_rules,
                    ibm_o3=ibm_o3, ibm_dyn=ibm_dyn, ibm_matched=ibm_matched,
                    ibm_rules=ibm_rules, ibm_matched_dyn=ibm_matched_dyn,
                    ibm_dyn_rules=ibm_dyn_rules)
    values = {name: measure(qc, name.startswith("ibm_"))
              for name, qc in circuits.items()}
    for stage, stats in values.items():
        for key in METRICS + ("depth", "duration_ns", "duration_error"):
            row[f"{stage}_{key}"] = stats[key]

    row.update(hits_o3=hits_o3, hits_dynamic=hits_dyn, local_windows_ok=True)
    for label, (before, after) in PAIRS.items():
        a, b = values[before], values[after]
        row[f"{label}_primary"] = compare(a, b)
        row[f"{label}_all"] = compare(a, b, METRICS)
        if a["duration_ns"] is not None and b["duration_ns"] is not None:
            delta = a["duration_ns"] - b["duration_ns"]
            row[f"{label}_saved_ns"] = delta
            if a["duration_ns"] > 0:
                row[f"{label}_saved_pct"] = 100 * delta / a["duration_ns"]
    return row


def metadata(rule, rule_id, seed):
    return dict(rule_id=rule_id, seed=seed, size=rule["size"], kind=rule["kind"],
                redundant=rule["redundant"], discard=rule["discard"],
                lhs=json.dumps(rule["lhs"]), rhs=json.dumps(rule["rhs"]),
                duration_model=DURATION_MODEL)


def run_census(rules_path, output_path, max_size=2, seeds=(0,),
               nonredundant=False, limit=None):
    with open(rules_path) as f:
        entries = [(i, r) for i, r in enumerate(json.load(f))
                   if r["size"] <= max_size and (not nonredundant or not r["redundant"])]
    if limit is not None:
        entries = entries[:limit]
    fields = ["rule_id", "seed", "size", "kind", "redundant", "discard", "lhs", "rhs",
              "exact", "local_windows_ok", "hits_o3", "hits_dynamic", "duration_model", "error"]
    fields += [f"{stage}_{key}" for stage in STAGES
               for key in METRICS + ("depth", "duration_ns", "duration_error")]
    fields += [f"{pair}_{key}" for pair in PAIRS
               for key in ("primary", "all", "saved_ns", "saved_pct")]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    total = len(entries) * len(seeds)
    print(f"{len(entries):,} rule entries; {len(seeds)} seed(s); {total:,} observations")
    print("Duration model:", DURATION_MODEL)
    done = 0
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rule_id, rule in entries:
            try:
                exact = equivalent(tuple(map(tuple, rule["lhs"])),
                                   tuple(map(tuple, rule["rhs"])),
                                   discard=rule["discard"])
                verification_error = "" if exact else "Rule failed exact verification"
            except Exception as exc:
                exact = False
                verification_error = f"{type(exc).__name__}: {exc}"
            for seed in seeds:
                row = metadata(rule, rule_id, seed)
                row["exact"] = exact
                try:
                    if verification_error:
                        raise ValueError(verification_error)
                    row = test_rule(rule, rule_id, seed, exact=exact)
                    stats["completed"] += 1
                    for pair in PAIRS:
                        stats[f"{pair}_{row[f'{pair}_primary']}"] += 1
                    stats["fires_after_o3"] += int(row["hits_o3"] > 0)
                    stats["fires_after_dynamic"] += int(row["hits_dynamic"] > 0)
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    stats["errors"] += 1
                writer.writerow(row)
                done += 1
                if done % 100 == 0 or done == total:
                    f.flush()
                    print(f"Completed {done:,}/{total:,}", flush=True)
    print("\nResults (observations, not distinct families):")
    for key, value in sorted(stats.items()):
        print(f"{key}: {value}")
    print("Saved to:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", default="experiments/rules/rules.json")
    parser.add_argument("--max-size", type=int, default=2)
    parser.add_argument("--out", default="experiments/census/results/census.csv")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--nonredundant", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_census(args.rules, args.out, args.max_size, args.seeds,
               args.nonredundant, args.limit)
