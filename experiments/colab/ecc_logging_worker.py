
import os
import sys
import csv
import json
import runpy

from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

# Limit parallelism before importing Qiskit
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["QISKIT_NUM_PROCS"] = "1"

ROOT = Path("/content/superopt")

os.chdir(ROOT)

sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT))

import run_benchmarks as b

from superopt.enumerate import (
    Alphabet,
    relabel_op,
    circuit_cost,
    COST_KEYS
)

from superopt.label_ecc import (
    mechanism,
    effect,
    pattern_key
)

OUTPUT = Path("/content/ecc_logged")
OUTPUT.mkdir(exist_ok=True)

os.environ["BENCHMARK_OUTPUT"] = str(OUTPUT)

RUNTIME_RULES = Path(
    "/content/ecc_runtime_rules.json"
)

WORKER = Path("/content/ecc_worker.py")

assert RUNTIME_RULES.exists()
assert WORKER.exists()

# Store the exact log of the selected seed
selected_log = None
selected_seed = None


# ==========================================
# 1. ADD LOGGING TO WALID'S RULE OPTIMIZER
# ==========================================

def rules_with_logging(circuit, rule_pass):

    global selected_log
    global selected_seed

    best = None
    best_duration = float("inf")

    selected_log = []
    selected_seed = None

    for seed in range(3):

        intermediate = b.transpile(
            circuit,
            basis_gates=b.CLIFFORD_T,
            optimization_level=3,
            seed_transpiler=seed
        )

        pm = b.PassManager([rule_pass])

        rewritten = pm.run(intermediate)

        log = pm.property_set[
            "dynamic_rules_log"
        ] or []

        # Exactly verify applied rule windows
        if not b.check_windows(log):

            raise ValueError(
                "Applied rewrite failed verification"
            )

        final = b.best_transpile(rewritten)

        duration = b.duration(final)

        if duration < best_duration:

            best = final
            best_duration = duration

            # Keep only the winning seed's log
            selected_log = list(log)
            selected_seed = seed

    return best, len(selected_log)


# Replace the existing rules function for this
# isolated worker only
b.rules = rules_with_logging


# ==========================================
# 2. RUN EXISTING ECC WORKER
# ==========================================

worker_globals = runpy.run_path(
    str(WORKER),
    run_name="__main__"
)

benchmark = worker_globals["name"]
family = worker_globals["family"]
index = int(sys.argv[1])

assert selected_seed is not None

# ==========================================
# 3. MAP EACH APPLIED RULE TO ITS ECC
# ==========================================

alpha = Alphabet()

applied = []

for lhs, rhs, discard in selected_log:

    lhs = tuple(map(tuple, lhs))
    rhs = tuple(map(tuple, rhs))

    canonical_lhs, canonical_discard, perms = (
        alpha.canonical(lhs, discard)
    )

    qp, cp = perms

    canonical_rhs = tuple(
        relabel_op(op, qp, cp)
        for op in rhs
    )

    applied.append({
        "lhs": canonical_lhs,

        "rhs": canonical_rhs,

        "discard": canonical_discard
    })

# Find the relevant ECC-derived rules
wanted = {
    (r["lhs"], r["discard"])
    for r in applied
}

metadata = {}

with open(RUNTIME_RULES) as f:

    runtime_rules = json.load(f)

for rule in runtime_rules:

    key = (
        tuple(map(tuple, rule["lhs"])),
        rule["discard"]
    )

    if key in wanted:

        metadata[key] = rule

del runtime_rules


# ==========================================
# 4. CLASSIFY THE ACTUALLY APPLIED RULES
# ==========================================

rows = []

for step, rule in enumerate(applied):

    lhs = rule["lhs"]
    rhs = rule["rhs"]
    discard = rule["discard"]

    key = (lhs, discard)

    assert key in metadata, (
        f"Missing ECC metadata: {key}"
    )

    entry = metadata[key]

    assert tuple(
        map(tuple, entry["rhs"])
    ) == rhs, "Replacement mismatch"

    # Reconstruct cost vectors
    tagged = dict(rule)

    tagged["cost_lhs"] = dict(zip(
        COST_KEYS,
        circuit_cost(lhs)
    ))

    tagged["cost_rhs"] = dict(zip(
        COST_KEYS,
        circuit_cost(rhs)
    ))

    rule_key = json.dumps(
        [lhs, rhs, discard],
        separators=(",", ":")
    )

    rows.append({
        "benchmark": benchmark,

        "benchmark_family": family,

        "application": step,

        "selected_seed": selected_seed,

        "ecc_group_id": entry["ecc_group_id"],

        "rule_key": rule_key,

        "lhs": json.dumps(lhs),

        "rhs": json.dumps(rhs),

        "discard": discard,

        "context": (
            "unconditional"
            if discard is None
            else f"discard_c{discard}"
        ),

        "kind": entry["kind"],

        "cost_effect_family": effect(tagged),

        "mechanism": mechanism(tagged),

        "structural_pattern": json.dumps(
            pattern_key(tagged)
        ),

        "exact_window_verified": True
    })


# ==========================================
# 5. SAVE APPLICATION LOG
# ==========================================

columns = [
    "benchmark",
    "benchmark_family",
    "application",
    "selected_seed",
    "ecc_group_id",
    "rule_key",
    "lhs",
    "rhs",
    "discard",
    "context",
    "kind",
    "cost_effect_family",
    "mechanism",
    "structural_pattern",
    "exact_window_verified"
]

target = OUTPUT / f"rules_log_{index:03d}.csv"

temporary = target.with_suffix(".tmp")

with temporary.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=columns
    )

    writer.writeheader()
    writer.writerows(rows)

temporary.replace(target)

print("\n========== RULE USAGE ==========")

print("Benchmark:", benchmark)
print("Selected seed:", selected_seed)
print("Applied rules:", len(rows))

print(
    "Distinct applied rules:",
    len({r["rule_key"] for r in rows})
)

print(
    "ECC groups used:",
    len({r["ecc_group_id"] for r in rows})
)

print("Log saved:", target)
