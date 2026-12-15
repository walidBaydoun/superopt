
import json
import hashlib
from pathlib import Path

import pandas as pd

from run_ecc_kingston import (
    ROOT,
    RULES,
    suite_extended,
    CLIFFORD_T,
    transpile,
    DynamicRulesPass,
    PassManager,
    check_windows
)

from superopt.enumerate import Alphabet, relabel_op
from superopt.label_ecc import effect, mechanism, pattern_key
from superopt.ecc_dual import info


import argparse

parser = argparse.ArgumentParser(description="Regenerate logs for the earlier five-pipeline run")
parser.add_argument("--out", type=Path, default=ROOT / "experiments/checkpoints/recovered_logs")
OUT = parser.parse_args().out

OUT.mkdir(parents=True, exist_ok=True)

alpha = Alphabet()
suite = suite_extended()

all_rows = []

for strategy, filename, expected in [

    ("ecc_weight", "ecc_weight_rules.json", 304),

    ("ecc_kingston", "ecc_kingston_rules.json", 287)

]:

    print(f"\n========== {strategy} ==========")

    folder = OUT / strategy
    folder.mkdir(exist_ok=True)

    with open(RULES / filename) as f:
        rules = json.load(f)

    lookup = {
        (
            tuple(map(tuple, r["lhs"])),
            r["discard"]
        ): r
        for r in rules
    }

    pm = PassManager([
        DynamicRulesPass(str(RULES / filename))
    ])

    for index, (name, original) in enumerate(suite):

        path = folder / f"benchmark_{index:03d}.json"

        # Resume from existing results
        if path.exists():
            continue

        pre = transpile(
            original,
            basis_gates=CLIFFORD_T,
            optimization_level=3,
            seed_transpiler=0
        )

        optimized = pm.run(pre.copy())

        logs = pm.property_set["dynamic_rules_log"] or []

        # Exact verification
        assert check_windows(logs)

        rows = []

        for application, (lhs, rhs, discard) in enumerate(logs):

            lhs = tuple(map(tuple, lhs))
            rhs = tuple(map(tuple, rhs))

            # Retrieve the original ECC rule
            canon, d, (qp, cp) = alpha.canonical(
                lhs, discard
            )

            canon = tuple(map(tuple, canon))

            mapped = tuple(
                relabel_op(op, qp, cp)
                for op in rhs
            )

            rule = lookup[(canon, d)]

            assert mapped == tuple(
                map(tuple, rule["rhs"])
            )

            rule_id = hashlib.sha256(
                json.dumps(
                    [canon, mapped, d]
                ).encode()
            ).hexdigest()[:16]

            # Calculate local costs
            _, lw, lt, _ = info(lhs)
            _, rw, rt, _ = info(rhs)

            row = {
                "benchmark": name,
                "strategy": strategy,
                "application": application + 1,

                "rule_id": rule_id,
                "ecc_group_id": rule["ecc_group_id"],

                "lhs": json.dumps(lhs),
                "rhs": json.dumps(rhs),
                "discard": discard,

                "cost_effect_family": effect(rule),
                "mechanism": mechanism(rule),

                "structural_pattern": json.dumps(
                    pattern_key(rule)
                ),

                "weighted_before": lw / 10000,
                "weighted_after": rw / 10000,
                "weighted_delta": (rw - lw) / 10000,

                "serial_ns_before": lt / 1000,
                "serial_ns_after": rt / 1000,
                "serial_ns_delta": (rt - lt) / 1000
            }

            for operation in rule["cost_lhs"]:

                row[operation + "_delta"] = (
                    rule["cost_rhs"][operation]
                    - rule["cost_lhs"][operation]
                )

            rows.append(row)

        # Save after every benchmark
        tmp = path.with_suffix(".tmp")

        tmp.write_text(json.dumps({
            "benchmark": name,
            "applications": rows
        }))

        tmp.replace(path)

        print(
            f"{index+1}/100 | {name} | "
            f"Applied rules: {len(logs)}",
            flush=True
        )

    # Combine completed logs for this strategy
    strategy_rows = []

    for file in sorted(folder.glob("benchmark_*.json")):

        with open(file) as f:
            data = json.load(f)

        strategy_rows.extend(data["applications"])

    print("\nRecovered applications:", len(strategy_rows))
    print("Previously recorded:", expected)

    if len(strategy_rows) != expected:
        print("WARNING: regenerated totals differ.")

    all_rows.extend(strategy_rows)

    del rules, lookup, pm


logs_df = pd.DataFrame(all_rows)

logs_df.to_csv(
    OUT / "all_rule_applications.csv",
    index=False
)

family_summary = logs_df.groupby([
    "strategy",
    "cost_effect_family"
]).agg(

    applications=("rule_id", "size"),

    distinct_rules=("rule_id", "nunique"),

    ecc_groups=("ecc_group_id", "nunique"),

    affected_benchmarks=("benchmark", "nunique"),

    total_duration_delta=("serial_ns_delta", "sum"),

    mean_duration_delta=("serial_ns_delta", "mean"),

    total_weighted_delta=("weighted_delta", "sum")
)

family_summary["duration_saved_ns"] = (
    -family_summary["total_duration_delta"]
)

family_summary.to_csv(
    OUT / "family_summary.csv"
)

print("\nFINAL RESULTS")

print(
    family_summary.sort_values(
        "duration_saved_ns",
        ascending=False
    ).head(20)
)

print("\nSaved to:", OUT)
