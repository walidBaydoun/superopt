"""Rebuild the final evaluation from per-benchmark observations, never aggregates.

Outputs default to final_100/regenerated; pass --out experiments/final_100/analysis to
refresh the published tables. Compilation, simulation and local serial-rule savings are
different measurements; retrospective fallback does not have measured runtime.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PIPELINES = ("o3", "o3_dyn", "matched_o3_dyn", "ecc_weight", "ecc_kingston",
             "whole_only", "ecc_kingston_whole")
LABELS = ("O3", "DYN", "MATCHED", "ECC-W", "ECC-K", "WHOLE", "ECC+WHOLE")
PAIRS = (("ecc_weight", "matched_o3_dyn"), ("ecc_kingston", "matched_o3_dyn"),
         ("whole_only", "matched_o3_dyn"), ("ecc_kingston_whole", "matched_o3_dyn"),
         ("ecc_kingston_whole", "whole_only"))


def family(name):
    for prefix, label in (("teleport_", "Teleportation"), ("iterative_", "Iterative QPE"),
                          ("dynamic_ghz_", "Dynamic GHZ"), ("repetition_", "Repetition code"),
                          ("random_", "Random dynamic")):
        if name.startswith(prefix):
            return label
    raise ValueError(f"Unknown benchmark: {name}")


def load_results(raw):
    folders = sorted(raw.glob("benchmark_[0-9][0-9][0-9]"))
    if [p.name for p in folders] != [f"benchmark_{i:03d}" for i in range(100)]:
        raise ValueError("Expected exactly benchmark_000 through benchmark_099")
    compiles, fidelity, copies, logs = [], [], [], []
    for i, folder in enumerate(folders):
        meta = json.loads((folder / "metadata.json").read_text())
        c = pd.read_csv(folder / "compile.csv")
        f = pd.read_csv(folder / "fidelity.csv")
        s = pd.read_csv(folder / "copy_sensitivity.csv")
        if meta["index"] != i or set(meta["pipelines"]) != set(PIPELINES):
            raise ValueError(f"Invalid metadata: {folder}")
        for frame, keys, expected in ((c, ["pipeline"], 7),
                                      (f, ["pipeline"], 7),
                                      (s, ["pipeline", "copy_ns"], 35)):
            if (len(frame) != expected or frame.duplicated(keys).any()
                    or set(frame.pipeline) != set(PIPELINES)
                    or set(frame.benchmark) != {meta["benchmark"]}):
                raise ValueError(f"Incomplete or duplicated observations: {folder}")
        if not c.output_match.eq(True).all():
            raise ValueError(f"Failed output verification: {folder}")
        if not f.seed.eq(11).all() or not f.shots.eq(20000).all() or not f.pm.eq("calibration").all():
            raise ValueError(f"Unexpected fidelity configuration: {folder}")
        if not f[["F", "F_idle"]].ge(0).all().all() or not f[["F", "F_idle"]].le(1).all().all():
            raise ValueError(f"Invalid fidelity: {folder}")
        if (not set(s.copy_ns) == {0, 300, 600, 1200, 2280}
                or not s.policy.eq("fixed_mapped_circuit").all()):
            raise ValueError(f"Invalid copy sensitivity: {folder}")
        nominal = s[s.copy_ns == 600].set_index("pipeline").duration_ns
        if not np.allclose(nominal.loc[c.pipeline], c.duration_ns, rtol=0, atol=1e-6):
            raise ValueError(f"Nominal copy durations disagree: {folder}")
        for strategy in ("ecc_weight", "ecc_kingston"):
            entries = json.loads((folder / f"log_{strategy}.json").read_text())
            count = int(c.loc[c.pipeline == strategy, "rule_rewrites"].iloc[0])
            if len(entries) != count:
                raise ValueError(f"Rewrite count disagrees: {folder}/{strategy}")
            logs.extend((meta["benchmark"], strategy, j + 1, entry)
                        for j, entry in enumerate(entries))
        compiles.append(c)
        fidelity.append(f)
        copies.append(s)
    c, f, s = (pd.concat(frames, ignore_index=True) for frames in (compiles, fidelity, copies))
    if c.benchmark.nunique() != 100 or c.duplicated(["benchmark", "pipeline"]).any():
        raise ValueError("Benchmark names must be unique across all 100 observations")
    return c, f, s, logs


def tables(c, f, s):
    summary = c.groupby("pipeline").agg(
        benchmarks=("benchmark", "nunique"), total_duration_ns=("duration_ns", "sum"),
        mean_duration_ns=("duration_ns", "mean"), total_weighted_cost=("weighted_cost", "sum"),
        total_cz=("cz", "sum"), total_measurements=("meas", "sum"),
        total_mid_measurements=("mid_meas", "sum"), total_resets=("reset", "sum"),
        total_copies=("copy", "sum"), total_conditions=("if_blocks", "sum"),
        total_rewrites=("rule_rewrites", "sum"), mean_compile_ms=("compile_ms", "mean"),
        mean_database_load_ms=("database_load_ms", "mean")).reindex(PIPELINES)
    summary["total_duration_us"] = summary.total_duration_ns / 1000
    for source, target in (("total_duration_ns", "duration_reduction_vs_matched_pct"),
                           ("total_weighted_cost", "weighted_reduction_vs_matched_pct")):
        summary[target] = 100 * (1 - summary[source] / summary.loc["matched_o3_dyn", source])
    fs = f.groupby("pipeline").agg(
        mean_fidelity=("F", "mean"), mean_fidelity_idle=("F_idle", "mean"),
        median_fidelity=("F", "median"), median_fidelity_idle=("F_idle", "median"),
        std_fidelity_idle=("F_idle", "std"), benchmarks=("benchmark", "nunique")).reindex(PIPELINES)
    d = c.pivot(index="benchmark", columns="pipeline", values="duration_ns")
    per, outcomes, fallback, families = [], [], [], []
    for target, baseline in PAIRS:
        gains = 100 * (1 - d[target] / d[baseline])
        delta = d[baseline] - d[target]
        improved, equal, regressed = delta > 1e-6, delta.abs() <= 1e-6, delta < -1e-6
        outcomes.append(dict(target=target, baseline=baseline, improved=int(improved.sum()),
                             unchanged=int(equal.sum()), regressed=int(regressed.sum()),
                             aggregate_improvement_pct=100*(1-d[target].sum()/d[baseline].sum()),
                             mean_improvement_pct=gains.mean(), median_improvement_pct=gains.median(),
                             best_improvement_pct=gains.max(), worst_improvement_pct=gains.min()))
        for name, gain in gains.items():
            per.append(dict(benchmark=name, family=family(name), target=target,
                            baseline=baseline, improvement_pct=gain))
        if (target, baseline) != ("whole_only", "matched_o3_dyn") and not (
                target == "ecc_kingston_whole" and baseline == "matched_o3_dyn"):
            selected = d[target].where(improved, d[baseline])
            fallback.append(dict(strategy=target, baseline=baseline,
                                 baseline_duration_ns=d[baseline].sum(), without_fallback_ns=d[target].sum(),
                                 with_fallback_ns=selected.sum(),
                                 aggregate_improvement_pct=100*(1-selected.sum()/d[baseline].sum()),
                                 mean_improvement_pct=(100*(1-selected/d[baseline])).mean(),
                                 improved=int(improved.sum()), regressed=0))
        for label in sorted({family(n) for n in d.index}):
            subset = d.loc[[n for n in d.index if family(n) == label]]
            families.append(dict(family=label, pipeline=target, baseline=baseline,
                                 benchmarks=len(subset), aggregate_improvement_pct=
                                 100*(1-subset[target].sum()/subset[baseline].sum())))
    copy = s.groupby(["pipeline", "copy_ns"]).duration_ns.sum().rename("total_duration_ns").reset_index()
    return {"all_compilations": c, "all_fidelity": f, "all_copy_sensitivity": s,
            "main_summary": summary.reset_index(), "fidelity_summary": fs.reset_index(),
            "comparison_outcomes": pd.DataFrame(outcomes), "fallback_summary": pd.DataFrame(fallback),
            "per_benchmark_improvements": pd.DataFrame(per),
            "benchmark_family_improvements": pd.DataFrame(families), "copy_sensitivity_summary": copy}


def label_logs(logs, rules_dir):
    from superopt.enumerate import Alphabet, relabel_op
    from superopt.label_ecc import effect, mechanism, pattern_key

    alpha, rows = Alphabet(), []
    for strategy, filename in (("ecc_weight", "ecc_weight_rules.json"),
                               ("ecc_kingston", "ecc_kingston_rules.json")):
        rules = json.loads((rules_dir / filename).read_text())
        lookup = {(tuple(map(tuple, r["lhs"])), r["discard"]): r for r in rules}
        for name, mode, number, (lhs, rhs, discard) in logs:
            if mode != strategy:
                continue
            canon, d, (qp, cp) = alpha.canonical(tuple(map(tuple, lhs)), discard)
            rule = lookup[(canon, d)]
            mapped = tuple(relabel_op(tuple(op), qp, cp) for op in rhs)
            if mapped != tuple(map(tuple, rule["rhs"])):
                raise ValueError(f"Recorded RHS disagrees with selected table: {name}/{strategy}")
            rows.append(dict(benchmark=name, strategy=strategy, application=number,
                             ecc_group_id=rule["ecc_group_id"], family=effect(rule),
                             mechanism=mechanism(rule), structural_pattern=json.dumps(pattern_key(rule)),
                             local_savings_ns=rule["serial_ns_lhs"]-rule["serial_ns_rhs"]))
        del lookup, rules
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["strategy", "family"]).agg(
        applications=("application", "size"), affected_benchmarks=("benchmark", "nunique"),
        total_local_savings_ns=("local_savings_ns", "sum")).reset_index()
    return frame, summary


def plots(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=180)
        plt.close(fig)

    for name, key, ylabel in (("duration", "total_duration_us", "Total modeled duration (µs)"),
                              ("compile_time", "mean_compile_ms", "Mean compile time, excluding load (ms)"),
                              ("database_loading", "mean_database_load_ms", "Mean database load (ms)")):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(LABELS, data["main_summary"].set_index("pipeline").loc[list(PIPELINES), key])
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)
        save(fig, name)
    fig, ax = plt.subplots(figsize=(9, 4))
    fs = data["fidelity_summary"].set_index("pipeline").loc[list(PIPELINES)]
    x = np.arange(7)
    ax.bar(x-.2, fs.mean_fidelity, width=.4, label="Gate/readout")
    ax.bar(x+.2, fs.mean_fidelity_idle, width=.4, label="With idle decay")
    ax.set(xticks=x, xticklabels=LABELS, ylabel="Mean Hellinger fidelity", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
    save(fig, "fidelity")
    for name, frame, index, columns, value, ylabel in (
        ("outcomes", data["comparison_outcomes"].assign(
            comparison=lambda x: x.target + " / " + x.baseline).melt(
                id_vars="comparison", value_vars=["improved", "unchanged", "regressed"]),
         "comparison", "variable", "value", "Number of benchmarks"),
        ("families", data["benchmark_family_improvements"].query("baseline == 'matched_o3_dyn'"),
         "family", "pipeline", "aggregate_improvement_pct", "Aggregate duration reduction (%)")):
        ax = frame.pivot(index=index, columns=columns, values=value).plot.bar(figsize=(10, 5))
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)
        save(ax.figure, name)
    fig, ax = plt.subplots(figsize=(8, 4))
    for pipeline, frame in data["copy_sensitivity_summary"].groupby("pipeline"):
        ax.plot(frame.copy_ns, frame.total_duration_ns/1000, marker="o", label=pipeline)
    ax.set(xlabel="Copy latency (ns), fixed mapped circuits", ylabel="Total modeled duration (µs)")
    ax.legend(fontsize=7)
    save(fig, "copy_sensitivity")
    if "rule_family_summary" in data:
        frame = data["rule_family_summary"]
        top = frame[frame.strategy == "ecc_kingston"].nlargest(12, "total_local_savings_ns")
        ax = top.set_index("family").total_local_savings_ns.div(1000).sort_values().plot.barh(figsize=(10, 5))
        ax.set_xlabel("Sum of local serial savings (µs); not scheduled savings")
        save(ax.figure, "rule_families")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "experiments/final_100/raw_results")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/final_100/regenerated")
    parser.add_argument("--skip-rule-labels", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    c, f, s, logs = load_results(args.raw)
    data = tables(c, f, s)
    if not args.skip_rule_labels:
        data["rule_application_logs"], data["rule_family_summary"] = label_logs(
            logs, ROOT / "experiments/rules/copy_aware")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in data.items():
        frame.to_csv(args.out / f"{name}.csv", index=False)
    if not args.no_plots:
        plots(data, args.out)
    print(data["main_summary"][["pipeline", "total_duration_us", "duration_reduction_vs_matched_pct"]].to_string(index=False))
    print(f"Validated 700 compiled variants, 700 fidelity rows, 3500 copy rows, {len(logs)} rewrites. Saved to {args.out}")


if __name__ == "__main__":
    main()
