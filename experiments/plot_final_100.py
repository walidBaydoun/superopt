"""Report figures 01, 08, 10, 11, 14, 16 (and the two derived CSVs) from experiments/final_100/analysis/.

    python experiments/analyze_final_100.py --raw experiments/final_100/raw_results --out experiments/final_100/analysis
    python experiments/plot_final_100.py

Writes the PDF/PNG figures to experiments/final_100/analysis/ and copies the PDFs the report uses to
report/final/figures/. Same layout and colours as the original figures of the submitted analysis.
"""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "experiments" / "final_100" / "analysis"
FIG = ROOT / "report" / "final" / "figures"
PIPES = ["o3", "o3_dyn", "matched_o3_dyn", "ecc_weight", "ecc_kingston", "whole_only", "ecc_kingston_whole"]
LABEL = {"o3": "O3", "o3_dyn": "Enhanced O3", "matched_o3_dyn": "Matched Enhanced O3",
         "ecc_weight": "ECC Weighted", "ecc_kingston": "ECC Kingston",
         "whole_only": "Whole-program only", "ecc_kingston_whole": "ECC + Whole-program"}
COLOR = {"o3": "#9ca3af", "o3_dyn": "#64748b", "matched_o3_dyn": "#334155", "ecc_weight": "#2563eb",
         "ecc_kingston": "#0891b2", "whole_only": "#d97706", "ecc_kingston_whole": "#15803d"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 11})


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(A / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def main():
    ms = pd.read_csv(A / "main_summary.csv").set_index("pipeline").loc[PIPES]
    fs = pd.read_csv(A / "fidelity_summary.csv").set_index("pipeline").loc[PIPES]

    fig, ax = plt.subplots(figsize=(10.5, 5))
    bars = ax.bar([LABEL[p] for p in PIPES], ms.total_duration_us, color=[COLOR[p] for p in PIPES])
    for b, v in zip(bars, ms.total_duration_us):
        ax.text(b.get_x() + b.get_width() / 2, v + 15, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set(ylabel="Total modeled duration (µs)", title="Quantum Execution Duration — 100 Benchmarks",
           ylim=(0, ms.total_duration_us.max() * 1.18))
    ax.tick_params(axis="x", rotation=20)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.grid(axis="x", alpha=0.3)
    save(fig, "01_total_duration")

    co = pd.read_csv(A / "comparison_outcomes.csv")
    order = [("ecc_weight", "matched_o3_dyn", "ECC Weight"), ("ecc_kingston", "matched_o3_dyn", "ECC Kingston"),
             ("whole_only", "matched_o3_dyn", "Whole only"), ("ecc_kingston_whole", "matched_o3_dyn", "ECC + Whole"),
             ("ecc_kingston_whole", "whole_only", "ECC + Whole\nvs Whole only")]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(order))
    bottom = np.zeros(len(order))
    for key, color, name in (("improved", "#15803d", "Improved"), ("unchanged", "#9ca3af", "Unchanged"),
                             ("regressed", "#dc2626", "Regressed")):
        vals = np.array([int(co[(co.target == t) & (co.baseline == b)][key].iloc[0]) for t, b, _ in order])
        ax.bar(x, vals, bottom=bottom, color=color, label=name, width=0.8)
        for xi, v, b0 in zip(x, vals, bottom):
            if v >= 3:
                ax.text(xi, b0 + v / 2, str(v), ha="center", va="center", color="white", fontsize=10)
        bottom += vals
    ax.set(xticks=x, ylabel="Number of benchmarks", title="Optimization Outcomes", ylim=(0, 115))
    ax.set_xticklabels([o[2] for o in order], rotation=10)
    ax.legend(ncol=3, loc="upper center")
    save(fig, "08_optimization_outcomes")

    bf = pd.read_csv(A / "benchmark_family_improvements.csv")
    bf = bf[bf.baseline == "matched_o3_dyn"]
    fams = sorted(bf.family.unique())
    shown = ["ecc_weight", "ecc_kingston", "whole_only", "ecc_kingston_whole"]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    w = 0.2
    for k, p in enumerate(shown):
        v = [float(bf[(bf.family == f) & (bf.pipeline == p)].aggregate_improvement_pct.iloc[0]) for f in fams]
        ax.bar(np.arange(len(fams)) + (k - 1.5) * w, v, width=w, color=COLOR[p], label=LABEL[p])
    ax.axhline(0, color="black", lw=1)
    ax.set(xticks=np.arange(len(fams)), ylabel="Aggregate duration reduction (%)",
           title="Optimization by Benchmark Family")
    ax.set_xticklabels(fams, rotation=15)
    ax.legend(title="pipeline", loc="upper center")
    save(fig, "10_benchmark_families")

    fig, ax = plt.subplots(figsize=(12, 4.9))
    x = np.arange(len(PIPES))
    ax.bar(x - 0.18, fs.mean_fidelity, width=0.36, color="#64748b", label="Without idle noise")
    ax.bar(x + 0.18, fs.mean_fidelity_idle, width=0.36, color="#0891b2", label="With idle noise")
    ax.set(xticks=x, ylabel="Mean fidelity", ylim=(0, 1.2), title="Simulated Fidelity — 100 Benchmarks")
    ax.set_xticklabels([LABEL[p] for p in PIPES], rotation=20, ha="right")
    ax.legend(loc="upper center", ncol=2)
    save(fig, "11_fidelity")

    rf = pd.read_csv(A / "rule_family_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, (s, title) in zip(axes, (("ecc_weight", "ECC Weighted"), ("ecc_kingston", "ECC Kingston"))):
        top = rf[rf.strategy == s].nlargest(12, "applications").sort_values("applications")
        ax.barh(top.family, top.applications, color=COLOR[s])
        ax.set(title=title, xlabel="Rewrite applications")
        ax.grid(axis="y", alpha=0)
    save(fig, "14_rule_family_frequency")

    cs = pd.read_csv(A / "copy_sensitivity_summary.csv")
    fig, ax = plt.subplots(figsize=(10, 6))
    for p in PIPES:
        d = cs[cs.pipeline == p].sort_values("copy_ns")
        ax.plot(d.copy_ns, d.total_duration_ns / 1000, marker="o", color=COLOR[p], label=LABEL[p], lw=2)
    ax.set(xlabel="Assumed classical copy latency (ns)", ylabel="Total modeled duration (µs)",
           title="Copy-Latency Sensitivity — 100 Benchmarks")
    ax.legend(fontsize=9, loc="center right")
    save(fig, "16_copy_sensitivity")

    # derived CSVs of the original analysis
    pd.DataFrame({"pipeline": PIPES, "total_duration_us": ms.total_duration_us.values,
                  "mean_fidelity_idle": fs.mean_fidelity_idle.values}).to_csv(
        A / "duration_fidelity_tradeoff.csv", index=False)
    af = pd.read_csv(A / "all_fidelity.csv")
    af = af[af.pm == "calibration"].pivot_table(index="benchmark", columns="pipeline", values="F_idle")
    gain = af.sub(af["matched_o3_dyn"], axis=0)
    gain[sorted(gain.columns)].to_csv(A / "per_benchmark_fidelity_gain.csv")

    for name in ("01_total_duration", "08_optimization_outcomes", "10_benchmark_families", "11_fidelity",
                 "14_rule_family_frequency", "16_copy_sensitivity"):
        shutil.copy(A / f"{name}.pdf", FIG / f"{name}.pdf")
    print("figures written to", A, "and", FIG)


if __name__ == "__main__":
    main()
