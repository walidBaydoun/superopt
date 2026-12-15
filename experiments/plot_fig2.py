"""Fig. 2: per-benchmark structure counts (the proposal's metrics, plus depth).

    python experiments/plot_fig2.py      (reads experiments/legacy_15/results/benchmarks.csv)

Panels: two-qubit gates (CZ on IBM Kingston; one per logical CX), mid-circuit
measurements, conditional operations, depth. Bars: o3, o3_4 (baseline), o3_4_rules;
full is drawn hatched and labelled "whole-program methods". Writes
experiments/legacy_15/figures/fig2_structure.{png,pdf}.
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({          # the course template's settings (figures/make_example_figure.py)
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42,
})

HERE = os.path.dirname(os.path.abspath(__file__))
PIPES = [("o3", "o3"), ("o3_4", "o3_4 (baseline)"),
         ("o3_4_rules", "o3_4_rules"), ("full", "full (whole-program methods)")]
COLORS = {"o3": "#257de0", "o3_4": "#f47230", "o3_4_rules": "#00b894", "full": "#f2a600"}
METRICS = [("cz", "CX/CZ gates"), ("mid_meas", "Mid-circuit measurements"),
           ("cond_ops", "Conditional operations"), ("depth", "Depth")]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    rows = list(csv.DictReader(open(os.path.join(HERE, "legacy_15", "results", "benchmarks.csv"))))
    benches = list(dict.fromkeys(r["benchmark"] for r in rows))
    val = {(r["benchmark"], r["pipeline"]): r for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.6), sharex=True)   # two-column width (figure*)
    axes = axes.ravel()
    w = 0.2
    for ax, (key, title) in zip(axes, METRICS):
        for k, (p, label) in enumerate(PIPES):
            xs = [i + (k - 1.5) * w + (0.05 if p == "full" else 0) for i in range(len(benches))]
            ys = [int(val[(b, p)][key]) for b in benches]
            ax.bar(xs, ys, width=w * 0.9, color=COLORS[p] if p != "full" else "white",
                   edgecolor=COLORS[p], linewidth=1.2 if p == "full" else 0,
                   hatch="////" if p == "full" else None, label=label, zorder=3)
        ax.set_title(title, loc="left", fontsize=8, color=INK)
        ax.grid(axis="y", color=GRID, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(INK2)
        ax.tick_params(colors=INK2)
        ax.set_ylim(bottom=0)
    short = {"teleport_chain_": "tele", "iterative_qpe_": "iqpe", "dynamic_ghz_": "ghz",
             "repetition_": "rep", "rounds": "", "random_": "rand"}
    labels = []
    for b in benches:
        for k, v in short.items():
            b = b.replace(k, v)
        labels.append(b)
    for ax in axes[2:]:
        ax.set_xticks(range(len(benches)))
        ax.set_xticklabels(labels, rotation=60, ha="right")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(HERE, "legacy_15", "figures")
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig2_structure.{ext}"), dpi=200)
    print("wrote experiments/legacy_15/figures/fig2_structure.png/.pdf")


if __name__ == "__main__":
    main()
