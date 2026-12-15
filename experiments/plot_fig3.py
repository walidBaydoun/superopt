"""Fig. 3: mean Hellinger fidelity vs readout error pm.

    python experiments/plot_fig3.py      (reads experiments/legacy_15/results/noise_sweep.csv)

For each pipeline, pm and simulator seed, the fidelity is averaged over the 15 benchmarks;
points show the mean over the 5 seeds and error bars one standard deviation. Left panel:
F (Kingston gate noise + readout pm). Right panel: F_idle (also T1/T2 decay while qubits
wait). Writes experiments/legacy_15/figures/fig3_fidelity_vs_pm.{png,pdf}.
"""
import csv
import os
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({          # the course template's settings (figures/make_example_figure.py)
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42,
})

HERE = os.path.dirname(os.path.abspath(__file__))
PIPES = [("o3", "o3", "o"), ("o3_4", "o3_4 (baseline)", "s"),
         ("o3_4_rules", "o3_4_rules", "^"), ("full", "full (whole-program)", "D")]
COLORS = {"o3": "#257de0", "o3_4": "#f47230", "o3_4_rules": "#00b894", "full": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    rows = list(csv.DictReader(open(os.path.join(HERE, "legacy_15", "results", "noise_sweep.csv"))))
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.6), sharey=True)     # one column
    for ax, col, title in zip(axes, ("F", "F_idle"), ("Gate + readout", "+ idle decay")):
        for p, label, marker in PIPES:
            per = defaultdict(list)                  # (pm, seed) -> fidelities over benchmarks
            for r in rows:
                if r["pipeline"] == p:
                    per[(float(r["pm"]), int(r["seed"]))].append(float(r[col]))
            pms = sorted({pm for pm, _ in per})
            means, sds = [], []
            for pm in pms:
                seed_means = [np.mean(v) for (q, _), v in per.items() if q == pm]
                means.append(np.mean(seed_means))
                sds.append(np.std(seed_means, ddof=1) if len(seed_means) > 1 else 0.0)
            ax.errorbar([100 * x for x in pms], means, yerr=sds, color=COLORS[p], marker=marker,
                        markersize=4, linewidth=1.2, capsize=2, label=label, zorder=3)
        ax.set_title(title, loc="left", fontsize=8, color=INK)
        ax.set_xlabel(r"Readout error $p_m$ (%)", color=INK2)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5])
        ax.set_xticklabels(["0.5", "1", "2", "5"])
        ax.minorticks_off()
        ax.grid(color=GRID, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(INK2)
        ax.tick_params(colors=INK2)
    axes[0].set_ylabel("Mean Hellinger fidelity", color=INK2)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    out = os.path.join(HERE, "legacy_15", "figures")
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig3_fidelity_vs_pm.{ext}"), dpi=200)
    print("wrote experiments/legacy_15/figures/fig3_fidelity_vs_pm.png/.pdf")


if __name__ == "__main__":
    main()
