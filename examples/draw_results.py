"""Draw docs/figures/run_time_saved.svg and its dark twin: every benchmark circuit's cut in modeled run time against Qiskit's highest optimization level.

    python examples/draw_results.py

It reads the published runs of the final version (experiments/v2/README.md, Section 16.25) and measures nothing.
"""
import gzip
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ROWS = ROOT / "experiments/v2/results/final_21_rows.jsonl.gz"
LIGHT = {"surface": "#ffffff", "ink": "#191919", "soft": "#666666", "grid": "#e7e7e7", "base": "#c2c2c2", "ours": "#257de0", "longer": "#f47230"}
DARK = {"surface": "#0d1117", "ink": "#efefef", "soft": "#9c9c9c", "grid": "#303030", "base": "#474747", "ours": "#338ced", "longer": "#e76624"}


def cuts():
    """The cut in % of each circuit, mean over its seeds, largest first."""
    out = {}
    with gzip.open(ROWS, "rt") as f:
        for r in map(json.loads, f):
            out.setdefault(r["key"], []).append(100 * (1 - r["final"]["ns"] / r["o3"]["ns"]))
    return sorted((st.mean(v) for v in out.values()), reverse=True)


def draw(values, colors, path):
    c, n, mean = colors, len(values), st.mean(values)
    shorter, longer = sum(v > 1e-9 for v in values), sum(v < -1e-9 for v in values)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.hashsalt": "superopt"})
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=c["surface"])
    fig.subplots_adjust(left=0.085, right=0.975, top=0.80, bottom=0.10)
    ax.set_facecolor(c["surface"])
    ax.fill_between(range(n + 1), values + values[-1:], step="post", color=c["ours"], linewidth=0,
                    where=[v > 0 for v in values] + [False])
    ax.bar([i + 0.5 for i, v in enumerate(values) if v < -1e-9], [v for v in values if v < -1e-9], width=3, color=c["longer"])
    ax.axhline(0, color=c["base"], linewidth=1)
    ax.axhline(mean, color=c["soft"], linewidth=1.5, dashes=(4, 2.7))
    ax.text(n, mean - 2.5, f"average {mean:.1f}%", ha="right", va="top", color=c["ink"], fontsize=13, fontweight="bold")
    same = f"{n - shorter - longer} take the same time"
    if longer:
        ax.text(n - 8, -38, "1 circuit takes longer" if longer == 1 else f"{longer} circuits take longer", ha="right", va="center", color=c["soft"])
    ax.text(n - 8, -9, same if longer else f"{same}, none takes longer", ha="right", va="center", color=c["soft"])
    low = -62 if longer else -18
    ticks = range(-50 if longer else 0, 101, 25)
    ax.set(xlim=(0, n + 2), ylim=(low, 100), yticks=ticks, xticks=[])
    ax.set_yticklabels([f"{t}%".replace("-", "−") for t in ticks])
    ax.set_xlabel(f"The {n} benchmark circuits, sorted by saving", color=c["soft"])
    ax.tick_params(length=0, colors=c["soft"])
    ax.grid(axis="y", color=c["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.text(0.02, 0.93, f"{shorter} of {n} circuits finish sooner than with Qiskit", fontsize=15, fontweight="bold", color=c["ink"])
    fig.text(0.02, 0.87, "Run time saved against Qiskit's highest optimization level, on a model of IBM's Kingston chip", fontsize=10.5, color=c["soft"])
    fig.savefig(path, metadata={"Date": None}, facecolor=c["surface"])
    plt.close(fig)


if __name__ == "__main__":
    values = cuts()
    for colors, name in ((LIGHT, "run_time_saved.svg"), (DARK, "run_time_saved_dark.svg")):
        draw(values, colors, ROOT / "docs/figures" / name)
    print(f"{len(values)} circuits, mean cut {st.mean(values):.1f}%, half of them save at least {st.median(values):.0f}%")
