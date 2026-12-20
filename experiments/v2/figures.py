"""Figures for the superopt 2.0 results (static PNG, 300 dpi) in experiments/v2/figures/.

  matcher_benchmarks.png  100 benchmarks: duration reduction vs matched O3, per table,
                          window vs dependency-graph matcher (rerun_100_summary.json)
  pass_time.png           rewrite-pass time vs circuit size, random dynamic circuits of
                          8 to 156 qubits (large_circuits.json)
  partition_cost.png      time to partition every circuit of length <= 4 by qubits,
                          exact channels vs modular fingerprints (scaling_universe.json)
  population_gain.png     random dynamic circuits, 2 to 156 qubits: mean per-circuit
                          reduction vs matched O3 with 95% intervals, error weight and
                          Kingston duration (population_random.json)

    python experiments/v2/figures.py
"""
import json
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "figures")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})


def matcher_benchmarks():
    s = json.load(open(os.path.join(RES, "rerun_100_summary.json")))
    rows = {r["pipeline"]: r for r in s["pipelines"]}
    tables = [("ecc_weight", "ECC-W (published)"), ("ecc_kingston", "ECC-K (published)"),
              ("ecc_kingston_complete", "ECC-K complete"), ("ecc_weight_complete_t", "ECC-W complete, Clifford+T"),
              ("ecc_kingston_complete_t", "ECC-K complete, Clifford+T"),
              ("ecc_ft_complete_t", "Fault-tolerant complete, Clifford+T")]
    tables = [t for t in tables if t[0] in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    h = 0.36
    for k, (key, label) in enumerate(tables):
        y = len(tables) - 1 - k
        for dy, p, color in ((h / 2 + 0.02, key, BLUE), (-h / 2 - 0.02, key + "_graph", ORANGE)):
            v = rows[p]["reduction_vs_matched_pct"]
            ax.barh(y + dy, v, height=h, color=color, edgecolor="white", linewidth=0.8)
            ax.text(v + 0.25, y + dy, f"{v:.1f}%", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(tables)))
    ax.set_yticklabels([t[1] for t in reversed(tables)])
    ax.set_xlabel("Duration reduction vs matched O3 (%), 100 benchmarks")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(r["reduction_vs_matched_pct"] for r in rows.values() if r["pipeline"].startswith("ecc")
                       and not r["pipeline"].endswith("_whole")) * 1.18)
    ax.legend(handles=[Patch(color=BLUE, label="Window matcher (published)"),
                       Patch(color=ORANGE, label="Dependency-graph matcher")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "matcher_benchmarks.png"), dpi=300)
    plt.close(fig)


def pass_time():
    rows = json.load(open(os.path.join(RES, "large_circuits.json")))["rows"]
    size = {r["benchmark"]: r["ops"] for r in rows if r["pipeline"] == "matched_logical"}
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    qubits = {r["benchmark"]: r["qubits"] for r in rows if r["pipeline"] == "matched_logical"}
    for p, label, color in (("ecc_w_complete_t", "Window matcher", BLUE),
                            ("ecc_w_complete_t_graph", "Dependency-graph matcher", ORANGE)):
        pts = [(size[r["benchmark"]], r["pass_ms"] / 1000, r["benchmark"].split("_s")[0]) for r in rows
               if r["pipeline"] == p and r["benchmark"].startswith("random_")]
        ax.scatter([x for x, _, _ in pts], [y for _, y, _ in pts], s=14, color=color, alpha=0.55, linewidths=0)
        groups = {}
        for x, y, g in pts:                       # median over the seeds of one size
            groups.setdefault(g, []).append((x, y))
        med = sorted((float(np.median([x for x, _ in v])), float(np.median([y for _, y in v])))
                     for v in groups.values())
        ax.plot([x for x, _ in med], [y for _, y in med], "o-", color=color, lw=2, ms=5, label=label,
                markeredgecolor="white", markeredgewidth=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Instructions (random dynamic Clifford+T circuits, 8 to 156 qubits)")
    ax.set_ylabel("Rewrite pass time (s)")
    ax.legend(loc="upper left", fontsize=8, title="median over seeds; dots: each circuit", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pass_time.png"), dpi=300)
    plt.close(fig)


def partition_cost():
    rows = json.load(open(os.path.join(RES, "scaling_universe.json")))["rows"]
    # from 2 qubits: at 1 qubit both take under the 0.1 s resolution of the timings
    last = [r for r in rows if "total_seconds" in r and r["gates"] == "clifford+t" and r["length"] == 4
            and r["n_qubits"] >= 2]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for method, label, color in (("exact", "Exact channels", BLUE), ("modular", "Modular fingerprints", AQUA)):
        pts = sorted((r["n_qubits"], r["total_seconds"]) for r in last if r["method"] == method)
        ax.plot([x for x, _ in pts], [y for _, y in pts], "o-", color=color, lw=2, ms=6, label=label,
                markeredgecolor="white", markeredgewidth=0.8)
    ax.set_yscale("log")
    ax.set_xticks(sorted({r["n_qubits"] for r in last}))
    ax.set_xlabel("Qubits (2 classical bits, Clifford+T, every circuit of length 4 or less)")
    ax.set_ylabel("Time to partition all circuits (s)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "partition_cost.png"), dpi=300)
    plt.close(fig)


def population_gain():
    s = json.load(open(os.path.join(RES, "population_random.json")))
    rows = s["by_qubits"]
    lines = (("ecc_w_published", "Published table, window", MUTED, "--"),
             ("ecc_w_complete_t", "Complete Clifford+T table, window", BLUE, "-"),
             ("ecc_w_complete_t_graph", "Complete Clifford+T table, graph", ORANGE, "-"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for ax, metric, title in ((axes[0], None, "Error weight"), (axes[1], "device_duration", "Kingston duration")):
        top = 0
        for key, label, color, ls in lines:
            pts = [(r["qubits"], r[key] if metric is None else r[key].get(metric)) for r in rows]
            pts = [(n, e) for n, e in pts if e]
            x = np.array([n for n, _ in pts])
            y = np.array([e["mean_gain_pct"] for _, e in pts])
            h = np.array([e["ci95_pct"] for _, e in pts])
            top = max(top, float((y + h).max()))
            ax.fill_between(x, y - h, y + h, color=color, alpha=0.18, linewidth=0)
            ax.plot(x, y, ls, color=color, lw=2, marker="o", ms=4, markeredgecolor="white",
                    markeredgewidth=0.6, label=label if metric is None else None)
        ax.set_xscale("log", base=2)
        ticks = [n for n in (2, 4, 8, 16, 32, 64, 156) if n <= x.max()]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(n) for n in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Qubits")
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_ylim(0, top * 1.08)
    axes[0].set_ylabel("Mean reduction vs matched O3 (%)")
    fig.legend(loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.99, 0.01, "bands: 95% confidence interval of the mean", ha="right", va="bottom",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    fig.savefig(os.path.join(OUT, "population_gain.png"), dpi=300)
    plt.close(fig)


def five_ops_time():
    """Duration only: every circuit of up to 5 operations (left), random circuits on Kingston (right)."""
    census = json.load(open(os.path.join(RES, "five_ops_census.json")))
    pool = json.load(open(os.path.join(RES, "population_time.json")))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axes[0]
    bars = (("4-op table, window", "4-op table, window", AQUA),
            ("4-op table, graph", "4-op table, graph", BLUE),
            ("5-op table, graph", "5-op table, graph", ORANGE))
    ns = sorted(census["spaces"], key=int)
    width = 0.26
    for j, (key, label, color) in enumerate(bars):
        y = [census["spaces"][n]["rows"][0]["scheduled_duration"][key]["mean_gain_pct"] for n in ns]
        ax.bar(np.arange(len(ns)) + (j - 1) * width, y, width * 0.92, color=color, label=label)
    ax.set_xticks(np.arange(len(ns)))
    ax.set_xticklabels(ns)
    ax.set_xlabel("Qubits")
    ax.set_ylabel("Mean duration reduction (%)")
    ax.set_title("Every circuit of 1 to 5 operations", fontsize=9, color=INK)
    ax = axes[1]
    rows = pool["by_qubits"]
    lines = (("ecc_k_published", "Published table, window", MUTED, "--"),
             ("ecc_k_complete_t_4q_graph", None, BLUE, "-"),
             ("ecc_k5_complete_t_4q_graph", None, ORANGE, "-"))
    x = np.array([r["qubits"] for r in rows])
    for key, label, color, ls in lines:
        y = np.array([r[key]["mean_gain_pct"] for r in rows])
        h = np.array([r[key]["ci95_pct"] for r in rows])
        ax.fill_between(x, y - h, y + h, color=color, alpha=0.18, linewidth=0)
        ax.plot(x, y, ls, color=color, lw=2, marker="o", ms=4, markeredgecolor="white",
                markeredgewidth=0.6, label=label)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xscale("log", base=2)
    ticks = (2, 4, 8, 16, 32, 64, 156)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(n) for n in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Qubits")
    ax.set_ylabel("Mean reduction vs matched O3 (%)")
    ax.set_title("1,000 random circuits per size, on Kingston", fontsize=9, color=INK)
    fig.legend(loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.99, 0.01, "bands: 95% confidence interval of the mean", ha="right", va="bottom",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    fig.savefig(os.path.join(OUT, "five_ops_time.png"), dpi=300)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in (matcher_benchmarks, pass_time, partition_cost, population_gain, five_ops_time):
        try:
            f()
            print("wrote", f.__name__)
        except FileNotFoundError as e:
            print("skipped", f.__name__, e)


if __name__ == "__main__":
    main()
