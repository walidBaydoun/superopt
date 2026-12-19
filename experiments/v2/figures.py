"""Figures for the superopt 2.0 results (static PNG, 300 dpi) in experiments/v2/figures/.

  matcher_benchmarks.png  100 benchmarks: duration reduction vs matched O3, per table,
                          window vs dependency-graph matcher (rerun_100_summary.json)
  pass_time.png           rewrite-pass time vs circuit size, random dynamic circuits of
                          8 to 156 qubits (large_circuits.json)
  partition_cost.png      time to partition every circuit of length <= 4 by qubits,
                          exact channels vs modular fingerprints (scaling_universe.json)

    python experiments/v2/figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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
    ax.set_xlabel("Modeled duration reduction vs matched O3, 100 benchmarks (%)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(r["reduction_vs_matched_pct"] for r in rows.values() if r["pipeline"].startswith("ecc")
                       and not r["pipeline"].endswith("_whole")) * 1.18)
    ax.barh([], [], color=BLUE, label="Window matcher (published)")
    ax.barh([], [], color=ORANGE, label="Dependency-graph matcher")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "matcher_benchmarks.png"), dpi=300)
    plt.close(fig)


def pass_time():
    rows = json.load(open(os.path.join(RES, "large_circuits.json")))["rows"]
    size = {r["benchmark"]: r["ops"] for r in rows if r["pipeline"] == "matched_logical"}
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for p, label, color in (("ecc_w_complete_t", "Window matcher", BLUE),
                            ("ecc_w_complete_t_graph", "Dependency-graph matcher", ORANGE)):
        pts = sorted((size[r["benchmark"]], r["pass_ms"] / 1000) for r in rows
                     if r["pipeline"] == p and r["benchmark"].startswith("random_"))
        ax.plot([x for x, _ in pts], [y for _, y in pts], "o-", color=color, lw=2, ms=5, label=label,
                markeredgecolor="white", markeredgewidth=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Instructions in the circuit (random dynamic Clifford+T, 8 to 156 qubits)")
    ax.set_ylabel("Rewrite pass time (s)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pass_time.png"), dpi=300)
    plt.close(fig)


def partition_cost():
    rows = json.load(open(os.path.join(RES, "scaling_universe.json")))["rows"]
    last = [r for r in rows if "total_seconds" in r and r["gates"] == "clifford+t" and r["length"] == 4]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for method, label, color in (("exact", "Exact channels", BLUE), ("modular", "Modular fingerprints", AQUA)):
        pts = sorted((r["n_qubits"], r["total_seconds"]) for r in last if r["method"] == method)
        ax.plot([x for x, _ in pts], [max(y, 0.05) for _, y in pts], "o-", color=color, lw=2, ms=6, label=label,
                markeredgecolor="white", markeredgewidth=0.8)
    ax.set_yscale("log")
    ax.set_xticks(sorted({r["n_qubits"] for r in last}))
    ax.set_xlabel("Qubits (2 classical bits, Clifford+T, every circuit of length 4 or less)")
    ax.set_ylabel("Time to partition all circuits (s)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "partition_cost.png"), dpi=300)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in (matcher_benchmarks, pass_time, partition_cost):
        try:
            f()
            print("wrote", f.__name__)
        except FileNotFoundError as e:
            print("skipped", f.__name__, e)


if __name__ == "__main__":
    main()
