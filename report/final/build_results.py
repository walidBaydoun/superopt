"""Draw the report's figures, write its result tables, and check the numbers in its text.

    python build_results.py                     # figures and table rows, then the check
    python build_results.py --check             # the check alone
    python build_results.py --results DIR       # other folder with the result files

Everything is read from experiments/v2/results and experiments/final_100/analysis; nothing is measured here. The check builds the
sentence fragments that carry a number from the result files and looks for them in report.tex,
so a number that no longer matches its file is reported and the script exits with status 1.
"""
import argparse
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#6B6B6B"
ARITHMETIC = ("adder", "multiplier")   # names of the 20 adders and multipliers in the comparison


def load(folder, name):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def pct(x, digits=1):
    """A signed percentage body for LaTeX, rounded half up like the README's tables."""
    s = f"{x:.{digits}f}"
    return s if float(s) >= 0 else "$-$" + s[1:]


def pm(pair, digits=1):
    return f"{pct(pair[0], digits)} $\\pm$ {pair[1]:.{digits}f}"


def num(n):
    return f"{n:,}".replace(",", "{,}")


def tex_name(key):
    return key.replace("mqt_", "").replace("qasmbench_", "").replace("_", r"\_")


# ---------------------------------------------------------------- figures

def style(plt):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def save(fig, name):
    fig.savefig(HERE / "figures" / f"{name}.pdf", metadata={"CreationDate": None})


def fig_random(plt, R):
    time = R["population_time"]["by_qubits"]
    search = R["search_mode_random"]["by_qubits"]
    fig, ax = plt.subplots(figsize=(3.45, 2.75), layout="constrained")
    series = [
        (search, "search_alt", "search, equal alternatives", BLUE, "o", "-"),
        (search, "search", "search", GREEN, "s", "-"),
        (time, "ecc_k5_complete_t_4q_graph", "graph matcher", ORANGE, "^", "--"),
        (time, "ecc_k_published", "window matcher (first version)", GREY, "D", ":")]
    for rows, key, label, color, marker, dash in series:
        d = [r["pipelines"][key] if "pipelines" in r else r[key] for r in rows]
        x = [r["qubits"] for r in rows]
        ax.errorbar(x, [q["mean_gain_pct"] for q in d], yerr=[q["ci95_pct"] for q in d], color=color,
                    marker=marker, ms=3.5, lw=1.2, ls=dash, elinewidth=0.8, label=label)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64, 156], ["2", "4", "8", "16", "32", "64", "156"])
    ax.minorticks_off()
    ax.set_xlabel("qubits")
    ax.set_ylabel("duration cut vs. O3 (%)")
    fig.legend(loc="outside lower center", ncols=1, handlelength=2.6)
    save(fig, "20_random_width")
    return fig


def fig_quspect(plt, R):
    per = R["compare_tools"]["quspect"]["best"]["per_circuit"]
    fig, ax = plt.subplots(figsize=(3.45, 3.35), layout="constrained")
    groups = [("adders and multipliers (20)", True, ORANGE, "^"), ("other circuits (85)", False, BLUE, "o")]
    for label, arith, color, marker in groups:
        d = [v for k, v in per.items() if any(a in k for a in ARITHMETIC) == arith]
        ax.scatter([100 * v["tool_us"] / v["o3_us"] for v in d], [100 * v["ours_us"] / v["o3_us"] for v in d],
                   s=16, marker=marker, facecolor="none", edgecolor=color, lw=0.9, label=label)
    ax.plot([0, 110], [0, 110], color="black", lw=0.7)
    ax.text(47, 54, "equal", rotation=45, fontsize=8, ha="center", va="center", rotation_mode="anchor")
    ax.set_xlim(0, 110), ax.set_ylim(0, 110)
    ax.set_aspect("equal")
    ax.set_xticks(range(0, 101, 20)), ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("quspect duration (% of O3)")
    ax.set_ylabel("our duration (% of O3)")
    ax.text(12, 103, "quspect shorter", fontsize=8, color=GREY)
    ax.text(74, 4, "ours shorter", fontsize=8, color=GREY)
    fig.legend(loc="outside lower center", ncols=1, handletextpad=0.3)
    save(fig, "21_quspect_scatter")
    return fig


def fig_joint(plt, R):
    import numpy as np
    per = R["mapping_search"]["per_circuit"].values()
    groups = [("need SWAPs", [v for v in per if not v["develop"] and v["needs_swaps"]]),
              ("need no SWAP", [v for v in per if not v["develop"] and not v["needs_swaps"]]),
              ("design set", [v for v in per if v["develop"]])]
    arms = [("pass", "search after routing", GREY, "D"), ("mapping", "mapping by time alone", ORANGE, "^"),
            ("joint", "joint search", BLUE, "o")]
    fig, ax = plt.subplots(figsize=(3.45, 2.9), layout="constrained")
    for g, (name, rows) in enumerate(groups):
        for a, (key, label, color, marker) in enumerate(arms):
            y = np.sort([v[key][0] for v in rows])
            x0 = g + (a - 1) * 0.29
            spread = np.resize([-0.09, 0.03, -0.03, 0.09, 0.0, 0.06, -0.06], len(y))
            ax.scatter(x0 + spread, y, s=5, color=color, marker=marker, alpha=0.45, lw=0,
                       label=label if g == 0 else None)
            m, half = y.mean(), t_half(y)
            ax.errorbar([x0 + 0.145], [m], yerr=[half], color="black", marker="_", ms=5, lw=1, capsize=1.5)
    ax.axhline(0, color="black", lw=0.6, zorder=0)
    ax.set_xticks(range(3), [f"{n}\n({len(r)})" for n, r in groups])
    ax.tick_params(axis="x", length=0, labelsize=8)
    ax.set_ylabel("duration cut vs. O3 (%)")
    fig.legend(loc="outside lower center", ncols=1, markerscale=1.8, handletextpad=0.3)
    save(fig, "22_joint_search")
    return fig


def fig_dynamic(plt, R):
    best = R["dynamic_pairs"]["best"]
    names = {"ghz": "GHZ state", "qft": "QFT", "qpe": "phase estimation", "bv": "Bernstein-Vazirani",
             "fanout": "CX fan-out", "parity": "parity", "mcx": "multi-controlled X"}
    keys, y, pos = list(best), [], 0.0
    for i, k in enumerate(keys):
        if i and k.split("-")[0] != keys[i - 1].split("-")[0]:
            pos += 0.8
        y.append(pos)
        pos += 1
    fig, ax = plt.subplots(figsize=(3.45, 4.7), layout="constrained")
    normal = [best[k]["joint"]["normal"][0] for k in keys]
    dynamic = [best[k]["joint"]["dynamic"][0] for k in keys]
    ax.hlines(y, normal, dynamic, color="#BBBBBB", lw=1.2, zorder=1)
    ax.scatter(normal, y, s=18, color=BLUE, marker="o", label="best normal version", zorder=2)
    ax.scatter(dynamic, y, s=20, color=ORANGE, marker="s", label="best dynamic version", zorder=2)
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.grid(axis="x", color="#E5E5E5", lw=0.6), ax.set_axisbelow(True)
    ax.set_yticks(y, [f"{names[k.split('-')[0]]}, {k.split('-')[1]}" for k in keys])
    ax.set_ylim(max(y) + 0.8, -0.8)
    ax.set_xlabel("duration after the joint search (µs)")
    fig.legend(loc="outside lower center", ncols=2, handletextpad=0.2, columnspacing=1)
    save(fig, "23_dynamic_vs_normal")
    return fig


def rows_of(name):
    """A summary table of the first version's evaluation (experiments/final_100/analysis)."""
    import csv
    with open(HERE.parents[1] / "experiments" / "final_100" / "analysis" / f"{name}.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fig_families(plt, R):
    d = {(r["family"], r["pipeline"]): r for r in rows_of("benchmark_family_improvements") if r["baseline"] == "matched_o3_dyn"}
    arms = [("ecc_kingston", "ECC-K", BLUE, None), ("whole_only", "Whole", "#BBBBBB", None),
            ("ecc_kingston_whole", "ECC+Whole", ORANGE, "////")]
    names = ["Random dynamic", "Iterative QPE", "Teleportation", "Repetition code", "Dynamic GHZ"]
    fig, ax = plt.subplots(figsize=(3.45, 2.9), layout="constrained")
    for a, (key, label, color, hatch) in enumerate(arms):
        ax.barh([i + (a - 1) * 0.27 for i in range(len(names))], [float(d[n, key]["aggregate_improvement_pct"]) for n in names],
                height=0.25, color=color, hatch=hatch, edgecolor="white", lw=0.4, label=label)
    ax.set_yticks(range(len(names)), [f"{n} ({d[n, 'ecc_kingston']['benchmarks']})" for n in names], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("cut in summed duration vs. Matched (%)")
    ax.grid(axis="x", color="#E5E5E5", lw=0.6), ax.set_axisbelow(True)
    fig.legend(loc="outside lower center", ncols=3, handlelength=1.4)
    save(fig, "10_benchmark_families")
    return fig


def fig_rule_families(plt, R):
    d = {}
    for r in rows_of("rule_family_summary"):
        d.setdefault(r["family"], {})[r["strategy"]] = int(r["applications"])
    top = sorted(d, key=lambda f: -d[f].get("ecc_kingston", 0))[:11]

    def name(f):
        words = {"oneq": "1-qubit", "cx": "CX", "meas": "measurement"}
        parts = [p.rsplit("_", 1) for p in f.split("__")]
        return ", ".join(("+" if way == "up" else "\u2212") + words.get(k, k) for k, way in sorted(parts, key=lambda p: p[1] != "up"))
    fig, ax = plt.subplots(figsize=(3.45, 3.3), layout="constrained")
    for a, (key, label, color) in enumerate([("ecc_kingston", "ECC-K", BLUE), ("ecc_weight", "ECC-W", "#BBBBBB")]):
        ax.barh([i + (a - 0.5) * 0.38 for i in range(len(top))], [d[f].get(key, 0) for f in top], height=0.36, color=color, label=label)
    ax.set_yticks(range(len(top)), [name(f) for f in top])
    ax.invert_yaxis()
    ax.set_xlabel("rewrites applied")
    fig.legend(loc="outside lower center", ncols=2, handlelength=1.4)
    save(fig, "14_rule_family_frequency")
    return fig


def fig_copy(plt, R):
    d = rows_of("copy_sensitivity_summary")
    fig, ax = plt.subplots(figsize=(3.45, 2.8), layout="constrained")
    for key, label, color, marker, dash in [("matched_o3_dyn", "Matched", GREY, "D", ":"), ("ecc_kingston", "ECC-K", BLUE, "o", "-"),
                                            ("whole_only", "Whole", GREEN, "s", "-"), ("ecc_kingston_whole", "ECC+Whole", ORANGE, "^", "--")]:
        p = sorted((int(r["copy_ns"]), float(r["total_duration_ns"]) / 1000) for r in d if r["pipeline"] == key)
        ax.plot(*zip(*p), color=color, marker=marker, ms=3.5, lw=1.2, ls=dash, label=label)
    ax.set_ylim(0, 1400)
    ax.set_xlabel("assumed copy latency (ns)")
    ax.set_ylabel("total duration (\u00b5s)")
    fig.legend(loc="outside lower center", ncols=2)
    save(fig, "16_copy_sensitivity")
    return fig


def t_half(values):
    """Half-width of the 95% t interval of the mean."""
    from scipy.stats import t
    n = len(values)
    return float(t.ppf(0.975, n - 1) * st.stdev(values) / math.sqrt(n))


def family(key):
    """The suite and family of a circuit key such as mqt_qft_32."""
    return key.rsplit("_", 1)[0]


def family_interval(per_circuit, column, draws=100_000):
    """95% bootstrap interval of the mean cut when whole families are resampled."""
    import numpy as np
    groups = {}
    for key, v in per_circuit.items():
        groups.setdefault(family(key), []).append(v[column][0])
    total = np.array([sum(g) for g in groups.values()])
    size = np.array([len(g) for g in groups.values()])
    pick = np.random.default_rng(0).integers(len(total), size=(draws, len(total)))
    low, high = np.percentile(total[pick].sum(1) / size[pick].sum(1), [2.5, 97.5])
    return f"{low:.1f}\\% to {high:.1f}\\%"


# ---------------------------------------------------------------- tables

def table_joint(R):
    m = R["mapping_search"]
    rows = [("All", "all"), ("Not used for the design", "held_out"), ("\\quad that need SWAPs", "held_out_needing_swaps"),
            ("\\quad that need none", "held_out_without_swaps"), ("Used for the design", "develop")]
    out = []
    for name, key in rows:
        g = m[key]
        out.append(f"{name} & {g['circuits']} & {pm(g['pass'])} & {pm(g['mapping'])} & {pm(g['joint'])} & "
                   f"{pct(g['median_joint'])} & {pm(g['joint_vs_o3_same_compile_time'])}\\\\")
    return out


def table_tools(R):
    c = R["compare_tools"]
    rows = [("quspect", c["quspect"]["best"]["all"]), ("\\quad need SWAPs", c["quspect"]["best"]["needing_swaps"]),
            ("\\quad need none", c["quspect"]["best"]["without_swaps"]),
            ("\\quad same compile time", c["quspect"]["same_compile_time"]["all"]), None]
    m = c["mirage"]
    m = m.get("best", m)
    rows += [("MIRAGE", m["all"]), ("\\quad need SWAPs", m["needing_swaps"]), ("\\quad need none", m["without_swaps"]), None,
             ("qlin", c["qlin"]["best"]["all"]), ("\\quad same compile time", c["qlin"]["same_compile_time"]["all"])]
    out = []
    for r in rows:
        if r is None:
            out.append("\\midrule")
            continue
        name, g = r
        q = g["ours_over_tool_geomean"]
        out.append(f"{name} & {g['circuits']} & {pm(g['tool_cut'])} & {pct(g['median_tool_cut'])} & "
                   f"{pm(g['ours_cut'])} & {pct(g['median_ours_cut'])} & {q[0]:.2f} ({q[1]:.2f}--{q[2]:.2f}) & {g['win']} / {g['tie']} / {g['loss']}\\\\")
    return out


def table_losses(R, tool):
    c = R["compare_tools"][tool]
    per = c.get("best", c)["per_circuit"]
    lost = sorted(((k, v) for k, v in per.items() if v["result"] == "loss"),
                  key=lambda kv: kv[1]["ours_shorter_than_tool"])
    return [f"{tex_name(k)} & {v['o3_us']:.2f} & {v['tool_us']:.2f} & {v['ours_us']:.2f} & "
            f"{-v['ours_shorter_than_tool']:.2f}\\\\" for k, v in lost]


def table_qlin(R):
    c = R["compare_tools"]["qlin"]
    same = c["same_compile_time"]["per_circuit"]
    return [f"{tex_name(k)} & {v['o3_us']:.2f} & {v['tool_us']:.2f} & {same[k]['tool_us']:.2f} & {v['ours_us']:.2f}\\\\"
            for k, v in c["best"]["per_circuit"].items()]


def table_gates(R):
    per = R["gates_for_feedforward"]["per_circuit"]
    order = [f"mqt_{f}_{w}" for f, widths in (("dynamic_qft", (4, 8, 16, 32, 64)), ("iqpe", (4, 8, 64)), ("ghz_dynamic", (4, 8, 16, 64)))
             for w in widths] + ["qasmbench_cc_12", "qasmbench_cc_32", "qasmbench_square_root_18"]
    if set(order) != set(per):
        raise SystemExit("gates_for_feedforward.json: the circuits have changed")
    us = lambda v, arm: f"{v[arm]['ns'] / 1000:.2f}" if arm in v else "--"
    pair = lambda v, what: f"{v['o3'][what]:,.0f} / {v['gates'][what]:,.0f}"
    return [f"{tex_name(k)} & {us(v, 'o3')} & {us(v, 'forms_o3')} & {us(v, 'qlin')} & {us(v, 'joint')} & {us(v, 'gates')} & "
            f"{pct(v['gates']['cut_percent'])} & {pair(v, 'if_else')} & {pair(v, 'cz')}\\\\" for k, v in ((k, per[k]) for k in order)]


def table_length(R):
    d = R["rule_length"]["rule_length"]
    rows = [("None: mapping by time only", "none"), ("Up to 2 operations", "le2"), ("Up to 3", "le3"), ("Up to 4", "le4"),
            ("Up to 5: the full search", "le5"), ("Up to 5, no alternatives", "noalt")]
    return [f"{name} & {pct(d['all'][k]['mean'])} & {d['all'][k]['ci95_families'][0]:.1f} to {d['all'][k]['ci95_families'][1]:.1f} & "
            f"{pct(d['held_out'][k]['mean'])} & {pct(d['dynamic'][k]['mean'])}\\\\" for name, k in rows]


def table_delay(R):
    d = R["rule_length"]["feed_forward"]["all"]
    return [f"{float(us):.2f} & {pct(d['le5'][us]['mean'])} & {pct(d['le5'][us]['median'])} & "
            f"{pct(d['gates4'][us]['mean'])} & {pct(d['gates4'][us]['median'])}\\\\" for us in d["le5"]]


def table_families(R):
    """Mean cut per circuit family, over its widths (each width is the mean over 6 seeds)."""
    per, fam = R["mapping_search"]["per_circuit"], {}
    for k, v in per.items():
        name, width = k.rsplit("_", 1)
        fam.setdefault(name, []).append((int(width), v))
    out = []
    for name in sorted(fam, key=lambda n: (n.startswith("qasm"), n)):
        d = sorted(fam[name], key=lambda t: t[0])
        cols = [st.mean(v[a][0] for _, v in d) for a in ("pass", "mapping", "joint")]
        same = st.mean(v["joint_vs_o3_same_compile_time"][0] for _, v in d)
        suite = "Q" if name.startswith("qasm") else "M"
        widths = ", ".join(f"{w}{'*' if v['develop'] else ''}" for w, v in d)
        out.append(f"{tex_name(name)} & {suite} & {widths} & " + " & ".join(pct(c) for c in cols + [same]) + "\\\\")
    return out


def table_population(R):
    c = R["census_search"]["spaces"]
    out = []
    for n in "1234":
        rows = c[n]["rows"]
        m = rows["L=1..4"]["search_model"]
        out.append(f"{n} & {num(c[n]['circuits'])} & " + " & ".join(
            f"{m[p]['mean_gain_pct']:.2f}" for p in ("greedy5", "search", "search_alt")) + " & " +
            " & ".join(f"{m[p]['shorter_same_longer_pct'][2]:.2f}" for p in ("greedy5", "search", "search_alt")) + "\\\\")
    return out


def table_benchmarks(R):
    s = R["search_mode_benchmarks"]["pipelines"]
    five = R["five_ops_benchmarks_summary"]
    out = []
    names = [("greedy5", "Graph matcher"), ("search", "Search"), ("search_no_beam", "Search, no beam"),
             ("search_alt", "Search, alternatives")]
    for key, name in names:
        g = s[key]
        a, b, c = g["improved_tied_worse"]
        out.append(f"{name} & {g['mean_gain_pct']:.1f} $\\pm$ {g['ci95_pct']:.1f} & {g['median_gain_pct']:.1f} & "
                   f"{g['aggregate_gain_pct']:.1f} & {a} / {b} / {c} & {g['mean_pass_ms'] / 1000:.2f}\\\\")
    return out


def table_suites(R):
    e = R["physical_search"]["evaluate"]["all"]
    g = R["standard_suites"]["groups"]["all"]
    out = []
    for key, name in [("greedy5", "Graph matcher"), ("search", "Search"), ("search_alt", "Search, alternatives"),
                      ("search_alt_kc", "\\quad on existing CX pairs only")]:
        d = g[key]
        out.append(f"{name} & {pct(d['mean_gain_pct'])} $\\pm$ {d['ci95_pct']:.1f} & " + " / ".join(map(str, d["shorter_same_longer"])) + "\\\\")
    return out


def table_after(R):
    p = R["physical_search"]
    a = p["ablation"]
    rows = [("SWAPs written as three CX, no rules", a["expand"]), ("Rules, no alternatives, no ancilla resets", a["search_noreset"]),
            ("Rules, ancilla resets", a["search_anc"]), ("Rules, alternatives", a["alt_noreset"]),
            ("Full pass", p["evaluate"]["all"]["physical"])]
    return [f"{n} & {pct(d['mean_pct'])} $\\pm$ {d['ci95_pct']:.1f} & " + " / ".join(map(str, d["shorter_same_longer"])) + "\\\\"
            for n, d in rows]


def table_census(R):
    a, b = ({(r["population"], r["size"], r["kind"]): r for r in R[f]["summary"]} for f in ("census_clifford", "census_clifford_t"))
    names = [("All", ("all", "any", "any")), ("\\quad pure", ("all", "any", "pure")),
             ("\\quad secondary", ("all", "any", "secondary")), ("\\quad trade", ("all", "any", "trade")),
             ("Non-redundant", ("nonredundant", "any", "any"))]
    return [name + "".join(f" & {t[k]['qiskit_misses']:,} / {t[k]['circuits']:,} & {t[k]['miss_rate_pct']:.1f}" for t in (a, b)) + "\\\\"
            for name, k in names]


def table_rerun(R):
    p = {q["pipeline"]: q["reduction_vs_matched_pct"] for q in R["rerun_100_summary"]["pipelines"]}
    rows = [("\\eccw, first version", "ecc_weight"), ("\\ecck, first version", "ecc_kingston"),
            ("\\ecck, complete, Clifford", "ecc_kingston_complete"), ("\\eccw, complete, Clifford+$T$", "ecc_weight_complete_t"),
            ("\\ecck, complete, Clifford+$T$", "ecc_kingston_complete_t"), ("$T$ count first, complete", "ecc_ft_complete_t")]
    out = [f"{n} & {p[k]:.2f} & {p[k + '_graph']:.2f}\\\\" for n, k in rows]
    return out + [f"First-version \\ecck\\ + whole-program & {p['ecc_kingston_whole']:.2f} & {p['ecc_kingston_graph_whole']:.2f}\\\\"]


TABLES = {"census": table_census, "rerun": table_rerun, "joint": table_joint, "tools": table_tools, "losses_quspect": lambda R: table_losses(R, "quspect"),
          "losses_mirage": lambda R: table_losses(R, "mirage"), "qlin": table_qlin, "families": table_families,
          "population": table_population, "benchmarks": table_benchmarks, "suites": table_suites, "after": table_after,
          "gates": table_gates, "length": table_length, "delay": table_delay}
RESULTS = ("mapping_search", "compare_tools", "dynamic_pairs", "population_time", "search_mode_random", "search_mode_benchmarks",
           "five_ops_benchmarks_summary", "census_search", "physical_search", "standard_suites", "coverage_clifford",
           "coverage_clifford_t", "coverage_clifford_t_4q", "census_clifford", "census_clifford_t", "five_ops_census",
           "five_ops_rules_clifford_t", "five_ops_rules_clifford_t_4q", "matcher_reach", "rerun_100_summary",
           "rule_length", "gates_for_feedforward", "gates_for_feedforward_verify", "verify_outputs_summary", "qcec_benchmarks", "qcec_random", "qcec_large", "random_sim_check", "alternatives")


def fill(tex, name, rows):
    """The report with the rows between the markers of one table replaced."""
    new, n = re.subn(rf"(% BEGIN {name}\n).*?(% END {name}\n)", lambda m: m[1] + "\n".join(rows) + "\n" + m[2], tex, flags=re.S)
    if n != 1:
        raise SystemExit(f"report.tex: {n} places for table {name}, expected 1")
    return new


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=HERE.parents[1] / "experiments" / "v2" / "results")
    ap.add_argument("--check", action="store_true", help="only check the numbers in report.tex")
    args = ap.parse_args()
    R = {name: load(args.results, name) for name in RESULTS}
    if not args.check:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        style(plt)
        for draw in (fig_random, fig_quspect, fig_joint, fig_dynamic, fig_families, fig_rule_families, fig_copy):
            plt.close(draw(plt, R))
        tex = (HERE / "report.tex").read_text(encoding="utf-8")
        for name, make in TABLES.items():
            tex = fill(tex, name, make(R))
        (HERE / "report.tex").write_text(tex, encoding="utf-8")
    sys.exit(check(R))


def claims(R):
    """Fragments of the report's text, each built from the result files."""
    m, c, p = R["mapping_search"], R["compare_tools"], R["physical_search"]
    q, tools = c["quspect"], c["quspect"]["best"]["per_circuit"]
    cut = lambda pair: f"\\cut{{{pair[0]:.1f}}}{{{pair[1]:.1f}}}"
    mean = lambda d: f"\\cut{{{d['mean_pct']:.1f}}}{{{d['ci95_pct']:.1f}}}"
    arith = [v for k, v in tools.items() if any(a in k for a in ARITHMETIC)]
    other = [v for k, v in tools.items() if not any(a in k for a in ARITHMETIC)]
    avg = lambda rows, key: st.mean(v[key] for v in rows)
    v4, k4 = (R["coverage_clifford_t_4q"], R["coverage_clifford"])
    t3 = R["coverage_clifford_t"]
    r5, r53 = R["five_ops_rules_clifford_t_4q"], R["five_ops_rules_clifford_t"]
    for r in (v4, k4, t3):
        d = r["tables"]
        yield f"{r['circuits']:,} & {r['partition']['n_classes']:,} & {d['weight']['entries']:,} & {d['duration']['entries']:,}"
    for r in (r53, r5):
        yield f"{r['circuits']:,} & {r['partition']['n_classes']:,} & -- & {r['table']['entries']:,}"
    full = v4["tables"]["weight"]["using_all_qubits"]
    yield f"{full['lhs_using_all_qubits']:,} use all four qubits, and {full['of_which_connected']} of these are connected"
    yield f"{r5['new_rules']['entries']:,} minimal five-operation rules"
    yield f"{r5['new_rules']['entries']:,} new minimal rules, which save {r5['new_rules']['serial_duration_saved_ns']['mean'] / 1000:.2f}~$\\mu$s"
    yield f"{r5['new_rules']['entries'] - r5['vs_3_qubits']['new_rules_using_at_most_3_qubits']:,} use all four qubits"
    yield f"({r5['certificates']['proved'] + r53['certificates']['proved']:,} proofs, summed over both)"
    yield f"{t3['t_gate']['t_count_reducible']:,} have an equal circuit with fewer $T$ gates and {t3['t_gate']['t_removable_entirely']:,} have one with none"
    a = R["alternatives"]
    yield f"Of {a['canonical_left_sides']:,} canonical pieces, {a['left_sides_with_alternatives']:,} have such alternatives, {a['alternatives']:,} in all"
    census = [next(r for r in R[f]["summary"] if (r["population"], r["size"], r["kind"]) == ("all", "any", "any")) for f in ("census_clifford", "census_clifford_t")]
    yield f"misses {census[0]['miss_rate_pct']:.1f}\\% of the reducible Clifford circuits and {census[1]['miss_rate_pct']:.1f}\\% of those"
    yield f"misses {census[0]['miss_rate_pct']:.1f}\\% of the Clifford circuits and {census[1]['miss_rate_pct']:.1f}\\% of those"
    r = R["matcher_reach"]["total"]
    n = r["left_sides"]
    yield (f"{n:,} distinct non-redundant left sides of the first version, the window matcher can form {r['window_formable']:,} "
           f"({100 * r['window_formable'] / n:.1f}\\%) and the graph matcher {r['graph_formable']:,} ({100 * r['graph_formable'] / n:.1f}\\%)")
    yield (f"brings {r['window_reaches_optimum']:,} of them ({100 * r['window_reaches_optimum'] / n:.1f}\\%) to the optimum and the graph "
           f"matcher {r['graph_reaches_optimum']:,} ({100 * r['graph_reaches_optimum'] / n:.1f}\\%)")
    s = R["census_search"]["spaces"]
    yield f"{sum(s[k]['circuits'] for k in '1234'):,} circuits up to four operations"
    four = s["4"]["rows"]["L=1..4"]
    g = four["search_model"]
    yield (f"by {g['greedy5']['mean_gain_pct']:.2f}\\%, but it makes {g['greedy5']['shorter_same_longer_pct'][2]:.2f}\\% of the circuits longer")
    yield f"({four['census_metric']['search_alt']['mean_gain_pct']:.2f}\\% against {four['census_metric']['greedy5']['mean_gain_pct']:.2f}\\% at four qubits)"
    run = {x["pipeline"]: x for x in R["rerun_100_summary"]["pipelines"]}
    yield f"from {run['ecc_kingston']['reduction_vs_matched_pct']:.2f}\\% to {run['ecc_kingston_graph']['reduction_vs_matched_pct']:.2f}\\%"
    yield f"lowers it from {run['matched_o3_dyn']['total_t_count']} to {run['ecc_ft_complete_t_graph']['total_t_count']}"
    b = R["search_mode_benchmarks"]["pipelines"]
    yield f"mean cut to {b['search_alt']['mean_gain_pct']:.1f}\\%, with one circuit longer"
    yield f"without it, the search cuts {b['search_no_beam']['mean_gain_pct']:.1f}\\%"
    w = [x["ecc_k5_complete_t_4q_graph"]["mean_gain_pct"] for x in R["population_time"]["by_qubits"]]
    yield f"between {min(w):.1f}\\% and {max(w):.1f}\\%"
    z = R["search_mode_random"]
    y = z["all_sizes"]["pipelines"]
    g3 = [cut((y[k]["mean_gain_pct"], y[k]["ci95_pct"])) for k in ("greedy5", "search", "search_alt")]
    yield f"greedy cuts {g3[0]}, the search {g3[1]}, and the search with alternatives {g3[2]}"
    yield f"at 156 qubits the last reaches {z['by_qubits'][-1]['pipelines']['search_alt']['mean_gain_pct']:.1f}\\%"
    yield f"{y['search_alt']['mean_pass_ms'] / 1000:.1f}~s per circuit on average, against {y['greedy5']['mean_pass_ms'] / 1000:.1f}~s"
    u = R["standard_suites"]
    alt = u["groups"]["all"]["search_alt"]
    yield f"makes {alt['shorter_same_longer'][2]} circuits longer and the average circuit {-alt['mean_gain_pct']:.1f}\\% longer"
    kf = u["keep_fastest"]["groups"]["all"]["O3, greedy, search with alternatives"]
    yield f"it cuts {kf['mean_gain_pct']:.1f}\\% with none longer, for {kf['mean_extra_s']:.1f}~s more compile time per circuit, and {kf['vs_control_mean_gain_pct']:.1f}\\% against"
    tl = p["timeloss"]
    yield f"accounts for {tl['lattice_share_aggregate_pct']}\\% of all device time ({tl['unitary']['lattice_share_aggregate_pct']}\\% for the unitary circuits and {tl['dynamic']['lattice_share_aggregate_pct']}\\% for the dynamic ones)"
    cp, cd = tl["unitary"]["critical_path_pct"], tl["dynamic"]["critical_path_pct"]
    yield f"CZ gates take {cp['cz']}\\% of the time, one-qubit gates {cp['one_qubit']}\\% and measurement {cp['measure']}\\%"
    yield f"feed-forward and reset take {cd['measure'] + cd['feed_forward'] + cd['reset']:.1f}\\%"
    e = p["evaluate"]["all"]
    yield f"cuts {mean(e['physical'])} on the 180 circuits, at {e['physical_extra_s_mean']:.1f}~s more compile time"
    yield f"{mean(p['by_routing']['unitary, routing added SWAPs']['physical'])} on the 111 unitary circuits"
    dyn = next(v for k, v in p["by_routing"].items() if k.startswith("dynamic"))
    yield f"gain {mean(dyn['physical'])} with or without SWAPs"
    yield f"12 mapping tries the cut is {mean(p['tries']['physical_12_vs_o3_12'])}"
    ab = p["ablation"]
    yield f"The rules add {ab['search_noreset']['mean_pct'] - ab['expand']['mean_pct']:.1f} points and the alternatives a further {ab['alt_noreset']['mean_pct'] - ab['search_noreset']['mean_pct']:.1f}"
    al, un, sw, no = (m[k] for k in ("all", "held_out", "held_out_needing_swaps", "held_out_without_swaps"))
    yield (f"by {al['joint'][0]:.1f}\\% on average against Qiskit with the same seed, by {un['joint'][0]:.1f}\\% on the 120 circuits that played no "
           f"part in its design, and by {un['joint_vs_o3_same_compile_time'][0]:.1f}\\% on those")
    yield (f"On all 180 circuits the cut is {cut(al['joint'])}. On the 120 circuits not used for the design it is {cut(un['joint'])}, with a "
           f"median of {un['median_joint']:.1f}\\%, and {un['joint_shorter']} of them get shorter")
    yield f"On the 62 unseen circuits that need SWAP gates it is {cut(sw['joint'])}; on the 58 that need none it is {cut(no['joint'])}"
    yield f"alone cuts {al['mapping'][0]:.1f}\\% and the search after routing {al['pass'][0]:.1f}\\%, while together they cut {al['joint'][0]:.1f}\\%"
    yield f"the cut is {cut(al['joint_vs_o3_same_compile_time'])} on all circuits and {cut(un['joint_vs_o3_same_compile_time'])} on the unseen ones"
    seeds = m["by_seed"].values()
    yield f"between {min(seeds):.1f}\\% and {max(seeds):.1f}\\%"
    per, equal = m["per_circuit"], "joint_vs_o3_same_compile_time"
    unseen = {k: v for k, v in per.items() if not v["develop"]}
    designed = {family(k) for k, v in per.items() if v["develop"]}
    new = {k: v for k, v in unseen.items() if family(k) not in designed}
    cuts = [v["joint"][0] for v in new.values()]
    yield (f"Of the 120 circuits, {len(new)} come from families of which no width was used for the design. Their cut is "
           f"{cut((st.mean(cuts), t_half(cuts)))}, with a median of {st.median(cuts):.1f}\\%. Only {sum(v['needs_swaps'] for v in new.values())} of them")
    yield f"On the {len(new)} that come from other families the cut is {st.mean(cuts):.1f}\\%"
    without = lambda rows, column: st.mean(v[column][0] for k, v in rows.items() if "vqe_two_local" not in k)
    yield (f"the cuts are {without(per, 'joint'):.1f}\\% on all circuits, {without(unseen, 'joint'):.1f}\\% on the unseen ones and "
           f"{without(unseen, equal):.1f}\\% on those at the same compile time")
    yield (f"95\\% intervals of {family_interval(per, 'joint')} on all circuits, {family_interval(unseen, 'joint')} on the unseen ones "
           f"and {family_interval(unseen, equal)} on those at the same compile time")
    suite = R["standard_suites"]["circuits"]
    yield f"{min(x['qubits'] for x in suite)} to {max(x['qubits'] for x in suite)} qubits wide"
    dynamic_keys = [f"{x['suite']}_{x['family']}_{x['width']}" for x in suite if x["dynamic"]]
    yield f"with a median of only {st.median(per[k]['joint'][0] for k in dynamic_keys):.1f}\\%"
    yield f"{m['compile_s']['joint'][0]:.0f}~s per circuit on average against {m['compile_s']['o3'][0]:.1f}~s"
    yield f"cuts are {al['joint_vs_o3_same_compile_time'][0]:.1f}\\% and {un['joint_vs_o3_same_compile_time'][0]:.1f}\\%"
    top = max(v["joint"][0] for v in m["per_circuit"].values() if not v["develop"])
    yield f"largest cut on an unseen circuit, {top:.1f}\\%"
    best = R["dynamic_pairs"]["best"]
    if all(x["normal"][0] < x["dynamic"][0] for task in best.values() for x in task.values()):
        yield f"faster in all {len(best)} cases, under every compiler"
    ghz = best["ghz-64"]["joint"]
    yield f"takes {ghz['normal'][0]:.2f}~$\\mu$s against its {ghz['dynamic'][0]:.2f}~$\\mu$s"
    dynamic = [x["joint_cut"][0] for k, x in R["dynamic_pairs"]["per_circuit"].items() if "-dyn" in k]
    yield f"by {cut((st.mean(dynamic), t_half(dynamic)))} on {len(dynamic)} circuits"
    all_q = q["best"]["all"]
    yield f"It cuts {cut(all_q['tool_cut'])} against our {cut(all_q['ours_cut'])}, with medians of {all_q['median_tool_cut']:.1f}\\% and {all_q['median_ours_cut']:.1f}\\%"
    yield f"more circuits ({all_q['win']} against {all_q['loss']})"
    yield (f"more than 3\\% shorter on {sum(x['ours_us'] < 0.97 * x['tool_us'] for x in tools.values())} circuits, quspect's on "
           f"{sum(x['tool_us'] < 0.97 * x['ours_us'] for x in tools.values())}")
    yield f"with {q['compile_s_mean_median'][0]:.1f}~s per run"
    cz = q["best"]["cz_seed_0"]
    yield f"({cz['tool_total']:,} in total, against {cz['ours_total']:,} for ours and {cz['o3_total']:,} for O3)"
    yield f"On the {len(arith)} adders and multipliers quspect cuts {avg(arith, 'tool_cut'):.1f}\\% and we cut {avg(arith, 'ours_cut'):.1f}\\%"
    yield f"On the other {len(other)} circuits the two are level, {avg(other, 'tool_cut'):.1f}\\% and {avg(other, 'ours_cut'):.1f}\\%"
    yield f"for each circuit would cut {st.mean(max(x['tool_cut'], x['ours_cut']) for x in tools.values()):.1f}\\%"
    g = c["mirage"]["all"]
    yield f"shorter on {g['win']} circuits and longer on {g['loss']}, with a mean ratio of {g['ours_over_tool_geomean'][0]:.2f}"
    rest = sorted(c["mirage"]["per_circuit"].values(), key=lambda x: x["tool_cut"])[3:]
    yield f"without them it is {avg(rest, 'tool_cut'):.1f}\\%, against {avg(rest, 'ours_cut'):.1f}\\% for ours"
    rl = R["rule_length"]["rule_length"]
    step = lambda group, name: rl[group]["steps"][name]["mean"]
    span = lambda name, d=1: " to ".join(f"{x:.{d}f}" for x in rl["all"]["steps"][name]["ci95_families"])
    yield (f"Rules of four operations add {step('all', 'le4-le3'):.2f} points ({step('held_out', 'le4-le3'):.2f} on the unseen circuits), and those "
           f"of five add {step('all', 'le5-le4'):.2f} points ({step('held_out', 'le5-le4'):.2f}), with a 95\\% interval of {span('le5-le4', 2)} on all circuits")
    yield f"On the 22 dynamic circuits the five-operation rules add only {step('dynamic', 'le5-le4'):.1f} points"
    yield f"without them the cut falls by {step('all', 'le5-noalt'):.1f} points, with an interval of {span('le5-noalt')}"
    seeds = R["rule_length"]["seeds_per_circuit"]
    yield (f"(three on {seeds['3']} circuits, one on the {seeds['1']} slowest), so the full search gives {rl['all']['le5']['mean']:.1f}\\% here "
           f"and {m['all']['joint'][0]:.1f}\\% there")
    ff = R["rule_length"]["feed_forward"]["all"]
    yield f"from {ff['le5']['0.6']['mean']:.1f}\\% to {ff['le5']['3.45']['mean']:.1f}\\% at 3.45~$\\mu$s"
    if not any(x["better_same_worse"][2] for arm in ff.values() for x in arm.values()):
        yield "No circuit becomes longer than O3's on average over its seeds"
    blocks, gain = R["rule_length"]["conditional_blocks_seed_0"], R["rule_length"]["dynamic_gain_us_seed_0"]
    if all(v["le5"] == v["o3"] + 1 for k, v in blocks.items() if "ghz_dynamic" in k):
        yield "leaves one conditional block more than O3 in the dynamic GHZ circuits"
    yield f"At 4 to 32 qubits its gain there is {gain['mqt_ghz_dynamic_4']:.2f} to {gain['mqt_ghz_dynamic_32']:.2f}~$\\mu$s"
    gf = R["gates_for_feedforward"]
    per, forms = gf["per_circuit"], gf["mean_cut_percent"]["with_a_form"]
    arm = lambda a: cut((st.mean(v[a]["cut_percent"] for v in per.values()), t_half([v[a]["cut_percent"] for v in per.values()])))
    yield f"The mean cut on the {len(per)} circuits rises from {arm('joint')} to {arm('gates')}"
    yield (f"on the {len(per)} dynamic circuits of the comparison from {gf['mean_cut_percent']['joint']:.1f}\\% to "
           f"{gf['mean_cut_percent']['gates']:.1f}\\%")
    yield f"the option cuts {gf['qlin_circuits']['gates']:.1f}\\% and qlin {gf['qlin_circuits']['qlin']:.1f}\\%"
    ql = [v for v in per.values() if "qlin" in v]
    if len(ql) == 9 and all(v["gates"]["ns"] < v["qlin"]["ns"] for v in ql):
        yield "ours is shorter on each of the nine"
    if all(v["qlin_time"]["gates_ns_same_seeds"] < v["qlin_time"]["ns"] for v in ql):
        yield "It also stays ahead when qlin gets the same compile time"
    yield (f"On the {forms['circuits']} circuits that have such a form, plain O3 on the forms already cuts {forms['forms_o3']:.1f}\\%. The joint "
           f"search without them cuts {forms['joint']:.1f}\\%, and both together {forms['gates']:.1f}\\%")
    q64, g16, g64 = per["mqt_dynamic_qft_64"], per["mqt_ghz_dynamic_16"], per["mqt_ghz_dynamic_64"]
    yield f"goes from no CZ gate to {q64['gates']['cz']:,.0f}"
    yield f"gains {g16['gates_vs_joint_percent']:.1f}\\% and {g64['gates_vs_joint_percent']:.1f}\\% over the joint search"
    yield f"for the 64-qubit dynamic QFT from {q64['joint']['s']:.0f} to {q64['gates']['s']:.0f}~s"
    if all(v["o3_time"]["ns"] >= v["o3"]["ns"] for v in per.values() if "forms_o3" in v):
        yield f"O3 with the same compile time gains nothing on the {forms['circuits']} circuits"
    if max(x for r in R["gates_for_feedforward_verify"] for x in r.values() if isinstance(x, float)) < 1e-14:
        yield "from a random product state for each of six seeds, to within $10^{-14}$"
    d = [R[f]["distinct_changed"] for f in ("qcec_benchmarks", "qcec_random", "qcec_large")]
    yield (f"Of {d[0]['outputs']} distinct changed outputs on the 100 benchmarks QCEC proves {d[0]['qcec_equivalent']} equal; it proves "
           f"{d[1]['qcec_equivalent']} of {d[1]['outputs']} on random circuits and {d[2]['qcec_equivalent']} of {d[2]['outputs']} on large ones")
    x = R["random_sim_check"]["all"]
    eq, zero = x["sim"]["equivalent"], x["sim"]["equivalent_on_zero_input"]
    yield f"decides {eq + zero} of the {x['outputs']} outputs that QCEC left open, {eq} of them for every input and {zero} for"
    first = {(x["pipeline"]): x for x in rows_of("main_summary")}
    fid = {x["pipeline"]: float(x["mean_fidelity_idle"]) for x in rows_of("fidelity_summary")}
    yield (f"rises from {fid['matched_o3_dyn']:.4f} for \\matched\\ to {fid['ecc_kingston']:.4f} for \\ecck, {fid['whole_only']:.4f} for "
           f"\\textsc{{Whole}} and {fid['ecc_kingston_whole']:.4f}")
    for k in ("o3", "o3_dyn", "matched_o3_dyn", "ecc_weight", "ecc_kingston", "whole_only"):
        yield f"{float(first[k]['total_duration_us']):.3f} & {float(first[k]['total_weighted_cost']):.2f} & {first[k]['total_cz']}"


def check(R):
    """Print the claims and table rows that report.tex does not contain; the exit status."""
    tex = (HERE / "report.tex").read_text(encoding="utf-8")
    flat = " ".join(tex.split())
    found, missing = 0, []
    for claim in claims(R):
        if claim in flat:
            found += 1
        else:
            missing.append(claim)
    for name, make in TABLES.items():
        if fill(tex, name, make(R)) != tex:
            missing.append(f"table {name}: rows differ from the result files")
    print(f"{found} statements and {len(TABLES)} tables checked, {len(missing)} problems")
    for claim in missing:
        print("  NOT IN THE TEXT:", claim)
    return 1 if missing else 0


if __name__ == "__main__":
    main()
