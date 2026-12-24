"""Draw the report's figures, write its result tables, and check the numbers in its text.

    python build_results.py                     # figures and table rows, then the check
    python build_results.py --check             # the check alone
    python build_results.py --results DIR       # other folder with the result files

Everything is read from experiments/v2/results and experiments/final_100/analysis; nothing is measured here. The check builds the
sentence fragments that carry a number from the result files and looks for them in report.tex,
so a number that no longer matches its file is reported and the script exits with status 1.
"""
import argparse
import gzip
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#6B6B6B"


def load(folder, name):
    if name.endswith("_rows"):
        with gzip.open(folder / f"{name}.jsonl.gz", "rt") as fh:
            return [json.loads(line) for line in fh]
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
    for prefix, short in (("mqt_", ""), ("qasmbench_", ""), ("blind_feynman_", "f:"), ("blind_revlib_", "r:"), ("blind_veriq_", "v:"), ("blind_qlin_", "")):
        key = key.replace(prefix, short)
    for long, short in (("qubit_mapping_", "queko_"), ("supre_circuit_inst_", "supremacy_"), ("qv_quantum_volume", "quantum_volume"),
                        ("rand_cliff_rand_cliff", "rand_cliff"), ("QCNN_qcnn", "qcnn"), ("HFVQE_hf", "hfvqe"), ("QBT", ""), ("CYC", ""), ("GN_1_0P2_0", "")):
        key = key.replace(long, short)
    return key.replace("_", r"\_")


def final_rows(R):
    """{circuit: its rows of the main run, one per seed}."""
    out = {}
    for r in R["final_compare_rows"]:
        if r["part"] == "run" and "error" not in r:
            out.setdefault(r["key"], []).append(r)
    return out


def final_cuts(R):
    """{circuit: [mean cut of the time-routed search against O3 over ten seeds]}, in the shape of family_interval."""
    return {k: {"cut": [st.mean(100 * (1 - r["ours"]["ns"] / r["o3"]["ns"]) for r in v)]} for k, v in final_rows(R).items()}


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
    from matplotlib.ticker import NullLocator
    when = R["quspect_when"]
    sets = [("suite (105)", "final_compare", BLUE, "o", lambda k: True), ("blind test, RevLib (25)", "blind_test", ORANGE, "^", lambda k: "revlib" in k),
            ("blind test, others (47)", "blind_test", GREEN, "s", lambda k: "revlib" not in k)]
    fig, ax = plt.subplots(figsize=(3.45, 3.3), layout="constrained")
    ax.axhline(1, color="black", lw=0.7, zorder=1)
    ax.axvline(16.5, color=GREY, lw=0.8, ls="--", zorder=1)
    for label, test, color, marker, belongs in sets:
        per = {k: v for k, v in R[test]["quspect"]["one_run"]["per_circuit"].items() if belongs(k)}
        ax.scatter([when["circuits"][k].get("qubits_used", when["circuits"][k]["qubits"]) for k in per], [v["ours_us"] / v["tool_us"] for v in per.values()],
                   s=15, marker=marker, facecolor="none", edgecolor=color, lw=0.9, label=label, zorder=2)
    ax.set_xscale("log", base=2), ax.set_yscale("log", base=2)
    ax.set_xticks([4, 8, 16, 32, 64, 128], ["4", "8", "16", "32", "64", "128"])
    ax.set_yticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(2.5, 190), ax.set_ylim(0.13, 2.9)
    ax.set_xlabel("qubits")
    ax.set_ylabel("our duration / quspect's")
    ax.text(180, 2.3, "quspect shorter", fontsize=8, color=GREY, ha="right")
    ax.text(180, 0.145, "ours shorter", fontsize=8, color=GREY, ha="right")
    fig.legend(loc="outside lower center", ncols=1, handletextpad=0.3)
    save(fig, "21_quspect_when")
    return fig


def fig_joint(plt, R):
    import numpy as np
    swaps = R["mapping_search"]["per_circuit"]
    per = [{**v, "needs_swaps": swaps[k]["needs_swaps"]} for k, v in R["time_search"]["per_circuit"].items()]
    groups = [("need SWAPs", [v for v in per if not v["develop"] and v["needs_swaps"]]),
              ("need no SWAP", [v for v in per if not v["develop"] and not v["needs_swaps"]]),
              ("design set", [v for v in per if v["develop"]])]
    arms = [("joint", "joint search, SABRE's mappings", GREY, "D"), ("router", "time router, no rules", ORANGE, "^"),
            ("time", "time router and rules", BLUE, "o")]
    fig, ax = plt.subplots(figsize=(3.45, 2.9), layout="constrained")
    for g, (name, rows) in enumerate(groups):
        for a, (key, label, color, marker) in enumerate(arms):
            y = np.sort([v[key] for v in rows])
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
    arms = [("ecc_kingston", "ECC-K", BLUE, None), ("ecc_weight", "ECC-W", "#BBBBBB", None)]
    names = ["Random dynamic", "Iterative QPE", "Teleportation", "Repetition code", "Dynamic GHZ"]
    fig, ax = plt.subplots(figsize=(3.45, 2.5), layout="constrained")
    for a, (key, label, color, hatch) in enumerate(arms):
        ax.barh([i + (a - 0.5) * 0.38 for i in range(len(names))], [float(d[n, key]["aggregate_improvement_pct"]) for n in names],
                height=0.36, color=color, hatch=hatch, edgecolor="white", lw=0.4, label=label)
    ax.set_yticks(range(len(names)), [f"{n} ({d[n, 'ecc_kingston']['benchmarks']})" for n in names], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("cut in summed duration vs. Matched (%)")
    ax.grid(axis="x", color="#E5E5E5", lw=0.6), ax.set_axisbelow(True)
    fig.legend(loc="outside lower center", ncols=2, handlelength=1.4)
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
    for key, label, color, marker, dash in [("matched_o3_dyn", "Matched", GREY, "D", ":"), ("ecc_kingston", "ECC-K", BLUE, "o", "-")]:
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

def table_router(R):
    t = R["time_search"]
    rows = [("All", "all"), ("Without conditionals", "ordinary"), ("With conditionals", "dynamic"), ("Not used for the design", "held_out"),
            ("Used for the design", "develop")]
    return [f"{name} & {t[k]['circuits']} & {pm(t[k]['joint'])} & {pm(t[k]['router'])} & {pm(t[k]['time'])}\\\\" for name, k in rows]


def table_final(R):
    f, b = R["final_compare"]["cut_against_o3"], R["blind_test"]["cut_against_o3"]
    rows = [("Suite, all", f["all"]), ("\\quad not used for the joint search's design", f["held_out"]), ("\\quad used for it", f["design"]),
            ("\\quad with conditionals", f["dynamic"]), ("\\quad with conditionals, with gates", f["dynamic_with_gates_option"]), None,
            ("Blind test, all", b["all"]), ("\\quad Feynman", b["feynman"]), ("\\quad RevLib", b["revlib"]), ("\\quad VeriQBench", b["veriq"]),
            ("\\quad qlin's benchmarks", b["qlin"]), ("\\quad all dynamic circuits", b["dynamic"]), ("\\quad all dynamic circuits, with gates", b["dynamic_with_gates_option"])]
    return ["\\midrule" if r is None else f"{r[0]} & {r[1]['circuits']} & {pm(r[1]['cut'])}\\\\" for r in rows]


def router_seconds(R):
    return [r["time"]["cpu_s"] for r in R["time_search_rows"]]


def table_compile(R):
    c, s = R["compile_time"]["all"], router_seconds(R)
    rows = [("Joint search, Python", c["before"]), ("Joint search, C++", c["default"]), ("Joint search, quick mode", c["quick"])]
    return [f"{name} & {d['mean_s']:.1f} & {d['median_s']:.1f} & {pct(d['cut_vs_o3_percent'][0])}\\\\" for name, d in rows] + [
        f"Time-routed search & {st.mean(s):.1f} & {st.median(s):.1f} & {pct(R['time_search']['all']['time'][0])}\\\\"]


def table_tools(R):
    f, b = R["final_compare"], R["blind_test"]
    rows = ["Suite", ("O3, same compile time", f["o3_same_compile_time"]["all"]), ("quspect", f["quspect"]["one_run"]["all"]),
            ("\\quad adders and multipliers", f["quspect"]["one_run"]["arithmetic"]), ("\\quad others", f["quspect"]["one_run"]["other"]),
            ("quspect, same compile time", f["quspect"]["same_compile_time"]["all"]), ("MIRAGE", f["mirage"]["one_run"]["all"]),
            ("qlin", f["qlin"]["one_run"]["all"]), ("qlin, same compile time", f["qlin"]["same_compile_time"]["all"]),
            ("qlin, ours with gates", f["qlin"]["one_run_with_gates_option"]["all"]),
            "Blind test", ("O3, same compile time", b["o3_same_compile_time"]["all"]), ("quspect", b["quspect"]["one_run"]["all"]),
            ("\\quad RevLib", b["quspect"]["one_run"]["revlib"]), ("\\quad Feynman", b["quspect"]["one_run"]["feynman"]),
            ("\\quad VeriQBench", b["quspect"]["one_run"]["veriq"]), ("quspect, same compile time", b["quspect"]["same_compile_time"]["all"]),
            ("qlin", b["qlin"]["one_run"]["all"]), ("qlin, same compile time", b["qlin"]["same_compile_time"]["all"]),
            ("qlin, ours with gates", b["qlin"]["one_run_with_gates_option"]["all"])]
    out = []
    for r in rows:
        if isinstance(r, str):
            out += (["\\midrule"] if out else []) + [f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{r}}}}}\\\\"]
            continue
        name, g = r
        q = g["ours_over_tool_geomean"]
        out.append(f"{name} & {g['circuits']} & {pm(g['tool_cut'])} & {pct(g['median_tool_cut'])} & "
                   f"{pm(g['ours_cut'])} & {pct(g['median_ours_cut'])} & {q[0]:.2f} ({q[1]:.2f}--{q[2]:.2f}) & {g['win']} / {g['tie']} / {g['loss']}\\\\")
    return out


def table_when(R):
    w = R["quspect_when"]
    def row(name, g):
        ci = g.get("ratio_ci95_families")
        return (f"{name} & {g['circuits']} & {pct(g['quspect_cut'])} & {pct(g['ours_cut'])} & {g['ours_over_quspect']:.2f}"
                + (f" ({ci[0]:.2f}--{ci[1]:.2f})" if ci else "") + " & " + " / ".join(map(str, g["win_tie_loss"])) + "\\\\")
    out = [row("Suite, 17 or more qubits", w["suite"]["wide"]), row("Suite, fewer than 17", w["suite"]["narrow"]),
           row("Blind test, 17 or more qubits", w["blind"]["wide"]), row("Blind test, fewer than 17", w["blind"]["narrow"]),
           row("\\quad RevLib", w["blind"]["narrow_revlib"]), row("\\quad others", w["blind"]["narrow_others"]), "\\midrule"]
    names = {"GF(2^n) multipliers": "Multipliers over GF($2^n$)", "Bernstein-Vazirani, Deutsch-Jozsa": "Bernstein--Vazirani, Deutsch--Jozsa"}
    return out + [row(names.get(k, k), g) for k, g in sorted(w["kinds"].items(), key=lambda kv: kv[1]["ours_over_quspect"])]


def by_ratio(per, result):
    return sorted(((k, v) for k, v in per.items() if v["result"] == result), key=lambda kv: -abs(kv[1]["ours_shorter_than_tool"]))


def table_against(per, result):
    return [f"{tex_name(k)} & {v['o3_us']:.2f} & {v['tool_us']:.2f} & {v['ours_us']:.2f} & {abs(v['ours_shorter_than_tool']):.1f}\\\\"
            for k, v in by_ratio(per, result)]


def table_qlin(R):
    out = []
    for name in ("final_compare", "blind_test"):
        q = R[name]["qlin"]
        gates = q["one_run_with_gates_option"]["per_circuit"]
        out += (["\\midrule"] if out else []) + [
            f"{tex_name(k)} & {v['o3_us']:.2f} & {v['tool_us']:.2f} & {v['ours_us']:.2f} & {gates[k]['ours_us']:.2f}\\\\"
            for k, v in sorted(q["one_run"]["per_circuit"].items(), key=lambda kv: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", kv[0])])]
    return out


def table_gates(R):
    rows = {k: v for k, v in final_rows(R).items() if "ours_gates" in v[0]}
    order = sorted(rows, key=lambda k: (k.startswith("qasm"), family(k), int(k.rsplit("_", 1)[1])))
    out = []
    for k in order:
        mean = lambda arm, what: st.mean(r[arm][what] for r in rows[k])
        arms = ("o3", "ours", "ours_gates")
        cut = st.mean(100 * (1 - r["ours_gates"]["ns"] / r["o3"]["ns"]) for r in rows[k])
        out.append(f"{tex_name(k)} & " + " & ".join(f"{mean(a, 'ns') / 1000:.2f}" for a in arms) + f" & {pct(cut)} & "
                   + " & ".join(" / ".join(f"{mean(a, what):,.0f}" for a in arms) for what in ("if_else", "cz")) + "\\\\")
    return out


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
    """Mean cut per circuit family, over its widths (each width is the mean over its seeds)."""
    cuts, same, design, fam = final_cuts(R), R["final_compare"]["o3_same_compile_time"]["per_circuit"], R["mapping_search"]["per_circuit"], {}
    for k in cuts:
        fam.setdefault(family(k), []).append(k)
    out = []
    for name in sorted(fam, key=lambda n: (n.startswith("qasm"), n)):
        keys = sorted(fam[name], key=lambda k: int(k.rsplit("_", 1)[1]))
        widths = ", ".join(k.rsplit("_", 1)[1] + ("*" if design[k]["develop"] else "") for k in keys)
        out.append(f"{tex_name(name)} & {'Q' if name.startswith('qasm') else 'M'} & {widths} & {pct(st.mean(same[k]['tool_cut'] for k in keys))} & "
                   f"{pct(st.mean(cuts[k]['cut'][0] for k in keys))}\\\\")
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
    return [f"{n} & {p[k]:.2f} & {p[k + '_graph']:.2f}\\\\" for n, k in rows]


PER = {"suite": lambda R: R["final_compare"]["quspect"]["one_run"]["per_circuit"], "blind": lambda R: R["blind_test"]["quspect"]["one_run"]["per_circuit"]}
TABLES = {"census": table_census, "rerun": table_rerun, "router": table_router, "final": table_final, "compile": table_compile, "tools": table_tools,
          "when": table_when, "losses_quspect": lambda R: table_against(PER["suite"](R), "loss"),
          "blind_losses": lambda R: table_against(PER["blind"](R), "loss"), "blind_wins": lambda R: table_against(PER["blind"](R), "win"),
          "qlin": table_qlin, "families": table_families, "population": table_population, "benchmarks": table_benchmarks, "suites": table_suites,
          "after": table_after, "gates": table_gates, "length": table_length, "delay": table_delay}
RESULTS = ("mapping_search", "final_compare", "final_compare_rows", "blind_test", "blind_test_verify", "quspect_when", "time_search", "time_search_rows",
           "compile_time", "dynamic_pairs", "population_time", "search_mode_random", "search_mode_benchmarks",
           "five_ops_benchmarks_summary", "census_search", "physical_search", "standard_suites", "coverage_clifford",
           "coverage_clifford_t", "coverage_clifford_t_4q", "census_clifford", "census_clifford_t", "five_ops_census",
           "five_ops_rules_clifford_t", "five_ops_rules_clifford_t_4q", "matcher_reach", "rerun_100_summary",
           "rule_length", "gates_for_feedforward", "verify_outputs_summary", "qcec_benchmarks", "qcec_random", "qcec_large", "random_sim_check", "alternatives")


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
    m, p = R["mapping_search"], R["physical_search"]
    cut = lambda pair: f"\\cut{{{pair[0]:.1f}}}{{{pair[1]:.1f}}}"
    mean = lambda d: f"\\cut{{{d['mean_pct']:.1f}}}{{{d['ci95_pct']:.1f}}}"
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
    al, un = m["all"], m["held_out"]
    yield f"cuts {cut(al['joint'])} on the 180 circuits and {cut(un['joint'])} on the 120 not used for its design"
    yield f"alone cuts {al['mapping'][0]:.1f}\\% and the search after routing {al['pass'][0]:.1f}\\%, while together they cut {al['joint'][0]:.1f}\\%"
    t = R["time_search"]
    ta, per = t["all"], t["per_circuit"]
    yield f"shortens {ta['shorter']} circuits, lengthens {ta['longer']} and leaves {ta['circuits'] - ta['shorter'] - ta['longer']} as they were"
    worst = [-per[k]["time_vs_joint"] for k in ("mqt_ghz_dynamic_128", "mqt_qpeexact_32", "mqt_wstate_128")]
    if sorted((-v["time_vs_joint"] for v in per.values()), reverse=True)[:3] == worst:
        yield f"on 128 qubits ({worst[0]:.1f}\\% longer), exact phase estimation on 32 ({worst[1]:.1f}\\%) and the W state on 128 ({worst[2]:.1f}\\%)"
    yield f"the mean cut on the 180 circuits would be {ta['cut_if_measure'][0]:.1f}\\%"
    yield f"would give about {ta['cut_if_no_swap'][0]:.0f}\\%"
    x = ta["times_faster"]
    if x["10x"] == 1:
        yield (f"({ta['time'][0]:.1f}\\% with the seed of Table~\\ref{{tab:router}}) makes {x['2x']} of the 180 circuits at least twice as fast, {x['3x']} at "
               f"least three times and one more than ten times, a 32-qubit variational circuit ({ta['most'] + 1e-6:.1f} times)")
    f, b, w = R["final_compare"], R["blind_test"], R["quspect_when"]
    fa, ba = f["cut_against_o3"]["all"]["cut"], b["cut_against_o3"]["all"]["cut"]
    yield f"shortens the modeled duration by {fa[0]:.1f}\\% on average against Qiskit with the same seed, over ten seeds"
    yield f"before any compiler ran on them, the cut is {ba[0]:.1f}\\%"
    yield f"by {fa[0]:.1f}\\% on 180 suite circuits and by {ba[0]:.1f}\\% on 97 circuits of a blind test"
    yield f"On the 180 suite circuits the cut is {cut(fa)}"
    yield f"In the blind test the cut is {cut(ba)} on {b['circuits']} circuits"
    seeds = f["cut_by_seed"].values()
    yield f"between {min(seeds):.1f}\\% and {max(seeds):.1f}\\%, so the seed hardly matters"
    so, bo = f["o3_same_compile_time"]["all"], b["o3_same_compile_time"]["all"]
    yield f"cuts only {cut(so['tool_cut'])} on the suite and {cut(bo['tool_cut'])} in the blind test"
    if so["loss"] == bo["loss"] == 0:
        yield (f"Ours is never longer than it: {so['win']} circuits are shorter and {so['tie']} the same on the suite, and {bo['win']} and {bo['tie']} in the blind test")
    mine = final_cuts(R)
    unseen = {k: v for k, v in mine.items() if not m["per_circuit"][k]["develop"]}
    designed = {family(k) for k, v in m["per_circuit"].items() if v["develop"]}
    new = [v["cut"][0] for k, v in unseen.items() if family(k) not in designed]
    yield (f"Of the {len(unseen)} circuits not used for the design, {len(new)} come from families of which no width was used for it. Their cut is "
           f"{cut((st.mean(new), t_half(new)))}, with a median of {st.median(new):.1f}\\%")
    yield f"95\\% intervals of {family_interval(mine, 'cut')} on all 180 and {family_interval(unseen, 'cut')} on the 120"
    ct = R["compile_time"]["all"]
    if ct["default"]["same_time"] == 180:
        yield f"which made the joint search {ct['default']['times_faster_total']:.1f} times faster with the same output durations on all 180 circuits"
    yield f"fewer candidates takes {ct['quick']['mean_s']:.1f}~s. The time-routed search takes {st.mean(router_seconds(R)):.1f}~s"
    cs = f["compile_s"]
    yield f"it took {cs['ours'][0]:.1f}~s on average (median {cs['ours'][1]:.1f}~s) against {cs['o3'][0]:.1f}~s for O3"
    suite = R["standard_suites"]["circuits"]
    yield f"{min(x['qubits'] for x in suite)} to {max(x['qubits'] for x in suite)} qubits wide"
    best = R["dynamic_pairs"]["best"]
    if all(x["normal"][0] < x["dynamic"][0] for task in best.values() for x in task.values()):
        yield f"faster in all {len(best)} cases, under every compiler"
    ghz = best["ghz-64"]["joint"]
    yield f"takes {ghz['normal'][0]:.2f}~$\\mu$s against its {ghz['dynamic'][0]:.2f}~$\\mu$s"
    dynamic = [x["joint_cut"][0] for k, x in R["dynamic_pairs"]["per_circuit"].items() if "-dyn" in k]
    yield f"by {cut((st.mean(dynamic), t_half(dynamic)))} on {len(dynamic)} circuits"
    q, bq = f["quspect"]["one_run"], b["quspect"]["one_run"]
    qa, ba, sw, bw = q["all"], bq["all"], w["suite"]["wide"], w["blind"]["wide"]
    faster, slower = 100 * (1 - qa["ours_over_tool_geomean"][0]), 100 * (ba["ours_over_tool_geomean"][0] - 1)
    yield f"our circuits take {faster:.1f}\\% less time than its circuits on the suite and {slower:.1f}\\% more in the blind test"
    yield f"On the {qa['circuits']} suite circuits ours are shorter on {qa['win']} and longer on {qa['loss']}, and take {faster:.1f}\\% less time on average"
    yield (f"ours are shorter on only {ba['win']} of {ba['circuits']} and longer on {ba['loss']}, and take {slower:.1f}\\% more time. quspect cuts "
           f"{ba['tool_cut'][0]:.1f}\\% there and we cut {ba['ours_cut'][0]:.1f}\\%")
    yield f"17 or more qubits ({sw['win_tie_loss'][0] + bw['win_tie_loss'][0]} of {sw['circuits'] + bw['circuits']})"
    yield (f"ours are shorter on {sw['win_tie_loss'][0]} of {sw['circuits']} in the suite (a cut of {sw['ours_cut']:.1f}\\% against {sw['quspect_cut']:.1f}\\%) "
           f"and on {bw['win_tie_loss'][0]} of {bw['circuits']} in the blind test ({bw['ours_cut']:.1f}\\% against {bw['quspect_cut']:.1f}\\%)")
    if max(w["suite"]["ratio_from_qubits"].values()) < 1 and [k for k, v in w["blind"]["ratio_from_qubits"].items() if v < 1][0] == "17":
        yield "On the suite this holds for every limit between 8 and 50 qubits. In the blind test it starts at 17"
    if sw["ratio_ci95_families"][1] < 1 < bw["ratio_ci95_families"][1]:
        yield f"below 1 on the suite but includes 1 in the blind test, whose {bw['circuits']} wide circuits come from {bw['families']} families"
    kinds = w["kinds"]
    k5 = [kinds[k] for k in ("SWAP test and kNN", "Bernstein-Vazirani, Deutsch-Jozsa", "Modular and Draper adders", "GF(2^n) multipliers", "GHZ and cat states")]
    yield f"SWAP test and kNN ({k5[0]['ours_cut']:.1f}\\% against {k5[0]['quspect_cut']:.1f}\\%)"
    if not any(k["win_tie_loss"][2] for k in k5):
        yield f"On these {sum(k['circuits'] for k in k5)} circuits ours is never longer"
    share = lambda name, i: f"{kinds[name]['win_tie_loss'][i]} of the {kinds[name]['circuits']}"
    yield f"We also win on {share('Random, supremacy, quantum volume', 0)} random"
    rv, tof, add, mul = (kinds[k] for k in ("RevLib", "Toffoli chains", "Ripple-carry adders", "Integer multipliers"))
    if rv["win_tie_loss"] == [0, 0, 25] and tof["win_tie_loss"] == [0, 0, 8]:
        yield f"on all 25 RevLib circuits, where it cuts {rv['quspect_cut']:.1f}\\% and we cut {rv['ours_cut']:.1f}\\%, and on all eight Toffoli chains"
    yield f"ripple-carry adders ({add['win_tie_loss'][2]} of {add['circuits']}) and integer multipliers ({mul['win_tie_loss'][2]} of {mul['circuits']})"
    ratio = lambda k: q["per_circuit"][k]["ours_us"] / q["per_circuit"][k]["tool_us"]
    yield f"on the VBE adder with 130 qubits ours is {100 * ratio('mqt_vbe_ripple_carry_adder_130') - 100:.1f}\\% longer"
    yield f"where ours takes {ratio('qasmbench_gcm_13'):.1f} times as long"
    yield f"level in the blind test, with a ratio of {w['blind']['narrow_others']['ours_over_quspect']:.2f}"
    cz, bz = f["quspect"]["cz_mean"], b["quspect"]["cz_mean"]
    yield f"{cz['tool']:.0f} on average against {cz['ours'] + 1e-6:.0f} for ours on the suite and {bz['tool']:.0f} against {bz['ours']:.0f} in the blind test"
    yield f"would cut {w['suite']['all']['shorter_of_both_cut']:.1f}\\% on the suite and {w['blind']['all']['shorter_of_both_cut']:.1f}\\% in the blind test"
    g = f["mirage"]["one_run"]
    rest = sorted(g["per_circuit"].values(), key=lambda x: x["tool_cut"])
    ising = g["per_circuit"]["qasmbench_ising_98"]
    if g["all"]["loss"] == 1 and ising["result"] == "loss":
        yield f"shorter on {g['all']['win']} of {g['all']['circuits']} circuits and longer on one, \\texttt{{ising\\_98}}, by {-ising['ours_shorter_than_tool']:.1f}\\%"
    long = [x["tool_us"] / x["o3_us"] for x in rest[:3]]
    avg = lambda rows, key: st.mean(v[key] for v in rows)
    yield f"{min(long):.1f} to {max(long):.1f} times as long as O3's; without them it is {avg(rest[3:], 'tool_cut'):.1f}\\%, against {avg(rest[3:], 'ours_cut'):.1f}\\% for ours"
    ql, qo = b["qlin"]["one_run"]["all"], b["qlin"]["one_run_with_gates_option"]["all"]
    yield f"ours is shorter on {ql['win']} of {ql['circuits']}, with a cut of {ql['ours_cut'][0]:.1f}\\% against {ql['tool_cut'][0]:.1f}\\%"
    if ql["ours_over_tool_geomean"][2] > 1:
        yield "but the interval of the ratio includes 1"
    yield f"which does the same, ours is shorter on {qo['win']} of {qo['circuits']}"
    dy = f["cut_against_o3"]
    yield f"The mean cut on the 20 circuits rises from {cut(dy['dynamic']['cut'])} to {cut(dy['dynamic_with_gates_option']['cut'])}"
    if all(r["ours"]["if_else"] == 0 for k, v in final_rows(R).items() if "dynamic_qft" in k for r in v):
        yield "already removes all of its feed-forward"
    fc, bc, v = f["checks"], b["checks"], R["blind_test_verify"]
    if fc["legal"] == fc["outputs"] and bc["legal"] == bc["outputs"] and not fc["over_1e-9"] and fc["largest_distance"] < 1e-13:
        yield (f"All {fc['outputs'] + bc['outputs']:,} outputs behind the main results ({fc['outputs']:,} on the suite and {bc['outputs']:,} in the blind test) use only")
        yield f"{fc['simulated']} and {bc['simulated']}, were simulated from a random product state. All {fc['simulated']} have the output distribution of the input to within $10^{{-13}}$"
    if {k for k, *_ in bc["over_1e-9"]} == {"blind_veriq_HFVQE_hf_10_2_5"} and len(bc["over_1e-9"]) == 10 and bc["largest_distance"] < 1.8e-6:
        yield "except the ten of one circuit, \\texttt{HFVQE\\_hf\\_10\\_2\\_5}, which differ by at most $1.8\\cdot10^{-6}$"
    if len(t["verify"]["above_1e-9"]) == 3 and t["verify"]["max_distance"] < 3e-5:
        yield f"{t['verify']['outputs']} outputs of {t['verify']['circuits']} circuits were simulated. They agree to within $10^{{-9}}$, except one output each of three"
    if not v["not_legal"]:
        yield (f"those of {v['simulated']} of the {v['circuits']} circuits, "
               f"{len(PER['blind'](R)) - sum(k in PER['blind'](R) for k in v['not_simulated'])} of quspect's {len(PER['blind'](R))} among them, and all are right")
    na = b["qlin"]["one_run"]["without_false_alarm"]
    yield (f"the cut against O3 is {b['cut_against_o3']['without_false_alarm']['cut'][0]:.1f}\\% instead of {b['cut_against_o3']['all']['cut'][0]:.1f}\\%, but qlin and ours are then "
           f"about level ({na['tool_cut'][0]:.1f}\\% and {na['ours_cut'][0]:.1f}\\%)")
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
    forms = gf["mean_cut_percent"]["with_a_form"]
    yield (f"{forms['circuits']} circuits had such a form. Plain O3 on the forms already cut {forms['forms_o3']:.1f}\\% there, the joint "
           f"search without them {forms['joint']:.1f}\\%, and both together {forms['gates']:.1f}\\%")
    d = [R[f]["distinct_changed"] for f in ("qcec_benchmarks", "qcec_random", "qcec_large")]
    yield (f"Of {d[0]['outputs']} distinct changed outputs on the 100 benchmarks QCEC proves {d[0]['qcec_equivalent']} equal; it proves "
           f"{d[1]['qcec_equivalent']} of {d[1]['outputs']} on random circuits and {d[2]['qcec_equivalent']} of {d[2]['outputs']} on large ones")
    x = R["random_sim_check"]["all"]
    eq, zero = x["sim"]["equivalent"], x["sim"]["equivalent_on_zero_input"]
    yield f"decides {eq + zero} of the {x['outputs']} outputs that QCEC left open, {eq} of them for every input and {zero} for"
    first = {(x["pipeline"]): x for x in rows_of("main_summary")}
    fid = {x["pipeline"]: float(x["mean_fidelity_idle"]) for x in rows_of("fidelity_summary")}
    yield f"rises from {fid['matched_o3_dyn']:.4f} for \\matched\\ to {fid['ecc_kingston']:.4f} for \\ecck"
    for k in ("o3", "o3_dyn", "matched_o3_dyn", "ecc_weight", "ecc_kingston"):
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
