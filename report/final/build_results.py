"""Draw the report's figures, write its result tables, and check the numbers in its text.

    python build_results.py                     # figures and table rows, then the check
    python build_results.py --check             # the check alone
    python build_results.py --results DIR       # other folder with the result files

Everything is read from experiments/v2/results; nothing is measured here. The check builds the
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
    wide = {v["key"]: v for v in R["wide_test"]["tool"]["per_circuit"]}
    ax.scatter([v["qubits"] for v in wide.values()], [v["ours_us"] / v["tool_us"] for v in wide.values()], s=17, marker="x", color="#CC79A7", lw=0.9,
               label=f"wide test ({len(wide)})", zorder=2)
    ax.set_xscale("log", base=2), ax.set_yscale("log", base=2)
    ax.set_xticks([4, 8, 16, 32, 64, 128], ["4", "8", "16", "32", "64", "128"])
    ax.set_yticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(2.5, 190), ax.set_ylim(0.1, 2.9)
    ax.set_xlabel("qubits")
    ax.set_ylabel("our duration / quspect's")
    ax.text(180, 2.3, "quspect shorter", fontsize=8, color=GREY, ha="right")
    ax.text(180, 0.112, "ours shorter", fontsize=8, color=GREY, ha="right")
    fig.legend(loc="outside lower center", ncols=2, columnspacing=1, handletextpad=0.3)
    save(fig, "21_quspect_when")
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
    rows = [("All", "all"), ("Without conditionals", "ordinary"), ("With conditionals", "dynamic"), ("Outside the design set", "held_out"),
            ("In the design set", "develop")]
    return [f"{name} & {t[k]['circuits']} & {pm(t[k]['joint'])} & {pm(t[k]['router'])} & {pm(t[k]['time'])}\\\\" for name, k in rows]


def table_final(R):
    f, b = R["final_compare"]["cut_against_o3"], R["blind_test"]["cut_against_o3"]
    rows = [("Suite, all", f["all"]), ("\\quad outside the design set", f["held_out"]), ("\\quad in the design set", f["design"]),
            ("\\quad with conditionals", f["dynamic"]), None,
            ("Blind test, all", b["all"]), ("\\quad Feynman", b["feynman"]), ("\\quad RevLib", b["revlib"]), ("\\quad VeriQBench", b["veriq"]),
            ("\\quad qlin's benchmarks", b["qlin"])]
    return ["\\midrule" if r is None else f"{r[0]} & {r[1]['circuits']} & {pm(r[1]['cut'])}\\\\" for r in rows]


def table_tools(R):
    f, b = R["final_compare"], R["blind_test"]
    rows = ["Suite", ("O3, same time", f["o3_same_compile_time"]["all"]), ("quspect", f["quspect"]["one_run"]["all"]),
            ("MIRAGE", f["mirage"]["one_run"]["all"]), ("qlin", f["qlin"]["one_run"]["all"]),
            "Blind test", ("O3, same time", b["o3_same_compile_time"]["all"]), ("quspect", b["quspect"]["one_run"]["all"]),
            ("qlin", b["qlin"]["one_run"]["all"])]
    out = []
    for r in rows:
        if isinstance(r, str):
            out += (["\\midrule"] if out else []) + [f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{r}}}}}\\\\"]
            continue
        name, g = r
        q = g["ours_over_tool_geomean"]
        out.append(f"{name} & {g['circuits']} & {pm(g['tool_cut'])} & {pm(g['ours_cut'])} & {q[0]:.2f} ({q[1]:.2f}--{q[2]:.2f}) & "
                   f"{g['win']} / {g['tie']} / {g['loss']}\\\\")
    w, d = R["wide_test"]["tool"], R["dynamic_test"]
    half = lambda name: [v for v in w["per_circuit"] if name in ("all", v["half"])]
    for title, rows in (("Wide test, planned", [("quspect", w["all"], half("all")), ("\\quad logic", w["logic"], half("logic")), ("\\quad others", w["other"], half("other"))]),
                        ("Dynamic test, planned", [("qlin, option", d["gates_option_against_qlin"]["all"], d["gates_option_against_qlin"]["per_circuit"]),
                                                   ("qlin, normal", d["normal_version_against_qlin"]["all"], d["normal_version_against_qlin"]["per_circuit"])])):
        out += ["\\midrule", f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{title}}}}}\\\\"]
        for name, g, per in rows:
            tool, ours = ([v[k] for v in per] for k in ("tool_cut", "ours_cut"))
            out.append(f"{name} & {g['circuits']} & {pm((st.mean(tool), t_half(tool)))} & {pm((st.mean(ours), t_half(ours)))} & "
                       f"{g['ratio']:.2f} ({g['ci95'][0]:.2f}--{g['ci95'][1]:.2f}) & {g['win']} / {g['tie']} / {g['loss']}\\\\")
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


def table_census(R):
    a, b = ({(r["population"], r["size"], r["kind"]): r for r in R[f]["summary"]} for f in ("census_clifford", "census_clifford_t"))
    names = [("All", ("all", "any", "any")), ("\\quad pure", ("all", "any", "pure")),
             ("\\quad secondary", ("all", "any", "secondary")), ("\\quad trade", ("all", "any", "trade")),
             ("Non-redundant", ("nonredundant", "any", "any"))]
    return [name + "".join(f" & {t[k]['qiskit_misses']:,} / {t[k]['circuits']:,} & {t[k]['miss_rate_pct']:.1f}" for t in (a, b)) + "\\\\"
            for name, k in names]


def table_combine(R):
    """Each compiler alone, the shorter circuit of the two, and each alone with the compile time of both."""
    rows = ["With quspect", ("Suite", "final_compare_quspect"), ("Blind test", "blind_test_quspect"), ("Wide test", "wide_test_quspect"),
            "With qlin, ours without gates in place of feed-forward", ("Suite", "final_compare_qlin"), ("Blind test", "blind_test_qlin"), ("Dynamic test", "dynamic_test_qlin"),
            "With qlin, ours with gates in place of feed-forward", ("Suite", "final_compare_qlin_gates_option"), ("Blind test", "blind_test_qlin_gates_option"),
            ("Dynamic test", "dynamic_test_qlin_gates_option")]
    out = []
    for r in rows:
        if isinstance(r, str):
            out += (["\\midrule"] if out else []) + [f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{r}}}}}\\\\"]
            continue
        g = R["best_of_both"][r[1]]
        one, more = g["cut_against_o3"], g["control"]["cut_against_o3"]
        out.append(f"{r[0]} & {g['circuits']} & " + " & ".join(pct(x + 1e-9) for x in (one["tool"], one["ours"], one["best_of_both"], more["tool_more_tries"], more["ours_more_tries"])) + "\\\\")
    return out


def table_merged(R):
    """The merged compiler on new circuits: ratios and counts for all, RevLib and the two other groups together."""
    import sys
    sys.path[:0] = [str(HERE.parents[1] / "experiments" / "v2")]
    from wide_test import ratio
    t, both = R["parity_test"], R["parity_test_both"]
    group = {c["key"]: c for c in R["parity_test_circuits"]["circuits"]}
    out = []
    for name, base in (("Ours before the merge", "old"), ("\\quad same processor time", "more"), ("quspect", "quspect"), ("Shorter of ours and quspect", "both")):
        g = both["per_circuit"] if base == "both" else t[f"new / {base}"]["all"]["per_circuit"]
        cells, counts = [], []
        for groups in (("revlib", "library", "new"), ("revlib",), ("library", "new")):
            rows = [{**group[k], "x": math.log(v), "result": "win" if v < 1 - 5e-4 else "loss" if v > 1 / (1 - 5e-4) else "tie"} for k, v in g.items() if group[k]["half"] in groups]
            x = ratio(rows)
            cells.append(f"{x['ratio']:.2f} ({x['ci95'][0]:.2f}--{x['ci95'][1]:.2f})")
            counts.append(f"{x['win']} / {x['tie']} / {x['loss']}")
        out += [f"{name} & " + " & ".join(cells) + "\\\\", " & " + " & ".join(counts) + "\\\\"]
    return out


def table_again(R):
    """Both versions on the circuits of the two main tests."""
    t, out = R["merged_test"], []
    for label, name in (("Suite, all", "suite"), ("\\quad not used for the design", "suite_held_out"), ("Blind test, all", "blind"), ("\\quad RevLib", "blind_revlib"), ("\\quad others", "blind_without_revlib")):
        g = t[name]
        x, c = g["merged / before"], g["cut_against_o3"]
        out.append(f"{label} & {g['circuits']} & {c['before']:.1f} & {c['merged']:.1f} & {x['ratio']:.2f} ({x['ci95'][0]:.2f}--{x['ci95'][1]:.2f}) & {x['win']} / {x['tie']} / {x['loss']}\\\\")
    return out


PER = {"suite": lambda R: R["final_compare"]["quspect"]["one_run"]["per_circuit"], "blind": lambda R: R["blind_test"]["quspect"]["one_run"]["per_circuit"]}
TABLES = {"census": table_census, "router": table_router, "final": table_final, "tools": table_tools, "when": table_when, "combine": table_combine, "merged": table_merged, "again": table_again}
RESULTS = ("mapping_search", "final_compare", "final_compare_rows", "blind_test", "blind_test_verify", "quspect_when",
           "time_search", "dynamic_pairs", "population_time", "search_mode_benchmarks", "census_search", "physical_search",
           "standard_suites", "coverage_clifford", "coverage_clifford_t", "coverage_clifford_t_4q", "census_clifford",
           "census_clifford_t", "five_ops_rules_clifford_t", "five_ops_rules_clifford_t_4q", "matcher_reach", "rule_length",
           "gates_for_feedforward", "qcec_benchmarks", "qcec_random", "qcec_large", "random_sim_check", "alternatives", "follow_up", "best_of_both", "wide_test",
           "wide_test_circuits", "wide_test_verify", "dynamic_test", "blind_test_rows", "rules_test", "conditionals_test", "parity_test", "parity_test_both",
           "parity_test_circuits", "parity_test_verify", "quspect_steps", "merged_test", "merged_test_verify")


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
        plt.close(fig_quspect(plt, R))
        tex = (HERE / "report.tex").read_text(encoding="utf-8")
        for name, make in TABLES.items():
            tex = fill(tex, name, make(R))
        (HERE / "report.tex").write_text(tex, encoding="utf-8")
    sys.exit(check(R))


def claims(R):
    """Fragments of the report's text, each built from the result files."""
    m, p = R["mapping_search"], R["physical_search"]
    cut = lambda pair: f"\\cut{{{pair[0]:.1f}}}{{{pair[1]:.1f}}}"
    v4, k4 = (R["coverage_clifford_t_4q"], R["coverage_clifford"])
    t3 = R["coverage_clifford_t"]
    r5, r53 = R["five_ops_rules_clifford_t_4q"], R["five_ops_rules_clifford_t"]
    for r in (v4, k4, t3):
        d = r["tables"]
        yield f"{r['circuits']:,} & {r['partition']['n_classes']:,} & {d['duration']['entries']:,}"
    for r in (r53, r5):
        yield f"{r['circuits']:,} & {r['partition']['n_classes']:,} & {r['table']['entries']:,}"
    yield f"{r5['new_rules']['entries']:,} minimal five-operation rules"
    yield f"{r5['new_rules']['entries']:,} new minimal rules, which save {r5['new_rules']['serial_duration_saved_ns']['mean'] / 1000:.2f}~$\\mu$s"
    yield f"({r5['certificates']['proved'] + r53['certificates']['proved']:,} proofs, summed over both)"
    a = R["alternatives"]
    yield f"Of {a['canonical_left_sides']:,} canonical pieces, {a['left_sides_with_alternatives']:,} have such alternatives, {a['alternatives']:,} in all"
    census = [next(r for r in R[f]["summary"] if (r["population"], r["size"], r["kind"]) == ("all", "any", "any")) for f in ("census_clifford", "census_clifford_t")]
    yield f"misses {census[0]['miss_rate_pct']:.1f}\\% of the Clifford circuits and {census[1]['miss_rate_pct']:.1f}\\% of those"
    r = R["matcher_reach"]["total"]
    s = R["census_search"]["spaces"]
    four = s["4"]["rows"]["L=1..4"]
    g = four["search_model"]
    yield (f"by {g['greedy5']['mean_gain_pct']:.2f}\\%, but it makes {g['greedy5']['shorter_same_longer_pct'][2]:.2f}\\% of the circuits longer")
    if g["search_alt"]["shorter_same_longer_pct"][2] == 0:
        yield f"The search with alternatives cuts {g['search_alt']['mean_gain_pct']:.2f}\\% and makes none longer"
    b = R["search_mode_benchmarks"]["pipelines"]
    w = [x["ecc_k5_complete_t_4q_graph"]["mean_gain_pct"] for x in R["population_time"]["by_qubits"]]
    u = R["standard_suites"]
    alt = u["groups"]["all"]["search_alt"]
    yield f"the graph matcher cuts {u['groups']['all']['greedy5']['mean_gain_pct']:.1f}\\%, and the search with alternatives makes the average circuit {-alt['mean_gain_pct']:.1f}\\% longer"
    tl = p["timeloss"]
    yield f"accounts for {tl['unitary']['lattice_share_aggregate_pct']}\\% of the device time of the unitary circuits and {tl['dynamic']['lattice_share_aggregate_pct']}\\% of that of the dynamic ones"
    t = R["time_search"]
    ta, per = t["all"], t["per_circuit"]
    yield f"the mean cut on the 180 circuits would be {ta['cut_if_measure'][0]:.1f}\\%"
    x = ta["times_faster"]
    f, b, w = R["final_compare"], R["blind_test"], R["quspect_when"]
    fa, ba = f["cut_against_o3"]["all"]["cut"], b["cut_against_o3"]["all"]["cut"]
    yield (f"modeled duration of 180 benchmark circuits by {fa[0]:.1f}\\% on average against Qiskit's highest optimization level, and that of 97 circuits in "
           f"a blind test by {ba[0]:.1f}\\%")
    yield f"on IBM Kingston by {fa[0]:.1f}\\% on 180 suite circuits and by {ba[0]:.1f}\\% on 97 circuits of a blind test"
    yield f"On the 180 suite circuits the cut is {cut(fa)}"
    yield f"In the blind test the cut is {cut(ba)} on {b['circuits']} circuits"
    seeds = f["cut_by_seed"].values()
    yield f"between {min(seeds):.1f}\\% and {max(seeds):.1f}\\%, so the seed hardly matters"
    so, bo = f["o3_same_compile_time"]["all"], b["o3_same_compile_time"]["all"]
    yield f"cuts only {cut(so['tool_cut'])} on the suite and {cut(bo['tool_cut'])} in the blind test"
    if so["loss"] == bo["loss"] == 0:
        yield "Ours is never longer than it"
    mine = final_cuts(R)
    unseen = {k: v for k, v in mine.items() if not m["per_circuit"][k]["develop"]}
    designed = {family(k) for k, v in m["per_circuit"].items() if v["develop"]}
    new = [v["cut"][0] for k, v in unseen.items() if family(k) not in designed]
    yield (f"Of the {len(unseen)} circuits not used for the design, {len(new)} come from families of which no width was used for it. Their cut is "
           f"{cut((st.mean(new), t_half(new)))}, with a median of {st.median(new):.1f}\\%")
    yield f"95\\% intervals of {family_interval(mine, 'cut')} on all 180 and {family_interval(unseen, 'cut')} on the 120"
    cs = f["compile_s"]
    yield f"took {cs['ours'][0]:.1f}~s per circuit on average (median {cs['ours'][1]:.1f}~s) against {cs['o3'][0]:.1f}~s for O3"
    suite = R["standard_suites"]["circuits"]
    yield f"{min(x['qubits'] for x in suite)} to {max(x['qubits'] for x in suite)} qubits wide"
    best = R["dynamic_pairs"]["best"]
    if all(x["normal"][0] < x["dynamic"][0] for task in best.values() for x in task.values()):
        yield f"faster in all {len(best)} cases, under every compiler"
    q, bq = f["quspect"]["one_run"], b["quspect"]["one_run"]
    qa, ba, sw, bw = q["all"], bq["all"], w["suite"]["wide"], w["blind"]["wide"]
    faster, slower = 100 * (1 - qa["ours_over_tool_geomean"][0]), 100 * (ba["ours_over_tool_geomean"][0] - 1)
    yield f"On the {qa['circuits']} suite circuits ours are shorter on {qa['win']} and longer on {qa['loss']}, and take {faster:.1f}\\% less time on average"
    yield (f"ours are shorter on only {ba['win']} of {ba['circuits']} and longer on {ba['loss']}, and take {slower:.1f}\\% more time. quspect cuts "
           f"{ba['tool_cut'][0]:.1f}\\% there and we cut {ba['ours_cut'][0]:.1f}\\%")
    W, D = R["wide_test"]["tool"], R["dynamic_test"]
    less = lambda x: f"{100 * (1 - x) + 1e-9:.1f}\\%"
    a, lo, ot = W["all"], W["logic"], W["other"]
    if R["wide_test"]["verdict"] == "holds":
        yield (f"The claim holds: ours is shorter on {a['win']} of {a['circuits']} circuits and longer on {a['loss']}, and takes {less(a['ratio'])} less time (95\\% interval "
               f"{less(a['ci95'][1])} to {less(a['ci95'][0])})")
        yield f"for a claim fixed before the run, our circuits take {less(a['ratio'])} less time than those of quspect"
        yield f"is ahead on wide circuits, by {less(a['ratio'])} in a test planned"
    yield f"On the {ot['circuits']} other circuits ours takes {less(ot['ratio'])} less time and is shorter on {ot['win']}"
    if lo["ci95"][0] < 1 < lo["ci95"][1]:
        yield f"level, with a ratio of {lo['ratio']:.2f} ({lo['ci95'][0]:.2f} to {lo['ci95'][1]:.2f}) and {lo['win']} circuits to {lo['loss']}"
    listed = R["wide_test_circuits"]["circuits"]
    yield (f"It has {len(listed)} circuits of {min(x['qubits'] for x in listed)} to {max(x['qubits'] for x in listed)} qubits from {a['families']} families: "
           f"{sum(x['half'] == 'logic' for x in listed)} of reversible logic")
    g, n = D["gates_option_against_qlin"]["all"], D["normal_version_against_qlin"]["all"]
    if (g["verdict"], n["verdict"]) == ("holds", "fails"):
        yield (f"it is shorter than qlin on {g['win']} of {g['circuits']} circuits, equal on {g['tie']} and longer on {g['loss']}, and takes {less(g['ratio'])} less time "
               f"(95\\% interval {less(g['ci95'][1])} to {less(g['ci95'][0])})")
        yield f"shorter on {n['win']} and longer on {n['loss']}, and takes {100 * n['ratio'] - 100:.1f}\\% more time (ratio {n['ci95'][0]:.2f} to {n['ci95'][1]:.2f})"
    n1, n2 = R["conditionals_test"]["claim_1_new_against_old"], R["conditionals_test"]["claim_2_new_against_qlin"]
    x, y = n1["all"], n2["all"]
    if x["win"] == y["win"] == x["circuits"] == 27 and x["verdict"] == y["verdict"] == "holds" and x["families"] == 7:
        yield (f"takes {less(x['ratio'])} less time than the old one (95\\% interval {less(x['ci95'][1])} to {less(x['ci95'][0])}) and {less(y['ratio'])} less than qlin "
               f"({less(y['ci95'][1])} to {less(y['ci95'][0])}), and is shorter on all 27 both times")
        yield f"{n1['textbook']['circuits']} of the 27 circuits we wrote ourselves, knowing the fix, and the other {n1['dynamarq']['circuits']} come"
    ising = [v["ours_shorter_than_tool"] for v in n2["per_circuit"] if "tfim" in v["key"]]
    if len(ising) == 4 and min(ising) > 0:
        yield f"on the four TFIM circuits it is ahead of qlin by at most {max(ising):.1f}\\%"
    t, two, w1 = R["parity_test"], R["parity_test_both"], R["quspect_steps"]
    old, more, tool = (t[f"new / {x}"]["all"] for x in ("old", "more", "quspect"))
    mix, sec, c3 = two["all"]["new / both"], two["processor_seconds"], two["all"]["cut_against_o3"]
    if all(t["verdict"].values()):
        yield f"the merged compiler takes {less(tool['ratio'])} less time than quspect and {less(old['ratio'])} less than ours before the merge, and {less(mix['ratio'])} less than the shorter of their two circuits"
        yield f"the merged compiler takes {less(tool['ratio'])} less time than quspect and {less(old['ratio'])} less than ours before the merge on {tool['circuits']} new circuits, and beats even"
        yield f"The merged compiler takes {less(tool['ratio'])} less time than quspect and is shorter on {tool['win']} of {tool['circuits']} circuits. It takes {less(old['ratio'])} less than ours before the merge, and {less(more['ratio'])} less if"
    before, after = t["old / quspect"], t["new / quspect"]
    yield f"On RevLib quspect was shorter than ours on {before['revlib']['loss']} of {before['revlib']['circuits']} circuits before the merge, and the merged compiler is shorter than quspect on {after['revlib']['win']}"
    yield (f"On the other {before['library']['circuits'] + before['new']['circuits']} circuits ours was already ahead of quspect, on {before['library']['win'] + before['new']['win']} against "
           f"{before['library']['loss'] + before['new']['loss']}")
    yield f"that cuts {c3['both']:.1f}\\% against O3, more than quspect alone ({c3['quspect']:.1f}\\%) or ours alone ({c3['old']:.1f}\\%). The merged compiler cuts {c3['new']:.1f}\\%"
    yield (f"take {less(mix['ratio'])} less time than the shorter of the two (95\\% interval {less(mix['ci95'][1])} to {less(mix['ci95'][0])}), and it needs {sec['new']:.1f}~s of processor time "
           f"per circuit and not the {sec['both']:.1f}~s of both")
    others = [v for g in ("library", "new") for v in t["new / old"][g]["per_circuit"].values()]
    yield f"Outside RevLib its gain over that version is {less(math.exp(st.mean(map(math.log, others))))}"
    if round(t["new / old"]["dynamic"]["ratio"], 2) == 1 and t["new / old"]["dynamic"]["circuits"] == 10:
        yield "Ten further dynamic circuits gain nothing (ratio 1.00)"
    worst = max(tool["per_circuit"].items(), key=lambda kv: kv[1])
    yield f"ahead on {tool['loss']} of the {tool['circuits']}, by up to {100 * worst[1] - 100 - 1e-9:.1f}\\% on \\texttt{{{worst[0].replace('parity_', '').replace('_', chr(92) + '_')}}}"
    yield f"its circuits are {100 * w1['ratio_to_ours']['quspect_without_the_steps'] - 100:.1f}\\% longer than ours on the same {w1['circuits']}"
    listed = [x for x in R["parity_test_circuits"]["circuits"] if x["half"] != "dynamic"]
    yield f"{len(listed)} circuits of {min(x['qubits'] for x in listed)} to {max(x['qubits'] for x in listed)} qubits: {sum(x['half'] == 'revlib' for x in listed)} from RevLib"
    v = R["parity_test_verify"]
    if v["largest"] < 1e-13 and not t["not_legal"]:
        yield f"Of the {v['outputs']} circuits with at most 22 qubits in the test of Section~\\ref{{sec:merged}}, the ten dynamic ones included, we could simulate the first-seed outputs of {v['simulated']}"
    T = R["rules_test"]
    o, k, l = (T[x]["on_against_control"] for x in ("qiskit", "quspect", "qlin"))
    if [T[x]["verdict"] for x in ("qiskit", "quspect", "qlin")] == ["fails", "holds", "not shown"]:
        yield (f"after quspect they do: {less(k['ratio'])} less time (95\\% interval {less(k['ci95'][1])} to {less(k['ci95'][0])}), with {k['win']} circuits shorter and "
               f"{k['loss']} longer")
        yield f"the mean is {less(o['ratio'])} lower, but only {o['win']} of {o['circuits']} circuits are shorter and {o['loss']} are longer"
        yield f"not shown: {less(l['ratio'])} less time, with an interval that includes zero, {l['win']} shorter and {l['loss']} longer"
    ratio_of = lambda rows: math.exp(st.mean(math.log(v["ours_us"] / v["tool_us"]) for v in rows))
    if all(ratio_of(sorted(g["per_circuit"], key=lambda v: v["ours_us"] / v["tool_us"])[5:]) > 0.99 for g in (o, k, l)):
        yield "without the five best circuits every ratio is above 0.99"
    part = {h: [v for v in o["per_circuit"] if v["half"] == h] for h in ("logic", "gates", "patterns")}
    count = lambda rows, x: sum(v["result"] == x for v in rows)
    yield (f"reversible logic (ratio {ratio_of(part['logic']):.2f}, {count(part['logic'], 'win')} circuits shorter and {count(part['logic'], 'loss')} longer), where more routings "
           f"are the better use of the time, and gain on teleportation and long-range gates ({ratio_of(part['gates']):.2f}) and on measurement patterns ({ratio_of(part['patterns']):.2f})")
    z = T["quspect"]["on_against_start"]
    yield f"longer on {z['loss']} of {z['circuits']} and shorter on {z['win']} (mean ratio {z['ratio']:.2f})"
    first = {}
    for r in R["blind_test_rows"]:
        if r.get("tool_name") == "quspect" and "error" not in r:
            first.setdefault(r["key"], []).append(100 * (1 - r["tool"]["each_ns"][0] / r["o3"]["ns"]))
    if len(first) == ba["circuits"]:
        yield f"from the same input as ours it cuts {st.mean(st.mean(x) for x in first.values()):.1f}\\%"
    v = R["wide_test_verify"]
    if not v["not_legal"] and v["ours"]["largest"] < 2.6e-5 and v["quspect"]["largest"] < 1.2e-5 and len(v["quspect"]["over_1e-9"]) == 1:
        yield (f"For the {v['circuits']} circuits of the wide test with at most 22 qubits we simulated the outputs of one seed. Of ours, {v['ours']['simulated']} could be simulated "
               f"and agree with the input, {v['ours']['simulated'] - len(v['ours']['over_1e-9'])} of them")
        yield f"All {v['quspect']['simulated']} outputs of quspect agree too"
    kinds = w["kinds"]
    k5 = [kinds[k] for k in ("SWAP test and kNN", "Bernstein-Vazirani, Deutsch-Jozsa", "Modular and Draper adders", "GF(2^n) multipliers", "GHZ and cat states")]
    yield f"SWAP test and kNN ({k5[0]['ours_cut']:.1f}\\% against {k5[0]['quspect_cut']:.1f}\\%)"
    if not any(k["win_tie_loss"][2] for k in k5):
        yield f"On these {sum(k['circuits'] for k in k5)} circuits ours is never longer"
    share = lambda name, i: f"{kinds[name]['win_tie_loss'][i]} of the {kinds[name]['circuits']}"
    yield f"It is also shorter on {share('Random, supremacy, quantum volume', 0)} random"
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
    two = R["best_of_both"]
    alone = lambda k: [two[k]["control"]["cut_against_o3"][x] for x in ("tool_more_tries", "ours_more_tries")]
    both = lambda k: two[k]["cut_against_o3"]["best_of_both"]
    gain = lambda k: [100 * (1 - x) for x in two[k]["control"]["best_over_ours_more_tries"]]
    bk, sk = "blind_test_quspect", "final_compare_quspect"
    yield f"The combination cuts {both(bk):.1f}\\% in the blind test. With the same time quspect alone reaches {alone(bk)[0] + 1e-9:.1f}\\% and ours alone {alone(bk)[1]:.1f}\\%"
    yield f"On the suite the combination cuts {both(sk):.1f}\\%, against {alone(sk)[0] + 1e-9:.1f}\\% and {alone(sk)[1]:.1f}\\%"
    x, y = gain(bk), gain(sk)
    yield (f"take {x[0]:.1f}\\% less time than ours with more tries in the blind test (95\\% interval {x[2]:.1f}\\% to {x[1]:.1f}\\%) and {y[0]:.1f}\\% less on the suite "
           f"({y[2]:.1f}\\% to {y[1]:.1f}\\%)")
    r = two["wide_test_quspect"]["control"]["best_over_ours_more_tries"]
    yield f"the combination cuts {both('wide_test_quspect'):.1f}\\% and ours with the same time {alone('wide_test_quspect')[1] + 1e-9:.1f}\\%, and the interval of the ratio ({r[1]:.2f} to {r[2]:.2f})"
    yield (f"takes {gain('dynamic_test_qlin')[0]:.1f}\\% less time than our normal version with more tries, but only {gain('dynamic_test_qlin_gates_option')[0]:.1f}\\% less than "
           "the version with the option")
    n, g = "blind_test_qlin", "blind_test_qlin_gates_option"
    yield f"the two together cut {both(n):.1f}\\%, against {alone(n)[1]:.1f}\\% for ours with more tries"
    r = two[g]["control"]["best_over_ours_more_tries"]
    if r[2] > 1:
        yield (f"ours alone cuts {two[g]['cut_against_o3']['ours']:.1f}\\%, and what qlin still adds is no longer distinguishable from the effect of more tries "
               f"({both(g):.1f}\\% against {alone(g)[1]:.1f}\\%, but the interval of the ratio, {r[1]:.2f} to {r[2]:.2f}, includes 1)")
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
    yield f"The mean cut on the 20 circuits with conditionals rises from {cut(dy['dynamic']['cut'])} to {cut(dy['dynamic_with_gates_option']['cut'])}"
    fc, bc, v = f["checks"], b["checks"], R["blind_test_verify"]
    if fc["legal"] == fc["outputs"] and bc["legal"] == bc["outputs"] and not fc["over_1e-9"] and fc["largest_distance"] < 1e-13:
        yield (f"All {fc['outputs'] + bc['outputs']:,} outputs behind the main results ({fc['outputs']:,} on the suite and {bc['outputs']:,} in the blind test) use only")
        yield f"{fc['simulated']} and {bc['simulated']}, were simulated from a random product state. All {fc['simulated']} have the output distribution of the input to within $10^{{-13}}$"
    if {k for k, *_ in bc["over_1e-9"]} == {"blind_veriq_HFVQE_hf_10_2_5"} and len(bc["over_1e-9"]) == 10 and bc["largest_distance"] < 1.8e-6:
        yield "except the ten of one circuit, \\texttt{HFVQE\\_hf\\_10\\_2\\_5}, which differ by at most $1.8\\cdot10^{-6}$"
    if not v["not_legal"]:
        yield (f"those of {v['simulated']} of the {v['circuits']} circuits, "
               f"{len(PER['blind'](R)) - sum(k in PER['blind'](R) for k in v['not_simulated'])} of quspect's {len(PER['blind'](R))} among them, and all are right")
    na = b["qlin"]["one_run"]["without_false_alarm"]
    yield (f"the cut against O3 is {b['cut_against_o3']['without_false_alarm']['cut'][0]:.1f}\\% instead of {b['cut_against_o3']['all']['cut'][0]:.1f}\\%, but qlin and ours are then "
           f"about level ({na['tool_cut'][0]:.1f}\\% and {na['ours_cut'][0]:.1f}\\%)")
    rl = R["rule_length"]["rule_length"]
    step = lambda group, name: rl[group]["steps"][name]["mean"]
    yield (f"Rules of four operations add {step('all', 'le4-le3'):.2f} points ({step('held_out', 'le4-le3'):.2f} on the 120 circuits outside the design set), and those "
           f"of five add {step('all', 'le5-le4'):.2f} points ({step('held_out', 'le5-le4'):.2f})")
    yield f"without them the cut falls by {step('all', 'le5-noalt'):.1f} points"
    u = R["follow_up"]
    done = [r for r in u["rules_blind"] if "error" not in r]
    c = {arm: [100 * (1 - r[arm] / r["o3"]) for r in done] for arm in ("norules", "full")}
    revlib = [y - x for r, x, y in zip(done, c["norules"], c["full"]) if "revlib" in r["key"]]
    if all(y > x - 0.05 for x, y in zip(c["norules"], c["full"])):
        yield (f"on the {len(done)} blind-test circuits that finished both runs, with one seed, the router alone cuts {st.mean(c['norules']):.1f}\\%, and the rules raise "
               f"this to {st.mean(c['full']):.1f}\\%. The rules add most on RevLib ({st.mean(revlib):.1f} points) and made no circuit longer")
    chip = {d: [100 * (1 - r["ours"] / r["o3"]) for r in u["chips"] if r["dev"] == d] for d in ("kingston", "fez", "pittsburgh", "nighthawk")}
    x = [st.mean(v) for v in chip.values()]
    yield f"cuts {x[0]:.1f}\\% on Kingston, {x[1]:.1f}\\% on Fez, {x[2]:.1f}\\% on Pittsburgh and {x[3]:.1f}\\% on Nighthawk"
    yield f"for the same {len(chip['fez'])} circuits"
    ff = {(k, t): st.mean(100 * (1 - r["ours"][t] / r["o3"][t]) for r in u["feedforward"][k] if k == "suite" or r["key"] in b["qlin"]["one_run"]["per_circuit"]) for k in ("suite", "blind") for t in ("0.6", "3.45")}
    yield (f"the cut changes from {ff['suite', '0.6']:.1f}\\% to {ff['suite', '3.45']:.1f}\\% on the suite and from {ff['blind', '0.6']:.1f}\\% to "
           f"{ff['blind', '3.45']:.1f}\\% in the blind test")
    gf = R["gates_for_feedforward"]
    forms = gf["mean_cut_percent"]["with_a_form"]
    yield f"in an earlier test plain O3 on such forms already cut {forms['forms_o3']:.1f}\\%, and with our search {forms['gates']:.1f}\\%"
    d = [R[f]["distinct_changed"] for f in ("qcec_benchmarks", "qcec_random", "qcec_large")]
    yield f"Of {sum(x['outputs'] for x in d)} distinct changed outputs"
    yield f"proves {sum(x['qcec_equivalent'] for x in d)} equal and decides no other"
    x = R["random_sim_check"]["all"]
    eq, zero = x["sim"]["equivalent"], x["sim"]["equivalent_on_zero_input"]
    yield f"decides {eq + zero} of the other {x['outputs']}, {zero} of them only for the all-zero input"


def claims_again(R):
    """The merged compiler on the circuits of the main tests."""
    t, v = R["merged_test"], R["merged_test_verify"]
    c, m = t["suite"]["cut_against_o3"], t["machine"]["before / stored"]
    if not t["errors"] and not t["not_legal"] and m["ci95"][0] < 1 < m["ci95"][1] and abs(m["ratio"] - 1) < 1e-3:
        yield f"on average over all {m['circuits']} circuits the two machines agree to within 0.1\\%"
    b = t["blind"]["cut_against_o3"]
    yield f"the cut rises from {c['before']:.1f}\\% to {c['merged']:.1f}\\%, and in the blind test from {b['before']:.1f}\\% to {b['merged']:.1f}\\%"
    q = [t[f"{n} against quspect"] for n in ("suite", "blind")]
    yield (f"on {q[0]['merged']['win']} of {q[0]['merged']['circuits']} suite circuits and longer on {q[0]['merged']['loss']}, before the merge on {q[0]['before']['win']} and "
           f"{q[0]['before']['loss']}. In the blind test it is shorter on {q[1]['merged']['win']} of {q[1]['merged']['circuits']} and longer on {q[1]['merged']['loss']}, before the merge on "
           f"{q[1]['before']['win']} and {q[1]['before']['loss']}")
    worst = max(q[0]["merged"]["per_circuit"].items(), key=lambda kv: kv[1])
    if worst[0] == "qasmbench_gcm_13":
        yield f"\\texttt{{gcm\\_13}}, where the merged compiler is {100 * (worst[1] - 1):.0f}\\% longer"
    yield f"we could simulate {v['simulated']} of the {v['outputs']} first-seed outputs with at most 22 qubits"


def check(R):
    """Print the claims and table rows that report.tex does not contain; the exit status."""
    tex = (HERE / "report.tex").read_text(encoding="utf-8")
    flat = " ".join(tex.split())
    found, missing = 0, []
    for claim in (*claims(R), *claims_again(R)):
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
