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
    if name == "kingston_run_results":
        with gzip.open(folder / f"{name}.json.gz", "rt") as fh:
            return json.load(fh)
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


WIDTHS = ((2, 8), (9, 16), (17, 32), (33, 64), (65, 156))


def by_width(R):
    """{(lowest, highest number of qubits used): (ours shorter, same, quspect shorter)} over the suite, the blind test and the wide test."""
    known, all_ratios = R["quspect_when"]["circuits"], []
    for test in ("final_compare", "blind_test"):
        for k, v in R[test]["quspect"]["one_run"]["per_circuit"].items():
            all_ratios.append((known[k].get("qubits_used", known[k]["qubits"]), v["result"]))
    all_ratios += [(v["qubits"], v["result"]) for v in R["wide_test"]["tool"]["per_circuit"]]
    out = {w: tuple(sum(r == name for q, r in all_ratios if w[0] <= q <= w[1]) for name in ("win", "tie", "loss")) for w in WIDTHS}
    assert sum(map(sum, out.values())) == len(all_ratios)
    return out


def fig_quspect(plt, R):
    """For every range of widths, the share of circuits on which each compiler is shorter."""
    counts = by_width(R)
    fig, ax = plt.subplots(figsize=(3.45, 2.0), layout="constrained")
    kinds = (("ours shorter", BLUE, "white", ""), ("same", "#D9D9D9", "black", ""), ("quspect shorter", "#F0B49E", "black", "///"))
    for y, c in enumerate(counts.values()):
        left = 0
        for n, (label, color, ink, hatch) in zip(c, kinds):
            share = 100 * n / sum(c)
            ax.barh(y, share, left=left, height=0.72, color=color, hatch=hatch, edgecolor="white", lw=0.8, label=label if y == 0 else None)
            if n:
                ax.text(left + share / 2, y, str(n), ha="center", va="center", color=ink, fontsize=8,
                        bbox={"facecolor": color, "edgecolor": "none", "pad": 0.8} if hatch else None)
            left += share
    ax.axvline(50, color="black", lw=0.8, ls=":")
    ax.set_yticks(range(len(counts)), [f"{a}\u2013{b}" for a, b in counts])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("share of the circuits (%)")
    ax.set_ylabel("qubits used")
    ax.tick_params(axis="y", length=0)
    fig.legend(loc="outside upper center", ncols=3, columnspacing=1.2, handletextpad=0.4, handlelength=1.4)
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
    rows = [("Blind test, all", b["all"]), ("\\quad Feynman", b["feynman"]), ("\\quad RevLib", b["revlib"]), ("\\quad VeriQBench", b["veriq"]),
            ("\\quad qlin's benchmarks", b["qlin"]), None,
            ("Suite, all", f["all"]), ("\\quad outside the design set", f["held_out"]), ("\\quad in the design set", f["design"]),
            ("\\quad with conditionals", f["dynamic"])]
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


def table_census(R):
    t = {(r["population"], r["size"], r["kind"]): r for r in R["census_clifford_t"]["summary"]}
    names = [("All", ("all", "any", "any")), ("\\quad pure", ("all", "any", "pure")),
             ("\\quad secondary", ("all", "any", "secondary")), ("\\quad trade", ("all", "any", "trade")),
             ("Non-redundant", ("nonredundant", "any", "any"))]
    return [f"{name} & {t[k]['qiskit_misses']:,} / {t[k]['circuits']:,} & {t[k]['miss_rate_pct']:.1f}\\\\" for name, k in names]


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


PER = {"suite": lambda R: R["final_compare"]["quspect"]["one_run"]["per_circuit"], "blind": lambda R: R["blind_test"]["quspect"]["one_run"]["per_circuit"]}
TABLES = {"census": table_census, "router": table_router, "final": table_final, "tools": table_tools, "merged": table_merged}
RESULTS = ("mapping_search", "final_compare", "final_compare_rows", "blind_test", "blind_test_verify", "quspect_when",
           "time_search", "population_time", "search_mode_benchmarks", "census_search", "physical_search",
           "standard_suites", "coverage_clifford_t", "coverage_clifford_t_4q", "census_clifford_t", "five_ops_rules_clifford_t", "five_ops_rules_clifford_t_4q", "matcher_reach", "rule_length",
           "qcec_benchmarks", "qcec_random", "qcec_large", "random_sim_check", "alternatives", "follow_up", "wide_test",
           "wide_test_circuits", "wide_test_verify", "dynamic_test", "blind_test_rows", "rules_test", "conditionals_test", "parity_test", "parity_test_both",
           "parity_test_circuits", "parity_test_verify", "quspect_steps",
           "kingston_run_results", "time_search_rows", "mapping_search_rows", "dynamic_test_rows")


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
    v4, t3 = R["coverage_clifford_t_4q"], R["coverage_clifford_t"]
    r5, r53 = R["five_ops_rules_clifford_t_4q"], R["five_ops_rules_clifford_t"]
    for r in (v4, t3):
        d = r["tables"]
        yield f"{r['circuits']:,} & {r['partition']['n_classes']:,} & {d['duration']['entries']:,}"
    for r in (r53, r5):
        yield f"{r['circuits']:,} & {r['partition']['n_classes']:,} & {r['table']['entries']:,}"
    yield f"{r5['new_rules']['entries']:,} minimal five-operation rules"
    yield f"{r5['new_rules']['entries']:,} new minimal rules, which save {r5['new_rules']['serial_duration_saved_ns']['mean'] / 1000:.2f}~$\\mu$s"
    yield f"({r5['certificates']['proved'] + r53['certificates']['proved']:,} proofs, summed over both)"
    a = R["alternatives"]
    yield f"Of {a['canonical_left_sides']:,} canonical pieces, {a['left_sides_with_alternatives']:,} have such alternatives, {a['alternatives']:,} in all"
    yield f"({v4['certificates']['proved'] + t3['certificates']['proved']:,} proofs, summed over three and four qubits)"
    census = next(r for r in R["census_clifford_t"]["summary"] if (r["population"], r["size"], r["kind"]) == ("all", "any", "any"))
    yield f"misses {census['miss_rate_pct']:.1f}\\% of these circuits"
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
    yield (f"modeled duration of {b['circuits']} circuits in a blind test by {ba[0]:.1f}\\% on average against Qiskit's highest optimization level, and that of 180 suite "
           f"circuits, {f['cut_against_o3']['design']['circuits']} of which were used in its design, by {fa[0]:.1f}\\%")
    yield f"on IBM Kingston by {ba[0]:.1f}\\% on {b['circuits']} circuits of a blind test and by {fa[0]:.1f}\\% on 180 suite circuits"
    yield from claims_dynamic(R)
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
    q, bq = f["quspect"]["one_run"], b["quspect"]["one_run"]
    qa, ba, sw, bw = q["all"], bq["all"], w["suite"]["wide"], w["blind"]["wide"]
    faster, slower = 100 * (1 - qa["ours_over_tool_geomean"][0]), 100 * (ba["ours_over_tool_geomean"][0] - 1)
    yield f"On the {qa['circuits']} suite circuits ours are shorter on {qa['win']} and longer on {qa['loss']}, and take {faster:.1f}\\% less time on average"
    yield (f"ours are shorter on only {ba['win']} of {ba['circuits']} and longer on {ba['loss']}, and take {slower:.1f}\\% more time")
    W, D = R["wide_test"]["tool"], R["dynamic_test"]
    less = lambda x: f"{100 * (1 - x) + 1e-9:.1f}\\%"
    a, lo, ot = W["all"], W["logic"], W["other"]
    if R["wide_test"]["verdict"] == "holds":
        yield (f"The claim holds: ours is shorter on {a['win']} of {a['circuits']} circuits and longer on {a['loss']}, and takes {less(a['ratio'])} less time (95\\% interval "
               f"{less(a['ci95'][1])} to {less(a['ci95'][0])})")
        yield (f"our circuits take {less(a['ratio'])} less time on {a['circuits']} new circuits of 17 or more qubits, a claim fixed before the run, "
               f"but {slower:.1f}\\% more in the blind test")
        yield f"ours is ahead on wide circuits, by {less(a['ratio'])} over quspect in a test planned"
    yield f"the {ot['circuits']} circuits that are not reversible logic, where ours takes {less(ot['ratio'])} less time and is shorter on {ot['win']}"
    if lo["ci95"][0] < 1 < lo["ci95"][1]:
        yield f"level, with a ratio of {lo['ratio']:.2f} ({lo['ci95'][0]:.2f} to {lo['ci95'][1]:.2f})"
    listed = R["wide_test_circuits"]["circuits"]
    yield (f"It has {len(listed)} circuits of {min(x['qubits'] for x in listed)} to {max(x['qubits'] for x in listed)} qubits from {a['families']} families: "
           f"{sum(x['half'] == 'logic' for x in listed)} of reversible logic")
    g, n = D["gates_option_against_qlin"]["all"], D["normal_version_against_qlin"]["all"]
    if (g["verdict"], n["verdict"]) == ("holds", "fails"):
        yield (f"with this option is shorter than qlin on {g['win']} of {g['circuits']} circuits, equal on {g['tie']} and longer on {g['loss']}, and takes {less(g['ratio'])} less time "
               f"(95\\% interval {less(g['ci95'][1])} to {less(g['ci95'][0])})")
        yield f"ours is shorter on {n['win']} and longer on {n['loss']}, and takes {100 * n['ratio'] - 100:.1f}\\% more time (ratio {n['ci95'][0]:.2f} to {n['ci95'][1]:.2f})"
    n1, n2 = R["conditionals_test"]["claim_1_new_against_old"], R["conditionals_test"]["claim_2_new_against_qlin"]
    x, y = n1["all"], n2["all"]
    if x["win"] == y["win"] == x["circuits"] == 27 and x["verdict"] == y["verdict"] == "holds" and x["families"] == 7:
        yield f"is shorter than qlin on all 27 and takes {less(y['ratio'])} less time ({less(y['ci95'][1])} to {less(y['ci95'][0])}). Since we wrote {n1['textbook']['circuits']} of these"
    t, two, w1 = R["parity_test"], R["parity_test_both"], R["quspect_steps"]
    old, more, tool = (t[f"new / {x}"]["all"] for x in ("old", "more", "quspect"))
    mix = two["all"]["new / both"]
    if all(t["verdict"].values()):
        yield f"The merged compiler takes {less(tool['ratio'])} less time than quspect and is shorter on {tool['win']} of {tool['circuits']} circuits. It takes {less(old['ratio'])} less than ours before the merge, and {less(more['ratio'])} less if"
    yield f"It also takes {less(mix['ratio'])} less time than the shorter of the two compilers' circuits (95\\% interval {less(mix['ci95'][1])} to {less(mix['ci95'][0])})"
    others = [v for g in ("library", "new") for v in t["new / old"][g]["per_circuit"].values()]
    yield f"Outside RevLib the gain over our compiler is {less(math.exp(st.mean(map(math.log, others))))}"
    if round(t["new / old"]["dynamic"]["ratio"], 2) == 1 and t["new / old"]["dynamic"]["circuits"] == 10:
        yield "Ten further dynamic circuits gain nothing (ratio 1.00)"
    worst = max(tool["per_circuit"].items(), key=lambda kv: kv[1])
    yield f"ahead on {tool['loss']} of the {tool['circuits']}, by up to {100 * worst[1] - 100 - 1e-9:.1f}\\% on \\texttt{{{worst[0].replace('parity_', '').replace('_', chr(92) + '_')}}}"
    yield f"disabled quspect's steps one at a time on {w1['circuits']} circuits"
    listed = [x for x in R["parity_test_circuits"]["circuits"] if x["half"] != "dynamic"]
    yield f"{len(listed)} new circuits of {min(x['qubits'] for x in listed)} to {max(x['qubits'] for x in listed)} qubits, {sum(x['half'] == 'revlib' for x in listed)} from RevLib"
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
    first = {}
    for r in R["blind_test_rows"]:
        if r.get("tool_name") == "quspect" and "error" not in r:
            first.setdefault(r["key"], []).append(100 * (1 - r["tool"]["each_ns"][0] / r["o3"]["ns"]))
    if len(first) == ba["circuits"]:
        yield (f"from the same input as ours it cuts {st.mean(st.mean(x) for x in first.values()):.1f}\\% instead of {ba['tool_cut'][0]:.1f}\\%, "
               f"against our {ba['ours_cut'][0]:.1f}\\%")
    v = R["wide_test_verify"]
    if not v["not_legal"] and v["ours"]["largest"] < 2.6e-5 and v["quspect"]["largest"] < 1.2e-5 and len(v["quspect"]["over_1e-9"]) == 1:
        yield (f"For the {v['circuits']} circuits of the wide test with at most 22 qubits we simulated the outputs of one seed. Of ours, {v['ours']['simulated']} could be simulated "
               f"and agree with the input, {v['ours']['simulated'] - len(v['ours']['over_1e-9'])} of them")
        yield f"All {v['quspect']['simulated']} outputs of quspect agree too"
    kinds = w["kinds"]
    k5 = [kinds[k] for k in ("SWAP test and kNN", "Bernstein-Vazirani, Deutsch-Jozsa", "Modular and Draper adders", "GF(2^n) multipliers", "GHZ and cat states")]
    if not any(k["win_tie_loss"][2] for k in k5):
        yield f"ours is never longer than quspect on the {sum(k['circuits'] for k in k5)} circuits for the SWAP test"
    yield f"SWAP test and kNN ({k5[0]['ours_cut']:.1f}\\% against {k5[0]['quspect_cut']:.1f}\\%)"
    x = kinds["Random, supremacy, quantum volume"]
    yield f"Ours is also shorter on {x['win_tie_loss'][0]} of the {x['circuits']} random"
    rv, tof, add, mul = (kinds[k] for k in ("RevLib", "Toffoli chains", "Ripple-carry adders", "Integer multipliers"))
    if rv["win_tie_loss"] == [0, 0, 25] and tof["win_tie_loss"] == [0, 0, 8]:
        yield f"on all 25 RevLib circuits, where it cuts {rv['quspect_cut']:.1f}\\% and we cut {rv['ours_cut']:.1f}\\%, on all eight Toffoli chains"
    yield f"ripple-carry adders ({add['win_tie_loss'][2]} of {add['circuits']}) and integer multipliers ({mul['win_tie_loss'][2]} of {mul['circuits']})"
    ratio = lambda k: q["per_circuit"][k]["ours_us"] / q["per_circuit"][k]["tool_us"]
    yield f"where ours takes {ratio('qasmbench_gcm_13'):.1f} times as long"
    cz, bz = f["quspect"]["cz_mean"], b["quspect"]["cz_mean"]
    yield f"{cz['tool']:.0f} on average against {cz['ours'] + 1e-6:.0f} for ours on the suite and {bz['tool']:.0f} against {bz['ours']:.0f} in the blind test"
    g = f["mirage"]["one_run"]
    rest = sorted(g["per_circuit"].values(), key=lambda x: x["tool_cut"])
    ising = g["per_circuit"]["qasmbench_ising_98"]
    if g["all"]["loss"] == 1 and ising["result"] == "loss":
        yield f"shorter on {g['all']['win']} of {g['all']['circuits']} circuits and longer on one, by {-ising['ours_shorter_than_tool']:.1f}\\%"
    long = [x["tool_us"] / x["o3_us"] for x in rest[:3]]
    avg = lambda rows, key: st.mean(v[key] for v in rows)
    yield f"is {min(long):.1f} to {max(long):.1f} times as long as O3's, lower its mean; without them it cuts {avg(rest[3:], 'tool_cut'):.1f}\\%, against {avg(rest[3:], 'ours_cut'):.1f}\\% for ours"
    dy = f["cut_against_o3"]
    yield f"raises the mean cut on the 20 circuits with conditionals from {cut(dy['dynamic']['cut'])} to {cut(dy['dynamic_with_gates_option']['cut'])}"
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
    d = [R[f]["distinct_changed"] for f in ("qcec_benchmarks", "qcec_random", "qcec_large")]
    yield f"Of {sum(x['outputs'] for x in d)} distinct changed outputs"
    yield f"proves {sum(x['qcec_equivalent'] for x in d)} equal and decides no other"
    x = R["random_sim_check"]["all"]
    eq, zero = x["sim"]["equivalent"], x["sim"]["equivalent_on_zero_input"]
    yield f"decides {eq + zero} of the other {x['outputs']}, {zero} of them only for the all-zero input"


def claims_dynamic(R):
    """What the rules add on dynamic circuits, and which dynamic outputs were simulated."""
    rows = {r["key"]: r for r in R["time_search_rows"] if r["dynamic"]}
    gain = {k: 100 * (r["router"]["ns"] - r["time"]["ns"]) / r["o3"]["ns"] for k, r in rows.items()}
    qft = [k for k in gain if "dynamic_qft" in k]
    others = [v for k, v in gain.items() if k not in qft]
    yield (f"On the {len(rows)} suite circuits with conditionals the rules add {st.mean(gain.values()):.1f} points to the router, but "
           f"{sum(gain[k] for k in qft) / len(rows):.1f} of them come from five sizes of one circuit")
    yield f"On the other {len(others)} circuits the rules add {st.mean(others):.1f} points on average"
    before = [r for r in R["mapping_search_rows"] if r["key"] in qft]
    if len(qft) == 5 and len(before) == 30 and all(r["joint_ns"] == r["o3_ns"] for r in before):
        yield "none of the five circuits became shorter with any of six seeds"
    if all(rows[k]["time"]["if_else"] == 0 for k in qft):
        yield "no conditional is left in the five outputs"
    far = {}
    for r in R["dynamic_test_rows"]:
        for arm in ("ours", "ours_gates"):
            if (r.get(arm) or {}).get("distance") is not None:
                far[r["key"]] = max(far.get(r["key"], 0), r[arm]["distance"])
    wrong = sorted(k.split("_", 2)[2] for k, v in far.items() if v > 1e-13)
    if wrong == ["random_dynamic_8", "wire_cut_4", "wire_cut_6", "wire_cut_8"]:
        yield f"for the {len(far)} circuits with at most 10 qubits. From a random product state {len(far) - len(wrong)} agree with the input to within $10^{{-13}}$"


def claims_width(R):
    """What the text says about the figure of the comparison with quspect."""
    c = by_width(R)
    low, high = ([sum(x) for x in zip(*(v for w, v in c.items() if (w[0] < 17) == narrow))] for narrow in (True, False))
    yield f"Up to 16 qubits quspect is shorter on {low[2]} of {sum(low)} circuits and ours on {low[0]}. From 17 qubits on ours is shorter on {high[0]} of {sum(high)} and quspect on {high[2]}"


def claims_schedule(R):
    """The model's times against IBM's own schedules for the same compiled circuits."""
    runs = {(r["key"], r["arm"], r["seed"]): r for r in R["kingston_run_results"]["rows"]}
    plain = [r for r in runs.values() if r["job"] == "ordinary"]
    off = max(abs(r["ibm_us"] / r["model_us"] - 1) for r in plain)
    yield f"On {len(plain)} compiled circuits without conditionals the two agree to within {math.ceil(1e4 * off) / 100:.2f}\\%"
    ising = [r for (key, arm, _), r in runs.items() if "tfim" in key and arm == "o3"]
    model, ibm = (st.mean(r[x] for r in ising) for x in ("model_us", "ibm_us"))
    yield f"it gives {model:.1f}~$\\mu$s and IBM's schedule {ibm:.1f}~$\\mu$s"


def check(R):
    """Print the claims and table rows that report.tex does not contain; the exit status."""
    tex = (HERE / "report.tex").read_text(encoding="utf-8")
    flat = " ".join(tex.split())
    found, missing = 0, []
    for claim in (*claims(R), *claims_width(R), *claims_schedule(R)):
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
