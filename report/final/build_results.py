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
sys.path.insert(0, str(HERE.parents[1] / "experiments" / "v2"))
from family_interval import mean_ci  # noqa: E402
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#6B6B6B"


def load(folder, name):
    if name.endswith("_rows"):
        with gzip.open(folder / f"{name}.jsonl.gz", "rt") as fh:
            return [json.loads(line) for line in fh]
    if name.startswith("kingston_run") and name.endswith("results"):
        with gzip.open(folder / f"{name}.json.gz", "rt") as fh:
            return json.load(fh)
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def pct(x, digits=1):
    """A signed percentage body for LaTeX, rounded half up like the README's tables."""
    s = f"{x:.{digits}f}"
    return s if float(s) >= 0 else "$-$" + s[1:]


def pm(pair, digits=1):
    return f"{pct(pair[0], digits)} $\\pm$ {pair[1]:.{digits}f}"


def final_cuts(R):
    """{circuit: mean cut of the final version against O3 over the seeds}."""
    out = {}
    for r in R["final_21_rows"]:
        out.setdefault(r["key"], []).append(100 * (1 - r["final"]["ns"] / r["o3"]["ns"]))
    return {k: st.mean(v) for k, v in out.items()}


# ---------------------------------------------------------------- figures

def style(plt):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def save(fig, name):
    fig.savefig(HERE / "figures" / f"{name}.pdf", metadata={"CreationDate": None})


WIDTHS = ((1, 8), (9, 16), (17, 32), (33, 64), (65, 156))


def fig_quspect(plt, R):
    """Our duration over quspect's for every circuit, by the number of qubits used, with the geometric mean of each range."""
    width = {c["key"]: c["qubits_used"] for c in R["final_21_circuits"]}
    ratio = R["final_21"]["quspect"]["together"]["per_circuit"]
    fig, ax = plt.subplots(figsize=(3.45, 2.2), layout="constrained")
    ax.axhline(1, color="black", lw=0.8)
    for keep, color, marker in ((lambda v: v <= 1, BLUE, "o"), (lambda v: v > 1, ORANGE, "^")):
        some = [(width[k], v) for k, v in ratio.items() if keep(v)]
        ax.scatter(*zip(*some), s=11, color=color, marker=marker, alpha=0.55, lw=0)
    for (a, b) in WIDTHS:
        x = R["final_21"]["quspect"][f"{a} to {b} qubits"]
        ax.plot([max(a, 1.9), b], [x["ratio"]] * 2, color="black", lw=2.2, solid_capstyle="butt")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([2, 4, 8, 16, 32, 64, 128], ["2", "4", "8", "16", "32", "64", "128"])
    ax.set_yticks([0.1, 0.2, 0.5, 1, 1.5], ["0.1", "0.2", "0.5", "1", "1.5"])
    ax.minorticks_off()
    ax.set_xlim(1.8, 175)
    ax.set_ylim(0.09, 1.7)
    ax.grid(axis="y", color="#E4E4E4", lw=0.6)
    ax.set_axisbelow(True)
    ax.text(2, 1.42, "quspect shorter", fontsize=8, va="center")
    ax.text(2, 0.125, "ours shorter", fontsize=8, va="center")
    ax.set_xlabel("qubits used")
    ax.set_ylabel("our duration / quspect's")
    save(fig, "22_quspect_ratio")
    return fig


def by_family(R, cuts):
    """(mean, half of the 95% interval with whole families as units) of {circuit: cut}."""
    sys.path.insert(0, str(HERE.parents[1] / "experiments" / "v2"))
    from family_interval import mean_ci
    family = {c["key"]: c["family"] for c in R["final_21_circuits"]}
    return mean_ci(list(cuts.values()), [family[k] for k in cuts])


# ---------------------------------------------------------------- tables

def interval(g):
    return f"{g['ratio']:.2f} ({g['ci95'][0]:.2f}--{g['ci95'][1]:.2f})"


def counts(g):
    return f"{g['win']} / {g['tie']} / {g['loss']}"


STEPS = ("mapping", "rules", "router", "own")
GROUPS = (("All circuits", "all"), ("\\quad without conditionals", "all without conditionals"), ("\\quad with conditionals", "all with conditionals"), None,
          ("Suite", "suite"), ("\\quad outside the design set", "suite, outside the design set"), ("\\quad with conditionals", "suite, with conditionals"),
          ("Blind-test circuits", "blind"), ("\\quad RevLib", "blind, revlib"), ("Wide test", "wide"), ("\\quad reversible logic", "wide, logic"),
          ("Parity test, no conditionals", "parity, without conditionals"), ("Three dynamic sets", "three dynamic sets"))


def table_steps(R):
    """The rules and the search, our router and our step on the slowest path, one at a time."""
    t = R["rules_search"]["groups"]
    return ["\\midrule" if r is None else f"{r[0]} & {t[r[1]]['circuits']} & " + " & ".join(pm(t[r[1]][x]["cut"]) for x in STEPS) + f" & {t[r[1]]['cz']['o3']:,.0f} & {t[r[1]]['cz']['own']:,.0f}\\\\" for r in GROUPS]


def table_final(R):
    t = R["final_21"]["cut_against_o3"]
    rows = [("All circuits", "all"), ("\\quad without conditionals", "all without conditionals"), None,
            ("Suite", "suite"), ("\\quad outside the design set", "suite, outside the design set"), ("\\quad with conditionals", "suite, with conditionals"),
            ("Blind test", "blind"), ("Wide test", "wide"), ("\\quad reversible logic", "wide, logic"), ("Parity test, no conditionals", "parity, without conditionals"),
            ("Three dynamic sets", ("dynamic test", "conditionals test", "option test")), None, ("All with conditionals", "all with conditionals"), ("\\quad with the option", ("option",))]
    out = []
    for r in rows:
        if r is None:
            out.append("\\midrule")
            continue
        name, k = r
        arm = "final"
        if k == ("option",):
            g, arm, k = t["all with conditionals"], "option", None
        elif isinstance(k, tuple):
            keys = {c["key"] for c in R["final_21_circuits"] if c["set"] in ("dynamic", "conditionals", "if_option")}
            mine = {c: v for c, v in final_cuts(R).items() if c in keys}
            assert len(mine) == sum(t[x]["circuits"] for x in k)
            cz = lambda a: sum(t[x]["cz"][a] * t[x]["circuits"] for x in k) / len(mine)
            g = {"circuits": len(mine), "final": {"cut": by_family(R, mine)}, "cz": {"o3": cz("o3"), "final": cz("final")}}
        else:
            g = t[k]
        own = "" if k is None else pm(R["rules_search"]["groups"]["three dynamic sets" if isinstance(k, tuple) else k]["own"]["cut"])
        out.append(f"{name} & {g['circuits']} & {own} & {pm(g[arm]['cut'])} & {g['cz']['o3']:,.0f} & {g['cz'][arm]:,.0f}\\\\")
    return out


def table_tools(R):
    F = R["final_21"]
    q, l, o = F["quspect"], F["qlin"]["final"], F["o3_same_compile_time"]
    cuts = F["cut_against_o3"]
    o3 = lambda k: {**o[k], "tool_cut": cuts[k]["o3_time"]["cut"], "ours_cut": cuts[k]["final"]["cut"]}
    rows = [("O3, same time", None), ("\\quad suite", o3("suite")), ("\\quad blind test", o3("blind")), None,
            ("quspect, together", q["together"]), ("\\quad suite", q["suite"]), ("\\quad blind test", q["blind"]), ("\\quad wide test, logic", q["wide, logic"]),
            ("\\quad wide test, others", q["wide, other"]), ("\\quad parity test", q["parity"]), None, ("MIRAGE, suite", F["mirage"]), None,
            ("qlin, together", l["together"]), ("\\quad suite", l["suite"]), ("\\quad blind test", l["blind"]), ("\\quad dynamic sets: 1", l["dynamic test"]),
            ("\\quad\\phantom{dynamic sets:} 2", l["conditionals test"]), ("\\quad\\phantom{dynamic sets:} 3", l["option test"]),
            ("\\quad with the option", F["qlin"]["option"]["together"])]
    out = []
    for r in rows:
        if r is None:
            out.append("\\midrule")
        elif r[1] is None:
            out.append(f"{r[0]} & & & & & \\\\")
        else:
            name, g = r
            out.append(f"{name} & {g['circuits']} & {pm(g['tool_cut'])} & {pm(g['ours_cut'])} & {interval(g)} & {counts(g)}\\\\")
    return out


def readme(R, fragment):
    """A number that is only in the README, because its raw data are not published."""
    if fragment not in R["README"]:
        raise SystemExit(f"README.md: not found: {fragment}")


def table_planned(R):
    C, T = R["clock_check"], R["if_option_test_sorted"]
    crit = C["critical"]["repeated"]["groups"]
    x = R["ibm_schedules"]["choice"]["v21"]
    assert x["verdict"] == "holds"
    ibm = {**x, "win": x["won"], "tie": x["circuits"] - x["won"] - x["lost"], "loss": x["lost"]}
    assert C["wide"]["repeated"]["verdict"] == "holds" and all(C["parity"]["repeated"]["verdict"].values()) and set(C["critical"]["repeated"]["verdict"].values()) == {"holds"}
    option, against = T["claim_1_new_against_v21_same_compile_time"]["all"], T["claim_2_new_against_qlin"]["all"]
    assert option["verdict"] == "clearly better" and against["verdict"] == "holds"
    dynamic = R["feedforward_test_sorted"]["v21_against_qlin"]
    assert dynamic["verdict"] == "holds"
    rules = [(f"Rules / no rules$^{{*}}$, after {name}", R["rules_test"][k]["on_against_control"], R["rules_test"][k]["verdict"]) for k, name in (("qiskit", "O3"), ("quspect", "quspect"), ("qlin", "qlin"))]
    rows = [("Ours / quspect, 17+ qubits", C["wide"]["repeated"]["tool"]["all"], "holds"), ("Ours / qlin, dynamic$^{a}$", dynamic, "holds"), *rules,
            ("Parities / none$^{*}$", C["parity"]["repeated"]["new / more"]["all"], "holds"), ("With parities / quspect", C["parity"]["repeated"]["new / quspect"]["all"], "holds"),
            ("IBM's clock / simple clock$^{b}$", ibm, "holds"), ("Slowest path / none$^{*}$", crit["known (claim 1)"]["new / more"], "holds"),
            ("Option / none$^{*}$", option, "holds"), ("Option / qlin", against, "holds")]
    return [f"{name} & {g['circuits']} & {interval(g)} & {counts(g)} & {v}\\\\" for name, g, v in rows]


def picked(R, day):
    """The gain in quality on each of the twelve picked circuits, as in kingston_run.summary."""
    info = {c["key"]: c for c in R["kingston_test_circuits"]["circuits"]}
    counts_of = {}
    for r in R[day]["rows"]:
        c = counts_of.setdefault((r["key"], r["arm"], r["seed"]), {})
        for k, v in r["counts"].items():
            c[k] = c.get(k, 0) + v
    quality = {}
    for (key, arm, _), c in counts_of.items():
        ideal, bits, total = info[key]["answer"], info[key]["answer_bits"], sum(c.values())
        f = sum(math.sqrt(p * c.get(k, 0) / total) for k, p in ideal.items()) ** 2
        u = sum(math.sqrt(p / 2 ** bits) for p in ideal.values()) ** 2
        quality.setdefault(key, {}).setdefault(arm, []).append((f - u) / (1 - u))
    return {k: st.mean(v["ours"]) - st.mean(v["o3"]) for k, v in quality.items()}


def mean_gain(x):
    """(mean, 95% interval) of gains in quality, as in kingston_run.interval."""
    import numpy as np
    x = np.array(x)
    return (x.mean(), *np.quantile(x[np.random.default_rng(0).integers(0, len(x), (20_000, len(x)))].mean(1), (0.025, 0.975)))


def table_chip(R):
    import numpy as np
    S = R["kingston_random_summary"]
    out = []
    for name, day in (("Picked, first day$^{\\dagger}$", "kingston_run_results"), ("Picked, second day$^{\\dagger}$", "kingston_run_2_results")):
        x = np.array(list(picked(R, day).values()))
        low, high = np.quantile(x[np.random.default_rng(0).integers(0, len(x), (20_000, len(x)))].mean(1), (0.025, 0.975))
        out.append(f"{name} & {len(x)} & {x.mean():.3f} ({low:.3f} to {high:.3f}) & {(x > 0).sum()} / {(x < 0).sum()}\\\\")
    out.append("\\midrule")
    assert S["verdict"] == {"1": "holds", "2": "holds"}
    signed = lambda v: ("$-$" if v < 0 else "") + f"{abs(v):.3f}"
    for name, g in (("Random, all$^{\\dagger}$", S["claim_1"]), ("\\quad without feed-forward", S["by_kind"]["plain"]), ("\\quad with feed-forward", S["by_kind"]["feedback"]),
                    ("\\quad without, decoupled$^{\\dagger}$", S["claim_2"])):
        out.append(f"{name} & {g['circuits']} & {signed(g['mean_gain'])} ({signed(g['ci95'][0])} to {signed(g['ci95'][1])}) & {g['better']} / {g['worse']}\\\\")
    K = R["kingston_known_summary"]
    assert K["verdict"] == {"1": "holds", "2": "holds"} and len(K["days"]) == 2 and not K["invalid_days"]
    out.append("\\midrule")
    for name, g in (("Known, all$^{\\dagger}$", K["claim_1"]), ("\\quad with feed-forward$^{\\dagger}$", K["claim_2"]), ("\\quad without feed-forward", K["plain"]),
                    ("\\quad slowest path alone", K["step"]["answers"])):
        out.append(f"{name} & {g['circuits']} & {signed(g['mean_gain'])} ({signed(g['ci95'][0])} to {signed(g['ci95'][1])}) & {g['better']} / {g['worse']}\\\\")
    return out


def table_census(R):
    t = {(r["population"], r["size"], r["kind"]): r for r in R["census_clifford_t"]["summary"]}
    names = [("All", ("all", "any", "any")), ("\\quad pure", ("all", "any", "pure")),
             ("\\quad secondary", ("all", "any", "secondary")), ("\\quad trade", ("all", "any", "trade")),
             ("Non-redundant", ("nonredundant", "any", "any"))]
    return [f"{name} & {t[k]['qiskit_misses']:,} / {t[k]['circuits']:,} & {t[k]['miss_rate_pct']:.1f}\\\\" for name, k in names]


TABLES = {"census": table_census, "steps": table_steps, "final": table_final, "planned": table_planned, "tools": table_tools, "chip": table_chip}
RESULTS = ("copies", "cap_check", "rule_families", "rules_search", "rules_search_rows", "final_21", "final_21_rows", "final_21_circuits", "final_21_verify", "clock_check", "critical_test", "if_option_test", "if_option_verify", "feedforward_test", "feedforward_test_sorted", "if_option_test_sorted",
           "rules_test", "blind_test", "blind_test_verify", "wide_test_verify", "standard_suites", "physical_search", "time_search", "follow_up", "quspect_steps",
           "coverage_clifford_t", "coverage_clifford_t_4q", "census_clifford_t", "census_search", "five_ops_rules_clifford_t", "five_ops_rules_clifford_t_4q", "alternatives",
           "qcec_benchmarks", "qcec_random", "qcec_large", "random_sim_check", "kingston_test_circuits", "kingston_run_results", "kingston_run_2_results", "kingston_random_summary", "fallback_check", "kingston_known_summary", "kingston_known_circuits", "ibm_schedules", "order_effect", "order_check_circuits", "clock_test_circuits", "blind_test_rows")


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
    R["README"] = " ".join((args.results.parent / "README.md").read_text(encoding="utf-8").replace("**", "").split())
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


def cutm(pair):
    return f"\\cut{{{pair[0]:.1f}}}{{{pair[1]:.1f}}}"


def less(x):
    return f"{100 * (1 - x) + 1e-9:.1f}\\%"


def claims(R):
    """Fragments of the report's text on the rules, each built from the result files."""
    v4, t3 = R["coverage_clifford_t_4q"], R["coverage_clifford_t"]
    r5, r53 = R["five_ops_rules_clifford_t_4q"], R["five_ops_rules_clifford_t"]
    for r in (v4, t3):
        yield f"{r['circuits']:,} & {r['partition']['n_classes']:,} & {r['tables']['duration']['entries']:,}"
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
    g = R["census_search"]["spaces"]["4"]["rows"]["L=1..4"]["search_model"]
    yield f"by {g['greedy5']['mean_gain_pct']:.2f}\\%, but it makes {g['greedy5']['shorter_same_longer_pct'][2]:.2f}\\% of the circuits longer"
    if g["search_alt"]["shorter_same_longer_pct"][2] == 0:
        yield f"The search with alternatives cuts {g['search_alt']['mean_gain_pct']:.2f}\\% and makes none longer"
    u = R["standard_suites"]["groups"]["all"]
    yield f"the graph matcher cuts {u['greedy5']['mean_gain_pct']:.1f}\\%, and the search with alternatives makes the average circuit {-u['search_alt']['mean_gain_pct']:.1f}\\% longer"
    tl = R["physical_search"]["timeloss"]
    yield f"accounts for {tl['unitary']['lattice_share_aggregate_pct']}\\% of the device time of the unitary circuits and {tl['dynamic']['lattice_share_aggregate_pct']}\\% of that of the dynamic ones"
    yield f"the mean cut on the 180 circuits would be {R['time_search']['all']['cut_if_measure'][0]:.1f}\\%"


def claims_steps(R):
    """The paper's first part: our own steps against O3, without anything taken from another compiler."""
    S, c = R["rules_search"], {x["key"]: x for x in R["final_21_circuits"]}
    t, every, w = S["groups"], S["groups"]["all"], R["final_21"]["where_from_seed_0"]
    assert S["seeds"] == [0] and not S["checks"]["not_legal"]
    rows = {r["key"]: r for r in R["rules_search_rows"]}
    cut = {a: {k: 100 * (1 - r[a]["ns"] / r["o3"]["ns"]) for k, r in rows.items()} for a in STEPS}
    n, own, rules = every["circuits"], every["own"]["cut"], every["rules"]["cut"]
    step = lambda g, a, b: f"{g[b]['cut'][0] - g[a]['cut'][0]:.1f}"
    yield f"With only our own rules, search and routing, {n} benchmark circuits take {own[0]:.1f}\\% less time on average"
    yield f"The rules and the search alone shorten the {n} circuits by {cutm(rules)}"
    x = every["rules"]["shorter_same_longer"]
    if sorted(k for k, v in cut["rules"].items() if v < -0.05) == ["dynamic_qiskit_qiskit_random_7_0", "dynamic_qiskit_qiskit_random_7_1"]:
        yield f"{x[0]} circuits get shorter, {x[1]} stay as long as they were, and two get longer, \\texttt{{qiskit\\_random\\_7\\_0}} and \\texttt{{7\\_1}}"
    if x[2] == 0:
        yield f"{x[0]} circuits get shorter, {x[1]} stay as long as they were, and none gets longer"
    m, a, v = every["mapping"]["cut"], every["rules_against_mapping"]["cut"], every["rules_against_mapping"]["shorter_same_longer"]
    yield f"alone saves only {cutm(m)}. Against it the rules and the search make a circuit {cutm(a)} shorter, with {v[0]} circuits shorter, {v[1]} the same and {v[2]} longer"
    yield f"our router in place of SABRE adds {step(every, 'rules', 'router')} points, and the step on the slowest path {step(every, 'router', 'own')}"
    yield f"All our steps together save {cutm(own)}"
    late = lambda g: f"{w[g]['rules'][0] - w[g]['router'][0]:.1f}"
    yield f"the rules and the search alone save {rules[0]:.1f}\\%"
    yield f"save {rules[0]:.1f}\\% of the modeled time of Qiskit's O3 over {n} circuits. Our router and the step on the slowest path raise this to {own[0]:.1f}\\%"
    known = {"blind_veriq_HFVQE_hf_10_2_5", "dynamic_bqcp_bqcp_random_3_2", "dynamic_bqcp_random_dynamic_8", "dynamic_qiskit_qiskit_random_3_3"}
    assert all(k in known or max(d) < 2e-9 for k, _, _, d in S["checks"]["above_1e-9"])
    yield f"{sum(S['checks']['simulated'].values())} small ones among them were simulated"
    yield f"Added to the finished compiler's router instead of to Qiskit's mapping, they bring only {late('suite')} points on the suite and {late('blind')} on the circuits of the blind test"
    d = [k for k in rows if c[k]["set"] == "suite" and c[k]["conditional"]]
    qft = [k for k in d if "dynamic_qft" in k]
    yield f"For the suite's {len(d)} programs with conditionals we cannot claim a gain from our own steps"
    yield f"Of the {st.mean(cut['rules'][k] for k in d):.1f} points, {sum(cut['rules'][k] for k in qft) / len(d):.1f} come from {['none', 'one', 'two', 'three', 'four', 'five'][len(qft)]} dynamic QFTs"
    f = R["rule_families"]["groups"]
    a, dyn, two = f["all"], f["with conditionals"]["families"], "only rearranged + CX removed"
    assert all({x for x, y in g["families"].items() if y["matters"]} == {"rearranged", "CX removed"} for g in f.values())
    yield f"With these two alone the cut is {cutm(a['cut'][two])}, against {cutm(a['cut']['all'])} with every rule and {cutm(a['cut']['none'])} for the same search without any"
    yield f"closes the gap to {a['cut'][two + ' + feed-forward to CX'][0]:.1f}\\%"
    if not any(y["matters"] for n, y in a["families"].items() if n not in ("rearranged", "CX removed")):
        yield f"On one circuit from each of {a['circuits']} program families the same search saves {a['cut']['none'][0]:.1f}\\% without any rule and {a['cut']['all'][0]:.1f}\\% with all of them"
    yield f"Alone they add {a['families']['CX removed']['gains_alone'][0]:.1f} and {a['families']['rearranged']['gains_alone'][0]:.1f} points"
    x, low = dyn["feed-forward to CX"], dyn["feed-forward to CX"]["wide"][0]
    if x["circuits_changed"][0] == 10 and low[0] < low[1]:
        yield f"adds {x['gains_alone'][0]:.1f} points on the {f['with conditionals']['circuits']} programs with conditionals, but through ten circuits"
    o = t["suite, outside the design set"]
    yield f"On the {o['circuits']} suite circuits outside the design set the rules and the search save {cutm(o['rules']['cut'])} and all our steps {cutm(o['own']['cut'])}"
    designed = {x["family"] for x in c.values() if x["group"] == "design"}
    new = [k for k in o_keys(c) if c[k]["family"] not in designed]
    vals = [{k: cut[a][k] for k in new} for a in ("rules", "own")]
    yield f"On the {len(new)} of them from families of which no width was used for the design it is {cutm(by_family(R, vals[0]))} and {cutm(by_family(R, vals[1]))}, with medians of {st.median(vals[0].values()):.1f}\\% and {st.median(vals[1].values()):.1f}\\%"
    s, b = t["suite"], t["blind"]
    yield f"O3 then saves {cutm(s['o3_time']['cut'])} on the suite, where the rules and the search save {cutm(s['rules']['cut'])}, and {cutm(b['o3_time']['cut'])} against {cutm(b['rules']['cut'])} on the circuits of the blind test"
    sl, bl = (g["rules_against_o3_time"]["shorter_same_longer"] for g in (s, b))
    yield f"Ours is shorter on {sl[0] + bl[0]} of these {sum(sl) + sum(bl)} circuits and longer on {sl[2] + bl[2]}"
    cpu = every["cpu"]
    yield f"The rules and the search take {cpu['rules'][0]:.0f}~s of processor time per circuit on average (median {cpu['rules'][1]:.1f}~s), and all our steps {cpu['own'][0]:.0f}~s (median {cpu['own'][1]:.1f}~s)"
    z = every["cz"]
    yield f"{z['rules']:.0f} CZ gates on average with the rules and the search and {z['own']:.0f} with all our steps, against O3's {z['o3']:.0f}"
    F = {}
    for r in R["final_21_rows"]:
        if r["seed"] == 0:
            F[r["key"]] = 100 * (1 - r["final"]["ns"] / r["o3"]["ns"])
    both = lambda keys: (st.mean(cut["own"][k] for k in keys), st.mean(F[k] for k in keys))
    x, y = both([k for k in rows if not c[k]["conditional"]]), both([k for k in rows if c[k]["conditional"]])
    yield f"With the same seed the extensions raise the mean cut from {both(rows)[0]:.1f}\\% to {both(rows)[1]:.1f}\\%"
    yield f"from {x[0]:.1f}\\% to {x[1]:.1f}\\% on circuits without conditionals, where only the rewrites by parities act, and from {y[0]:.1f}\\% to {y[1]:.1f}\\% on programs with conditionals"
    rv = both([k for k in rows if c[k]["set"] == "blind" and c[k]["group"] == "revlib"])
    yield f"RevLib's small reversible circuits ({rv[0]:.1f}\\% to {rv[1]:.1f}\\%)"


def o_keys(circuits):
    return [k for k, x in circuits.items() if x["set"] == "suite" and x["group"] == "outside"]


def claims_final(R):
    """The final comparison: against O3, step by step, and against the other compilers."""
    F, cuts = R["final_21"], final_cuts(R)
    t, a = F["cut_against_o3"], F["against_o3"]["all"]
    c = {x["key"]: x for x in R["final_21_circuits"]}
    everything = t["all"]["final"]["cut"]
    for text in (f"which raises the saving to {everything[0]:.1f}\\%", f"and two methods of other compilers to {everything[0]:.1f}\\%",
                 f"shortens the {t['all']['circuits']} circuits by {cutm(everything)}"):
        yield text
    yield f"The {t['all']['circuits']} circuits, of up to {max(x['qubits_used'] for x in c.values())} qubits"
    timed = [x for x in R["final_21_rows"] if "o3_time" in x]
    capped = [x["key"] for x in timed if x["o3_time"]["runs"] == 300]
    yield f"The limit of 300 applied in {len(capped)} of the {len(timed)} runs, on {len(set(capped))} circuits"
    more = R["cap_check"]
    was, now = ([more["cuts"][g]["o3_with_our_time_against_o3"][i] for g in ("suite", "blind")] for i in (0, 1))
    yield f"{more['extra_runs']:,} more runs, changes its cut on the suite from {was[0]:.2f}\\% to {now[0]:.2f}\\% and on the blind test from {was[1]:.2f}\\% to {now[1]:.2f}\\%"
    if not more["ours_longer_than_it"]:
        yield "and ours is still never longer"
    if a["loss"] == 0:
        yield f"It is shorter than O3 on {a['win']}, equal on {a['tie']} and longer on none"
    if a["loss"] == 1 and [k for k, v in cuts.items() if v < -0.05] == ["dynamic_qiskit_qiskit_random_7_0"]:
        yield f"It is shorter than O3 on {a['win']}, equal on {a['tie']} and longer on one, \\texttt{{qiskit\\_random\\_7\\_0}}"
    if max(F["cut_by_seed"].values()) - min(F["cut_by_seed"].values()) < 0.2 and len(F["seeds"]) == 3:
        yield "The three seeds differ by less than 0.2 points"
    readme(R, "The mean cut over all circuits was 42.6% before and is 42.8% now")
    ghz = [r["final"]["ns"] / 1000 for r in sorted(R["final_21_rows"], key=lambda r: r["seed"]) if r["key"] == "mqt_ghz_dynamic_128"]
    if R["final_21"]["option"]["suite"]["option / final"]["families"] == 4:
        yield f"Its 20 programs with conditionals come from only four, so even the final compiler's cut on them, {cutm(t['suite, with conditionals']['final']['cut'])}, says little"
    yield "from 42.6\\% to 42.8\\%, with the times as written. Nearly all of the gain is on two GHZ programs"
    yield f"its circuits take {ghz[0]:.1f}, {ghz[1]:.1f} and {ghz[2]:.1f}~$\\mu$s"
    outside = [k for k, x in c.items() if x["set"] == "suite" and x["group"] == "outside"]
    designed = {x["family"] for x in c.values() if x["group"] == "design"}
    new = {k: cuts[k] for k in outside if c[k]["family"] not in designed}
    yield f"On the {len(outside)} suite circuits outside the design set the cut is {cutm(t['suite, outside the design set']['final']['cut'])}"
    yield f"{len(new)} come from families of which no width was used for the design; their cut is {cutm(by_family(R, new))}, with a median of {st.median(new.values()):.1f}\\%"
    first = {}
    for x in (x for x in R["blind_test_rows"] if "ours" in x and "o3" in x):
        first.setdefault(x["key"], []).append(100 * (1 - x["ours"]["ns"] / x["o3"]["ns"]))
    blind = by_family(R, {k: st.mean(v) for k, v in first.items()})
    assert abs(blind[0] - R["blind_test"]["cut_against_o3"]["all"]["cut"][0]) < 0.02
    yield f"an earlier version saved {blind[0]:.1f}\\% in a blind test"
    yield f"the cut was {cutm(blind)} on {R['blind_test']['circuits']} circuits; the final version reaches {cutm(t['blind']['final']['cut'])} on them"
    dyn = t["suite, with conditionals"]
    cz = [r["final"]["cz"] - r["o3"]["cz"] for r in R["final_21_rows"]]
    fewer, more = (100 * st.mean(x) for x in ([d < 0 for d in cz], [d > 0 for d in cz]))
    yield f"On average ours has {t['all']['cz']['final']:.0f} CZ gates and O3 {t['all']['cz']['o3']:.0f}, although ours has fewer in {fewer:.0f}\\% of the runs and more in {more:.0f}\\%"
    k = R["copies"]["final"]
    cut = dict(zip(R["copies"]["times_ns"], k["mean_cut_by_time_of_a_copy"], strict=True))
    if k["with_a_copy"] == 4:
        yield (f"of the {k['circuits'] - len(k['not_stored'])} final circuits with the first seed that we could inspect, four copy a bit, and the mean cut with that seed would fall only "
               f"from {cut[600]:.2f}\\% to {cut[2280]:.2f}\\% if a copy took as long as a measurement")
    yield f"on the {dyn['circuits']} of the suite, ours has {dyn['cz']['final']:.0f} CZ gates and O3 {dyn['cz']['o3']:.0f}"
    part = t["all with conditionals"]
    if (part["cz"]["final"] - part["cz"]["o3"]) * part["circuits"] > 0.5 * (t["all"]["cz"]["final"] - t["all"]["cz"]["o3"]) * t["all"]["circuits"]:
        yield "More than half of the difference comes from programs with conditionals"
    huge = {r["key"] for r in R["final_21_rows"] if c[r["key"]]["set"] == "suite" and c[r["key"]]["conditional"] and r["final"]["cz"] > 6000}
    if huge == {"mqt_dynamic_qft_64", "mqt_iqpe_64"}:
        yield "a dynamic QFT and an iterative phase estimation on 64 qubits, come out with more than 6,000 CZ gates"
    s = F["compile_time_seed_0"]["all"]
    yield f"A circuit takes {s['final']['cpu'][0]:.0f}~s of processor time on average (median {s['final']['cpu'][1]:.0f}~s)"
    if 0.28 < 1 - s["no_step"]["cpu"][0] / s["final"]["cpu"][0] < 0.38 and F["compile_s"]["all"]["o3"][0] < 1:
        yield "of which the step on the slowest path takes about a third; O3 takes less than one second"
    if 45 < F["compile_s"]["all"]["final"][0] / F["compile_s"]["all"]["o3"][0] < 55:
        yield "The compiler takes about 50 times as long as O3"
    saved = {}
    for r in R["final_21_rows"]:
        saved.setdefault(r["key"], []).append((r["o3"]["ns"] - r["final"]["ns"]) / 1000)
    if 2 < st.median(st.mean(v) for v in saved.values()) < 9:
        yield "A typical circuit runs a few microseconds shorter"
    o = F["o3_same_compile_time"]
    yield f"it then cuts {cutm(t['suite']['o3_time']['cut'])} on the suite and {cutm(t['blind']['o3_time']['cut'])} on the circuits of the blind test"
    if o["suite"]["loss"] == o["blind"]["loss"] == 0:
        yield "Ours is never longer than it"
    q, l = F["quspect"], F["qlin"]["final"]["together"]
    g, m = q["together"], F["mirage"]
    yield f"On the {g['circuits']} circuits that quspect ran, ours takes {g['ratio']:.3f} times as long. It is shorter on {g['win']}, equal on {g['tie']} and longer on {g['loss']}"
    yield f"On average ours takes {g['ratio']:.3f} times as long as quspect and {l['ratio']:.3f} times as long as qlin"
    yield f"The final circuits take {g['ratio']:.3f} times as long as those of quspect and {l['ratio']:.3f} times as long as those of qlin"
    yield f"the ratio is {q['1 to 8 qubits']['ratio']:.2f} for up to 8 qubits, {q['9 to 16 qubits']['ratio']:.2f} for 9 to 16, and {q['65 to 156 qubits']['ratio']:.2f} above 64"
    yield f"for the {g['circuits']} circuits that quspect ran, by the number of qubits used"
    yield f"It needs fewer CZ gates, {g['cz'][1]:.0f} on average against our {g['cz'][0]:.0f}"
    worst = sorted(g["per_circuit"].items(), key=lambda kv: -kv[1])[:3]
    if [k for k, _ in worst] == ["qasmbench_gcm_13", "blind_revlib_miller_11", "blind_veriq_QCNN_qcnn_4"]:
        x = [f"{100 * v - 100:.0f}\\%" for _, v in worst]
        yield f"on {g['loss']} of the {g['circuits']}, by most on \\texttt{{gcm\\_13}} ({x[0]}), \\texttt{{miller\\_11}} ({x[1]}) and \\texttt{{QCNN\\_qcnn\\_4}} ({x[2]})"
    if m["loss"] == 0:
        yield f"Ours is shorter on {m['win']} of {m['circuits']} circuits and longer on none"
    long, first = {}, R["blind_test"]
    yield f"On {l['circuits']} dynamic circuits ours takes {l['ratio']:.3f} times as long and is longer on {['none', 'one', 'two', 'three', 'four', 'five', 'six'][l['loss']]}"
    d, s = t["all with conditionals"], F["compile_s"]["all with conditionals"]
    yield (f"it raises the mean cut on the {d['circuits']} programs with conditionals from {d['final']['cut'][0]:.1f}\\% to {d['option']['cut'][0]:.1f}\\%, with {d['cz']['option']:.0f} CZ gates "
           f"instead of {d['cz']['final']:.0f}, and takes {s['option'][0]:.0f}~s instead of {s['final'][0]:.0f}~s to compile")


def claims_tests(R):
    """The planned tests, with the runs repeated on the right clock."""
    W, P, K = R["clock_check"]["wide"], R["clock_check"]["parity"]["repeated"], R["clock_check"]["critical"]["repeated"]["groups"]["known (claim 1)"]
    a, lo = W["repeated"]["tool"]["all"], W["repeated"]["tool"]["logic"]
    yield f"was {W['stored']['tool']['all']['ratio']:.3f} as first computed, is {W['same circuits']['tool']['all']['ratio']:.3f} for the same circuits timed correctly, and {a['ratio']:.3f} after the repetition"
    if lo["ci95"][0] < 1 < lo["ci95"][1]:
        yield f"On circuits of 17 or more qubits ours took {less(a['ratio'])} less time (95\\% interval {less(a['ci95'][1])} to {less(a['ci95'][0])}), but on the half that is reversible logic the two were level"
    q, rv, old = P["new / quspect"]["all"], P["new / quspect"]["revlib"], P["old / quspect"]["revlib"]
    yield (f"With the rewrites by parities ours took {less(q['ratio'])} less time on {q['circuits']} new circuits, and was shorter on {rv['win']} of {rv['circuits']} from RevLib, where the version "
           f"before them had lost {old['loss']} of {old['circuits']}")
    yield f"the rewrites by parities save {less(P['new / more']['all']['ratio'])} and the step on the slowest path {less(K['new / more']['ratio'])}, and both claims hold"
    yield f"disabling its steps one at a time on {R['quspect_steps']['circuits']} circuits"
    d = R["feedforward_test_sorted"]
    g, n = d["v21_against_qlin"], d["v21_normal_against_qlin"]
    span = lambda x: f"{x['ratio']:.2f} ({x['ci95'][0]:.2f} to {x['ci95'][1]:.2f})"
    yield f"In the planned test on {g['circuits']} new circuits the ratio is {span(g)}"
    yield f"without it ours is not shown to be shorter, with a ratio of {span(n)}"
    T = R["if_option_test_sorted"]
    x, y, arms = T["claim_1_new_against_v21_same_compile_time"], T["claim_2_new_against_qlin"]["all"], T["arms"]
    yield f"the ratio is {span(x['all'])}, and {span(y)} against qlin"
    yield f"On {x['arithmetic']['circuits']} arithmetic circuits the ratio is {x['arithmetic']['ratio']:.2f}"
    yield f"{arms['new']['cz']:.1f} CZ gates on average instead of {arms['v21']['cz'] + 1e-6:.1f}, against {arms['o3']['cz']:.1f} for O3 and {arms['qlin']['cz']:.1f} for qlin"
    yield f"this holds for {arms['v21']['circuits_not_allowed_seed_0']} of {T['circuits']} outputs, and for {arms['o3']['circuits_not_allowed_seed_0']} of O3's"
    r = R["rules_test"]
    o, k, l = (r[x]["on_against_control"] for x in ("qiskit", "quspect", "qlin"))
    if [r[x]["verdict"] for x in ("qiskit", "quspect", "qlin")] == ["fails", "holds", "not shown"]:
        yield f"after quspect they do: {less(k['ratio'])} less time (95\\% interval {less(k['ci95'][1])} to {less(k['ci95'][0])}), with {k['win']} circuits shorter and {k['loss']} longer"
        yield f"the mean is {less(o['ratio'])} lower, but only {o['win']} of {o['circuits']} circuits are shorter and {o['loss']} are longer"
        yield f"not shown: {less(l['ratio'])} less time, with an interval that includes zero, {l['win']} shorter and {l['loss']} longer"
    ratio_of = lambda rows: math.exp(st.mean(math.log(v["ours_us"] / v["tool_us"]) for v in rows))
    if all(ratio_of(sorted(g["per_circuit"], key=lambda v: v["ours_us"] / v["tool_us"])[5:]) > 0.99 for g in (o, k, l)):
        yield "without the five best circuits every ratio is above 0.99"
    part = {h: [v for v in o["per_circuit"] if v["half"] == h] for h in ("logic", "gates", "patterns")}
    count = lambda rows, x: sum(v["result"] == x for v in rows)
    yield (f"reversible logic (ratio {ratio_of(part['logic']):.2f}, {count(part['logic'], 'win')} circuits shorter and {count(part['logic'], 'loss')} longer), where more routings "
           f"are the better use of the time, and gain on teleportation and long-range gates ({ratio_of(part['gates']):.2f}) and on measurement patterns ({ratio_of(part['patterns']):.2f})")
    chip = {d: [100 * (1 - r["ours"] / r["o3"]) for r in R["follow_up"]["chips"] if r["dev"] == d] for d in ("kingston", "fez", "pittsburgh", "nighthawk")}
    x = [st.mean(v) for v in chip.values()]
    yield f"cut {x[0]:.1f}\\% on Kingston, {x[1]:.1f}\\% on Fez, {x[2]:.1f}\\% on Pittsburgh and {x[3]:.1f}\\% on Nighthawk"
    yield f"for the same {len(chip['fez'])} circuits"


def claims_chip(R):
    """The runs on the chip. The numbers without qubit 79 and IBM's schedule of the random circuits are only in the README."""
    for fragment in ("without the 8 circuits that touched qubit 79 the gain is +0.026 (0.004 to 0.052); with only the first day for those 8 it is +0.020 (-0.001 to 0.043)",
                     "On IBM's own schedule ours are shorter on all 38 circuits that ran: 30% on average without feed-forward, 26% with it",
                     "six circuits with feed-forward, five of O3's and one of ours, lost more than 0.2 against the first day, and all six were placed on qubit 79",
                     ):
        readme(R, fragment)
    yield "Without the eight circuits that touched this qubit the gain is 0.026 (0.004 to 0.052); with only the first day for these eight it is 0.020 ($-$0.001 to 0.043)"
    yield "ours is shorter on all 38 that differ from O3's, by 30\\% on average without feed-forward and 26\\% with it"
    ibm = {}
    for r in R["kingston_run_results"]["rows"]:
        ibm.setdefault(r["key"], {}).setdefault(r["arm"], []).append(r["ibm_us"])
    cuts = [1 - st.mean(v["ours"]) / st.mean(v["o3"]) for v in ibm.values()]
    if min(cuts) > 0 and len(cuts) == 12:
        yield f"On IBM's schedule ours is shorter on all 12, by {100 * st.mean(cuts):.0f}\\% on average"
    more = [c["key"] for c in R["kingston_test_circuits"]["circuits"] if c["cz"]["ours"] > c["cz"]["o3"]]
    if (len(more), *(sum(picked(R, d)[k] > 0 for k in more) for d in ("kingston_run_results", "kingston_run_2_results"))) == (4, 1, 3):
        yield "of the four picked circuits on which ours has more of them, one gained on the first day on the chip and three on the second"


def claims_known(R):
    """The final version on known algorithms on the chip. The numbers without some of the qubits are only in the README."""
    K, info = R["kingston_known_summary"], {c["key"]: c for c in R["kingston_known_circuits"]["circuits"]}
    rows, signed = K["circuits"], lambda v: ("$-$" if v < 0 else "") + f"{abs(v):.3f}"
    gain = lambda part: [r["gain"] for r in part]
    span = lambda x: f"{signed(x[0])} ({signed(x[1])} to {signed(x[2])})"
    for part, g in ((rows, K["claim_1"]), ([r for r in rows if r["kind"] == "feedback"], K["claim_2"]), ([r for r in rows if r["kind"] == "plain"], K["plain"])):
        assert len(part) == g["circuits"] and all(abs(a - b) < 1.5e-3 for a, b in zip(mean_gain(gain(part)), (g["mean_gain"], *g["ci95"])))
    s = K["ibm_schedule"]["final"]
    if s["shorter"] == s["circuits"] == 40:
        yield f"ours is shorter on all 40 and takes {s['ratio']:.2f} times as long ({s['ci95'][0]:.2f} to {s['ci95'][1]:.2f})"
    o3 = st.mean(r["quality_o3"] for r in rows)
    yield f"The mean quality rises from {o3:.3f} to {o3 + K['claim_1']['mean_gain']:.3f}"
    fed = [r for r in rows if r["kind"] == "feedback"]
    none, kept = [r for r in fed if not info[r["key"]]["if_else"]["final"]], [r for r in fed if info[r["key"]]["if_else"]["final"]]
    if min(gain(none)) > 0:
        yield f"On {len(none)} of the {len(fed)} ours has no feed-forward left, because gates replace it, and is better on all {len(none)}; on the other {len(kept)} the mean gain is {span(mean_gain(gain(kept)))}"
    a, b = K["step"]["answers"], K["step"]["ibm_schedule"]
    yield f"The step changed {a['circuits']} of the {len(rows)} circuits and made them {less(b['ratio'])} shorter on IBM's schedule, but the answers did not get better: the mean change is {span((a['mean_gain'], *a['ci95']))}"
    step = sorted((r["step"], r["key"]) for r in rows if r["step"])
    assert "tfim" in step[0][1]
    yield f"One Ising circuit lost {-step[0][0]:.2f}; without it, a choice made after the results were seen, the change is {span(mean_gain([r["step"] for r in rows if r["step"] and r["key"] != step[0][1]]))}"
    more = [r for r in rows if r["cz"]["final"] > r["cz"]["o3"]]
    if min(gain(more)) > 0:
        yield f"ours was better on all {len(more)} known algorithms on which it has more of them"
    readme(R, "and +0.058 (0.019 to 0.097) with feed-forward")
    readme(R, "and +0.055 (0.017 to 0.096) for the 18 with feed-forward")
    yield "holds without its three largest values (0.058, 0.019 to 0.097) and without the passes on a suspicious group of qubits (0.055, 0.017 to 0.096)"
    design = {c["key"] for c in R["final_21_circuits"] if c["group"] == "design"}
    yield f"{['none', 'one', 'two', 'three', 'four'][sum(r['key'] in design for r in rows)]} of them belong to the design set"


def claims_checks(R):
    """Legal outputs and simulations."""
    B = R["fallback_check"]
    if not any("," in v for r in B["programs"].values() for v in r):
        yield f"In the final comparison {len(B['programs'])} programs took this path, and none of the circuits returned for them contains such a replacement"
    rules = R["rules_test"]
    if [rules[x]["verdict"] for x in ("qiskit", "quspect", "qlin")].count("holds") == 1:
        yield "at equal compile time, adding the rules was shown to help in only one of three planned tests"
    F, V = R["final_21"]["checks"], R["final_21_verify"]
    off = V["over_1e-9"]
    zero = {k for k, _, d in off if d[0] < 1e-9 and d[1] > 0.01}
    rest = [max(d) for k, _, d in off if k not in zero]
    if not F["not_legal"] and len({k for k, *_ in off}) == 8 and len(zero) == 3 and max(rest) < 2.6e-5:
        yield f"All {F['outputs']:,} outputs of our compiler"
        yield f"Of {V['outputs']} outputs, {V['simulated']} could be simulated, from $\\ket{{0}}$ and from a random product state, and {V['simulated'] - len(off)} agree with the input to within $10^{{-9}}$. The other {len(off)} belong to eight circuits"
        yield "differ by at most $2.6\\cdot10^{-5}$"
    v, per = R["blind_test_verify"], R["blind_test"]["quspect"]["one_run"]["per_circuit"]
    if not v["not_legal"]:
        yield f"{len(per) - sum(k in per for k in v['not_simulated'])} of quspect's {len(per)} among them"
    w = R["wide_test_verify"]
    if not w["not_legal"] and w["quspect"]["largest"] < 1.2e-5 and len(w["quspect"]["over_1e-9"]) == 1:
        yield f"all {w['quspect']['simulated']} outputs of quspect with at most 22 qubits agree with the input"
    o = R["if_option_verify"]
    done = [x for x in o.values() if isinstance(x, dict) and "simulated" in x]
    if not any(x["above_1e-6"] for x in done):
        yield f"compared {sum(x['simulated'] for x in done)} of the {o['outputs']} outputs of its planned test"
    d = [R[f]["distinct_changed"] for f in ("qcec_benchmarks", "qcec_random", "qcec_large")]
    yield f"Of {sum(x['outputs'] for x in d)} distinct changed outputs"
    yield f"proves {sum(x['qcec_equivalent'] for x in d)} equal and decides no other"
    x = R["random_sim_check"]["all"]
    eq, zero = x["sim"]["equivalent"], x["sim"]["equivalent_on_zero_input"]
    yield f"decides {eq + zero} of the other {x['outputs']}, {zero} of them only for the all-zero input"


def claims_schedule(R):
    """The model's times against IBM's own schedules for the same compiled circuits, and the two orders."""
    runs = {(r["key"], r["arm"], r["seed"]): r for r in R["kingston_run_results"]["rows"]}
    plain = [r for r in runs.values() if r["job"] == "ordinary"]
    off = max(abs(r["ibm_us"] / r["model_us"] - 1) for r in plain)
    yield f"On {len(plain)} compiled circuits it agrees with IBM's own schedule to within {math.ceil(1e4 * off) / 100:.2f}\\%"
    ising = [r for (key, arm, _), r in runs.items() if "tfim" in key and arm == "o3"]
    model, ibm = (st.mean(r[x] for r in ising) for x in ("model_us", "ibm_us"))
    yield f"it gives {model:.1f}~$\\mu$s and IBM's schedule {ibm:.1f}~$\\mu$s"
    I, E = R["ibm_schedules"], R["order_effect"]
    if (I["timing_test"]["verdict"], I["timing_test_2"]["verdict"], *(I[k][c] for k in ("order_check", "clock_test") for c in ("claim_1", "claim_2"))) == ("fails", "holds", *4 * ["fails"]):
        yield f"The first version failed on {I['timing_test']['model']['circuits']} circuits. The corrected one passed on {I['timing_test_2']['model']['circuits']} others"
        yield "passed one of four tests"
    c, w, t = I["order_check"]["changed"], I["order_check"]["model_written"], I["clock_test"]
    error = st.mean(abs(x["predicted_us"][x["chosen"]] / x["ibm_us"][x["chosen"]] - 1) for x in t["table"])       # rounded once
    yield (f"sorting should have shortened {c['pairs']} circuits by {c['cut_predicted']:.0f}\\%, and on IBM's schedule it was {c['cut_on_ibm']:.0f}\\%, "
           f"with {c['shorter_on_ibm']} of the {c['pairs']} shorter")
    yield f"than the model did (mean error {100 * w['mean']:.0f}\\%)"
    yield f"tested it on {t['used']['circuits']} compiled circuits of programs that had never been on the chip"
    yield f"the mean error is {100 * error:.1f}\\%, but only {100 * t['used']['within_5_percent']:.1f}\\% of the circuits are within 5\\%"
    yield f"In time order the mean error is {100 * t['sorted']['mean']:.1f}\\%, with {100 * t['sorted']['within_5_percent']:.0f}\\% of the circuits within 5\\%"
    yield f"the order that the model picks takes {100 * t['worse_than_the_better_order']:.1f}\\% longer on IBM's schedule than the better of the two, where we had allowed 1\\%"
    arms = {}
    for x in t["table"]:
        arms.setdefault(x["key"], {})[x["arm"]] = x
    pairs = [x for x in arms.values() if len(x) == 2]
    gain = {c: [100 * (1 - x["ours"][c]["sorted"] / x["o3"][c]["sorted"]) for x in pairs] for c in ("ibm_us", "predicted_us")}
    yield f"read only IBM's schedule, for {len(pairs)} programs with feed-forward"
    yield (f"In time order ours take {cutm(mean_ci(gain['ibm_us'], [x['ours']['family'] for x in pairs]))} less time there (median {st.median(gain['ibm_us']):.1f}\\%), "
           f"and {sum(g > 0.05 for g in gain['ibm_us'])} of the {len(pairs)} are shorter; our model says {st.mean(gain['predicted_us']):.1f}\\%")
    yield f"On {sum(x['ours']['part'] == 'fresh' for x in pairs)} of the programs ours ran without gates in place of feed-forward"
    chip = E["cut_against_o3_with_ibm_times"]
    yield (f"our cut against O3 on {E['cut_against_o3']['circuits']} circuits with feed-forward is {chip['written'][0]:.1f}\\% as written "
           f"and {chip['time_order'][0]:.1f}\\% in time order")
    sent = [c for c in R["order_check_circuits"]["circuits"] if c["job"] == "expressions"]
    if not I["order_check"]["refused"]:
        more = sum(c["job"] == "expressions" and 2 - c["same"] for c in R["clock_test_circuits"]["circuits"])
        yield f"the chip accepted all {2 * len(sent) + more} such circuits that we sent"


def check(R):
    """Print the claims and table rows that report.tex does not contain; the exit status."""
    tex = (HERE / "report.tex").read_text(encoding="utf-8")
    flat = " ".join(tex.split())
    found, missing = 0, []
    for claim in (*claims(R), *claims_steps(R), *claims_final(R), *claims_tests(R), *claims_chip(R), *claims_known(R), *claims_checks(R), *claims_schedule(R)):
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
