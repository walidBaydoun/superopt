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


def fig_steps(plt, R):
    """The cut of every circuit against O3, sorted for each version of the compiler (first seed; the final one: mean over the seeds)."""
    rows = R["rules_search_rows"]
    cut = {a: [100 * (1 - r[a]["ns"] / r["o3"]["ns"]) for r in rows] for a in ("mapping", "rules", "own")}
    cut["final"] = list(final_cuts(R).values())
    assert len({len(v) for v in cut.values()}) == 1
    fig, ax = plt.subplots(figsize=(3.45, 2.25), layout="constrained")
    for a, name, color, dash, lw in (("final", "final compiler", GREEN, "-", 1.3), ("own", "rules, search, own steps", ORANGE, (0, (5, 1.5)), 1.3),
                                     ("rules", "rules and search", BLUE, "-", 2.2), ("mapping", "no rules, best mapping", GREY, (0, (1.5, 1.2)), 1.3)):
        y = sorted(cut[a], reverse=True)
        ax.plot([100 * (i + 0.5) / len(y) for i in range(len(y))], y, color=color, ls=dash, lw=lw, label=name)
    ax.set_xlim(0, 100)
    ax.set_ylim(-3, 103)
    ax.grid(axis="y", color="#E4E4E4", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", handlelength=2.6, borderaxespad=0.1)
    ax.set_xlabel("share of the 615 circuits (%), largest cut first")
    ax.set_ylabel("duration cut against O3 (%)")
    save(fig, "23_cut_by_step")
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
          ("Suite", "suite"), ("\\quad outside the design set", "suite, outside the design set"), ("Blind-test circuits", "blind"), ("Wide test", "wide"),
          ("Parity test, no conditionals", "parity, without conditionals"), ("Three dynamic sets", "three dynamic sets"))


def table_core(R):
    """The paper's first result: the search without rules and with them."""
    t = R["rules_search"]["groups"]
    return ["\\midrule" if r is None else f"{r[0]} & {t[r[1]]['circuits']} & {pm(t[r[1]]['mapping']['cut'])} & {pm(t[r[1]]['rules']['cut'])} & {t[r[1]]['cz']['o3']:,.0f} & {t[r[1]]['cz']['rules']:,.0f}\\\\" for r in GROUPS]


def final_group(R, name):
    """The final version's cut against O3 and the CZ counts on one group of circuits."""
    t = R["final_21"]["cut_against_o3"]
    if name != "three dynamic sets":
        return t[name]
    sets = ("dynamic test", "conditionals test", "option test")
    keys = {c["key"] for c in R["final_21_circuits"] if c["set"] in ("dynamic", "conditionals", "if_option")}
    mine = {c: v for c, v in final_cuts(R).items() if c in keys}
    assert len(mine) == sum(t[x]["circuits"] for x in sets)
    cz = {a: sum(t[x]["cz"][a] * t[x]["circuits"] for x in sets) / len(mine) for a in ("o3", "final")}
    return {"circuits": len(mine), "final": {"cut": by_family(R, mine)}, "cz": cz}


def table_steps(R):
    """The steps added to the rules and the search, one at a time, up to the final version."""
    t, out = R["rules_search"]["groups"], []
    for r in GROUPS:
        if r is None:
            out.append("\\midrule")
            continue
        g, f = t[r[1]], final_group(R, r[1])
        assert g["circuits"] == f["circuits"]
        out.append(f"{r[0]} & {g['circuits']} & " + " & ".join(pm(g[x]["cut"]) for x in STEPS[1:]) + f" & {pm(f['final']['cut'])} & {f['cz']['o3']:,.0f} & {f['cz']['final']:,.0f}\\\\")
    d = R["final_21"]["cut_against_o3"]["all with conditionals"]
    own = " & ".join(pm(t["all with conditionals"][x]["cut"]) for x in STEPS[1:])
    return [*out, "\\midrule", f"All with conditionals & {d['circuits']} & {own} & {pm(d['final']['cut'])} & {d['cz']['o3']:,.0f} & {d['cz']['final']:,.0f}\\\\",
            f"\\quad with the option & {d['circuits']} & & & & {pm(d['option']['cut'])} & {d['cz']['o3']:,.0f} & {d['cz']['option']:,.0f}\\\\"]


def table_tools(R):
    F = R["final_21"]
    rows = [("quspect", F["quspect"]["together"]), ("MIRAGE", F["mirage"]), ("qlin", F["qlin"]["final"]["together"]), ("qlin, with the option", F["qlin"]["option"]["together"])]
    return [f"{name} & {g['circuits']} & {pm(g['tool_cut'])} & {pm(g['ours_cut'])} & {interval(g)} & {counts(g)}\\\\" for name, g in rows]


def readme(R, fragment):
    """A number that is only in the README, because its raw data are not published."""
    if fragment not in R["README"]:
        raise SystemExit(f"README.md: not found: {fragment}")


def table_planned(R):
    C, T = R["clock_check"], R["if_option_test_sorted"]
    crit = C["critical"]["repeated"]["groups"]
    assert C["wide"]["repeated"]["verdict"] == "holds" and all(C["parity"]["repeated"]["verdict"].values()) and set(C["critical"]["repeated"]["verdict"].values()) == {"holds"}
    option, against = T["claim_1_new_against_v21_same_compile_time"]["all"], T["claim_2_new_against_qlin"]["all"]
    assert option["verdict"] == "clearly better" and against["verdict"] == "holds"
    dynamic = R["feedforward_test_sorted"]["v21_against_qlin"]
    assert dynamic["verdict"] == "holds"
    rules = [(f"Rules / no rules$^{{*}}$, after {name}", R["rules_test"][k]["on_against_control"], R["rules_test"][k]["verdict"]) for k, name in (("qiskit", "O3"), ("quspect", "quspect"), ("qlin", "qlin"))]
    rows = [("Ours / quspect, 17+ qubits", C["wide"]["repeated"]["tool"]["all"], "holds"), ("Ours / qlin, dynamic$^{a}$", dynamic, "holds"), *rules,
            ("Parities / none$^{*}$", C["parity"]["repeated"]["new / more"]["all"], "holds"), ("With parities / quspect", C["parity"]["repeated"]["new / quspect"]["all"], "holds"),
            ("Slowest path / none$^{*}$", crit["known (claim 1)"]["new / more"], "holds"),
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


TABLES = {"core": table_core, "steps": table_steps, "planned": table_planned, "tools": table_tools, "chip": table_chip}
RESULTS = ("copies", "cap_check", "rule_families", "rules_search", "rules_search_rows", "final_21", "final_21_rows", "final_21_circuits",
           "final_21_verify", "clock_check", "feedforward_test_sorted", "if_option_test_sorted", "rules_test", "blind_test", "coverage_clifford_t",
           "coverage_clifford_t_4q", "census_clifford_t", "census_search", "five_ops_rules_clifford_t", "five_ops_rules_clifford_t_4q",
           "alternatives", "kingston_test_circuits", "kingston_run_results", "kingston_run_2_results", "kingston_random_summary", "fallback_check",
           "kingston_known_summary", "ibm_schedules", "order_effect", "blind_test_rows")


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
        plt.close(fig_steps(plt, R))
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
    yield f"{r5['new_rules']['entries']:,} minimal rules of five operations"
    yield f"({r5['certificates']['proved'] + r53['certificates']['proved']:,} proofs, summed over both)"
    a = R["alternatives"]
    yield f"Of {a['canonical_left_sides']:,} canonical pieces, {a['left_sides_with_alternatives']:,} have such alternatives, {a['alternatives']:,} in all"
    yield f"({v4['certificates']['proved'] + t3['certificates']['proved']:,} proofs, summed over three and four qubits)"
    census = next(r for r in R["census_clifford_t"]["summary"] if (r["population"], r["size"], r["kind"]) == ("all", "any", "any"))
    pure = next(r for r in R["census_clifford_t"]["summary"] if (r["population"], r["size"], r["kind"]) == ("all", "any", "pure"))
    yield f"misses {census['miss_rate_pct']:.1f}\\% of these circuits, and {pure['miss_rate_pct']:.1f}\\% of those on which the rule only removes expensive operations"
    g = R["census_search"]["spaces"]["4"]["rows"]["L=1..4"]["search_model"]
    yield f"by {g['greedy5']['mean_gain_pct']:.2f}\\%, but it makes {g['greedy5']['shorter_same_longer_pct'][2]:.2f}\\% of the circuits longer"
    if g["search_alt"]["shorter_same_longer_pct"][2] == 0:
        yield f"The search with alternatives cuts {g['search_alt']['mean_gain_pct']:.2f}\\% and makes none longer"


def claims_steps(R):
    """The paper's first part: our own steps against O3, without anything taken from another compiler."""
    S, c = R["rules_search"], {x["key"]: x for x in R["final_21_circuits"]}
    t, every, w = S["groups"], S["groups"]["all"], R["final_21"]["where_from_seed_0"]
    assert S["seeds"] == [0] and not S["checks"]["not_legal"]
    rows = {r["key"]: r for r in R["rules_search_rows"]}
    cut = {a: {k: 100 * (1 - r[a]["ns"] / r["o3"]["ns"]) for k, r in rows.items()} for a in STEPS}
    n, own, rules = every["circuits"], every["own"]["cut"], every["rules"]["cut"]
    step = lambda g, a, b: f"{g[b]['cut'][0] - g[a]['cut'][0]:.1f}"
    final = R["final_21"]["cut_against_o3"]["all"]["final"]["cut"][0]
    yield f"On {n} benchmark circuits the rules and the search alone save {rules[0]:.1f}\\%"
    yield f"raise the saving to {own[0]:.1f}\\%, and two methods adopted from other compilers to {final:.1f}\\%"
    yield f"The rules and the search alone shorten the {n} circuits by {cutm(rules)}"
    x = every["rules"]["shorter_same_longer"]
    if x[2] == 0:
        yield f"{x[0]} circuits get shorter, {x[1]} stay as long as they were, and none gets longer"
    m, a, v = every["mapping"]["cut"], every["rules_against_mapping"]["cut"], every["rules_against_mapping"]["shorter_same_longer"]
    yield f"alone saves only {cutm(m)}. Against it the rules and the search make a circuit {cutm(a)} shorter, with {v[0]} circuits shorter, {v[1]} the same and {v[2]} longer"
    yield f"Our router adds {step(every, 'rules', 'router')} points and the step on the slowest path {step(every, 'router', 'own')}"
    yield f"so that our own steps save {cutm(own)}"
    late = lambda g: f"{w[g]['rules'][0] - w[g]['router'][0]:.1f}"
    yield f"save {rules[0]:.1f}\\% of the modeled time of Qiskit's O3 over {n} circuits, against {m[0]:.1f}\\% for picking the best of 100 mappings"
    yield f"with our router and the step on the slowest path the saving is {own[0]:.1f}\\%, and with two methods of other compilers {final:.1f}\\%"
    yield f"added last, to the finished compiler, the rules bring only {late('suite')} points on the suite and {late('blind')} on the circuits of the blind test"
    d = [k for k in rows if c[k]["set"] == "suite" and c[k]["conditional"]]
    qft = [k for k in d if "dynamic_qft" in k]
    yield f"For the suite's {len(d)} programs with conditionals we cannot claim a gain, {cutm(t['suite, with conditionals']['rules']['cut'])}"
    if len(qft) == 5 and 0.45 < sum(cut["rules"][k] for k in qft) / sum(cut["rules"][k] for k in d) < 0.55:
        yield "half of it is from five dynamic QFTs"
    f = R["rule_families"]["groups"]
    a, dyn, two = f["all"], f["with conditionals"]["families"], "only rearranged + CX removed"
    assert all({x for x, y in g["families"].items() if y["matters"]} == {"rearranged", "CX removed"} for g in f.values())
    yield f"With these two alone the cut is {cutm(a['cut'][two])}, against {cutm(a['cut']['all'])} with every rule and {cutm(a['cut']['none'])} for the same search without any"
    if not any(y["matters"] for n, y in a["families"].items() if n not in ("rearranged", "CX removed")):
        yield f"On one circuit from each of {a['circuits']} program families the same search saves {a['cut']['none'][0]:.1f}\\% without any rule and {a['cut']['all'][0]:.1f}\\% with all of them"
    x, low = dyn["feed-forward to CX"], dyn["feed-forward to CX"]["wide"][0]
    if x["circuits_changed"][0] == 10 and low[0] < low[1]:
        yield f"adds {x['gains_alone'][0]:.1f} points on the {f['with conditionals']['circuits']} programs with conditionals, but through ten circuits"
    o = t["suite, outside the design set"]
    yield f"On the {o['circuits']} suite circuits outside the design set the cut is {cutm(o['rules']['cut'])}"
    designed = {x["family"] for x in c.values() if x["group"] == "design"}
    new = [k for k in o_keys(c) if c[k]["family"] not in designed]
    vals = {k: cut["rules"][k] for k in new}
    yield f"On the {len(new)} of them from families of which no width was used for the design it is {cutm(by_family(R, vals))}, with a median of {st.median(vals.values()):.1f}\\%"
    s, b = t["suite"], t["blind"]
    yield f"O3 then saves {cutm(s['o3_time']['cut'])} on the suite, where the rules and the search save {cutm(s['rules']['cut'])}, and {cutm(b['o3_time']['cut'])} against {cutm(b['rules']['cut'])} on the circuits of the blind test"
    sl, bl = (g["rules_against_o3_time"]["shorter_same_longer"] for g in (s, b))
    yield f"Ours is shorter on {sl[0] + bl[0]} of these {sum(sl) + sum(bl)} circuits and longer on {sl[2] + bl[2]}"
    cpu = every["cpu"]
    yield f"The rules and the search take {cpu['rules'][0]:.0f}~s of processor time per circuit on average (median {cpu['rules'][1]:.1f}~s), where O3 needs less than one second"
    z = every["cz"]
    if abs(z["rules"] / z["o3"] - 1) < 0.02:
        yield "The number of CZ gates hardly changes"
    F = {}
    for r in R["final_21_rows"]:
        if r["seed"] == 0:
            F[r["key"]] = 100 * (1 - r["final"]["ns"] / r["o3"]["ns"])
    both = lambda keys: (st.mean(cut["own"][k] for k in keys), st.mean(F[k] for k in keys))
    x, y = both([k for k in rows if not c[k]["conditional"]]), both([k for k in rows if c[k]["conditional"]])
    yield f"where the cut rises from {y[0]:.1f}\\% to {y[1]:.1f}\\% with the same seed, and less on the others, from {x[0]:.1f}\\% to {x[1]:.1f}\\%"


def o_keys(circuits):
    return [k for k, x in circuits.items() if x["set"] == "suite" and x["group"] == "outside"]


def claims_final(R):
    """The final comparison: against O3, step by step, and against the other compilers."""
    F, cuts = R["final_21"], final_cuts(R)
    t, a = F["cut_against_o3"], F["against_o3"]["all"]
    c = {x["key"]: x for x in R["final_21_circuits"]}
    everything = t["all"]["final"]["cut"]
    yield f"shortens the {t['all']['circuits']} circuits by {cutm(everything)}"
    yield f"against the {everything[0]:.1f}\\% of the final compiler"
    yield f"The {t['all']['circuits']} circuits, of up to {max(x['qubits_used'] for x in c.values())} qubits"
    timed = [x for x in R["final_21_rows"] if "o3_time" in x]
    capped = [x["key"] for x in timed if x["o3_time"]["runs"] == 300]
    yield f"the limit of 300 runs, which applied in {len(capped)} of {len(timed)} cases"
    more = R["cap_check"]
    was, now = ([more["cuts"][g]["o3_with_our_time_against_o3"][i] for g in ("suite", "blind")] for i in (0, 1))
    if max(abs(x - y) for x, y in zip(was, now)) < 0.1 and not more["ours_longer_than_it"]:
        yield "changes these cuts by less than 0.1 points"
    if a["loss"] == 0:
        yield f"It is shorter than O3 on {a['win']}, equal on {a['tie']} and longer on none"
    readme(R, "The mean cut over all circuits was 42.6% before and is 42.8% now")
    yield "raised the mean cut over all circuits by 0.2 points, nearly all of it on two GHZ programs of the design set"
    outside = [k for k, x in c.items() if x["set"] == "suite" and x["group"] == "outside"]
    designed = {x["family"] for x in c.values() if x["group"] == "design"}
    new = {k: cuts[k] for k in outside if c[k]["family"] not in designed}
    yield f"On the {len(new)} suite circuits from unseen families the cut is {cutm(by_family(R, new))}, with a median of {st.median(new.values()):.1f}\\%"
    first = {}
    for x in (x for x in R["blind_test_rows"] if "ours" in x and "o3" in x):
        first.setdefault(x["key"], []).append(100 * (1 - x["ours"]["ns"] / x["o3"]["ns"]))
    blind = by_family(R, {k: st.mean(v) for k, v in first.items()})
    assert abs(blind[0] - R["blind_test"]["cut_against_o3"]["all"]["cut"][0]) < 0.02
    yield f"an earlier version saved {blind[0]:.1f}\\% in a blind test"
    yield f"the cut was {cutm(blind)}"
    dyn = t["suite, with conditionals"]
    cz = [r["final"]["cz"] - r["o3"]["cz"] for r in R["final_21_rows"]]
    fewer, more = (100 * st.mean(x) for x in ([d < 0 for d in cz], [d > 0 for d in cz]))
    yield f"On average ours has {t['all']['cz']['final']:.0f} CZ gates and O3 {t['all']['cz']['o3']:.0f}, although ours has fewer in {fewer:.0f}\\% of the runs and more in {more:.0f}\\%"
    k = R["copies"]["final"]
    cut = dict(zip(R["copies"]["times_ns"], k["mean_cut_by_time_of_a_copy"], strict=True))
    if k["with_a_copy"] == 4:
        assert abs(cut[600] - cut[2280]) < 0.05
        yield "only four of the final circuits that we could inspect contain one"
    yield f"on the {dyn['circuits']} of the suite, ours has {dyn['cz']['final']:.0f} CZ gates and O3 {dyn['cz']['o3']:.0f}"
    part = t["all with conditionals"]
    if (part["cz"]["final"] - part["cz"]["o3"]) * part["circuits"] > 0.5 * (t["all"]["cz"]["final"] - t["all"]["cz"]["o3"]) * t["all"]["circuits"]:
        yield "More than half of the difference comes from programs with conditionals"
    huge = {r["key"] for r in R["final_21_rows"] if c[r["key"]]["set"] == "suite" and c[r["key"]]["conditional"] and r["final"]["cz"] > 6000}
    if huge == {"mqt_dynamic_qft_64", "mqt_iqpe_64"}:
        yield "two programs on 64 qubits come out with more than 6,000"
    s = F["compile_time_seed_0"]["all"]
    yield f"A circuit takes {s['final']['cpu'][0]:.0f}~s of processor time on average (median {s['final']['cpu'][1]:.0f}~s)"
    o = F["o3_same_compile_time"]
    yield f"With the same time O3 cuts {cutm(t['suite']['o3_time']['cut'])} on the suite and {cutm(t['blind']['o3_time']['cut'])} on the circuits of the blind test"
    if o["suite"]["loss"] == o["blind"]["loss"] == 0:
        yield "and ours is never longer than it"
    q, l = F["quspect"], F["qlin"]["final"]["together"]
    g = q["together"]
    yield f"On the {g['circuits']} circuits that quspect ran, ours takes {g['ratio']:.3f} times as long"
    yield f"the ratio is {q['1 to 8 qubits']['ratio']:.2f} for up to 8 qubits, {q['9 to 16 qubits']['ratio']:.2f} for 9 to 16, and {q['65 to 156 qubits']['ratio']:.2f} above 64"
    yield f"quspect needs fewer CZ gates, {g['cz'][1]:.0f} on average against our {g['cz'][0]:.0f}"
    yield f"On {l['circuits']} dynamic circuits ours takes {l['ratio']:.3f} times as long and is longer on {['none', 'one', 'two', 'three', 'four', 'five', 'six'][l['loss']]}"


def claims_tests(R):
    """The planned tests, with the runs repeated on the right clock."""
    W, P, K = R["clock_check"]["wide"], R["clock_check"]["parity"]["repeated"], R["clock_check"]["critical"]["repeated"]["groups"]["known (claim 1)"]
    yield f"is from a ratio of {W['stored']['tool']['all']['ratio']:.3f} to {W['repeated']['tool']['all']['ratio']:.3f}"
    rv, old = P["new / quspect"]["revlib"], P["old / quspect"]["revlib"]
    yield f"ours had lost {old['loss']} of {old['circuits']} RevLib circuits, and with them it is shorter on {rv['win']} of {rv['circuits']}"
    yield f"the rewrites by parities save {less(P['new / more']['all']['ratio'])}, the step on the slowest path {less(K['new / more']['ratio'])}"
    n = R["feedforward_test_sorted"]["v21_normal_against_qlin"]
    span = lambda x: f"{x['ratio']:.2f} ({x['ci95'][0]:.2f} to {x['ci95'][1]:.2f})"
    yield f"without them ours is not shown to be shorter in the planned test, with a ratio of {span(n)}"
    T = R["if_option_test_sorted"]
    x = T["claim_1_new_against_v21_same_compile_time"]
    assert x["arithmetic"]["ratio"] < 0.6
    yield f"and the option {100 * (1 - x['all']['ratio']):.0f}\\% on its {T['circuits']} circuits, most of it on arithmetic"
    r = R["rules_test"]
    o, k, l = (r[x]["on_against_control"] for x in ("qiskit", "quspect", "qlin"))
    if [r[x]["verdict"] for x in ("qiskit", "quspect", "qlin")] == ["fails", "holds", "not shown"]:
        yield f"After quspect the rules take {less(k['ratio'])} off the time"
        yield f"the mean is {less(o['ratio'])} lower, but only {o['win']} of {o['circuits']} circuits are shorter and {o['loss']} are longer"
    ratio_of = lambda rows: math.exp(st.mean(math.log(v["ours_us"] / v["tool_us"]) for v in rows))
    if all(ratio_of(sorted(g["per_circuit"], key=lambda v: v["ours_us"] / v["tool_us"])[5:]) > 0.99 for g in (o, k, l)):
        yield "without the five best circuits every ratio is above 0.99"
    part = {h: [v for v in o["per_circuit"] if v["half"] == h] for h in ("logic",)}
    count = lambda rows, x: sum(v["result"] == x for v in rows)
    if count(part["logic"], "loss") > 0.5 * o["loss"] and ratio_of(part["logic"]) > 1:
        yield "are longer, mostly reversible logic, where more routings are the better use of the time"


def claims_chip(R):
    """The runs on the chip. The numbers without qubit 79 are only in the README."""
    readme(R, "without the 8 circuits that touched qubit 79 the gain is +0.026 (0.004 to 0.052); with only the first day for those 8 it is +0.020 (-0.001 to 0.043)")
    yield "without the eight circuits that touched it the gain is 0.026 (0.004 to 0.052), and with only the first day for these eight it is 0.020 ($-$0.001 to 0.043)"


def claims_known(R):
    """The final version on known algorithms on the chip."""
    K = R["kingston_known_summary"]
    rows = K["circuits"]
    gain = lambda part: [r["gain"] for r in part]
    for part, g in ((rows, K["claim_1"]), ([r for r in rows if r["kind"] == "feedback"], K["claim_2"]), ([r for r in rows if r["kind"] == "plain"], K["plain"])):
        assert len(part) == g["circuits"] and all(abs(a - b) < 1.5e-3 for a, b in zip(mean_gain(gain(part)), (g["mean_gain"], *g["ci95"])))
    s = K["ibm_schedule"]["final"]
    if s["shorter"] == s["circuits"] == 40:
        yield f"There ours is shorter on all 40 and takes {s['ratio']:.2f} times as long ({s['ci95'][0]:.2f} to {s['ci95'][1]:.2f})"
    o3 = st.mean(r["quality_o3"] for r in rows)
    yield f"The mean quality rises from {o3:.3f} to {o3 + K['claim_1']['mean_gain']:.3f}"
    a, b = K["step"]["answers"], K["step"]["ibm_schedule"]
    if a["ci95"][0] < 0 < a["ci95"][1]:
        yield f"The step on the slowest path made {a['circuits']} of the known algorithms {less(b['ratio'])} shorter on IBM's schedule, but their answers did not get better"
    yield f"gave better answers than O3 on {K['claim_1']['better']} of {len(rows)} small known algorithms"
    design = {c["key"] for c in R["final_21_circuits"] if c["group"] == "design"}
    yield f"{['none', 'one', 'two', 'three', 'four'][sum(r['key'] in design for r in rows)]} of them belong to the design set"


def claims_checks(R):
    """Legal outputs and simulations."""
    B = R["fallback_check"]
    if not any("," in v for r in B["programs"].values() for v in r):
        yield "none of the circuits that it returned in the final comparison contains such a replacement"
    rules = R["rules_test"]
    if [rules[x]["verdict"] for x in ("qiskit", "quspect", "qlin")].count("holds") == 1:
        yield "At equal compile time, adding the rules was shown to help in only one of three planned tests"
        yield "At equal compile time the rules were shown to help in one of three planned tests"
    F, V = R["final_21"]["checks"], R["final_21_verify"]
    off = V["over_1e-9"]
    zero = {k for k, _, d in off if d[0] < 1e-9 and d[1] > 0.01}
    rest = [max(d) for k, _, d in off if k not in zero]
    if not F["not_legal"] and len({k for k, *_ in off}) == 8 and len(zero) == 3 and max(rest) < 2.6e-5:
        yield f"All {F['outputs']:,} outputs of the final comparison"
        yield f"Of {V['outputs']} outputs on up to 22 qubits, {V['simulated']} could be simulated, and {V['simulated'] - len(off)} agree with the input to within $10^{{-9}}$ from $\\ket{{0}}$ and from a random product state. The other {len(off)} belong to eight circuits"
        yield "differ by at most $2.6\\cdot10^{-5}$"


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
    c, t = I["order_check"]["changed"], I["clock_test"]
    error = st.mean(abs(x["predicted_us"][x["chosen"]] / x["ibm_us"][x["chosen"]] - 1) for x in t["table"])       # rounded once
    yield (f"sorting should have shortened {c['pairs']} circuits by {c['cut_predicted']:.0f}\\%, and on IBM's schedule it was {c['cut_on_ibm']:.0f}\\%, "
           f"with {c['shorter_on_ibm']} of the {c['pairs']} shorter")
    yield f"tested it on {t['used']['circuits']} compiled circuits of programs that had never been on the chip"
    yield f"the mean error is {100 * error:.1f}\\%, but only {100 * t['used']['within_5_percent']:.1f}\\% of the circuits are within 5\\%"
    yield f"In time order the mean error is {100 * t['sorted']['mean']:.1f}\\%, with {100 * t['sorted']['within_5_percent']:.0f}\\% of the circuits within 5\\%"
    yield f"the order that the model picks takes {100 * t['worse_than_the_better_order']:.1f}\\% longer on IBM's schedule than the better of the two, where we had allowed 1\\%"
    arms = {}
    for x in t["table"]:
        arms.setdefault(x["key"], {})[x["arm"]] = x
    pairs = [x for x in arms.values() if len(x) == 2]
    gain = {c: [100 * (1 - x["ours"][c]["sorted"] / x["o3"][c]["sorted"]) for x in pairs] for c in ("ibm_us", "predicted_us")}
    yield f"also gives IBM's schedule for {len(pairs)} new programs with feed-forward"
    yield (f"In time order ours take {cutm(mean_ci(gain['ibm_us'], [x['ours']['family'] for x in pairs]))} less time there (median {st.median(gain['ibm_us']):.1f}\\%), "
           f"and {sum(g > 0.05 for g in gain['ibm_us'])} of the {len(pairs)} are shorter; our model says {st.mean(gain['predicted_us']):.1f}\\%")
    yield f"On {sum(x['ours']['part'] == 'fresh' for x in pairs)} of the programs ours ran without gates in place of feed-forward"
    chip = E["cut_against_o3_with_ibm_times"]
    yield (f"our cut against O3 on {E['cut_against_o3']['circuits']} circuits with feed-forward is {chip['written'][0]:.1f}\\% as written "
           f"and {chip['time_order'][0]:.1f}\\% in time order")


STATEMENTS = 90       # a claim behind an `if` is silently absent once its condition fails, so the number is checked too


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
    if found + len([m for m in missing if not m.startswith("table ")]) != STATEMENTS:
        missing.append(f"{found} statements found, {STATEMENTS} expected: a condition in front of a claim no longer holds")
    print(f"{found} statements and {len(TABLES)} tables checked, {len(missing)} problems")
    for claim in missing:
        print("  PROBLEM:", claim)
    return 1 if missing else 0


if __name__ == "__main__":
    main()
