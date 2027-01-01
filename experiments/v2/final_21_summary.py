"""Summary of final_21.py: results/final_21.json and results/final_21_rows.jsonl.gz (README Section 16.25). The measures are those fixed in final_21.py.

Only seeds that are complete count: every circuit of the list has a row, or a row that says why there is none.

  python experiments/v2/final_21.py --part summary
"""
import gzip
import json
import math
import os
import statistics as st

import final_21 as T  # first: sets the paths
import final_compare  # noqa: F401
import physical_search as P
import wide_test as W
from family_interval import mean_ci

SAME = 5e-4                                                          # nearer than this counts as the same time
WIDTHS = ((1, 8), (9, 16), (17, 32), (33, 64), (65, 156))


def measured():
    """The rows of the test; the raw file, where there is one, is saved as the committed one first."""
    f = T.files()
    if os.path.exists(f["raw"]):
        rows = T.rows_so_far(f["raw"])
        if os.path.exists(f["raw_qlin"]):
            for at, r in T.rows_so_far(f["raw_qlin"]).items():
                if at in rows and "error" not in rows[at]:
                    rows[at]["qlin"] = r["qlin"]
        for at, r in T.rows_so_far(f["raw_without"]).items():        # candidates without a proof: see final_21.py
            if at in rows and "error" not in r:
                for a in ("final", "normal", "option"):
                    if a in r:
                        rows[at][a]["without"] = r[a]
        for at, r in T.rows_so_far(f["raw_clock"]).items():          # outputs that had a conditional which the program does not have: see final_21.py
            if at in rows and "error" not in r:
                r["final"]["without"] = r["no_step"]["ns"]
                if at[1] > 0:                                        # no_step is an arm of seed 0 only
                    del r["no_step"]
                rows[at] |= {a: x for a, x in r.items() if isinstance(x, dict)}
        for at, r in T.rows_so_far(f["raw_schedule"]).items():       # conditionals that level 3 makes too: every arm by IBM's schedule
            if at in rows and "error" not in r:
                rows[at] = r
        for at, r in T.rows_so_far(f["raw_proof"]).items():          # arms that had dropped a candidate, with the extended proof: see final_21.py
            if at in rows and "error" not in r:
                rows[at] |= r
        with open(f["rows"], "wb") as out, gzip.GzipFile("", "wb", fileobj=out, mtime=0) as fh:
            fh.write("".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)).encode())
    with gzip.open(f["rows"], "rt") as fh:
        rows = {(r["key"], r["seed"]): r for r in map(json.loads, fh)}
    again = {at: r for at, r in T.rows_so_far(f["raw_order"]).items() if at in rows and "error" not in r}      # every compiler's circuits in the quicker order: see final_21.py
    if again:
        rows |= again
        with open(f["rows"], "wb") as out, gzip.GzipFile("", "wb", fileobj=out, mtime=0) as fh:
            fh.write("".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)).encode())
    return [rows[k] for k in sorted(rows)]


def stored():
    """{arm: {key: {seed: ns}}} of earlier runs: quspect, MIRAGE, version 2.0 as in the report ("report"), and 2.0 by the model of IBM's schedule ("report_ibm")."""
    def rows(name):
        with gzip.open(os.path.join(P.RESULTS, name + "_test_rows.jsonl.gz" if name != "final_compare" else "final_compare_rows.jsonl.gz"), "rt") as fh:
            return [r for r in map(json.loads, fh) if "error" not in r]
    got = {a: {} for a in ("quspect", "quspect_cz", "mirage", "report", "report_ibm", "o3")}

    def put(arm, r, value):
        got[arm].setdefault(r["key"], {})[r["seed"]] = value
    for name in ("final_compare", "blind", "wide", "dynamic"):
        for r in rows(name):
            if r.get("part") == "mirage":
                put("mirage", r, r["ns"])
                continue
            if r.get("tool_name") == "quspect" and "tool" in r:
                put("quspect", r, r["tool"]["ns"]), put("quspect_cz", r, r["tool"]["cz"])
            put("o3", r, r["o3"]["ns"])
            if "ours_gates" not in r:                                # with a conditional the old times are by the old clock
                put("report", r, r["ours"]["ns"])
    for r in rows("parity"):
        if r["arm"] == "quspect":
            put("quspect", r, r["ns"]), put("quspect_cz", r, r["cz"])
        elif r["arm"] == "old":
            put("report", r, r["ns"]), put("o3", r, r["o3"])
    for r in rows("feedforward"):
        put("report_ibm", r, r["v20"]["ibm"])
    return got


class Data:
    def __init__(self):
        rows = measured()
        self.info = {c["key"]: c for c in T.listed()}
        have = {(r["key"], r["seed"]) for r in rows if r.get("error") != "crashed"}
        self.seeds = [s for s in range(T.SEEDS) if all((k, s) in have for k in self.info)]
        self.rows = [r for r in rows if r["seed"] in self.seeds and "error" not in r]
        self.errors = [[r["key"], r["seed"], r["error"]] for r in rows if "error" in r]
        self.partial = len(rows) - len(self.rows) - len(self.errors)
        self.ns, self.cz, self.s, self.cpu = {}, {}, {}, {}
        for r in self.rows:
            for arm, x in r.items():
                if not isinstance(x, dict):
                    continue
                for name, field in ((self.ns, "ns"), (self.cz, "cz"), (self.s, "s"), (self.cpu, "cpu")):
                    if field in x:
                        name.setdefault(arm, {}).setdefault(r["key"], {})[r["seed"]] = x[field]
                if "without" in x:
                    self.ns.setdefault(arm + "_without", {}).setdefault(r["key"], {})[r["seed"]] = x["without"]
        self.ns |= {"old_" + a: v for a, v in stored().items()}

    def keys(self, where=None, **want):
        """Circuits of the list: want compares fields, where is a function of the circuit's entry."""
        return [k for k, c in self.info.items() if all(c.get(a) in (v if isinstance(v, (tuple, list, set)) else (v,)) for a, v in want.items()) and (where is None or where(c))]

    def cut(self, arm, keys, base="o3"):
        """[mean cut against O3 in %, half its 95% interval, families as units (family_interval.py)] over the circuits that have both; per circuit over the seeds that have both."""
        a, b = self.ns.get(arm, {}), self.ns[base]
        per = {k: 100 * st.mean(1 - a[k][s] / b[k][s] for s in set(a[k]) & set(b[k])) for k in keys if k in a and k in b and set(a[k]) & set(b[k])}
        return {"circuits": len(per), "cut": mean_ci(per.values(), [self.info[k]["family"] for k in per])} if per else None

    def ratio(self, ours, other, keys, paired=False):
        """R = ours / other, with its interval and the counts. paired: only seeds that both have (the same run); otherwise each arm's own mean over its seeds."""
        out, a, b = [], self.ns[ours], self.ns.get(other, {})
        for k in keys:
            if k not in a or k not in b:
                continue
            both = set(a[k]) & set(b[k]) if paired else None
            x, y = ([math.log(v[k][s]) for s in (both if paired else v[k])] for v in (a, b))
            if not x or not y:
                continue
            d = st.mean(x) - st.mean(y)
            out.append({"key": k, "half": f"{self.info[k]['set']} {self.info[k]['group']}", "family": self.info[k]["family"], "x": d,
                        "result": "win" if d < math.log(1 - SAME) else "loss" if d > -math.log(1 - SAME) else "tie"})
        if not out:
            return None
        return {**W.ratio(out), "per_circuit": {r["key"]: round(math.exp(r["x"]), 4) for r in sorted(out, key=lambda r: r["x"])}}

    def mean(self, table, arm, keys):
        """Mean over circuits (each its mean over seeds) of CZs or seconds."""
        per = [st.mean(table[arm][k].values()) for k in keys if k in table.get(arm, {})]
        return round(st.mean(per), 2) if per else None


def groups(D):
    out = {"suite": D.keys(set="suite"), "suite, outside the design set": D.keys(set="suite", group="outside"), "suite, design set": D.keys(set="suite", group="design"),
           "suite, without conditionals": D.keys(set="suite", conditional=False), "suite, with conditionals": D.keys(set="suite", conditional=True),
           "blind": D.keys(set="blind"), "blind, without conditionals": D.keys(set="blind", conditional=False)}
    out |= {f"blind, {s}": D.keys(set="blind", group=s) for s in ("feynman", "revlib", "veriq", "qlin")}
    out |= {"wide": D.keys(set="wide"), "wide, logic": D.keys(set="wide", group="logic"), "wide, other": D.keys(set="wide", group="other")}
    out |= {"parity, without conditionals": D.keys(set="parity", conditional=False), **{f"parity, {g}": D.keys(set="parity", group=g) for g in ("revlib", "library", "new")}}
    out |= {"dynamic test": D.keys(set="dynamic"), "conditionals test": D.keys(set="conditionals"), "option test": D.keys(set="if_option"),
            "all without conditionals": D.keys(conditional=False), "all with conditionals": D.keys(conditional=True), "all": D.keys()}
    return out


def summary():
    D = Data()
    done = {(r["key"], r["seed"]) for r in D.rows}
    outs = [(r, a, r[a]) for r in D.rows for a in ("final", "normal", "option") if a in r]
    far = [(r["key"], r["seed"], a, max(x["distance"])) for r, a, x in outs if x.get("distance")]
    zero = [r for r in D.rows if r["seed"] == 0]
    res = {"circuits": len(D.info), "seeds": D.seeds, "rows": len(D.rows), "rows_of_incomplete_seeds": D.partial, "errors": D.errors,
           "checks": {"outputs": len(outs), "not_legal": [[r["key"], r["seed"], a] for r, a, x in outs if not x["legal"]],
                      "simulated": len(far), "largest_distance": max((f[3] for f in far), default=None), "over_1e-9": [list(f) for f in far if f[3] > 1e-9],
                      "not_simulated_though_small": sorted({(r["key"], a, x["why"]) for r, a, x in outs if "why" in x}),
                      "outputs_with_unproved_candidates": sorted([r["key"], r["seed"], a, x["unproved"]] for r, a, x in outs if x["unproved"]),
                      "longer_than_o3": [[r["key"], r["seed"], a] for r, a, x in outs if x["ns"] > r["o3"]["ns"]],
                      "longer_than_without_the_step": [[r["key"], r["seed"], a] for r, a, x in outs if x["ns"] > x["without"]],
                      "no_step_differs_from_without": [[r["key"], r["no_step"]["ns"], r["final"]["without"]] for r in zero if r["no_step"]["ns"] != r["final"]["without"]],
                      "o3_as_in_earlier_runs": [sum(D.ns["o3"][k][s] == ns for k, v in D.ns["old_o3"].items() if k in D.ns["o3"] and not D.info[k]["conditional"] for s, ns in v.items() if (k, s) in done),
                                                sum(1 for k, v in D.ns["old_o3"].items() if k in D.ns["o3"] and not D.info[k]["conditional"] for s in v if (k, s) in done)]}}
    G = groups(D)
    res["cut_against_o3"] = {g: {"circuits": len(ks), **{a: D.cut(a, ks) for a in ("final", "final_without", "normal", "option", "qlin", "o3_time")},
                                 "report's version": D.cut("old_report", ks, "old_o3"), "cz": {a: D.mean(D.cz, a, ks) for a in ("o3", "final", "normal", "option", "qlin")}} for g, ks in G.items()}
    res["against_o3"] = {g: D.ratio("final", "o3", ks, True) for g, ks in G.items()}
    res["o3_same_compile_time"] = {g: D.ratio("final", "o3_time", G[g], True) for g in ("suite", "blind")}
    res["the_step"] = {g: D.ratio("final", "final_without", ks, True) for g, ks in G.items()}
    plain = {s: D.keys(set=s, conditional=False) for s in ("suite", "blind", "wide", "parity")}
    everything = [k for ks in plain.values() for k in ks]
    res["report_version"] = {**{s: D.ratio("final", "old_report", ks) for s, ks in plain.items()}, "together": D.ratio("final", "old_report", everything),
                             "with conditionals, IBM's schedule": D.ratio("final", "old_report_ibm", D.keys(conditional=True))}

    def tool(name, keys, ours="final"):
        """One comparison: the ratio, both cuts against O3 on the same circuits, and the CZs."""
        some = [k for k in keys if k in D.ns.get(name, {}) and k in D.ns.get(ours, {})]
        if not some:
            return None
        stored_run = name.startswith("old_")
        return {**D.ratio(ours, name, some, not stored_run), "ours_cut": D.cut(ours, some)["cut"], "tool_cut": D.cut(name, some, "old_o3" if stored_run else "o3")["cut"],
                "cz": [D.mean(D.cz, ours, some), D.mean({"old_quspect": D.ns["old_quspect_cz"]} if name == "old_quspect" else D.cz, name, some)]}
    with_run = [k for k in everything if k in D.ns["old_quspect"]]
    of = lambda where: [k for k in with_run if where(D.info[k])]                                 # noqa: E731
    res["quspect"] = {"together": tool("old_quspect", with_run), **{s: tool("old_quspect", ks) for s, ks in plain.items()},
                      **{f"wide, {g}": tool("old_quspect", of(lambda c, g=g: c["set"] == "wide" and c["group"] == g)) for g in ("logic", "other")},
                      "revlib": tool("old_quspect", of(lambda c: c["group"] == "revlib")), "all but revlib": tool("old_quspect", of(lambda c: c["group"] != "revlib")),
                      **{f"{a} to {b} qubits": tool("old_quspect", of(lambda c, a=a, b=b: a <= c["qubits_used"] <= b)) for a, b in WIDTHS},
                      "without the step": {k: v for k, v in tool("old_quspect", with_run, "final_without").items() if k != "per_circuit"}}
    res["mirage"] = tool("old_mirage", G["suite"])
    dynamic = {"suite": G["suite, with conditionals"], "dynamic test": G["dynamic test"], "conditionals test": G["conditionals test"], "option test": G["option test"], "blind": D.keys(set="blind", conditional=True),
               "parity": D.keys(set="parity", conditional=True), "together": D.keys(conditional=True)}
    dynamic["dynamic test"] = [k for k in dynamic["dynamic test"] if k in D.ns.get("qlin", {})]
    res["qlin"] = {a: {s: tool("qlin", ks, a) for s, ks in dynamic.items()} for a in ("final", "final_without")}
    has_if = {s: [k for k in ks if D.info[k]["conditional"]] for s, ks in dynamic.items()}
    res["qlin"] |= {a: {s: tool("qlin", ks, a) for s, ks in has_if.items()} for a in ("normal", "option")}
    res["option"] = {s: {"option / final": D.ratio("option", "final", ks, True), "option / final, both without the step": D.ratio("option_without", "final_without", ks, True),
                         "final / normal": D.ratio("final", "normal", ks, True), "cut": {a: D.cut(a, ks) for a in ("normal", "final", "option", "qlin")},
                         "cz": {a: D.mean(D.cz, a, ks) for a in ("o3", "normal", "final", "option", "qlin")}, "s": {a: D.mean(D.s, a, ks) for a in ("normal", "final", "option")}}
                     for s, ks in has_if.items()}
    first = {}                                                       # seed 0 alone: where the saving comes from
    for g in ("suite", "suite, outside the design set", "suite, with conditionals", "blind", "blind, revlib"):
        some = [r for r in zero if r["key"] in set(G[g])]
        first[g] = {"circuits": len(some), **{a: mean_ci([100 * (1 - r[a]["ns"] / r["o3"]["ns"]) for r in some], [D.info[r["key"]]["family"] for r in some]) for a in ("router", "rules", "no_step", "final")}}
    res["where_from_seed_0"] = first
    res["no_step_cz_seed_0"] = {g: [round(st.mean(r[a]["cz"] for r in zero if r["key"] in set(ks)), 1) for a in ("o3", "no_step", "final")] for g, ks in G.items()}
    res["compile_time_seed_0"] = {g: {a: {f: [round(m(r[a][f] for r in zero if r["key"] in set(ks)), 2) for m in (st.mean, st.median)] for f in ("cpu", "s")} for a in ("no_step", "final")} for g, ks in G.items()}
    res["compile_s"] = {g: {a: [round(m(x for k in ks if k in D.s.get(a, {}) for x in D.s[a][k].values()), 2) for m in (st.mean, st.median)]
                            for a in ("o3", "final", "normal", "option") if any(k in D.s.get(a, {}) for k in ks)} for g, ks in G.items()}
    per_seed = {s: round(st.mean(100 * (1 - r["final"]["ns"] / r["o3"]["ns"]) for r in D.rows if r["seed"] == s), 2) for s in D.seeds}
    res["cut_by_seed"] = per_seed
    with open(T.files()["out"], "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    return res


def short(x):
    return {k: short(v) for k, v in x.items() if k != "per_circuit"} if isinstance(x, dict) else x


def main():
    for k, v in summary().items():
        if isinstance(v, dict) and all(isinstance(w, dict) for w in v.values()):
            print(k)
            for g, w in v.items():
                print("   ", g, json.dumps(short(w)))
        else:
            print(k, json.dumps(short(v)))


if __name__ == "__main__":
    main()
