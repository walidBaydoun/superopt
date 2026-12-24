"""Run ours and one other tool and keep the shorter circuit: what that gives on Kingston, next to each tool alone (README Section 16.12).

COMPUTED AFTER THE RESULTS were known, from the saved rows, with no new run. It is not a claim that was fixed in advance. The shorter of two circuits
is never longer than either one, so "not worse" is true by construction; what the rows show is how much is gained. It also costs the compile
time of both tools, which is reported.

R is the geometric mean over circuits of (best of both) / (one tool), each the mean over seeds, with a 95% interval from 20,000 resamples of the
circuits (of whole families where the test's list names them). Cuts are against O3 with the same seed, in %.

  python experiments/v2/best_of_both.py          # writes results/best_of_both.json
"""
import gzip
import json
import math
import os
import statistics as st

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TESTS = {"final_compare": None, "blind_test": None, "wide_test": "wide_test_circuits.json", "dynamic_test": "dynamic_test_circuits.json"}


def load(name):
    path = os.path.join(HERE, f"{name}_rows.jsonl.gz")
    if not os.path.exists(path):
        return []
    with gzip.open(path, "rt") as fh:
        rows = [json.loads(line) for line in fh]
    return [r for r in rows if "error" not in r and "tool" in r and r.get("part", "run") == "run"]


def families(listing):
    if not listing:
        return {}
    with open(os.path.join(HERE, listing)) as fh:
        found = json.load(fh)
    return {c["key"]: c["family"] for c in (found["circuits"] if isinstance(found, dict) else found)}


def qlin_seconds(name):
    """qlin's own search, both inputs, per circuit; the rows only have the time of O3 on its programs."""
    file = {"final_compare": "compare_qlin_programs.json", "blind_test": "blind_test_qlin_programs.json", "dynamic_test": "dynamic_test_qlin_programs.json"}.get(name)
    out = {}
    if file:
        with open(os.path.join(HERE, file)) as fh:
            for r in json.load(fh):
                if r.get("variant", "opt") == "opt":
                    out[r["key"]] = out.get(r["key"], 0) + (r.get("seconds") or 0)
    return out


def ratio(x, family, draws=20_000):
    groups = {}
    for k, v in x.items():
        groups.setdefault(family.get(k, k), []).append(v)
    s, n = np.array([sum(v) for v in groups.values()]), np.array([len(v) for v in groups.values()])
    pick = np.random.default_rng(0).integers(len(n), size=(draws, len(n)))
    lo, hi = np.percentile(s[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])
    return [round(math.exp(v), 4) for v in (st.mean(x.values()), lo, hi)]


def compare(rows, arm, family, extra):
    by = {}
    for r in rows:
        ours, tool = r.get(arm, r["ours"]), r["tool"]
        by.setdefault(r["key"], []).append((ours["ns"], tool["ns"], min(ours["ns"], tool["ns"]), r["o3"]["ns"], ours["s"], tool["s"] + extra.get(r["key"], 0)))
    mean = lambda f: round(st.mean(st.mean(f(v) for v in vs) for vs in by.values()), 2)                                   # noqa: E731
    return {"circuits": len(by), "seeds": sorted({len(v) for v in by.values()}),
            "cut_against_o3": {name: mean(lambda v, i=i: 100 * (1 - v[i] / v[3])) for i, name in enumerate(("ours", "tool", "best_of_both"))},
            "best_over_ours": ratio({k: st.mean(math.log(v[2] / v[0]) for v in vs) for k, vs in by.items()}, family),
            "best_over_tool": ratio({k: st.mean(math.log(v[2] / v[1]) for v in vs) for k, vs in by.items()}, family),
            "circuits_where_the_tool_helps_ours": sum(any(v[1] < v[0] * 0.9995 for v in vs) for vs in by.values()),
            "circuits_where_ours_helps_the_tool": sum(any(v[0] < v[1] * 0.9995 for v in vs) for vs in by.values()),
            "compile_s": {"ours": mean(lambda v: v[4]), "tool": mean(lambda v: v[5]), "both": mean(lambda v: v[4] + v[5])}}


def main():
    res = {"note": "computed after the results, from the saved rows; the shorter of the two circuits for every circuit and seed"}
    for name, listing in TESTS.items():
        rows, family, extra = load(name), families(listing), qlin_seconds(name)
        for tool in ("quspect", "qlin"):
            mine = [r for r in rows if r.get("tool_name", "quspect" if name == "wide_test" else "qlin") == tool]
            if mine:
                more = extra if tool == "qlin" else {}
                res[f"{name}_{tool}"] = compare(mine, "ours", family, more)
                if tool == "qlin":
                    res[f"{name}_{tool}_gates_option"] = compare(mine, "ours_gates", family, more)
    with open(os.path.join(HERE, "best_of_both.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
