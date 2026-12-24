"""Summary of blind_test.py: results/blind_test.json and results/blind_test_rows.jsonl.gz. Same measures as
final_compare_summary.py. The groups were fixed before the results were looked at: all circuits, each source, and for the
tools their circuits as a whole and by source. The 11 circuits of FALSE_ALARM were stopped by a check of ours that was wrong
(a conditional block on two distant qubits taken for a gate); it was corrected during the test and they were
run again, so the numbers are also given without them.

  python experiments/v2/blind_test_summary.py
"""
import gzip
import json
import os
import statistics as st

import final_compare_summary as FS  # first: sets the paths
import blind_test as B
import compare_summary as S
import physical_search as P

ROWS = os.path.join(P.RESULTS, "blind_test_rows.jsonl.gz")
OUT = os.path.join(P.RESULTS, "blind_test.json")
FALSE_ALARM = {"blind_qlin_" + k for k in (
    "qec_repetition7_0 qec_repetition7_1 qec_repetition9_0 qec_repetition9_1 qec_repetition11_0 qec_repetition11_1 qec_surface3_0 "
    "qec_surface3_1 dynamarq_repetition5_0 dynamarq_repetition5_1 dynamarq_fanout4").split()}


def groups(pairs, source):
    """final_compare_summary.compare, with the sources in place of its adders and multipliers."""
    per = {k: {**S._versus(*(list(x) for x in zip(*v))), "seeds": len(v)} for k, v in pairs.items()}
    names = {"all": list(per), "without_false_alarm": [k for k in per if k not in FALSE_ALARM],
             **{s: [k for k in per if source[k] == s] for s in dict.fromkeys(source.values())}}
    return {**{g: S._group([per[k] for k in ks]) for g, ks in names.items() if ks},
            "over_3_percent": {"ours_shorter": sum(c["ours_shorter_than_tool"] > 3 for c in per.values()),
                               "tool_shorter": sum((c["ours_us"] / c["tool_us"] - 1) * 100 > 3 for c in per.values())},
            "per_circuit": dict(sorted(per.items(), key=lambda kv: kv[1]["ours_shorter_than_tool"]))}


def summary():
    last = {}
    with gzip.open(ROWS, "rt") as fh:
        for r in map(json.loads, fh):
            last[r["key"], r["seed"]] = r                       # a job run again replaces its error row
    listed = B.circuits("run")
    source = {c["key"]: c["source"] for c in listed}
    good = [r for r in last.values() if "error" not in r]
    seeds = {k: sum(r["key"] == k for r in good) for k in source}
    res = {"circuits": len(listed), "runs": len(good), "errors": [[*k, r["error"]] for k, r in last.items() if "error" in r],
           "fewer_seeds": {k: n for k, n in seeds.items() if n < max(seeds.values())}}
    pick = {"all": good, "without_false_alarm": [r for r in good if r["key"] not in FALSE_ALARM],
            **{s: [r for r in good if source[r["key"]] == s] for s in dict.fromkeys(source.values())},
            "ordinary": [r for r in good if not r["dynamic"]], "dynamic": [r for r in good if r["dynamic"]]}
    res["cut_against_o3"] = {g: FS.cuts(rs, "ours") for g, rs in pick.items() if rs}
    gates = [r for r in good if "ours_gates" in r]
    res["cut_against_o3"]["dynamic_with_gates_option"] = FS.cuts(gates, "ours_gates")
    res["cut_by_seed"] = {s: round(st.mean(S._cut(r["o3"]["ns"], r["ours"]["ns"]) for r in good if r["seed"] == s), 2) for s in sorted({r["seed"] for r in good})}
    res["o3_same_compile_time"] = groups(FS.collect(good, "ours", "o3_time"), source)
    for tool in ("quspect", "qlin"):
        rs = [r for r in good if r.get("tool_name") == tool]
        res[tool] = {"one_run": groups(FS.collect(rs, "ours", "tool"), source), "same_compile_time": groups(FS.collect(rs, "ours", "tool_time"), source),
                     "cz_mean": {a: round(st.mean(r[a]["cz"] for r in rs), 1) for a in ("o3", "ours", "tool")},
                     "compile_s_mean": {a: round(st.mean(r[a]["s"] for r in rs), 2) for a in ("ours", "tool")}}
    res["qlin"]["one_run_with_gates_option"] = groups(FS.collect(gates, "ours_gates", "tool"), source)
    outs = [(r, a) for r in good for a in ("ours", "ours_gates") if a in r]
    far = [r[a]["distance"] for r, a in outs if r[a].get("distance") is not None]
    res["checks"] = {"outputs": len(outs), "legal": sum(r[a]["legal"] for r, a in outs), "simulated": len(far), "largest_distance": max(far, default=None),
                     "over_1e-9": [[r["key"], r["seed"], a, r[a]["distance"]] for r, a in outs if (r[a].get("distance") or 0) > 1e-9],
                     "longer_than_o3": [[r["key"], r["seed"]] for r in good if r["ours"]["ns"] > r["o3"]["ns"]]}
    res["compile_s"] = {a: [round(f(r[a]["s"] for r in good if a in r), 2) for f in (st.mean, st.median)] for a in ("o3", "ours", "ours_gates")}
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    return res


if __name__ == "__main__":
    print(json.dumps(FS._short(summary()), indent=1))
