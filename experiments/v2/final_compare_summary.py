"""Summary of final_compare.py: results/final_compare.json and results/final_compare_rows.jsonl.gz.

All numbers are Kingston durations. A cut is against O3 with the same seed, in %; per circuit the mean over
seeds, per group the mean over circuits with its 95% interval (Student's t). Wins, ties (within 0.05%) and losses
are ours, by the mean over seeds; "clear" ones have a 95% interval over seeds that excludes zero.

  python experiments/v2/final_compare_summary.py
"""
import gzip
import json
import os
import statistics as st

import final_compare as F  # first: sets the paths
import compare_summary as S
import mapping_search as M
import physical_search as P

ROWS = os.path.join(P.RESULTS, "final_compare_rows.jsonl.gz")
OUT = os.path.join(P.RESULTS, "final_compare.json")
ARITHMETIC = ("adder", "multiplier", "multiply", "bigadder")


def rows():
    """{part: rows}: the checkpoints, saved as ROWS; without checkpoints, ROWS."""
    if not os.path.exists(F.OUT["run"]):
        out = {p: [] for p in F.OUT}
        with gzip.open(ROWS, "rt") as fh:
            for r in map(json.loads, fh):
                out[r.pop("part")].append(r)
        return out
    out = {}
    for part, path in F.OUT.items():
        last = {}
        if os.path.exists(path):
            with open(path) as fh:
                for r in map(json.loads, fh):
                    last[r["key"], r["seed"]] = r
        out[part] = [last[k] for k in sorted(last)]
    with open(ROWS, "wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as fh:
        for part, rs in out.items():
            for r in rs:
                fh.write((json.dumps({"part": part, **r}) + "\n").encode())
    return out


def compare(pairs):
    """pairs: {key: [(ours ns, theirs ns, o3 ns) per seed]} -> the group and its circuits."""
    per = {k: {**S._versus(*(list(x) for x in zip(*v))), "seeds": len(v)} for k, v in pairs.items()}
    groups = {"all": list(per), "arithmetic": [k for k in per if any(a in k for a in ARITHMETIC)]}
    groups["other"] = [k for k in per if k not in groups["arithmetic"]]
    return {**{g: S._group([per[k] for k in ks]) for g, ks in groups.items()},
            "over_3_percent": {"ours_shorter": sum(c["ours_shorter_than_tool"] > 3 for c in per.values()),
                               "tool_shorter": sum((c["ours_us"] / c["tool_us"] - 1) * 100 > 3 for c in per.values())},
            "per_circuit": dict(sorted(per.items(), key=lambda kv: kv[1]["ours_shorter_than_tool"]))}


def cuts(rs, arm):
    """Mean cut of an arm against O3 (or the arm's value in place of O3's) over circuits."""
    by = {}
    for r in rs:
        by.setdefault(r["key"], []).append(S._cut(r["o3"]["ns"], r[arm]["ns"]))
    return {"circuits": len(by), "cut": S._mean_ci([st.mean(v) for v in by.values()])}


def collect(rs, ours, theirs):
    out = {}
    for r in rs:
        if theirs in r:
            out.setdefault(r["key"], []).append((r[ours if ours in r else "ours"]["ns"], r[theirs]["ns"], r["o3"]["ns"]))
    return out


def summary():
    data = rows()
    good = [r for r in data["run"] if "error" not in r]
    held = [r for r in good if r["key"] not in M.DEVELOP]
    res = {"runs": len(good), "errors": [[r["key"], r["seed"], r["error"]] for p in data.values() for r in p if "error" in r],
           "seeds_per_circuit": sorted({sum(r["key"] == k for r in good) for k in {r["key"] for r in good}})}
    best = [{**r, "best": r.get("ours_gates", r["ours"])} for r in good]
    res["cut_against_o3"] = {name: cuts(rs, arm) for name, rs, arm in (
        ("all", good, "ours"), ("held_out", held, "ours"), ("design", [r for r in good if r["key"] in M.DEVELOP], "ours"),
        ("all_with_gates_option", best, "best"), ("dynamic", [r for r in good if "ours_gates" in r], "ours"),
        ("dynamic_with_gates_option", [r for r in good if "ours_gates" in r], "ours_gates"))}
    res["cut_by_seed"] = {s: round(st.mean(S._cut(r["o3"]["ns"], r["ours"]["ns"]) for r in good if r["seed"] == s), 2) for s in sorted({r["seed"] for r in good})}
    res["o3_same_compile_time"] = compare(collect(good, "ours", "o3_time"))
    for tool in ("quspect", "qlin"):
        rs = [r for r in held if r.get("tool_name") == tool]
        res[tool] = {"one_run": compare(collect(rs, "ours", "tool")), "same_compile_time": compare(collect(rs, "ours", "tool_time")),
                     "cz_mean": {a: round(st.mean(r[a]["cz"] for r in rs if "tool" in r), 1) for a in ("o3", "ours", "tool")} if rs else None,
                     "compile_s_mean": {a: round(st.mean(r[a]["s"] for r in rs if "tool" in r), 2) for a in ("ours", "tool")} if rs else None}
        if tool == "qlin":
            res[tool]["one_run_with_gates_option"] = compare(collect(rs, "ours_gates", "tool"))
            res[tool]["same_compile_time_with_gates_option"] = compare(collect(rs, "ours_gates", "tool_time"))
    mine, pairs = {(r["key"], r["seed"]): r for r in good}, {}
    for r in data["mirage"]:
        q = mine.get((r["key"], r["seed"]))
        if q and "error" not in r:
            pairs.setdefault(r["key"], []).append((q["ours"]["ns"], r["ns"], q["o3"]["ns"]))
    res["mirage"] = {"one_run": compare(pairs)}
    outs = [r[a] for r in good for a in ("ours", "ours_gates") if a in r]
    far = [d for d in (o.get("distance") for o in outs) if d is not None]
    res["checks"] = {"outputs": len(outs), "legal": sum(o["legal"] for o in outs), "simulated": len(far), "largest_distance": max(far, default=None),
                     "over_1e-9": [[r["key"], r["seed"], a, r[a]["distance"]] for r in good for a in ("ours", "ours_gates")
                                   if (r.get(a, {}).get("distance") or 0) > 1e-9],
                     "longer_than_o3": [[r["key"], r["seed"]] for r in good if r["ours"]["ns"] > r["o3"]["ns"]]}
    res["compile_s"] = {a: [round(f(r[a]["s"] for r in good if a in r), 2) for f in (st.mean, st.median)] for a in ("o3", "ours", "ours_gates")}
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    return res


def _short(x):
    return {k: _short(v) for k, v in x.items() if k != "per_circuit"} if isinstance(x, dict) else x


if __name__ == "__main__":
    print(json.dumps(_short(summary()), indent=1))
