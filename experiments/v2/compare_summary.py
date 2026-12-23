"""Summary of compare_tools.py: results/compare_tools.json and results/compare_tools_rows.jsonl.gz.

All numbers are Kingston durations. A cut is (o3 - arm) / o3 in %, for one circuit and seed, against
O3 with the same seed. Per circuit: mean over seeds. Per group: mean over circuits with its 95%
interval (Student's t, over circuits); ours over the tool's as a geometric mean of duration ratios.
Win, tie, loss compare the joint search's mean duration on a circuit with the tool's; within 0.05%
is a tie. "clear" ones have a 95% interval over the seeds that
excludes zero. Same compile time: the tool's fastest run within the joint search's compile time, first
3 seeds. Circuits a tool cannot run are listed and left out of its group, for every arm.
"""
import gzip
import json
import math
import os
import statistics as st

import compare_tools as C
import physical_search as P
from mapping_search import _mean_ci

STORED = os.path.join(P.RESULTS, "compare_tools_rows.jsonl.gz")
PARTS = ("check", "joint", "tools", "mirage", "verify")
TIE = 0.05


def _all_rows():
    rows = {p: C._rows(p) for p in PARTS}
    if any(rows.values()):
        with open(STORED, "wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as fh:
            for p in PARTS:
                for r in sorted(rows[p], key=lambda r: (r["key"], r["seed"])):
                    fh.write((json.dumps({"part": p, **r}) + "\n").encode())
        return rows
    rows = {p: [] for p in PARTS}                    # no checkpoint here: the published rows
    with gzip.open(STORED, "rt") as fh:
        for r in map(json.loads, fh):
            rows[r.pop("part")].append(r)
    return rows


def _cut(base, new):
    return (base - new) / base * 100


def _versus(ours, theirs, o3):
    """One circuit: ours, theirs, o3 are durations per seed, in the same order."""
    diff = [_cut(t, o) for o, t in zip(ours, theirs)]             # how much shorter ours is than theirs
    mean, half = _mean_ci(diff)
    d = _cut(st.mean(theirs), st.mean(ours))
    return {"o3_us": round(st.mean(o3) / 1000, 3), "tool_us": round(st.mean(theirs) / 1000, 3),
            "ours_us": round(st.mean(ours) / 1000, 3), "tool_cut": round(st.mean(map(_cut, o3, theirs)), 2),
            "ours_cut": round(st.mean(map(_cut, o3, ours)), 2), "ours_shorter_than_tool": round(d, 2),
            "result": "tie" if abs(d) <= TIE else "win" if d > 0 else "loss",
            "clear": half is not None and abs(mean) > half}


def _ratio(cs):
    """Geometric mean of ours / tool over circuits, with its 95% interval."""
    from scipy.stats import t
    v = [math.log(c["ours_us"] / c["tool_us"]) for c in cs]
    if len(v) < 2:
        return [round(math.exp(v[0]), 3), None, None]
    half = float(t.ppf(0.975, len(v) - 1)) * st.stdev(v) / math.sqrt(len(v))
    return [round(math.exp(st.mean(v) + h), 3) for h in (0, -half, half)]


def _group(cs):
    out = {"circuits": len(cs)}
    if cs:
        out.update({k: _mean_ci([c[k] for c in cs]) for k in ("tool_cut", "ours_cut")})
        out["ours_over_tool_geomean"] = _ratio(cs)
        out.update({"median_" + k: round(st.median(c[k] for c in cs), 2) for k in ("tool_cut", "ours_cut")})
        for r in ("win", "tie", "loss"):
            out[r] = sum(c["result"] == r for c in cs)
        for r in ("win", "loss"):
            out[f"clear_{r}"] = sum(c["result"] == r and c["clear"] for c in cs)
        out["tool_longer_than_o3"] = sum(c["tool_cut"] < -TIE for c in cs)
    return out


def _arm(per_circuit, needs_swaps):
    ks = sorted(per_circuit)
    return {"all": _group([per_circuit[k] for k in ks]),
            "needing_swaps": _group([per_circuit[k] for k in ks if needs_swaps[k]]),
            "without_swaps": _group([per_circuit[k] for k in ks if not needs_swaps[k]]),
            "losses": {k: per_circuit[k] for k in sorted(ks, key=lambda k: per_circuit[k]["ours_shorter_than_tool"])
                       if per_circuit[k]["result"] == "loss"},
            "per_circuit": {k: per_circuit[k] for k in ks}}


def summary():
    rows, published = _all_rows(), C.joint_rows()
    joint = {(r["key"], r["seed"]): dict(r) for r in rows["check"]}            # O3 and the joint search, same inputs as the tools
    for r in rows["joint"]:
        joint[r["key"], r["seed"]].update(r)
    with open(os.path.join(P.RESULTS, "mapping_search.json")) as fh:
        swaps = {k: c["needs_swaps"] for k, c in json.load(fh)["per_circuit"].items()}
    held = {k for k, _ in C.held_out()} if os.path.isdir(P.CKPT) else {r["key"] for r in rows["tools"]}
    tools, res = {}, {"circuits": len(held)}
    for r in rows["tools"]:
        tools.setdefault(r["tool"], {}).setdefault(r["key"], {})[r["seed"]] = r

    # against the published rows, whose input files were built on another system
    diff = lambda a: [[k, s, r[a], published[k, s][a]] for (k, s), r in sorted(joint.items())               # noqa: E731
                      if a in r and abs(r[a] - published[k, s][a]) > 0.1]
    mean = lambda rs: _mean_ci([st.mean(_cut(rs[k, s]["o3_ns"], rs[k, s]["joint_ns"]) for s in range(6) if "joint_ns" in joint.get((k, s), {}))  # noqa: E731
                                for k in sorted(held)])
    res["ours"] = {"runs": len(joint), "cut": mean(joint), "published_cut": mean(published), "o3_different": diff("o3_ns"),
                   "joint_different": diff("joint_ns"),
                   "compile_s_mean": [round(st.mean(rs[k]["joint_s"] for k in joint), 1) for rs in (joint, published)]}
    cz = {r["key"]: (r["o3_cz"], r["joint_cz"]) for r in rows["check"] if r["seed"] == 0}

    def count(theirs):
        """Mean CZ gates with seed 0: {key: tool's} -> summary."""
        ks = [k for k in theirs if k in cz]
        if not ks:
            return None
        rel = lambda new: _mean_ci([_cut(cz[k][0], new(k)) for k in ks if cz[k][0]])             # noqa: E731
        return {"circuits": len(ks), "o3_total": sum(cz[k][0] for k in ks), "ours_total": sum(cz[k][1] for k in ks),
                "tool_total": sum(theirs[k] for k in ks), "ours_fewer_than_o3_pct": rel(lambda k: cz[k][1]),
                "tool_fewer_than_o3_pct": rel(lambda k: theirs[k]),
                "ours_fewer_than_tool": sum(cz[k][1] < theirs[k] for k in ks), "equal": sum(cz[k][1] == theirs[k] for k in ks),
                "ours_more_than_tool": sum(cz[k][1] > theirs[k] for k in ks)}

    for tool, by_key in sorted(tools.items()):
        out = res[tool] = {"unsupported": sorted(k for k, by in by_key.items() if any(r.get("unsupported") for r in by.values()))}
        ran = {k: by for k, by in by_key.items() if k not in out["unsupported"]}
        names = lambda r, want: [v for n, v in r["runs"].items() if "fast" not in n and (want == "best" or n.startswith(want))]  # noqa: E731
        for want in ("best", "pre", "orig"):
            per, czs = {}, {}
            for k, by in ran.items():
                ss = [s for s in sorted(by) if names(by[s], want)]
                if ss:
                    per[k] = _versus([joint[k, s]["joint_ns"] for s in ss], [min(v[0] for v in names(by[s], want)) for s in ss],
                                     [joint[k, s]["o3_ns"] for s in ss])
                    per[k]["seeds"] = len(ss)
                    if 0 in ss:
                        czs[k] = min(names(by[0], want), key=lambda v: v[0])[1]
            out[want] = _arm(per, swaps)
            out[want]["cz_seed_0"] = count(czs)
        timed = {}
        for k, by in ran.items():
            ss = [s for s in sorted(by) if "time_ns" in by[s]]
            if ss:
                timed[k] = _versus([joint[k, s]["joint_ns"] for s in ss], [by[s]["time_ns"] for s in ss], [joint[k, s]["o3_ns"] for s in ss])
                timed[k]["seeds"], timed[k]["tool_runs"] = len(ss), round(st.mean(by[s]["time_runs"] for s in ss), 1)
        out["same_compile_time"] = _arm(timed, swaps)
        fast = {k: {n: v[0] / 1000 for n, v in by[0]["runs"].items() if "fast" in n} for k, by in ran.items() if 0 in by}
        if any(fast.values()):
            out["fast_paths_us_seed_0"] = fast
        secs = [v[2] for by in ran.values() for r in by.values() for n, v in r["runs"].items() if "fast" not in n]
        out["compile_s_mean_median"] = [round(st.mean(secs), 2), round(st.median(secs), 2)]

    if rows["mirage"]:
        per = {}
        for r in rows["mirage"]:
            per.setdefault(r["key"], {})[r["seed"]] = r
        out = res["mirage"] = {"missing": sorted(set(tools.get("quspect", {})) - set(per))}
        out.update(_arm({k: _versus([joint[k, s]["joint_ns"] for s in sorted(by)], [by[s]["ns"] for s in sorted(by)],
                                    [joint[k, s]["o3_ns"] for s in sorted(by)]) for k, by in per.items()}, swaps))
        out["cz_seed_0"] = count({k: by[0]["cz"] for k, by in per.items() if 0 in by})
        secs = [r["route_s"] for r in rows["mirage"]]
        out["route_s_mean_median"] = [round(st.mean(secs), 1), round(st.median(secs), 1)]

    ver, check = res.setdefault("verify", {}), rows["verify"]
    for name in ("quspect.pre", "quspect.orig", "mirage", "qlin.pre.opt", "qlin.orig.opt"):
        mine = [r for r in check if name in r["legal"]]
        dist = {r["key"]: max(r[name]) for r in mine if isinstance(r.get(name), list)}
        ver[name] = {"outputs": len(mine), "on_kingston": sum(r["legal"][name] for r in mine), "simulated": len(dist),
                     "largest_distance": max(dist.values(), default=None), "different": {k: v for k, v in dist.items() if v > 1e-6},
                     "not_simulated": sorted(r["key"] for r in mine if r["key"] not in dist)}
    with open(os.path.join(P.RESULTS, "compare_tools.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    drop = ("per_circuit",)
    return {k: {a: ({x: y for x, y in b.items() if x not in drop} if isinstance(b, dict) else b) for a, b in v.items() if a not in drop}
            if isinstance(v, dict) else v for k, v in res.items()}
