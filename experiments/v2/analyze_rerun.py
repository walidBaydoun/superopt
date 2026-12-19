"""Summarize experiments/v2/results/rerun_100.csv (written by rerun_100.py).

1. Reproduction: every pipeline that also exists in the published evaluation
   (experiments/final_100/analysis/all_compilations.csv) must give the same modeled
   duration on every benchmark.
2. Totals: modeled duration summed over the 100 benchmarks, reduction versus MATCHED,
   weighted cost, and per-benchmark improve / tie / regress counts versus MATCHED and,
   for every graph-matcher pipeline, versus the same table with the window matcher.
3. Two cost models: Kingston (duration, error weight; T is a virtual rz there) and
   fault-tolerant (logical T-count, then weight).
4. Every rule pipeline's rewrite record was replayed and proved (column certified).

    python experiments/v2/analyze_rerun.py
"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(HERE, "results")
PUBLISHED = os.path.join(ROOT, "experiments", "final_100", "analysis", "all_compilations.csv")


def outcome(a, b):
    """(improved, tied, regressed): benchmarks where a is shorter, equal, longer than b."""
    return int((a < b).sum()), int((a == b).sum()), int((a > b).sum())


def main():
    d = pd.read_csv(os.path.join(RES, "rerun_100.csv"))
    assert d.groupby("pipeline").size().eq(100).all(), "every pipeline must cover the 100 benchmarks"
    assert d["output_match"].all()
    dur = d.pivot(index="benchmark", columns="pipeline", values="duration_ns")
    wc = d.pivot(index="benchmark", columns="pipeline", values="weighted_cost")
    rw = d.pivot(index="benchmark", columns="pipeline", values="rule_rewrites")
    ms = d.pivot(index="benchmark", columns="pipeline", values="compile_ms")
    tc = d.pivot(index="benchmark", columns="pipeline", values="t_count")
    rules = d[d["pipeline"].str.startswith("ecc")]
    assert rules["certified"].astype(str).eq("True").all(), "every rule output must be certified"

    pub = pd.read_csv(PUBLISHED).pivot(index="benchmark", columns="pipeline", values="duration_ns")
    repro = {}
    for p in sorted(set(pub.columns) & set(dur.columns)):
        # the published file keeps float noise (~1e-11 ns); the rerun rounds to 1e-3 ns
        diff = (dur[p] - pub.loc[dur.index, p]).abs()
        repro[p] = {"benchmarks": int(len(diff)), "identical_within_1e-6_ns": int((diff < 1e-6).sum()),
                    "max_abs_diff_ns": float(diff.max()),
                    "total_us": round(dur[p].sum() / 1000, 3),
                    "published_total_us": round(pub.loc[dur.index, p].sum() / 1000, 3)}
        assert repro[p]["identical_within_1e-6_ns"] == 100, p
        print(f"reproduction {p:20s}: 100/100 identical (max diff {diff.max():.1e} ns), "
              f"total {repro[p]['total_us']} us")

    base = dur["matched_o3_dyn"]
    order = list(dict.fromkeys(d["pipeline"]))
    rows = []
    for p in order:
        row = {"pipeline": p, "matcher": "graph" if "_graph" in p else ("window" if p.startswith("ecc") else "-"),
               "total_duration_us": round(dur[p].sum() / 1000, 3),
               "reduction_vs_matched_pct": round(100 * (1 - dur[p].sum() / base.sum()), 2),
               "total_weighted_cost": round(float(wc[p].sum()), 4),
               "rewrites": int(rw[p].sum()), "mean_compile_ms": round(float(ms[p].mean()), 1),
               "total_t_count": int(tc[p].sum()),
               "t_count_reduction_vs_matched_pct": round(100 * (1 - tc[p].sum() / tc["matched_o3_dyn"].sum()), 2),
               "benchmarks_with_lower_t_count": int((tc[p] < tc["matched_o3_dyn"]).sum())}
        row["vs_matched_improved_tied_regressed"] = outcome(dur[p], base)
        # as in the report: keep the shorter of MATCHED and the candidate, per benchmark
        row["keep_shorter_reduction_vs_matched_pct"] = round(
            100 * (1 - pd.concat([dur[p], base], axis=1).min(axis=1).sum() / base.sum()), 2)
        if "_graph" in p:
            twin = p.replace("_graph", "")
            row["vs_window_twin"] = twin
            row["vs_window_improved_tied_regressed"] = outcome(dur[p], dur[twin])
            row["vs_window_duration_change_pct"] = round(100 * (dur[p].sum() / dur[twin].sum() - 1), 2)
        rows.append(row)
        extra = (f"  vs {row['vs_window_twin']}: {row['vs_window_duration_change_pct']:+.2f}% "
                 f"{row['vs_window_improved_tied_regressed']}" if "_graph" in p else "")
        print(f"{p:38s} {row['total_duration_us']:10.3f} us {row['reduction_vs_matched_pct']:6.2f}% "
              f"{row['vs_matched_improved_tied_regressed']} T={row['total_t_count']}{extra}")
    out = {"reproduction_vs_published": repro, "pipelines": rows,
           "matched_total_duration_us": round(base.sum() / 1000, 3),
           "matched_total_t_count": int(tc["matched_o3_dyn"].sum()),
           "rule_outputs_certified": int(len(rules))}
    with open(os.path.join(RES, "rerun_100_summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
