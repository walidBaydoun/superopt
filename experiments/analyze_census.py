"""Summarize preserved historical census rows without changing their timing model."""
import argparse
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ("logical_vs_o3", "logical_vs_dyn", "ibm_vs_o3", "ibm_vs_dyn", "ibm_ablation", "ibm_dyn_ablation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/checkpoints/census_analysis")
    args = parser.parse_args()
    output = []
    for scope in ("size2", "size3", "minimal"):
        with (ROOT / f"experiments/census/results/census_{scope}.csv").open() as f:
            rows = list(csv.DictReader(f))
        valid = [r for r in rows if not r["error"] and r["exact"] == "True"]
        models = sorted({r["duration_model"] for r in rows})
        for pair in PAIRS:
            counts = Counter(r[f"{pair}_primary"] for r in valid)
            durations = [float(r[f"{pair}_saved_ns"]) for r in valid if r[f"{pair}_saved_ns"]]
            output.append(dict(scope=scope, comparison=pair, observations=len(rows),
                               verified_completed=len(valid), errors=len(rows)-len(valid),
                               improved=counts["improved"], unchanged=counts["unchanged"],
                               tradeoff=counts["tradeoff"], worse=counts["worse"],
                               faster=sum(x > 1e-6 for x in durations),
                               same_duration=sum(abs(x) <= 1e-6 for x in durations),
                               slower=sum(x < -1e-6 for x in durations),
                               duration_available=len(durations), recorded_duration_model="; ".join(models)))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "census_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(f"Summarized historical scopes into {args.out / 'census_summary.csv'}")
    print("Recorded model: benchmarks.metrics.duration; these are not native Kingston makespans.")


if __name__ == "__main__":
    main()
