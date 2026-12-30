"""Which programs of the final comparison go through the earlier search, and what it returned for them (README Section 16.25).

    python experiments/v2/fallback_check.py

A program that the time router cannot read goes to mapping_search.search_mappings. There the forms with gates in place of
feed-forward have no proof. The name of the version of a returned circuit is "form, version" if it came from such a form
and only "version" if not. Needs the inputs of final_21.py; about a minute.
"""
import gzip
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))]
import final_21 as F
import final_compare  # noqa: F401  sets the paths
import hardware as hw
import physical_search as P
from superopt.time_search import Problem, _prepared, one_qubit_conditionals


def main():
    keys = [c["key"] for c in F.listed()
            if not Problem(_prepared(one_qubit_conditionals(P.load(os.path.join(P.PRE, c["key"]))), hw.TARGET, 0)).known]
    with gzip.open(F.files()["rows"], "rt") as fh:
        rows = sorted((r for r in map(json.loads, fh) if r["key"] in keys), key=lambda r: (r["key"], r["seed"]))
    out = {"programs": {k: [r["final"]["best"]["version"] for r in rows if r["key"] == k] for k in sorted(keys)}}
    with open(os.path.join(P.RESULTS, "fallback_check.json"), "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print(len(keys), "programs;", sum("," in v for r in out["programs"].values() for v in r), "circuits from a form with gates")


if __name__ == "__main__":
    main()
