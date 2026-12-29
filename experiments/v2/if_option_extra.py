"""Numbers looked at after the verdict of if_option_test.py; none of them was planned and none decides anything (README Section 16.23)

  python experiments/v2/if_option_extra.py            # from the stored rows; --clock also times the kept outputs by the usual clock (hardware.duration)
"""
import argparse
import collections
import gzip
import json
import math
import os
import statistics as st

import if_option_test as T
import wide_test as W


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clock", action="store_true")
    a = ap.parse_args()
    with gzip.open(T.ROWS, "rt") as fh:
        rows = [json.loads(line) for line in fh]
    info, per = {c["key"]: c for c in T.D.listed()}, collections.defaultdict(list)
    for r in rows:
        per[r["key"]].append(r)

    def ratio(table):
        return {**W.ratio(table), "median": round(math.exp(st.median(r["x"] for r in table)), 4)}

    def allowed(*arms):
        return {k: rs for k, rs in per.items() if not any(r[arm]["not_allowed"] for r in rs for arm in arms)}
    mean = lambda circuits, f: round(st.mean(st.mean(f(r) for r in rs) for rs in circuits.values()), 2)      # noqa: E731
    one, both, qlin = T.table(per, info, "new", "v21_time"), allowed("v21_ibm", "new_ibm"), allowed("new_ibm", "qlin")
    longer = {k for k, rs in per.items() if st.mean(math.log(r["new"]["ns"] / r["v21"]["ns"]) for r in rs) > 5e-4}
    shorter = {k: rs for k, rs in per.items() if st.mean(math.log(r["new"]["ns"] / r["v21"]["ns"]) for r in rs) < -5e-4}
    res = {"claim_1": {"all": ratio(one), "without_arithmetic": ratio([r for r in one if r["half"] != "arithmetic"]), "structured": ratio([r for r in one if not r["half"].startswith("random")]),
                       "random": ratio([r for r in one if r["half"].startswith("random")])},
           "longer_than_v21_with_the_same_seed": sorted(longer), "shorter_than_v21_with_the_same_seed": {"circuits": len(shorter), "cz_new": mean(shorter, lambda r: r["new"]["cz"]), "cz_v21": mean(shorter, lambda r: r["v21"]["cz"])},
           "ibm_rules": {"circuits_with_an_allowed_output_on_every_seed": {x: len(allowed(x)) for x in T.ARMS},
                         "new_against_v21_where_both_are_allowed": ratio(T.table(both, info, "new_ibm", "v21_ibm")),
                         "cut_against_o3_there": {x: mean(both, lambda r, x=x: 100 * (1 - r[x]["ns"] / r["o3"]["ns"])) for x in ("v21_ibm", "new_ibm")},
                         "cz_there": {x: mean(both, lambda r, x=x: r[x]["cz"]) for x in ("v21_ibm", "new_ibm")}, "new_against_qlin_where_both_are_allowed": ratio(T.table(qlin, info, "new_ibm", "qlin"))}}
    out = os.path.join(T.P.RESULTS, "if_option_extra.json")
    if a.clock:
        import hardware as hw
        from qiskit import qpy
        usual = {}
        for k, rs in per.items():
            usual[k] = []
            for r in rs:
                row = {}
                for arm in ("o3", "v21", "new", "qlin"):
                    with open(os.path.join(T.OUTPUTS, f"{k}.{r['seed']}.{arm}.qpy"), "rb") as fh:
                        row[arm] = {"ns": hw.duration(qpy.load(fh)[1]) * 1e9}
                usual[k].append(row)
        res["usual_clock"] = {f"{x}_against_{y}": ratio(T.table(usual, info, x, y)) for x, y in (("new", "v21"), ("new", "qlin"), ("v21", "qlin"))}
    elif os.path.exists(out):
        with open(out) as fh:
            res["usual_clock"] = json.load(fh).get("usual_clock")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
