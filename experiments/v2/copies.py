"""How many of the final version's circuits copy a classical bit, and how much their time depends on the assumed time of a copy (README Section 16.31).

IBM publishes no time for a copy (Qiskit's `store`), and nobody measured it here; superopt/kingston.py assumes T_COPY = 600 ns. This reads the stored circuits of final_21.py with seed 0, counts
the copies and times the circuits again with other values. The circuits stay the same: a search that knew another value could choose others, which would only help us.

  python experiments/v2/copies.py
"""
import gzip
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "benchmarks")]
RESULTS, OUTPUTS = os.path.join(HERE, "results"), os.path.join(ROOT, "experiments", "checkpoints", "v2", "final_21")
TIMES = (0, 600, 1200, 2280)                                             # ns; 2280 is a measurement


def copies(circ):
    """Copies in the circuit, those inside conditionals included."""
    return sum(1 if i.operation.name == "store" else sum(map(copies, getattr(i.operation, "blocks", ()))) for i in circ.data)


def again(pre):
    """The final version's circuit for a program with conditionals, seed 0, as in final_21.py."""
    import hardware as hw
    import physical_search as P
    import time_search as T
    from superopt.time_search import search_times
    g = P._setup()
    return search_times(pre, hw.TARGET, 0, g["table"], g["alts"], measure=T._measure_ibm, critical=True, gates=4, feedforward=True)[0]


def main():
    import hardware as hw
    import physical_search as P
    from qiskit import qpy
    from superopt import feedforward_time as F
    from superopt.device_time import duration
    with open(os.path.join(RESULTS, "final_21_circuits.json")) as f:
        info = {c["key"]: c for c in json.load(f)}
    rows = {r["key"]: r for r in map(json.loads, gzip.open(os.path.join(RESULTS, "final_21_rows.jsonl.gz"), "rt")) if r["seed"] == 0}
    res = {"times_ns": TIMES}
    for arm in ("final", "option"):
        keys = [k for k, r in rows.items() if arm in r]
        out, missing = {}, []
        for k in keys:
            path = os.path.join(OUTPUTS, f"{k}.{arm}.qpy")
            if os.path.exists(path) and os.path.getsize(path):
                with open(path, "rb") as f:
                    circ = qpy.load(f)[0]
            elif rows[k][arm]["if_else"]:                                # a condition on more than 63 bits can't be stored
                if arm == "option":                                      # takes 41 minutes; same time and gates as `final`
                    missing.append(k)
                    continue
                circ = again(P.load(os.path.join(P.PRE, k)))
                assert abs(F.sorted_order(circ, hw.TARGET)[1] * 1e9 - rows[k][arm]["ns"]) < 0.2, k
            else:                                                        # only on the laptop
                missing.append(k)
                continue
            if circ.count_ops().get("cz", 0) != rows[k][arm]["cz"] and not rows[k][arm]["if_else"]:
                print("not the circuit of the table:", arm, k)
            n = copies(circ)
            if n:
                ns = []
                for t in TIMES:
                    F.T_COPY = t * 1e-9
                    ns.append(round((F.sorted_order(circ, hw.TARGET)[1] if info[k].get("clock") == "ibm" else duration(circ, hw.TARGET, t_copy=t * 1e-9)) * 1e9, 1))
                F.T_COPY = 600e-9
                out[k] = {"copies": n, "ns": ns, "row_ns": rows[k][arm]["ns"], "o3_ns": rows[k]["o3"]["ns"]}
        bad = [k for k, x in out.items() if abs(x["ns"][1] - x["row_ns"]) > 0.2]
        print(arm, "circuits", len(keys), "with a copy", len(out), "not stored", len(missing), "time differs from the table", bad, flush=True)
        cut = [round(100 * st.mean(1 - (out[k]["ns"][i] if k in out else rows[k][arm]["ns"]) / rows[k]["o3"]["ns"] for k in keys), 2) for i in range(len(TIMES))]
        res[arm] = {"circuits": len(keys), "not_stored": sorted(missing), "with_a_copy": len(out), "mean_cut_by_time_of_a_copy": cut,
                    "longer_than_o3": [[k for k, x in out.items() if x["ns"][i] > x["o3_ns"] + 0.05] for i in range(len(TIMES))], "per_circuit": out}
    with open(os.path.join(RESULTS, "copies.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({a: {k: v for k, v in res[a].items() if k != "per_circuit"} for a in ("final", "option")}, indent=1))
    for a in ("final", "option"):
        for k, x in res[a]["per_circuit"].items():
            print(a, k, x)


if __name__ == "__main__":
    main()
