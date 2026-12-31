"""The rules and the search alone against O3, on all circuits of the paper (README Section 16.26).

The paper's first part is about the rules and the search, without what was added later. No stored run has that on all circuits by the right clock: Section 14 has the suite only, before the
rules for rotations by any angle, and Section 16.5 times conditionals by the simple schedule. So it is run here. Nothing in superopt/ is changed because of the results, and all of them are
reported, better or worse. This is no new evidence for a claim: the circuits were used before, and the search was designed on 60 circuits of the suite.

Everything above the results was fixed before the run.

CIRCUITS    the 615 of final_21.py (Section 16.25), its list and its clock: a circuit with a conditional is timed by the model of IBM's schedule in every arm
ARMS        o3        level 3 with the four extra passes, same seed
            rules     mapping_search.search_mappings(angles=True, fast=True): the rules and the search before and after routing, over mappings of Qiskit's own SABRE. No router of our own, no
                      gates in place of feed-forward, no rewrites by parities, no step on the slowest path. A program without a conditional whose output gets one is compiled again
                      without the rules that make it, as in final_21.py
            mapping   the same without any rule: the fastest of the same SABRE mappings
            o3_time   suite and blind test: the fastest of as many level-3 runs with other seeds as fit in the compile time of `rules`, at most 300
            router    time_search.search_times with the rules and the search, our router in place of SABRE (parity=0, gates=0)
            own       the same with our step on the slowest path (critical=True). Still nothing taken from quspect (rewrites by parities) or qlin (gates in place of feed-forward).
                      Added at walid's wish while the first arms were running, before any summary was made. These two arms are a pass of their own (--part own): a program without a
                      conditional is compiled with feedforward=True, which compiles it again without the rules that put one in, as in final_21.py
SEEDS       0 for all circuits. 1 and 2 follow if there is time; only complete seeds count
RESULTS     cut 100 (1 - arm / O3) per circuit (mean over its seeds), mean over circuits with a 95% interval (families as units: family_interval.py; until 2026-12-31 circuits were); shorter / same / longer by more than 0.05%; CZs; compile times
ORDER       Changed after all results were seen, as in final_21.py: every finished circuit of every arm is timed as written and in time order, and the shorter one counts. --part order and
            --part order-own repeat all rows of the 184 circuits that are timed by IBM's schedule, and these replace the old ones, better or worse
CHECKS      every output on Kingston's gates and couplers; inputs with at most 10 qubits and 12 bits are simulated against their outputs, as in final_21.py

  python experiments/v2/rules_search.py --part run --seeds 1 --workers 4      # needs the inputs of final_21.py in checkpoints/v2/physical/pre/
  python experiments/v2/rules_search.py --part own --seeds 1 --workers 4
  python experiments/v2/rules_search.py --part order --seeds 1 --workers 4
  python experiments/v2/rules_search.py --part order-own --seeds 1 --workers 4
  python experiments/v2/rules_search.py --part summary
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import statistics as st
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
OPTIONS = {"angles": True, "fast": True}
ARMS = {"rules": {}, "mapping": {"versions": ("input",), "physical": False}}


def files():
    import physical_search as P
    return {"raw": os.path.join(P.CKPT, "rules_search.jsonl"), "raw_own": os.path.join(P.CKPT, "rules_search_own.jsonl"),
            "raw_order": os.path.join(P.CKPT, "rules_search_order.jsonl"), "raw_order-own": os.path.join(P.CKPT, "rules_search_order_own.jsonl"),
            "rows": os.path.join(P.RESULTS, "rules_search_rows.jsonl.gz"), "out": os.path.join(P.RESULTS, "rules_search.json")}


def job(c, seed):
    import any_angle as A
    import compare_tools as C
    import conditionals_test_verify as CV
    import final_21 as F
    import hardware as hw
    import physical_search as P
    import time_search as T
    from superopt.mapping_search import search_mappings
    from superopt.time_search import without_conditionals
    key, ibm, row = c["key"], c.get("clock") == "ibm", {"key": c["key"], "seed": seed}
    try:
        g, pre = P._setup(), P.load(os.path.join(P.PRE, key))
        row["o3"] = F.described(*F.level_3(pre, seed, ibm))

        def measure(circ):
            return (T._measure_ibm if ibm else T._measure)(circ)
        for arm, options in ARMS.items():
            A._forget()
            cpu, t, again = time.process_time(), time.perf_counter(), False
            table, alts = g["table"], g["alts"]
            out, end, _ = search_mappings(pre, hw.TARGET, seed, table, alts, measure=measure, **OPTIONS, **options)
            if not ibm and not c["conditional"] and "if_else" in out.count_ops():
                again = True
                out, end, _ = search_mappings(pre, hw.TARGET, seed, *map(without_conditionals, (table, alts)), measure=measure, **OPTIONS, **options)
            row[arm] = {**F.described(out, end, time.perf_counter() - t), "cpu": round(time.process_time() - cpu, 3), "legal": C.legal(out), **({"again": True} if again else {})}
            if arm == "rules" and pre.num_qubits <= F.CHECK_QUBITS and pre.num_clbits <= F.CHECK_BITS:
                try:
                    row[arm]["distance"] = CV.compared(pre, out)[0]
                except Exception as e:
                    row[arm]["why"] = f"{type(e).__name__}: {e}"[:100]
        if c["set"] in F.TIMED:
            t, best, n = time.perf_counter(), math.inf, 0
            while n < 1 or (time.perf_counter() - t < row["rules"]["s"] and n < C.MAX_RUNS):
                best = min(best, F.level_3(pre, 10**6 * (seed + 1) + n, ibm)[1])
                n += 1
            row["o3_time"] = {"ns": round(best * 1e9, 1), "runs": n}
    except Exception as e:
        row |= {"error": f"{type(e).__name__}: {e}"[:300], "traceback": traceback.format_exc()[-1500:]}
    return row


def own(c, seed):
    import any_angle as A
    import compare_tools as C
    import conditionals_test_verify as CV
    import final_21 as F
    import hardware as hw
    import physical_search as P
    import time_search as T
    from superopt.time_search import search_times
    row = {"key": c["key"], "seed": seed}
    try:
        g, pre = P._setup(), P.load(os.path.join(P.PRE, c["key"]))
        for arm, options in {"router": {}, "own": {"critical": True}}.items():
            A._forget()
            cpu, t = time.process_time(), time.perf_counter()
            out, end, _ = search_times(pre, hw.TARGET, seed, g["table"], g["alts"], measure=T._measure_ibm if c.get("clock") == "ibm" else T._measure, parity=0, gates=0, feedforward=not c["conditional"] or c.get("clock") == "ibm", **options)
            row[arm] = {**F.described(out, end, time.perf_counter() - t), "cpu": round(time.process_time() - cpu, 3), "legal": C.legal(out)}
            if arm == "own" and pre.num_qubits <= F.CHECK_QUBITS and pre.num_clbits <= F.CHECK_BITS:
                try:
                    row[arm]["distance"] = CV.compared(pre, out)[0]
                except Exception as e:
                    row[arm]["why"] = f"{type(e).__name__}: {e}"[:100]
    except Exception as e:
        row |= {"error": f"{type(e).__name__}: {e}"[:300], "traceback": traceback.format_exc()[-1500:]}
    return row


def run(workers, seeds, only=None, part="run"):
    import final_21 as F
    raw, done, work = files()["raw" if part == "run" else f"raw_{part}"], {}, own if part.endswith("own") else job
    if os.path.exists(raw):
        done = {at for at, r in F.rows_so_far(raw).items() if "error" not in r}
    order = lambda j: (j[1], hashlib.sha256(f"{j[0]['key']} {j[1]}".encode()).digest())          # noqa: E731
    jobs = sorted(((c, s) for c in F.listed() for s in range(seeds) if (c["key"], s) not in done and (not part.startswith("order") or c.get("clock") == "ibm") and (not only or c["key"] in only)), key=order)
    start = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), max_tasks_per_child=40) as pool, open(raw, "a") as fh:
        for n, f in enumerate(as_completed([pool.submit(work, *j) for j in jobs]), 1):
            r = f.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{time.time() - start:7.0f} s  {n}/{len(jobs)}  {r['key']} {r['seed']}  {r.get('error', r.get('rules', r.get('own', {})).get('cpu'))}", flush=True)


def summary():
    import final_21 as F
    from family_interval import mean_ci
    f, info = files(), {c["key"]: c for c in F.listed()}
    if os.path.exists(f["raw"]):
        added = F.rows_so_far(f["raw_own"])
        rows = [{**r, **added.get(at, {"error": "not run"})} for at, r in sorted(F.rows_so_far(f["raw"]).items())]
    else:
        rows = [json.loads(x) for x in gzip.open(f["rows"], "rt")]
    first, second = F.rows_so_far(f["raw_order"]), F.rows_so_far(f["raw_order-own"])
    again = {at: {**r, **second[at]} for at, r in first.items() if at in second and "error" not in {**r, **second[at]}}      # see ORDER
    rows = [again.get((r["key"], r["seed"]), r) for r in rows]
    seeds = [s for s in range(10) if {r["key"] for r in rows if r["seed"] == s and "error" not in r} == set(info)]
    rows = [r for r in rows if r["seed"] in seeds]
    if os.path.exists(f["raw"]) or again:
        with gzip.GzipFile(f["rows"], "wb", mtime=0) as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rows).encode())
    by = {}
    for r in rows:
        by.setdefault(r["key"], []).append(r)
    groups = {"all": lambda c: True, "all without conditionals": lambda c: not c["conditional"], "all with conditionals": lambda c: c["conditional"], "suite": lambda c: c["set"] == "suite",
              "suite, outside the design set": lambda c: c["set"] == "suite" and c["group"] == "outside", "suite, with conditionals": lambda c: c["set"] == "suite" and c["conditional"],
              "blind": lambda c: c["set"] == "blind", "blind, revlib": lambda c: c["set"] == "blind" and c["group"] == "revlib", "wide": lambda c: c["set"] == "wide",
              "wide, logic": lambda c: c["set"] == "wide" and c["group"] == "logic", "wide, other": lambda c: c["set"] == "wide" and c["group"] != "logic",
              "parity, without conditionals": lambda c: c["set"] == "parity" and not c["conditional"], "three dynamic sets": lambda c: c["set"] in ("dynamic", "conditionals", "if_option")}
    out = {"seeds": seeds, "groups": {}, "checks": {"outputs": len(rows), "not_legal": [[r["key"], a] for r in rows for a in ("rules", "router", "own") if not r[a]["legal"]],
           "simulated": {a: sum(bool(r[a].get("distance")) for r in rows) for a in ("rules", "own")},
           "above_1e-9": [[r["key"], r["seed"], a, r[a]["distance"]] for r in rows for a in ("rules", "own") if r[a].get("distance") and max(r[a]["distance"]) > 1e-9],
           "compiled_again": sorted({r["key"] for r in rows if r["rules"].get("again")})}}
    for name, wanted in groups.items():
        keys = [k for k in by if wanted(info[k])]
        g = {"circuits": len(keys)}
        for arm in ("rules", "mapping", "o3_time", "router", "own"):
            if all(arm in r for k in keys for r in by[k]):
                cut = {k: st.mean(100 * (1 - r[arm]["ns"] / r["o3"]["ns"]) for r in by[k]) for k in keys}
                g[arm] = {"cut": mean_ci(cut.values(), [info[k]["family"] for k in cut]), "median": round(st.median(cut.values()), 2), "shorter_same_longer": [sum(v > 0.05 for v in cut.values()),
                          sum(abs(v) <= 0.05 for v in cut.values()), sum(v < -0.05 for v in cut.values())]}
        for other in ("mapping", "o3_time"):
            if other in g:
                cut = [st.mean(100 * (1 - r["rules"]["ns"] / r[other]["ns"]) for r in by[k]) for k in keys]
                g["rules_against_" + other] = {"cut": mean_ci(cut, [info[k]["family"] for k in keys]), "shorter_same_longer": [sum(v > 0.05 for v in cut), sum(abs(v) <= 0.05 for v in cut), sum(v < -0.05 for v in cut)]}
        g["cz"] = {a: round(st.mean(r[a]["cz"] for k in keys for r in by[k]), 1) for a in ("o3", "rules", "mapping", "router", "own")}
        g["cpu"] = {a: [round(st.mean(x), 1), round(st.median(x), 1)] for a in ("rules", "mapping", "router", "own") for x in [[r[a]["cpu"] for k in keys for r in by[k]]]}
        out["groups"][name] = g
        print(name, json.dumps(g))
    print(out["seeds"], out["checks"])
    with open(f["out"], "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("run", "own", "order", "order-own", "summary"), required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    if a.part != "summary":
        run(a.workers, a.seeds, a.only, a.part)
    else:
        summary()
