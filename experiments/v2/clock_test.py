"""Does the corrected model of IBM's schedule time circuits right that it was not corrected with? (README Section 16.29)

The model failed on the 142 circuits of Section 16.28. It was corrected with them (superopt/feedforward_time.py: `_closer`, PER_BIT, XOR), so it needs new circuits.

Fixed and pushed before the job is sent:

CIRCUITS    None of these programs was ever in a chip job of this project.
              paper     the circuits of the paper that are timed by IBM's schedule: seed-0 outputs of O3 and of our final version (Section 16.25)
              fresh     the 36 programs of experiments/v3/fresh_circuits.py, which no chip job had, and 17 programs of dynamic_pairs.py (GHZ, fan-out, Bernstein-Vazirani, parity, multi-controlled
                        X) in sizes of our choice, because the correction rests mostly on fan-out, GHZ and Ising circuits: O3, and our compiler with feed-forward kept (gates=0), seed 0
            Kept: 2 to 50 conditionals, at least two readouts that a conditional needs (with one there is nothing to group), and only what IBM documents (order_check.why_not).
            Each as written and in time order; one circuit if the two are the same. The same circuit counts once.
RUNS        10 shots each. Two jobs, `bits` and `expressions`, as in Section 16.28. Only IBM's schedule is read; the answers are not looked at.
CLAIM 1     The times that the paper uses: for the quicker of the two orders by the model (feedforward_time.quickest_order), the mean size of the error is at most 5%, and at least 90% are
            within 5%.
CLAIM 2     The model's choice of the order is good: IBM's time of the order it chooses is on average at most 1% longer than that of the better order.
DECISION    If claim 1 holds, the paper's circuits with feed-forward are timed by this model in the quicker order. If it fails, they are timed in time order only, where the errors were small in
            Section 16.28, and the paper states both failed tests. Nothing in the model may be changed between the job and the verdict.
            Judged on the circuits that IBM accepts; invalid with fewer than LEAST pairs. What was refused is reported.
ALSO        without a claim: the errors as written, in time order, for paper and fresh, for O3 and ours, and for the model before the correction,
            also on the circuits alone where the two models differ by more than 2%; the cut against O3 by both clocks. Two circuits of
            earlier jobs are sent again (REPEAT), to see whether IBM's own compiler still gives them the same schedule.
LIMITS      Schedules only, not answers. The author of the fresh programs wrote the model too.

NOTHING IS SENT TO THE CHIP unless --submit is given and the question that follows is answered with RUN.

  python experiments/v2/clock_test.py --part circuits --old DIR --workers 4      # cloud, once: writes circuits and predictions
  python experiments/v2/clock_test.py --part check                               # chip time. Sends nothing
  python experiments/v2/clock_test.py --part clock --submit                      # two jobs
  python experiments/v2/clock_test.py --part fetch
  python experiments/v2/clock_test.py --part summary
"""
import argparse
import gzip
import json
import os
import re
import sys

import numpy as np

import kingston_run as K
import order_check as O
import timing_test as T

CIRCUITS, INFO = (os.path.join(K.RESULTS, "clock_test_circuits." + e) for e in ("qpy.gz", "json"))
SENT = os.path.join(K.RESULTS, "clock_test_sent.json")                     # the programs of all earlier chip jobs
NEAR, SHARE, WORSE, LEAST, MOST = 0.05, 0.9, 0.01, 40, 50
PAIRS = {("ghz", "dyn_layers"): (6, 8, 10, 12, 16, 20), ("fanout", "dyn"): (6, 9, 13, 20), ("bv", "dyn_fanout"): (8, 16), ("parity", "dyn"): (8, 12, 20),
         ("mcx", "dyn_relative"): (4, 8)}
REPEAT = {"dynamic_dynamarq_tfim_3_4": 24.836, "dynamic_dynamarq_tfim_3_5": 31.292}     # IBM's us in the earlier job
ORDERS = O.ORDERS
sys.path[:0] = [K.ROOT]


def base(key):
    """A program's name without its libraries, since these prefixes changed between the tests."""
    return re.sub(r"^((dynamic|textbook|qualtran|pennylane|qlin|mqt|dynamarq|blind|parity)_)+", "", key)


def lines(circ):
    """The instructions in the order in which they are written. (== of two circuits does not look at the order.)"""
    return [(i.operation.name, *(circ.find_bit(b).index for b in (*i.qubits, *i.clbits))) for i in circ.data]


def fresh():
    """{name: (family, program)}"""
    sys.path.insert(0, os.path.join(K.ROOT, "experiments", "v3"))
    import dynamic_pairs as D
    import fresh_circuits
    out = {f"v3_{k}": v for k, v in fresh_circuits.circuits().items()}
    for (task, version), sizes in PAIRS.items():
        out |= {f"pairs_{task}_{version}_{n}": (f"{task}_{version}", D.build(task, version, n)) for n in sizes}
    return out


def compiled(key):
    """O3's and our circuit of a fresh program, feed-forward kept."""
    import final_compare  # noqa: F401  first: sets the paths
    import any_angle as A
    import hardware as hw
    import physical_search as P
    import time_search as TS

    from superopt.time_search import search_times
    g, program = P._setup(), fresh()[key][1]
    A._forget()
    o3 = P.plain(program, 0)[0]
    try:
        return key, o3, search_times(program, hw.TARGET, 0, g["table"], g["alts"], measure=TS._measure_ibm, gates=0, feedforward=True, critical=True)[0]
    except Exception as e:
        return key, o3, f"{type(e).__name__}: {e}"[:120]


def circuits(old, workers):
    """old: the folder with the outputs of final_21.py (KEY.final.qpy)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    import final_21 as F
    import final_compare  # noqa: F401  sets the paths
    import physical_search as P
    from qiskit import qpy

    from superopt.feedforward_time import _needed, earlier, items, length
    from superopt.kingston import BACKEND as fake
    from superopt.time_order import in_time_order, same_circuit
    with open(SENT) as fh:
        sent = set(json.load(fh))
    found, left_out, todo = [], [], []
    for c in F.listed():
        if c.get("clock") == "ibm" and base(c["key"]) not in sent:
            path = os.path.join(old, f"{c['key']}.final.qpy")
            todo.append(("paper", c["key"], c["family"], lambda c=c: P.plain(P.load(os.path.join(P.PRE, c["key"])), 0)[0], lambda path=path: qpy.load(open(path, "rb"))[0]))
    programs = fresh()
    os.environ.setdefault("SUPEROPT_THREADS", "1")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for key, o3, mine in pool.map(compiled, programs):
            todo.append(("fresh", key, programs[key][0], lambda o3=o3: o3, lambda mine=mine: mine))
    seen = []
    for part, key, family, *arms in todo:
        for arm, get in zip(("o3", "ours"), arms):
            try:
                circ = O.whole(get())
                n = circ.count_ops().get("if_else", 0)
                why = f"{n} conditionals" if not 2 <= n <= MOST else "fewer than two readouts that conditionals need" if len(_needed(items(circ))) < 2 else O.why_not(circ, fake.target)
                why = why or ("the same circuit as another" if circ in seen else None)
                moved = None if why else in_time_order(circ, fake.target)
            except Exception as e:
                why = f"{type(e).__name__}: {e}"[:120]
            if why:
                left_out.append([key, arm, why])
                continue
            assert same_circuit(circ, moved)
            seen.append(circ)
            us = {o: round(length(x, fake.target)[0] * 1e6, 3) for o, x in zip(ORDERS, (circ, moved))}
            with earlier():
                was = {o: round(length(x, fake.target)[0] * 1e6, 3) for o, x in zip(ORDERS, (circ, moved))}
            found.append(({"key": key, "arm": arm, "part": part, "family": family, "job": O.job(circ), "conditionals": n, "same": lines(circ) == lines(moved), "predicted_us": us, "earlier_us": was},
                          circ, moved))
    with open(CIRCUITS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
        qpy.dump([x for i, a, b in found for x in ((a,) if i["same"] else (a, b))], fh)
    with open(INFO, "w") as fh:
        json.dump({"circuits": [i for i, _, _ in found], "left_out": left_out}, fh, indent=1)
        fh.write("\n")
    print(len(found), "pairs,", sum(not i["same"] for i, _, _ in found), "with two orders;", len(left_out), "left out")


def stored():
    from qiskit import qpy
    with open(INFO) as fh, gzip.open(CIRCUITS, "rb") as f:
        info, circs = json.load(fh)["circuits"], iter(qpy.load(f))
    out = []
    for i in info:
        a = next(circs)
        out.append({"written": a} if i["same"] else {"written": a, "sorted": next(circs)})
    return info, out


def again():
    """[(program, O3's circuit in its earlier job)]"""
    import kingston_known as N
    early, late = REPEAT
    return [(early, K.stored()[0][early, "o3", 0]), (late, N.stored()[0][late, "o3"])]


def plan(backend):
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit
    chip, runs = K.Chip(backend), {"bits": [], "expressions": []}
    for i, pair in zip(*stored()):
        if any(is_isa_circuit(c, backend.target) for c in pair.values()):      # a coupler that is out of use today
            pair = {o: K.place(c, chip) for o, c in pair.items()}
        for o, c in pair.items():
            wrong = O.why_not(c, backend.target)
            if wrong:
                raise RuntimeError(f"{i['key']} {i['arm']}: {wrong}")
            runs[i["job"]].append((i["key"], f"{i['arm']} {o}", 0, 0, c))
    runs["bits"] += [(key, "repeat", 0, 0, K.place(c, chip)) for key, c in again()]
    return [(name, T.SHOTS, r) for name, r in runs.items()], chip


def summary(rows):
    with open(INFO) as fh:
        info = json.load(fh)["circuits"]
    us = {(r["key"], r["arm"]): r["ibm_us"] for r in rows if r.get("ibm_us") is not None}
    table = []
    for i in info:
        ibm = {o: us.get((i["key"], f"{i['arm']} {'written' if i['same'] else o}")) for o in ORDERS}
        if None in ibm.values():
            continue
        p = i["predicted_us"]
        table.append({**i, "ibm_us": {o: round(x, 3) for o, x in ibm.items()}, "chosen": "sorted" if p["sorted"] < p["written"] - 1e-6 else "written"})

    def errors(some, order=None, clock="predicted_us"):
        e = [t[clock][order or t["chosen"]] / t["ibm_us"][order or t["chosen"]] - 1 for t in some]
        return {"circuits": len(e), "mean": round(float(np.mean(np.abs(e))), 4), "bias": round(float(np.mean(e)), 4), "largest": round(float(np.max(np.abs(e))), 4),
                "within_5_percent": round(float(np.mean(np.abs(e) <= NEAR)), 3)} if e else None
    two = [t for t in table if not t["same"]]
    res = {"used": errors(table), "used_two_orders": errors(two), **{o: errors(table, o) for o in ORDERS}, **{f"earlier_{o}": errors(table, o, "earlier_us") for o in ORDERS},
           **{f"used_{k}": errors([t for t in table if k in (t["part"], t["arm"])]) for k in ("paper", "fresh", "o3", "ours")},
           "worse_than_the_better_order": round(float(np.mean([t["ibm_us"][t["chosen"]] / min(t["ibm_us"].values()) - 1 for t in table])), 4) if table else None}
    apart = [t for t in table if abs(min(t["predicted_us"].values()) / min(t["earlier_us"].values()) - 1) > 0.02]          # where the correction matters
    res["clocks_apart"] = {"now": errors(apart), "earlier": errors([{**t, "chosen": min(ORDERS, key=lambda o: t["earlier_us"][o])} for t in apart], clock="earlier_us")}
    arms = {}
    for t in table:
        arms.setdefault(t["key"], {})[t["arm"]] = t
    both = [a for a in arms.values() if len(a) == 2]
    res["cut_against_o3"] = {"programs": len(both), **{name: round(100 * float(np.mean([1 - a["ours"][c][a["ours"]["chosen"]] / a["o3"][c][a["o3"]["chosen"]] for a in both])), 2)
                                                       for name, c in (("ibm", "ibm_us"), ("model", "predicted_us"))}} if both else None
    res["repeat_us"] = {k: [before, us.get((k, "repeat"))] for k, before in REPEAT.items()}
    ran = {(t["key"], t["arm"]) for t in table}
    res["refused"] = [f"{i['key']} {i['arm']}" for i in info if (i["key"], i["arm"]) not in ran]
    if len(table) < LEAST:
        res["claim_1"] = res["claim_2"] = "invalid"
    else:
        res["claim_1"] = "holds" if res["used"]["mean"] <= NEAR and res["used"]["within_5_percent"] >= SHARE else "fails"
        res["claim_2"] = "holds" if res["worse_than_the_better_order"] <= WORSE else "fails"
    print(json.dumps(res, indent=1))
    return {**res, "table": table}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["circuits", "check", "clock", "fetch", "summary"])
    ap.add_argument("--submit", action="store_true", help="really send the job, after a question")
    ap.add_argument("--old", help="for circuits: the folder with the earlier outputs")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.part == "circuits":
        circuits(a.old, a.workers)
    elif a.part in ("check", "clock"):
        service, backend = K.connect()
        jobs, chip = plan(backend)
        K.send(service, backend, chip, "clock", jobs, a.part == "clock" and a.submit, T.MOST_SECONDS)
    elif a.part == "fetch":
        K.fetch("clock")
    else:
        for name in sorted(f for f in os.listdir(os.path.dirname(K.files(""))) if re.fullmatch(r"clock_\d+_\d+_results\.json\.gz", f)):
            with gzip.open(K.files(name), "rt") as fh:
                res = summary(json.load(fh)["rows"])
            with open(K.files(name.replace("_results.json.gz", "_summary.json")), "w") as fh:
                json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
