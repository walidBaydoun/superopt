"""Does writing a circuit in time order shorten it on IBM's own schedule, as our model of that schedule says? (README Section 16.28)

An outside reader of the paper noticed that the time of a circuit with feed-forward depends, in our model, on the order in which independent instructions are written. IBM's
schedule showed it for one circuit of three (Section 16.18), but the model was built with those three. Every compiler in the paper now gets the quicker of two orders
(feedforward_time.quickest_order), so the paper's numbers for circuits with feed-forward rest on the model being right about sorted circuits as well.

Fixed and pushed before the job is sent:

CIRCUITS    the seed-0 outputs of O3 and of our final version, as they were before the change (Section 16.25), of the circuits that are timed by IBM's schedule, if they still have a conditional, at
            most 50, and only what IBM documents. Each of them as written and in time order (time_order.in_time_order).
              changed   all for which the model says that the time order is at least 5% shorter
              alike     CONTROLS more for which it is less than 5% shorter, or longer, the first by a hash of their names
            Two that come out the same count once. dynamarq_tfim_3_4 is left out, because the model was built with it.
RUNS        10 shots each, about 5 s of chip time in all, two jobs: `bits` (conditions on one bit or on a whole register) and `expressions` (conditions on an XOR or another expression
            of several bits, and copies of bits). IBM documents both kinds, but we never ran the second, so it is a job of its own that may be refused. Only IBM's schedule is read; the
            answers are not looked at.
CLAIM 1     Sorting shortens on IBM what the model says it shortens: of the pairs in `changed`, at least 90% are shorter in time order on IBM's schedule, and their mean cut is within 5 points of
            the predicted one.
CLAIM 2     The model times both orders: over all compiled circuits the mean size of the error is at most 5%, and at least 90% are within 5%.
            Both are judged on all circuits that IBM accepts, if `bits` ran and at least LEAST pairs of `changed` did; otherwise the check is invalid. What was refused is reported.
            Nothing in the model or in the sorting may be changed between the job and these verdicts. If claim 1 fails, the numbers with sorting do not go into the paper as its main numbers.
ALSO        without a claim: the same for each family, and for O3's and our circuits apart.
LIMITS      Schedules only, not answers. Many of these programs, compiled in another way and as written, were in the timing tests that the model was corrected with (Sections 16.19 and 16.20).
            The circuits are those of our own comparisons, and a few families (fan-out, GHZ, Ising) make up much of `changed`. Programs with more than 50 conditionals, nested ones or
            measurements inside one are not tested.

NOTHING IS SENT TO THE CHIP unless --submit is given and the question that follows is answered with RUN.

  python experiments/v2/order_check.py --part circuits            # cloud, once: writes circuits and predictions
  python experiments/v2/order_check.py --part check               # chip time. Sends nothing
  python experiments/v2/order_check.py --part sorted --submit     # two jobs
  python experiments/v2/order_check.py --part fetch
  python experiments/v2/order_check.py --part summary
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import sys

import numpy as np

import kingston_run as K
import timing_test as T

CIRCUITS, INFO = (os.path.join(K.RESULTS, "order_check_circuits." + e) for e in ("qpy.gz", "json"))
NEAR, SHARE, CONTROLS, LEAST, LEFT_OUT = 0.05, 0.9, 20, 15, "dynamic_dynamarq_tfim_3_4"
# K.not_allowed is stricter than IBM's documentation (read on 2026-12-31), which allows registers and expressions of up to 32 bits, and copies
EXPRESSION = {"a condition that is not one bit", "a copy of a bit"}
ORDERS = ("written", "sorted")
sys.path[:0] = [K.ROOT]


def whole(circ):
    """circ with a condition that only wraps one bit, as in `if (c)`, written as (bit, 1), and without barriers, which the model does not know."""
    from qiskit.circuit import Clbit, IfElseOp
    from qiskit.circuit.classical import expr
    out = circ.copy_empty_like()
    for i in circ.data:
        if i.operation.name == "barrier":
            continue
        cond = getattr(i.operation, "condition", None)
        if i.operation.name == "if_else" and isinstance(cond, expr.Var) and isinstance(cond.var, Clbit):
            i = i.replace(operation=IfElseOp((cond.var, 1), *i.operation.blocks))
        out.append(i)
    return out


def job(circ):
    """`bits`, `expressions`, or the list of what IBM does not allow."""
    from qiskit.circuit import ClassicalRegister
    wrong = [w for w in K.not_allowed(circ) if w not in EXPRESSION]
    conds = [i.operation.condition for i in circ.data if i.operation.name == "if_else"]
    if any(isinstance(c, tuple) and isinstance(c[0], ClassicalRegister) and c[0].size > 32 for c in conds):
        wrong.append("more than 32 bits")
    return wrong or ("bits" if all(isinstance(c, tuple) for c in conds) and "store" not in circ.count_ops() else "expressions")


def why_not(circ, target):
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit
    n = circ.count_ops().get("if_else", 0)
    if not n:
        return "no conditional left"
    if n > T.MANY:
        return f"{n} conditionals"
    if any(i.operation.name == "if_else" and not i.qubits for i in circ.data):
        return "a conditional without a qubit"
    kind = job(circ)
    return ", ".join(kind) if isinstance(kind, list) else is_isa_circuit(circ, target)


def circuits(old):
    """old: the folder with the outputs of final_21.py from before the change (KEY.final.qpy)."""
    import final_21 as F
    import final_compare  # noqa: F401  sets the paths
    import physical_search as P
    from qiskit import qpy

    from superopt.feedforward_time import length
    from superopt.kingston import BACKEND as fake
    from superopt.time_order import in_time_order, same_circuit
    found, left_out = [], []
    for c in F.listed():
        if c.get("clock") != "ibm" or c["key"] == LEFT_OUT:
            continue
        mine = []
        for arm in ("o3", "ours"):
            try:
                if arm == "o3":
                    circ = P.plain(P.load(os.path.join(P.PRE, c["key"])), 0)[0]
                else:
                    with open(os.path.join(old, f"{c['key']}.final.qpy"), "rb") as fh:
                        circ = qpy.load(fh)[0]
                circ = whole(circ)
                why = why_not(circ, fake.target) or ("the same circuit as O3's" if circ in mine else None)
                moved = None if why else in_time_order(circ, fake.target)
            except Exception as e:
                why = f"{type(e).__name__}: {e}"[:120]
            if why:
                left_out.append([c["key"], arm, why])
                continue
            assert same_circuit(circ, moved)
            mine.append(circ)
            us = [round(length(x, fake.target)[0] * 1e6, 3) for x in (circ, moved)]
            found.append(({"key": c["key"], "arm": arm, "family": c["family"], "job": job(circ), "conditionals": circ.count_ops()["if_else"], "predicted_us": dict(zip(ORDERS, us)),
                           "group": "changed" if us[1] <= (1 - NEAR) * us[0] else "alike"}, circ, moved))
    alike = sorted((f for f in found if f[0]["group"] == "alike" and f[1] != f[2]), key=lambda f: hashlib.sha256(f"{f[0]['key']} {f[0]['arm']}".encode()).digest())[:CONTROLS]
    chosen = [f for f in found if f[0]["group"] == "changed"] + alike
    with open(CIRCUITS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
        qpy.dump([x for _, a, b in chosen for x in (a, b)], fh)
    with open(INFO, "w") as fh:
        json.dump({"circuits": [i for i, _, _ in chosen], "left_out": left_out}, fh, indent=1)
        fh.write("\n")
    print(len(chosen), "pairs,", len(chosen) - len(alike), "changed;", len(left_out), "left out")


def stored():
    from qiskit import qpy
    with open(INFO) as fh, gzip.open(CIRCUITS, "rb") as f:
        info, circs = json.load(fh)["circuits"], qpy.load(f)
    return info, [dict(zip(ORDERS, circs[2 * n:2 * n + 2])) for n in range(len(info))]


def plan(backend):
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit
    chip, runs = K.Chip(backend), {"bits": [], "expressions": []}
    for i, pair in zip(*stored()):
        if any(is_isa_circuit(c, backend.target) for c in pair.values()):      # a coupler that is out of use today
            pair = {o: K.place(c, chip) for o, c in pair.items()}
        for o, c in pair.items():
            wrong = why_not(c, backend.target)
            if wrong:
                raise RuntimeError(f"{i['key']} {i['arm']}: {wrong}")
            runs[i["job"]].append((i["key"], f"{i['arm']} {o}", 0, 0, c))
    return [(name, T.SHOTS, r) for name, r in runs.items()], chip


def summary(rows):
    with open(INFO) as fh:
        info = json.load(fh)["circuits"]
    us = {(r["key"], r["arm"]): r["ibm_us"] for r in rows if r.get("ibm_us") is not None}
    table = [{**i, "ibm_us": {o: round(us[i["key"], f"{i['arm']} {o}"], 3) for o in ORDERS}} for i in info if all((i["key"], f"{i['arm']} {o}") in us for o in ORDERS)]
    cut = lambda x: 1 - x["sorted"] / x["written"]      # noqa: E731

    def pairs(some):
        return {"pairs": len(some), "shorter_on_ibm": sum(cut(t["ibm_us"]) > 5e-4 for t in some), "cut_on_ibm": round(100 * float(np.mean([cut(t["ibm_us"]) for t in some])), 2),
                "cut_predicted": round(100 * float(np.mean([cut(t["predicted_us"]) for t in some])), 2)} if some else None

    def errors(some, orders=ORDERS):
        e = [abs(t["predicted_us"][o] / t["ibm_us"][o] - 1) for t in some for o in orders]
        return {"circuits": len(e), "mean": round(float(np.mean(e)), 4), "largest": round(max(e), 4), "within_5_percent": round(float(np.mean([x <= NEAR for x in e])), 3)} if e else None
    changed = [t for t in table if t["group"] == "changed"]
    res = {"changed": pairs(changed), "alike": pairs([t for t in table if t["group"] == "alike"]),
           "changed_by_family": {f: pairs([t for t in changed if t["family"] == f]) for f in sorted({t["family"] for t in changed})},
           "changed_by_arm": {a: pairs([t for t in changed if t["arm"] == a]) for a in ("o3", "ours")},
           "model": errors(table), **{f"model_{o}": errors(table, (o,)) for o in ORDERS}}
    ran = {(t["key"], t["arm"]) for t in table}
    res["refused"] = [f"{i['key']} {i['arm']}" for i in info if (i["key"], i["arm"]) not in ran]
    if any(i["job"] == "bits" and (i["key"], i["arm"]) not in ran for i in info) or len(changed) < LEAST:
        res["claim_1"] = res["claim_2"] = "invalid"
    else:
        c, m = res["changed"], res["model"]
        res["claim_1"] = "holds" if c["shorter_on_ibm"] >= SHARE * c["pairs"] and abs(c["cut_on_ibm"] - c["cut_predicted"]) <= 100 * NEAR else "fails"
        res["claim_2"] = "holds" if m["mean"] <= NEAR and m["within_5_percent"] >= SHARE else "fails"
    print(json.dumps(res, indent=1))
    return {**res, "table": table}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["circuits", "check", "sorted", "fetch", "summary"])
    ap.add_argument("--submit", action="store_true", help="really send the job, after a question")
    ap.add_argument("--old", help="for circuits: the folder with the earlier outputs")
    a = ap.parse_args()
    if a.part == "circuits":
        circuits(a.old)
    elif a.part in ("check", "sorted"):
        service, backend = K.connect()
        jobs, chip = plan(backend)
        K.send(service, backend, chip, "sorted", jobs, a.part == "sorted" and a.submit, T.MOST_SECONDS)
    elif a.part == "fetch":
        K.fetch("sorted")
    else:
        for name in sorted(f for f in os.listdir(os.path.dirname(K.files(""))) if re.fullmatch(r"sorted_\d+_\d+_results\.json\.gz", f)):
            with gzip.open(K.files(name), "rt") as fh:
                res = summary(json.load(fh)["rows"])
            with open(K.files(name.replace("_results.json.gz", "_summary.json")), "w") as fh:
                json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
