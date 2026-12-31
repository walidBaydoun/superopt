"""How much the written order of independent instructions changes the time of a circuit with feed-forward, by the model of IBM's schedule (README Section 16.28).

The seed-0 circuits of O3, of our final version and of O3 on qlin's programs, as they were before every compiler's circuit was written in time order, for the 184 circuits that are timed by IBM's schedule.
Each is written in other ways that only exchange instructions which share no qubit and no written bit: in time order (time_order.in_time_order, checked with same_circuit), by four simple rules
(`level`, `gates`, `ifm`, `late`), and for circuits of at most 1,500 instructions in six random orders. The question behind the four rules and the random orders: is the time order good enough for a
fair comparison, or would one compiler gain more from another order? The answer rests on the model for orders in which it failed its tests (Section 16.29), so it is only a hint.

  python experiments/v2/order_effect.py --part run --old DIR        # DIR: the outputs of final_21.py from before the change (KEY.final.qpy)
  python experiments/v2/order_effect.py --part summary
"""
import argparse
import gzip
import heapq
import json
import os
import random
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "benchmarks")]
ROWS, OUT = (os.path.join(HERE, "results", "order_effect" + e) for e in ("_rows.jsonl.gz", ".json"))
RULES, RANDOM, LARGE = ("level", "gates", "ifm", "late"), 6, 1500


def us(circ):
    import hardware as hw
    from superopt.feedforward_time import length
    return round(length(circ, hw.TARGET)[0] * 1e6, 4)


def another(circ, rule, rng=None):
    """circ in another written order: of the instructions that may come next, the first by the rule."""
    from superopt.feedforward_time import _before, items
    todo = items(circ)
    before, n = _before(todo), len(todo)
    after, left = [[] for _ in todo], [len(b) for b in before]
    for k, b in enumerate(before):
        for p in b:
            after[p].append(k)
    slow = [t.kind in ("measure", "reset") for t in todo]
    level, height = [0] * n, [0] * n
    for k, b in enumerate(before):
        level[k] = max((level[p] + slow[p] for p in b), default=0)
    for k in reversed(range(n)):
        height[k] = max((height[s] + slow[k] for s in after[k]), default=0)
    last, first = {"measure": 1, "if_else": 2, "store": 2}, {"measure": 2, "if_else": 1, "store": 1}
    draw = [rng.random() for _ in todo] if rng else None
    key = {"level": lambda k: (level[k], last.get(todo[k].kind, 0), k), "gates": lambda k: (last.get(todo[k].kind, 0), k), "ifm": lambda k: (first.get(todo[k].kind, 0), k),
           "late": lambda k: (-height[k] + 0.5 * (todo[k].kind == "measure"), k), "random": lambda k: (draw[k], k)}[rule]
    ready, out = [(key(k), k) for k in range(n) if not left[k]], circ.copy_empty_like()
    heapq.heapify(ready)
    while ready:
        k = heapq.heappop(ready)[1]
        out.append(circ.data[todo[k].index[0]])
        for s in after[k]:
            left[s] -= 1
            if not left[s]:
                heapq.heappush(ready, (key(s), s))
    return out


def orders(circ):
    import hardware as hw
    from superopt.time_order import in_time_order, same_circuit
    out = {"written": us(circ)}
    if "if_else" not in circ.count_ops():
        return out
    moved = in_time_order(circ, hw.TARGET)
    assert same_circuit(circ, moved)
    rng = random.Random(0)
    return out | {"time": us(moved)} | {r: us(another(circ, r)) for r in RULES} | ({f"random_{i}": us(another(circ, "random", rng)) for i in range(RANDOM)} if len(circ.data) <= LARGE else {})


def job(args):
    c, old = args
    import final_21  # noqa: F401  sets the paths
    import compare_tools as C
    import physical_search as P
    from qiskit import qpy
    row = {"key": c["key"], "family": c["family"], "set": c["set"]}
    try:
        row["o3"] = orders(P.plain(P.load(os.path.join(P.PRE, c["key"])), 0)[0])
        with open(os.path.join(old, f"{c['key']}.final.qpy"), "rb") as fh:
            row["final"] = orders(qpy.load(fh)[0])
        found = [orders(P.plain(q, 0)[0]) for n, q in sorted(C.qlin_programs(c["key"]).items()) if "fast" not in n]
        if found:
            row["qlin"] = min(found, key=lambda v: v["written"])
    except Exception as e:                                       # two outputs cannot be read back, some have a measurement inside a conditional
        row["error"] = f"{type(e).__name__}: {e}"[:200]
    return row


def run(old, workers):
    from multiprocessing import get_context

    import final_21 as F
    todo = sorted((c for c in F.listed() if c.get("clock") == "ibm"), key=lambda c: c["key"])
    with get_context("spawn").Pool(workers) as pool, open(ROWS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
        for r in pool.imap(job, [(c, old) for c in todo]):
            fh.write((json.dumps(r) + "\n").encode())


def summary():
    from family_interval import mean_ci
    with gzip.open(ROWS, "rt") as fh:
        rows = [json.loads(line) for line in fh]
    timed, best = (lambda v: v.get("time", v["written"])), (lambda v: min(v.values()))
    res = {"circuits": len(rows), "errors": [[r["key"], r["error"]] for r in rows if "error" in r]}
    for arm in ("o3", "final", "qlin"):
        some = [r[arm] for r in rows if arm in r]
        res[arm] = {"circuits": len(some), "saved_by_the_time_order": round(100 * st.mean(1 - timed(v) / v["written"] for v in some), 2),
                    "saved_more_by_the_best_of_all_orders": round(100 * st.mean(1 - best(v) / timed(v) for v in some), 2)}
    both = [r for r in rows if "o3" in r and "final" in r]
    fams = [r["family"] for r in both]
    res["cut_against_o3"] = {"circuits": len(both), **{name: mean_ci([100 * (1 - f(r["final"]) / f(r["o3"])) for r in both], fams)
                                                      for name, f in (("written", lambda v: v["written"]), ("time_order", timed), ("best_of_all_orders", best))}}
    import ibm_schedules
    chip = {(r["key"], r["arm"]): r["ibm_us"] for kind in ("sorted", "clock") for r in ibm_schedules.only(kind) if r.get("ibm_us")}

    def on_ibm(r, arm, order):                                   # IBM's time where the circuit ran on the chip, the model's elsewhere
        name, us = f"{'ours' if arm == 'final' else arm} ", r[arm].get(order, r[arm]["written"])
        us = chip.get((r["key"], name + "written"), us) if order == "written" or us == r[arm]["written"] else us
        return chip.get((r["key"], name + "sorted"), us) if order == "time" else us
    res["cut_against_o3_with_ibm_times"] = {"circuits_of_o3_on_the_chip": sum((r["key"], "o3 written") in chip for r in both), "of_ours": sum((r["key"], "ours written") in chip for r in both),
                                            "written": mean_ci([100 * (1 - on_ibm(r, "final", "written") / on_ibm(r, "o3", "written")) for r in both], fams),
                                            "time_order": mean_ci([100 * (1 - on_ibm(r, "final", "time") / on_ibm(r, "o3", "time")) for r in both], fams)}
    res["longer_than_o3"] = {name: sorted(r["key"] for r in both if f(r["final"]) > f(r["o3"]) * 1.0005) for name, f in (("written", lambda v: v["written"]), ("time_order", timed))}
    changed = [r for r in both if min(timed(r[a]) / r[a]["written"] for a in ("o3", "final")) < 0.95]
    res["changed_by_more_than_5_percent"] = {"circuits": len(changed), "written": round(100 * st.mean(1 - r["final"]["written"] / r["o3"]["written"] for r in changed), 1),
                                             "time_order": round(100 * st.mean(1 - timed(r["final"]) / timed(r["o3"]) for r in changed), 1)}
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=("run", "summary"), required=True)
    p.add_argument("--old")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(a.old, a.workers) if a.part == "run" else summary()
