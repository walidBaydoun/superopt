"""Dynamic circuits timed the way IBM schedules their conditionals (README Section 16.17).

NOT CONFIRMED: a later check on the chip showed that the timing rule used here is wrong in general. Do not use `written` and `sorted`.

IBM's schedules of the chip test (Section 16.16) show that conditionals start in the order in which they are written, and that entering and leaving one
costs 28 ns each. Our time model has neither. superopt/time_order.py has the corrected time and a pass that writes a circuit in time order. This script
checks the corrected time against IBM's schedules and measures what it changes in the comparisons made before. It uses no chip time.

The circuits have all been used before, so this corrects earlier results and is no new evidence that our optimizer is good.

TIMES       usual     the model of all earlier sections
            written   conditionals start in the order in which the tool's output has them (time_order.written_duration)
            sorted    the same after time_order.in_time_order, which every tool could run on its output
CIRCUITS    every dynamic circuit of the dynamic test (Section 16.10), the conditionals test (16.13), the blind test
            (16.7) and the 180-circuit suite (12). Seeds 0, 1 and 2. The optimizer is today's version, not that of each earlier test.
            Circuits with a measurement or reset inside a conditional end in an error and are listed: IBM's chips do not run them either.
ARMS        o3, ours, ours_gates (may use gates in place of feed-forward) and, where its programs are stored, qlin (O3 on the faster of its two)
QUESTIONS   1. How much longer is `written` than `usual`, for each arm? Mean ratio over circuits, and the share of circuits that are more than 5% longer.
            2. Is ours_gates still shorter than qlin on the 50 circuits of the dynamic test when both are timed as `written`? Measure and verdict
               rule of dynamic_test.py. The same for ours without the gates option, and on the other two sets.
            3. How does the cut against O3 change?
            The answers are reported whichever way they go.

The questions were fixed before any run. A first run was stopped after 134 of its rows (most of seed 0) had been looked at: the pass treated two reads of
one bit as if they had to keep their order, so it could not help error-correction circuits, and `written` lacked the 28 ns. In that first run our circuits
for repetition codes were up to 7.8 times longer as `written` than as `usual`. The pass and the time were changed then, the optimizer was not, and all
rows were computed again. So `sorted` was improved with those rows in view; the questions about `written` stand as they were. Comparisons
with `sorted` on both sides are in the summary as an addition.

  python experiments/v2/order_test.py --part chip
  python experiments/v2/order_test.py --part unpack
  python experiments/v2/order_test.py --part run --workers 4
  python experiments/v2/order_test.py --part summary
"""
import argparse
import gzip
import json
import math
import os
import statistics as st
import tarfile
import time
import traceback

import final_compare as F  # first: sets the paths
import blind_test as B
import compare_tools as C
import dynamic_test as D
import physical_search as P
import wide_test as W

SEEDS, GATES = (0, 1, 2), F.GATES
CONDITIONALS = [os.path.join(P.RESULTS, "conditionals_test_" + f) for f in ("circuits.json", "inputs.tgz")]
RAW, ROWS, OUT = os.path.join(P.CKPT, "order_test.jsonl"), os.path.join(P.RESULTS, "order_test_rows.jsonl.gz"), os.path.join(P.RESULTS, "order_test.json")
CHIP = os.path.join(P.RESULTS, "order_test_chip.json")
OUTPUTS = os.path.join(P.CKPT, "order_test_outputs")


# ---------- the corrected time against IBM's schedules ----------

def chip():
    """The 15 compiled circuits with a conditional of the chip test, both days. The model runs with the snapshot's gate times, but with the readout
    time that makes the usual model give the times that were computed on the day (kingston_run.py stored them)."""
    import copy

    import hardware as hw
    import kingston_run as K
    from superopt.time_order import in_time_order, same_circuit, written_duration
    circs, info = K.stored()
    target, table = copy.deepcopy(hw.TARGET), []
    for day, name in (("2026-12-25", "kingston_run_results.json.gz"), ("2026-12-27", "kingston_run_2_results.json.gz")):
        with gzip.open(os.path.join(P.RESULTS, name), "rt") as fh:
            rows = {(r["key"], r["arm"], int(r["seed"])): r for r in json.load(fh)["rows"]}

        def off(ns):
            for p in target["measure"].values():
                p.duration = ns * 1e-9
            return max(abs(K.timeline(c, target)[0] * 1e6 - rows[k]["model_us"]) for k, c in circs.items())
        readout = min(range(2000, 2400, 4), key=off)
        off(readout)
        for k, c in sorted(circs.items()):
            if "if_else" in c.count_ops():
                moved = in_time_order(c, target)
                assert same_circuit(c, moved)
                table.append({"day": day, "key": k[0], "arm": k[1], "seed": k[2], "readout_ns": readout, "ibm_us": rows[k]["ibm_us"],
                              **{n: round(v * 1e6, 3) for n, v in (("usual_us", K.timeline(c, target)[0]), ("written_us", written_duration(c, target)),
                                                                   ("sorted_us", written_duration(moved, target)))}})
    res = {m: {"largest_error": round(max(e), 3), "mean_error": round(st.mean(e), 3)}
           for m in ("usual", "written") for e in [[abs(r[m + "_us"] / r["ibm_us"] - 1) for r in table]]}
    with open(CHIP, "w") as fh:
        json.dump({**res, "circuits": table}, fh, indent=1)
        fh.write("\n")
    print(json.dumps(res))


# ---------- circuits ----------

def listed(path):
    with open(path) as fh:
        return json.load(fh)["circuits"]


def sets():
    """{set: [(key, path of the circuit as given)]}"""
    return {"dynamic_test": [(c["key"], os.path.join(D.ORIG, c["key"] + ".qpy")) for c in D.listed()],
            "conditionals_test": [(c["key"], os.path.join(P.CKPT, "conditionals", "orig", c["key"] + ".qpy")) for c in listed(CONDITIONALS[0])],
            "blind_test": [(c["key"], os.path.join(B.ORIG, c["key"] + ".qpy")) for c in B.circuits("run") if c["dynamic"]],
            "suite": P.circuits()}


def unpack():
    for archive in (D.INPUTS, CONDITIONALS[1], B.INPUTS):
        with tarfile.open(archive) as tar:
            tar.extractall(P.CKPT, filter="data")


# ---------- runs ----------

def times(out, d):
    """The three times of a finished circuit, after a check that sorting only rewrote the order."""
    import hardware as hw
    from superopt.time_order import in_time_order, same_circuit, written_duration
    moved = in_time_order(out, hw.TARGET)
    if not same_circuit(out, moved):
        raise RuntimeError("the pass changed the circuit")
    ops = out.count_ops()
    return {**{n: round(v * 1e9, 1) for n, v in (("usual", d), ("written", written_duration(out, hw.TARGET)), ("sorted", written_duration(moved, hw.TARGET)))},
            "cz": ops.get("cz", 0), "if_else": ops.get("if_else", 0)}


def job(args):
    group, key, path, seed = args
    t = time.perf_counter()
    try:
        import any_angle as A
        import hardware as hw
        import time_search as T
        from qiskit import qpy
        from superopt.time_search import search_times
        pre, g = P.o3_circuit(key, path), P._setup()
        if group == "suite" and not C.is_dynamic(pre):
            return None
        row = {"o3": times(*P.plain(pre, seed)[:2])}
        for arm, gates in (("ours", 0), ("ours_gates", GATES)):
            A._forget()
            out, d, _ = search_times(pre, hw.TARGET, seed, g["table"], g["alts"], measure=T._measure, gates=gates, time_order=False)
            row[arm] = {**times(out, d), "legal": C.legal(out)}
            try:
                os.makedirs(OUTPUTS, exist_ok=True)
                with open(os.path.join(OUTPUTS, f"{key}_{seed}_{arm}.qpy"), "wb") as fh:
                    qpy.dump(out, fh)
            except qpy.QpyError:                           # a condition on a register value of 64 bits; the times do not need the file
                pass
        found = [times(*P.plain(c, seed)[:2]) for n, c in C.qlin_programs(key).items() if "fast" not in n]
        if found:                                          # for every time the program that is faster by that time
            row["qlin"] = {n: min(f[n] for f in found) for n in ("usual", "written", "sorted")}
        return {"set": group, "key": key, "seed": seed, **row, "wall_s": round(time.perf_counter() - t, 1)}
    except Exception as e:
        return {"set": group, "key": key, "seed": seed, "error": f"{type(e).__name__}: {e}"[:300], "traceback": traceback.format_exc()[-1500:]}


def run(workers, only=None):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    import hardware
    hardware.share_threads(workers)
    os.environ.setdefault("SUPEROPT_THREADS", "1")
    done = set()
    if os.path.exists(RAW):
        with open(RAW) as fh:
            done = {(r["key"], r["seed"]) for r in map(json.loads, fh) if "error" not in r}
    todo = [(g, k, p, s) for s in SEEDS for g, cs in sets().items() for k, p in cs if (k, s) not in done and (not only or g in only)]
    t0 = time.time()
    with open(RAW, "a") as fh, ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for n, f in enumerate(as_completed([pool.submit(job, a) for a in todo]), 1):
            r = f.result()
            if r:
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                print(f"{time.time() - t0:6.0f} s {n}/{len(todo)} {r['key']} {r['seed']} {r.get('error', r.get('wall_s'))}", flush=True)


# ---------- summary ----------

def summary():
    import compare_summary as S
    if os.path.exists(RAW):
        with open(RAW) as fh:
            last = {(r["set"], r["key"], r["seed"]): r for r in map(json.loads, fh)}
        with open(ROWS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
            fh.write("".join(json.dumps(last[k]) + "\n" for k in sorted(last)).encode())
    with gzip.open(ROWS, "rt") as fh:
        rows = [json.loads(line) for line in fh]
    good = [r for r in rows if "error" not in r]
    info = {c["key"]: {"group": c["group"], "family": c["family"]} for path in (D.LIST, CONDITIONALS[0]) for c in listed(path)}
    info |= {c["key"]: {"group": "blind", "family": c["family"]} for c in B.circuits("run")}
    arms = ("o3", "ours", "ours_gates", "qlin")
    res = {"runs": len(good), "errors": [[r["key"], r["seed"], r["error"]] for r in rows if "error" in r],
           "not_legal": [[r["key"], r["seed"], a] for r in good for a in ("ours", "ours_gates") if not r[a]["legal"]],
           "sorted_longer_than_written": [[r["key"], r["seed"], a] for r in good for a in arms if a in r and r[a]["sorted"] > r[a]["written"] + 1]}
    for group in dict.fromkeys(r["set"] for r in good):
        mine = [r for r in good if r["set"] == group]
        keys = sorted({r["key"] for r in mine})
        per = {k: [r for r in mine if r["key"] == k] for k in keys}
        one = {"circuits": len(keys), "written_over_usual": {}, "sorted_over_usual": {}, "cut_against_o3": {}}
        for t, a in ((t, a) for t in ("written", "sorted") for a in arms):
            ratio = [st.mean(r[a][t] / r[a]["usual"] for r in rs if r[a]["usual"]) for rs in per.values() if a in rs[0] and rs[0][a]["usual"]]
            if ratio:
                one[t + "_over_usual"][a] = {"mean": round(st.mean(ratio), 4), "largest": round(max(ratio), 3), "over_5_percent": sum(x > 1.05 for x in ratio), "of": len(ratio)}
            if a != "o3" and all(a in rs[0] for rs in per.values()):
                one["cut_against_o3"][a] = {t: round(100 * st.mean(st.mean(1 - r[a][t] / r["o3"][t] for r in rs) for rs in per.values()), 2) for t in ("usual", "written", "sorted")}
        for a in ("ours_gates", "ours"):
            for t in ("usual", "written", "sorted"):
                table = [{"key": k, "half": info[k]["group"], "family": info[k]["family"], "x": st.mean(math.log(r[a][t] / r["qlin"][t]) for r in rs),
                          **S._versus([r[a][t] for r in rs], [r["qlin"][t] for r in rs], [r["o3"][t] for r in rs])}
                         for k, rs in per.items() if "qlin" in rs[0]]
                if table:
                    whole = W.ratio(table)
                    one[f"{a}_against_qlin_{t}"] = {**whole, "verdict": W.verdict(whole)}
        res[group] = one
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["chip", "unpack", "run", "summary"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", help="sets")
    a = ap.parse_args()
    run(a.workers, a.only) if a.part == "run" else {"chip": chip, "unpack": unpack, "summary": summary}[a.part]()


if __name__ == "__main__":
    main()
