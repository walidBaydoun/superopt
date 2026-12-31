"""Does a shorter time alone give better answers on the real ibm_kingston? And does IBM keep the order of a circuit written in time order?
(README Section 16.18)

The chip tests of Section 16.16 compared our circuits with O3's, which differ in time and in gates, so they cannot say what the time is worth. Here the
same circuit runs twice, once as fast as it can and once with waiting added until it takes as long as O3's.

Fixed before any run on the chip:

CIRCUITS    the circuits of Section 16.16, seeds 0, 1 and 2, compiled as they were there. random_blocks_10_2 is left out, because ours still has a conditional
            there and waiting around a conditional is not under our control. That leaves 11; ours have more CZ gates than O3's on 4 of them.
ARMS        fast    our circuit, every start time as in the usual schedule (as soon as possible, all final readouts together, as IBM does it)
            slow    the same circuit on the same qubits, the same gates in the same order, every start time multiplied by one factor, so that the waiting is spread
                    evenly from the first gate to the final readout. The factor makes it longer by O3's length minus ours on IBM's schedule of 2026-12-27.
                    Both arms have their waiting written out as delay instructions and differ only in those.
            o3      O3's circuit, to see how much of our lead is time
            fast and slow use the qubits that kingston_run.place picks for ours that day, o3 those it picks for O3's.
RUNS        1,000 shots each, twice: o3 fast slow, then slow fast o3, next to each other. No error suppression or mitigation.
MEASURE     answer quality as in Section 16.16. For each circuit the mean over the seeds, both passes together.
CLAIM       A shorter time alone gives better answers: the mean of fast - slow over the 11 circuits is above 0 with its 95% interval (bootstrap over
            circuits), and fast is better on more than half of them. If the interval includes 0 the claim is "not shown", if it lies below 0 "fails".
VALID       only if on IBM's schedule every slow circuit is within 5% of its O3 circuit's length, and every fast one within 5% of ours without delays.
            Otherwise the waiting was not what was planned, and the result is reported as invalid.
ALSO        without a claim: slow - o3 (what is left at equal time: gates, choice of qubits), and time's share of the lead, (fast - slow) / (fast - o3).
LIMITS      The circuits were chosen because ours were shorter, and all ran on the chip before. The result is about waiting spread evenly, one chip, one day.

ORDER       Three circuits with 16 to 18 conditionals, each in the order in which a compiler left it and in time order (superopt/time_order.py), 100 shots, one
            run each, for IBM's schedule only. The compiler KEEPS the order if for all three the schedule of the sorted circuit is nearer to the length predicted for
            it than to the length predicted for the written order; it does not if this is so for none; otherwise the answer is mixed.
            The repetition codes, where the order matters most, cannot be tested: ours condition on an XOR of bits, which IBM's documentation does not allow for.

NOTHING IS SENT TO THE CHIP unless --submit is given and the question that follows is answered with RUN.

  python experiments/v2/kingston_wait.py --part order              # cloud, once: writes the circuits of ORDER (after order_test.py --part run)
  python experiments/v2/kingston_wait.py --part rehearse           # a simulation with the noise of the stored calibration, no account
  python experiments/v2/kingston_wait.py --part check              # today's calibration, chip time. Sends nothing
  python experiments/v2/kingston_wait.py --part wait --submit      # three jobs
  python experiments/v2/kingston_wait.py --part fetch
  python experiments/v2/kingston_wait.py --part summary
"""
import argparse
import gzip
import json
import os
import random
import re
import sys

import numpy as np

import kingston_run as K

ARMS, LEFT_OUT, SEEDS = ("o3", "fast", "slow"), "parity_random_blocks_10_2", (0, 1, 2)
SHOTS, PASSES, ORDER_SHOTS, REHEARSAL_SHOTS, MOST_SECONDS = 1000, 2, 100, 1000, 170
OFF = 0.05                                                           # how far a schedule may be from the planned length
BEFORE = os.path.join(K.RESULTS, "kingston_run_2_results.json.gz")    # IBM's schedules of 2026-12-27
ORDER = {"dynamic_dynamarq_tfim_3_4": "o3", "dynamic_stim_color_code_3_3": "ours", "dynamic_textbook_random_blocks_10_4": "ours"}
ORDER_CIRCUITS, ORDER_INFO = (os.path.join(K.RESULTS, "kingston_wait_order." + e) for e in ("qpy.gz", "json"))


# ---------- the waiting ----------

def with_waits(circ, target, extra):
    """circ with explicit delays, `extra` seconds longer than its usual schedule, every start time multiplied by the same factor."""
    log, last = [], {}
    K.timeline(circ, target, log=log)
    for n, i in enumerate(circ.data):
        if i.operation.name not in ("rz", "sx", "x", "cz", "measure"):
            raise ValueError(f"{i.operation.name}: only gates and readouts can be moved in time")
        for q in K._index(circ, i.qubits):
            last[q] = n
    ticks = lambda t: round(t / target.dt)                            # noqa: E731
    final = {n for n, i in enumerate(circ.data) if i.operation.name == "measure" and last[K._index(circ, i.qubits)[0]] == n}
    readout = max(ticks(log[n][0]) for n in final)
    if any(ticks(log[n][1]) > readout for n in range(len(log)) if n not in final):
        raise ValueError("something runs after the final readout has begun")
    factor = (readout + ticks(extra)) / readout
    out, free = circ.copy_empty_like(), {}
    for n, (i, (start, end)) in enumerate(zip(circ.data, log)):
        if i.operation.name != "rz":                                 # takes no time, so it needs no place in it
            start, end = ticks(start), ticks(end)
            at = round(factor * (readout if n in final else start))
            for q in K._index(circ, i.qubits):
                if at > free.get(q, 0):
                    out.delay(at - free.get(q, 0), q, unit="dt")
                free[q] = at + end - start
        out.append(i)
    return out


def extra_time():
    """{(key, seed): seconds that O3's circuit took longer than ours on IBM's schedule}"""
    with gzip.open(BEFORE, "rt") as fh:
        us = {(r["key"], r["arm"], r["seed"]): r["ibm_us"] for r in json.load(fh)["rows"]}
    return {(k, s): (us[k, "o3", s] - us[k, "ours", s]) * 1e-6 for k, a, s in us if a == "ours" and k != LEFT_OUT}


# ---------- order ----------

def order_circuits():
    """Written once, with the lengths that superopt/time_order.py predicts."""
    from qiskit import qpy
    sys.path[:0] = [K.ROOT]
    from superopt.kingston import BACKEND as fake
    from superopt.time_order import in_time_order, same_circuit, written_duration
    circs, info = [], []
    for key, arm in ORDER.items():
        if arm == "o3":
            circ = K.stored()[0][key, "o3", 0]
        else:
            with open(os.path.join(K.ROOT, "experiments", "checkpoints", "v2", "order_test_outputs", f"{key}_0_ours.qpy"), "rb") as fh:
                circ = qpy.load(fh)[0]
        moved = in_time_order(circ, fake.target)
        assert same_circuit(circ, moved) and not K.not_allowed(circ)
        circs += [circ, moved]
        info.append({"key": key, "arm": arm, "conditionals": circ.count_ops()["if_else"],
                     "predicted_us": {n: round(written_duration(c, fake.target) * 1e6, 3) for n, c in (("written", circ), ("sorted", moved))}})
    with open(ORDER_CIRCUITS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
        qpy.dump(circs, fh)
    with open(ORDER_INFO, "w") as fh:
        json.dump(info, fh, indent=1)
        fh.write("\n")
    print(json.dumps(info, indent=1))


def order_job(chip):
    from qiskit import qpy
    with open(ORDER_INFO) as fh:
        info = json.load(fh)
    with gzip.open(ORDER_CIRCUITS, "rb") as fh:
        circs = qpy.load(fh)
    runs = []
    for c, (one, two) in zip(info, zip(circs[::2], circs[1::2])):
        runs += [(c["key"], "written", 0, 0, K.place(one, chip)), (c["key"], "sorted", 0, 0, K.place(two, chip))]
    return "order", ORDER_SHOTS, runs


# ---------- plan ----------

def plan(backend):
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit
    circs, info = K.stored()
    chip, extra, ready = K.Chip(backend), extra_time(), {}
    for k, s in extra:
        ours = K.place(circs[k, "ours", s], chip)
        ready[k, "o3", s] = K.place(circs[k, "o3", s], chip)
        ready[k, "fast", s], ready[k, "slow", s] = with_waits(ours, chip.target, 0.0), with_waits(ours, chip.target, extra[k, s])
    jobs = []
    for name, dynamic in (("ordinary", False), ("dynamic", True)):
        pairs = sorted((k, s) for k, s in extra if info[k]["dynamic"] == dynamic)
        random.Random(1).shuffle(pairs)
        jobs.append((name, SHOTS, [(k, a, s, p, ready[k, a, s]) for p in range(PASSES) for k, s in pairs for a in (ARMS if p % 2 == 0 else ARMS[::-1])]))
    jobs.append(order_job(chip))
    for _, _, runs in jobs:
        for r in runs:
            wrong = K.not_allowed(r[4]) or is_isa_circuit(r[4], backend.target)
            if wrong:
                raise RuntimeError(f"{r[:3]}: {wrong}")
    return jobs, chip


def show(jobs, chip):
    rows = {}
    for _, _, runs in jobs[:2]:
        for k, a, s, p, c in runs:
            if p == 0:
                rows.setdefault(k, {}).setdefault(a, []).append((K.timeline(c, chip.target)[0] * 1e6, sum(n == "cz" for n, _ in K.walk(c)), chip.expected(c)))
    print(f"\n{'circuit':38} {'time o3 / fast / slow (us)':>28} {'CZ gates o3 / ours':>20} {'rough chance of no error o3 / fast / slow':>43}")
    for k, r in rows.items():
        t, z, e = ([np.mean([x[j] for x in r[a]]) for a in ARMS] for j in range(3))
        print(f"{k:38} {t[0]:12.2f} / {t[1]:5.2f} / {t[2]:5.2f} {z[0]:12.1f} / {z[1]:5.1f} {e[0]:29.2f} / {e[1]:.2f} / {e[2]:.2f}")
    print("(O3's tfim_3_4 is longer on IBM's schedule than here, because its conditionals wait for each other; slow has IBM's length)")


# ---------- results ----------

def summary(rows):
    info = {c["key"]: c for c in json.load(open(K.INFO))["circuits"]}
    both, per, extra = {}, {}, extra_time()
    with gzip.open(BEFORE, "rt") as fh:
        plain = {(r["key"], r["seed"]): r["ibm_us"] for r in json.load(fh)["rows"] if r["arm"] == "ours"}
    for r in rows:
        if r["arm"] in ARMS:
            both.setdefault((r["key"], r["arm"], r["seed"]), []).append(r)
    for (k, a, s), parts in both.items():
        counts = {}
        for r in parts:
            for bits, n in r["counts"].items():
                counts[bits] = counts.get(bits, 0) + n
        per.setdefault(k, {})[a, s] = {"f": K.fidelity(counts, info[k]["answer"], info[k]["answer_bits"]), "ibm_us": parts[0].get("ibm_us")}
    table, wrong = [], []
    for k, r in per.items():
        f = {a: float(np.mean([r[a, s]["f"] for s in SEEDS])) for a in ARMS}
        us = {a: [r[a, s]["ibm_us"] for s in SEEDS] for a in ARMS}
        for s in SEEDS:
            if us["o3"][s] is not None:
                wrong += [[k, s, a, us[a][s], round(want, 3)] for a, want in (("slow", us["o3"][s]), ("fast", plain[k, s])) if abs(us[a][s] / want - 1) > OFF]
        table.append({"key": k, "more_cz": info[k]["cz"]["ours"] > info[k]["cz"]["o3"], "extra_us": round(float(np.mean([extra[k, s] for s in SEEDS])) * 1e6, 2),
                      **{f"f_{a}": round(f[a], 4) for a in ARMS}, "time_alone": f["fast"] - f["slow"], "rest": f["slow"] - f["o3"],
                      "time_alone_by_seed": [round(r["fast", s]["f"] - r["slow", s]["f"], 4) for s in SEEDS],
                      **{f"ibm_us_{a}": round(float(np.mean(us[a])), 3) if us[a][0] is not None else None for a in ARMS}})
    table.sort(key=lambda t: -t["extra_us"])
    gains = [t["time_alone"] for t in table]
    low, high = K.interval(gains)
    better = sum(g > 0 for g in gains)
    lead = np.mean([t["f_fast"] - t["f_o3"] for t in table])
    timed = all(t["ibm_us_o3"] is not None for t in table)
    res = {"time_alone": {"mean": round(float(np.mean(gains)), 4), "ci95": [low, high], "fast_better": better, "circuits": len(gains)},
           "rest_at_equal_time": {"mean": round(float(np.mean([t["rest"] for t in table])), 4), "ci95": K.interval([t["rest"] for t in table])},
           "lead_over_o3": round(float(lead), 4), "share_of_time": round(float(np.mean(gains) / lead), 3) if lead > 0 else None,
           "more_cz_only": round(float(np.mean([t["time_alone"] for t in table if t["more_cz"]])), 4),
           "schedules_off": wrong if timed else "no schedule",
           "verdict": "invalid" if timed and wrong else "holds" if low > 0 and 2 * better > len(gains) else "fails" if high < 0 else "not shown"}
    print(f"{'circuit':38} {'added us':>8} {'quality o3 / fast / slow':>26} {'time alone':>10} {'rest':>7} {'IBM us o3 / fast / slow':>25}")
    for t in table:
        us = " / ".join("-" if t[f"ibm_us_{a}"] is None else f"{t[f'ibm_us_{a}']:.2f}" for a in ARMS)
        print(f"{t['key']:38} {t['extra_us']:8.2f} {t['f_o3']:10.3f} / {t['f_fast']:.3f} / {t['f_slow']:.3f} {t['time_alone']:+10.3f} {t['rest']:+7.3f} {us:>25}")
    order = order_summary([r for r in rows if r["arm"] in ("written", "sorted")])
    if order:
        res["order"] = order
    print(json.dumps(res, indent=1))
    return {**res, "circuits": table}


def order_summary(rows):
    if not rows:
        return None
    with open(ORDER_INFO) as fh:
        info = json.load(fh)
    us = {(r["key"], r["arm"]): r["ibm_us"] for r in rows}
    table = [{**c, "ibm_us": {a: us[c["key"], a] for a in ("written", "sorted")}} for c in info]
    kept = [abs(t["ibm_us"]["sorted"] - t["predicted_us"]["sorted"]) < abs(t["ibm_us"]["sorted"] - t["predicted_us"]["written"]) for t in table]
    return {"ibm_keeps_the_order": "yes" if all(kept) else "no" if not any(kept) else "mixed", "circuits": table}


# ---------- rehearsal ----------

def rehearse(workers):
    from concurrent.futures import ProcessPoolExecutor
    sys.path[:0] = [K.ROOT]
    from superopt.kingston import BACKEND as fake
    jobs, chip = plan(fake)
    show(jobs, chip)
    print("\nestimates of chip time:", [round(s, 1) for s in K.seconds(fake, jobs)], "s")
    parts = [(REHEARSAL_SHOTS, runs[i::4 * workers]) for _, _, runs in jobs[:2] for i in range(4 * workers)]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for got in pool.map(K._simulated, parts) for r in got]
    print("\nTHIS IS A SIMULATION, NOT A RESULT")
    return summary(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["order", "rehearse", "check", "wait", "fetch", "summary"])
    ap.add_argument("--submit", action="store_true", help="really send the jobs, after a question")
    ap.add_argument("--workers", type=int, default=4, help="processes of the rehearsal")
    a = ap.parse_args()
    if a.part == "order":
        order_circuits()
    elif a.part == "rehearse":
        with open(os.path.join(K.RESULTS, "kingston_wait_rehearsal.json"), "w") as fh:
            json.dump({"note": "a simulation with the stored calibration's noise, not a hardware result", **rehearse(a.workers)}, fh, indent=1)
            fh.write("\n")
    elif a.part in ("check", "wait"):
        service, backend = K.connect()
        jobs, chip = plan(backend)
        show(jobs, chip)
        K.send(service, backend, chip, "wait", jobs, a.part == "wait" and a.submit, MOST_SECONDS)
    elif a.part == "fetch":
        K.fetch("wait")
    else:
        found = sorted(f for f in os.listdir(os.path.dirname(K.files(""))) if re.fullmatch(r"wait_\d+_\d+_results\.json\.gz", f))
        if not found:
            raise SystemExit("No results yet: --part fetch first")
        for name in found:
            print("\n" + name)
            with gzip.open(K.files(name), "rt") as fh:
                res = summary(json.load(fh)["rows"])
            with open(K.files(name.replace("_results.json.gz", "_summary.json")), "w") as fh:
                json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
