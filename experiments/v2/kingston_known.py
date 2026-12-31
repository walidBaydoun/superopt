"""The final version 2.1 against Qiskit's level 3 on the real ibm_kingston, on known algorithms (README Section 16.27)

No chip run so far has the step on the slowest path (Section 16.24), and the test that nobody picked for (Section 16.22) had random circuits only. There, with feed-forward alone, better
answers were not shown. This test has known algorithms, half of them with feed-forward. The rules were committed before the circuits were chosen and compiled for the chip.

CIRCUITS    From the 615 circuits of the final comparison (results/final_21_circuits.json), by a rule that sees the program and level 3's circuit, never ours:
            at most 12 qubits; no random circuit (critical_test.RANDOM); not one of the 12 circuits of the first chip test (Section 16.16);
            at most 64 possible answers, a uniform guess has fidelity at most 0.5; level 3's circuit within IBM's documented rules, at most 100 conditionals, and with a rough chance of 0.30 to 0.90
            of no error on its best qubits of the stored calibration.
            N = 20 of each kind, "feedback" (the program or level 3's circuit has a conditional) and "plain" (neither has), in the order of a hash of the name, each algorithm
            once and at most 8 from one library. The answer is the measurement of every qubit at the end, as in Section 16.16 (kingston_test.with_answer).
            Not blind: the modeled times of these programs are in Section 16.25 already. What nobody has seen is an answer of the chip.
ARMS        o3        level 3 and its four unused passes for dynamic circuits, seed 0
            old       search_times(feedforward=True, accept=...) without the step on the slowest path, seed 0; gates=4 if the program has a conditional
            final     the same with critical=True: version 2.1 as in the paper. accept: IBM's documented rules, so the rules that write a copy of a bit are left out in both
            Arms with the same circuit share one run. All go on qubits of the day by the same step (kingston_run.place).
RUNS        SHOTS shots each, twice, the arms next to each other: A B C, then C B A. NEW: the second pass is on other qubits, the best ones without any qubit that the arm's first pass
            uses. In Section 16.22 one bad spot of the chip that the calibration did not show moved the result; now it can spoil at most one of the two passes of a circuit.
            On two days, the second whatever the first one shows. No error suppression or mitigation.
MEASURE     answer quality as in Section 16.16: 1 for the exact distribution, 0 for a uniform guess; the mean over the two passes and the days. gain = final - o3
CLAIMS      1. The mean gain over the 40 circuits is above 0, with its whole 95% interval (20,000 resamples of circuits). Otherwise it fails.
            2. Judged only if 1 holds: the same for the 20 circuits with feed-forward.
ALSO        without a claim: the step alone (final - old) in answers and on IBM's schedule; each kind, each day, each pass; wins and losses; the largest losses; the circuits
            where ours has more CZ gates.
VALID       A day counts if all its jobs return complete results. If only one day can be run, the claims are judged on it and the report says so. No circuit is removed after
            results are seen.
LIMITS      One chip, two days, at most 12 qubits, one seed. The step gains most on larger circuits (Section 16.24), which the chip cannot answer well enough to compare.

NOTHING IS SENT TO THE CHIP unless --submit is given and the question that follows is answered with RUN.

  python experiments/v2/kingston_known.py --part choose --workers 4      # cloud, once: chooses, compiles and checks the circuits (needs the inputs of final_21.py)
  python experiments/v2/kingston_known.py --part rehearse                # a simulation with the noise of the stored calibration, no account
  python experiments/v2/kingston_known.py --part check                   # today's calibration, chip time. Sends nothing
  python experiments/v2/kingston_known.py --part day --submit            # one day: two jobs
  python experiments/v2/kingston_known.py --part fetch
  python experiments/v2/kingston_known.py --part summary
"""
import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import random
import re

import numpy as np

import kingston_run as K
import kingston_random as R

N, KINDS, ARMS = 20, ("plain", "feedback"), ("o3", "old", "final")
MAX_QUBITS, CHANCE, PER_LIBRARY, GATES = 12, (0.30, 0.90), 8, 4
SHOTS, PASSES, DAYS, MOST_ESTIMATE, MOST_SECONDS = 750, 2, 2, 78, 140          # MOST_SECONDS: IBM's own stop, 1.5 times the estimate and 10 s for each job
REHEARSAL_SHOTS = 100
LIBRARIES = "revlib feynman qualtran pennylane dynamarq textbook veriq graphix stim qasmbench mqt bqcp".split()              # the rest is from Qiskit's library
CIRCUITS, INFO = (os.path.join(K.RESULTS, "kingston_known_circuits." + e) for e in ("qpy.gz", "json"))


# ---------- circuits (cloud only) ----------

def digest(key):
    return hashlib.sha256(f"kingston_known/{key}".encode()).hexdigest()


def library(key):
    return next((x for x in LIBRARIES if x in key), "qiskit")


def algorithm(family):
    import critical_test as C
    family = re.sub(r"^(mqt|qasmbench)_", "", family)
    return C.SAME.get(family, family)


def listed():
    import critical_test as C
    with open(os.path.join(K.RESULTS, "final_21_circuits.json")) as fh:
        circs = json.load(fh)
    with open(K.INFO) as fh:
        before = {c["key"] for c in json.load(fh)["circuits"]}
    return sorted((c for c in circs if c["qubits_used"] <= MAX_QUBITS and algorithm(c["family"]) not in C.RANDOM and c["key"] not in before), key=lambda c: digest(c["key"]))


def baseline(c):
    """Level 3's circuit and why the circuit is left out, if it is."""
    import final_compare  # noqa: F401  first: sets the paths
    import kingston_test as T
    import physical_search as P

    from superopt.kingston import BACKEND
    row = {"key": c["key"], "algorithm": algorithm(c["family"]), "library": library(c["key"])}
    program = P.load(os.path.join(P.PRE, c["key"]))
    if program.count_ops().get("if_else", 0) > R.MANY:                          # IBM refuses it, and its exact answer takes too long to compute
        return {**row, "out": "too many conditionals"}, None
    try:
        circ, exact, bits = T.with_answer(program, c["key"])
    except Exception as e:                                                      # a conditional that cannot be written as single-bit ones, or too large to simulate
        return {**row, "out": f"no answer: {type(e).__name__}"}, None
    uniform = sum(math.sqrt(p / 2 ** bits) for p in exact.values()) ** 2
    row |= {"qubits": c["qubits_used"], "answer_bits": bits, "uniform": round(uniform, 4), "answers": len(exact)}
    if len(exact) > R.MAX_ANSWERS or uniform > R.MAX_UNIFORM:
        return {**row, "out": "too many answers" if len(exact) > R.MAX_ANSWERS else "answer near uniform"}, None
    o3 = P.plain(circ, 0)[0]
    row["kind"] = KINDS[any("if_else" in x.count_ops() for x in (circ, o3))]
    if not R.accept(o3):
        return {**row, "out": "level 3's circuit outside IBM's rules"}, None
    chip = K.Chip(BACKEND)
    row["chance_o3"] = round(chip.expected(K.place(o3, chip)), 4)
    if not CHANCE[0] <= row["chance_o3"] <= CHANCE[1]:
        return {**row, "out": "chance of no error " + ("below 0.30" if row["chance_o3"] < CHANCE[0] else "above 0.90")}, None
    return {**row, "answer": exact}, (circ, o3)


def chosen(rows):
    """The keys of the circuits that run, by the rule of the docstring. rows: in the order of the hash."""
    out = []
    for kind in KINDS:
        mine = []
        for r in rows:
            if "out" not in r and r["kind"] == kind and len(mine) < N and r["algorithm"] not in {m["algorithm"] for m in mine} \
                    and sum(m["library"] == r["library"] for m in mine) < PER_LIBRARY:
                mine.append(r)
        out += [m["key"] for m in mine]
    return out


def ours(args):
    """Both our circuits, and all arms checked against the exact answer, before and after both placements."""
    row, (circ, o3) = args
    import final_compare  # noqa: F401  first: sets the paths
    import any_angle as A
    import hardware as hw
    import kingston_test as T
    import physical_search as P
    import time_search as TS

    from superopt.feedforward_time import length
    from superopt.kingston import BACKEND
    from superopt.time_search import search_times
    g, chip = P._setup(), K.Chip(BACKEND)
    if "no copies" not in g:
        g["no copies"] = [g[x].without("copy") for x in ("table", "alts")]
    circs, row = {"o3": o3}, {**row, "refused": {}, "cz": {}, "us": {}, "if_else": {}, "distance": {}}
    for arm in ARMS[1:]:
        A._forget()
        circs[arm], _, report = search_times(circ, hw.TARGET, 0, *g["no copies"], measure=TS._measure, gates=GATES if "if_else" in circ.count_ops() else 0, feedforward=True,
                                             accept=R.accept, critical=arm == "final")
        assert R.accept(circs[arm])
        row["refused"][arm] = sum("refused" in c for c in report["candidates"])
    for arm, c in circs.items():
        row["cz"][arm] = sum(n == "cz" for n, _ in K.walk(c))
        row["us"][arm] = round(length(c, hw.TARGET)[0] * 1e6, 3)
        row["if_else"][arm] = c.count_ops().get("if_else", 0)
        row["distance"][arm] = max(R.far(T.answer(x), row["answer"]) for x in (c, *twice(c, chip)))
    row["same_as"] = {a: next(b for b in ARMS if circs[b] == circs[a]) for a in ARMS}                                   # the first arm with the same circuit
    return row, [circs[a] for a in ARMS]


def choose(workers):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from qiskit import qpy
    os.environ.setdefault("SUPEROPT_THREADS", "1")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        seen = list(pool.map(baseline, listed()))
        keys = chosen([r for r, _ in seen])
        done = list(pool.map(ours, [next(s for s in seen if s[0]["key"] == k) for k in keys]))
    with open(CIRCUITS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
        qpy.dump([c for _, circs in done for c in circs], fh)
    rows = [r for r, _ in done]
    with open(INFO, "w") as fh:
        json.dump({"screened": [{k: v for k, v in r.items() if k != "answer"} for r, _ in seen], "circuits": rows}, fh, indent=1)
        fh.write("\n")
    why = [r.get("out", "fits, " + r.get("kind", "")) for r, _ in seen]
    print({w: why.count(w) for w in sorted(set(why))})
    for r in rows:
        print(f"{r['key']:50} {r['kind']:9} {r['qubits']:3} us {r['us']} cz {r['cz']} same as {r['same_as']}")
    print("largest distance from the exact answers:", max(max(r["distance"].values()) for r in rows))


def stored():
    """({(key, arm): circuit}, {key: description})"""
    from qiskit import qpy
    with open(INFO) as fh:
        rows = json.load(fh)["circuits"]
    with gzip.open(CIRCUITS, "rb") as fh:
        circs = iter(qpy.load(fh))
    return {(r["key"], a): next(circs) for r in rows for a in ARMS}, {r["key"]: r for r in rows}


# ---------- plan of a day ----------

def twice(circ, chip):
    """The circuit on the best qubits of the chip, and on the best ones without any of these."""
    first = K.place(circ, chip)
    used = sorted({q for _, qs in K.walk(first) for q in qs})
    rest = copy.copy(chip)
    rest.one, rest.read, rest.two = chip.one.copy(), chip.read.copy(), chip.two.copy()
    rest.one[used] = rest.read[used] = rest.two[used] = rest.two[:, used] = math.inf
    return first, K.place(circ, rest)


def plan(backend):
    """[(job name, shots, [(key, arm, seed, pass, circuit)])]"""
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit
    circs, info = stored()
    chip = K.Chip(backend)
    ready = {(k, a): twice(c, chip) for (k, a), c in circs.items() if info[k]["same_as"][a] == a}
    for k, both in ready.items():
        for c in both:
            wrong = K.not_allowed(c) or is_isa_circuit(c, backend.target)
            if wrong:
                raise RuntimeError(f"{k}: {wrong}")
    jobs = []
    for kind in KINDS:
        keys = sorted(k for k in info if info[k]["kind"] == kind)
        random.Random(0).shuffle(keys)
        jobs.append((kind, SHOTS, [(k, a, 0, p, ready[k, a][p]) for p in range(PASSES) for k in keys for a in (ARMS if p % 2 == 0 else ARMS[::-1]) if (k, a) in ready]))
    return jobs, chip


def show(jobs, chip):
    print(f"\n{'circuit':50} time (us), CZ gates and rough chance of no error: " + ", ".join(ARMS))
    rows = {}
    for _, _, runs in jobs:
        for k, a, _, p, c in runs:
            if p == 0:
                rows.setdefault(k, {})[a] = f"{K.timeline(c, chip.target)[0] * 1e6:6.2f} {sum(n == 'cz' for n, _ in K.walk(c)):4} {chip.expected(c):.2f}"
    for k, r in rows.items():
        print(f"{k:50} " + " | ".join(r.get(a, "   the same    ") for a in ARMS))


def sent_days():
    """The dates on which a day's jobs were sent."""
    return sorted({f.split("_")[1] for f in os.listdir(os.path.dirname(K.files(""))) if re.fullmatch(r"known_\d+_\d+\.json", f)})


def check_or_submit(submit):
    import time
    days = sent_days()
    if submit and (len(days) >= DAYS or time.strftime("%Y%m%d") in days):
        raise SystemExit(f"Not sent: jobs were sent on {', '.join(days)} already, and the plan is {DAYS} days with one set of jobs each.")
    service, backend = K.connect()
    jobs, chip = plan(backend)
    show(jobs, chip)
    total = sum(K.seconds(backend, jobs))
    if submit and total > MOST_ESTIMATE:
        raise SystemExit(f"Not sent: the estimate is {total:.0f} s, more than the {MOST_ESTIMATE} s of the plan.")
    if submit and K.left(service) is None:
        raise SystemExit("Not sent: IBM did not say how much chip time is left. Try again later.")
    K.send(service, backend, chip, "known", jobs, submit, MOST_SECONDS)


# ---------- results ----------

def quality(rows, info):
    """{(key, arm): ([answer quality of each pass], IBM's schedule in us or None)} of one day. Raises if a run is missing."""
    got = {(r["key"], r["arm"], r["pass"]): r for r in rows}
    out = {}
    for key, c in info.items():
        for arm in ARMS:
            runs = [got.get((key, c["same_as"][arm], p)) for p in range(PASSES)]
            if any(r is None or not r["counts"] for r in runs):
                raise ValueError(f"{key}: a run is missing")
            us = [r.get("ibm_us") for r in runs]
            out[key, arm] = [K.fidelity(r["counts"], c["answer"], c["answer_bits"]) for r in runs], float(np.mean(us)) if all(us) else None
    return out


def summary(days):
    """days: {date: rows of that day}. The first two complete days count."""
    info, found, invalid = stored()[1], {}, {}
    for day, rows in sorted(days.items()):
        try:
            found[day] = quality(rows, info)
        except ValueError as e:
            invalid[day] = str(e)
    used = sorted(found)[:DAYS]
    if not used:
        raise SystemExit(f"No complete day: {invalid}")

    def gain(key, new, old, over=None, passes=range(PASSES)):
        return float(np.mean([found[d][key, new][0][p] - found[d][key, old][0][p] for d in over or used for p in passes]))

    def shorter(keys, new, old):
        """The mean change of the length on IBM's schedule, over the circuits that IBM timed: exp of the mean of ln(new / old) and its interval."""
        x = [math.log(found[used[0]][k, new][1] / found[used[0]][k, old][1]) for k in keys if found[used[0]][k, new][1] and found[used[0]][k, old][1]]
        return {"ratio": round(math.exp(np.mean(x)), 4), "ci95": [round(math.exp(v), 4) for v in K.interval(x)], "shorter": sum(v < -5e-4 for v in x), "longer": sum(v > 5e-4 for v in x), "circuits": len(x)} if x else None
    kind = {k: [key for key in info if info[key]["kind"] == k] for k in KINDS}
    res = {"days": used, "invalid_days": invalid, "claim_1": R.group([gain(k, "final", "o3") for k in info]), "claim_2": R.group([gain(k, "final", "o3") for k in kind["feedback"]])}
    first = res["claim_1"]["ci95"][0] > 0
    res["verdict"] = {"1": "holds" if first else "fails", "2": "not judged" if not first else "holds" if res["claim_2"]["ci95"][0] > 0 else "fails"}
    res["plain"] = R.group([gain(k, "final", "o3") for k in kind["plain"]])
    more = [k for k in info if info[k]["cz"]["final"] > info[k]["cz"]["o3"]]
    res["more_cz"] = R.group([gain(k, "final", "o3") for k in more]) if more else None
    changed = [k for k in info if info[k]["same_as"]["final"] == "final"]
    res["step"] = {"answers": R.group([gain(k, "final", "old") for k in changed]), "ibm_schedule": shorter(changed, "final", "old")} if changed else None
    res["ibm_schedule"] = {a: shorter(list(info), a, "o3") for a in ARMS[1:]}
    res["by_day"] = {d: R.group([gain(k, "final", "o3", [d]) for k in info]) for d in used}
    res["by_pass"] = {p: R.group([gain(k, "final", "o3", passes=[p]) for k in info]) for p in range(PASSES)}
    res["circuits"] = sorted(({"key": k, "kind": c["kind"], "gain": round(gain(k, "final", "o3"), 4), "by_day": [[round(gain(k, "final", "o3", [d], [p]), 4) for p in range(PASSES)] for d in used],
                               "step": round(gain(k, "final", "old"), 4), "quality_o3": round(float(np.mean([found[d][k, "o3"][0] for d in used])), 4), "cz": c["cz"],
                               "ibm_us": {a: v and round(v, 3) for a in ARMS for v in (found[used[0]][k, a][1],)}} for k, c in info.items()), key=lambda x: x["gain"])
    print(json.dumps({k: v for k, v in res.items() if k != "circuits"}, indent=1))
    print("largest losses:", [(c["key"], c["gain"]) for c in res["circuits"][:5]])
    return res


def rehearse(workers):
    """One day in simulation, with fewer shots."""
    import sys
    from concurrent.futures import ProcessPoolExecutor
    sys.path[:0] = [K.ROOT]
    from superopt.kingston import BACKEND as fake
    jobs, chip = plan(fake)
    show(jobs, chip)
    print("\nestimates of chip time for one day:", [round(s, 1) for s in K.seconds(fake, jobs)], "s")
    parts = [(name, REHEARSAL_SHOTS, runs[i::4 * workers]) for name, _, runs in jobs for i in range(4 * workers) if runs[i::4 * workers]]
    with ProcessPoolExecutor(workers) as pool:
        rows = [{**r, "job": name} for (name, *_), got in zip(parts, pool.map(K._simulated, [p[1:] for p in parts])) for r in got]
    print("\nTHIS IS A SIMULATION, NOT A RESULT")
    return summary({"simulated": rows})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["choose", "rehearse", "check", "day", "fetch", "summary"])
    ap.add_argument("--submit", action="store_true", help="really send the jobs, after a question")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.part == "choose":
        choose(a.workers)
    elif a.part == "rehearse":
        with open(os.path.join(K.RESULTS, "kingston_known_rehearsal.json"), "w") as fh:
            json.dump({"note": "a simulation with the stored calibration's noise, not a hardware result", **rehearse(a.workers)}, fh, indent=1)
            fh.write("\n")
    elif a.part in ("check", "day"):
        check_or_submit(a.part == "day" and a.submit)
    elif a.part == "fetch":
        K.fetch("known")
    else:
        folder, days = os.path.dirname(K.files("")), {}
        for name in sorted(f for f in os.listdir(folder) if re.fullmatch(r"known_\d+_\d+_results\.json\.gz", f)):
            with gzip.open(K.files(name), "rt") as fh:
                days.setdefault(name.split("_")[1], json.load(fh)["rows"])
        if not days:
            raise SystemExit("No results yet: --part fetch first")
        with open(K.files("known_summary.json"), "w") as fh:
            json.dump(summary(days), fh, indent=1)


if __name__ == "__main__":
    main()
