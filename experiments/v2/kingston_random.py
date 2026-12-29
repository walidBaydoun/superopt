"""Version 2.1 against Qiskit's level 3 on the real ibm_kingston, on random circuits that nobody picked (README Section 16.22)

The earlier chip tests of answer quality (Section 16.16) used 12 circuits that we chose because ours were shorter. Here a fixed rule draws the circuits, and nothing
about our output can keep one out. This file, with the rules, is committed before any circuit is drawn.

DRAW        Two kinds, N = 20 circuits each, taken in order k = 0, 1, 2, ... from random seeds that nothing used before:
            plain     5 to 10 qubits, 5 to 12 gates for each qubit: half CX, half H, S, T or X (no feed-forward)
            feedback  timing_export.mixed: 3 to 10 qubits, 1 to 6 rounds of gates, readouts, resets and conditionals
            The answer is the measurement of every qubit at the end, as in Section 16.16 (kingston_test.with_answer).
            Kept if: at most 64 possible answers, a uniform guess has fidelity at most 0.5, O3's circuit is within IBM's documented rules, and O3's circuit, on
            its best qubits of the stored calibration, has a rough chance of 0.30 to 0.95 of no error. The rule sees O3's circuit only, never ours.
ARMS        o3        level 3 and its four unused passes for dynamic circuits, seed 0
            ours      search_times(feedforward=True, accept=...), seed 0, with the gates option for the circuits with feed-forward. accept: IBM's documented rules
                      (kingston_run.not_allowed), and the rules that write a copy of a bit are left out. Level 3's circuit is one of the candidates, so there
                      is always one that the chip takes.
            Where both arms are the same circuit the gain is 0 and nothing runs.
            Both go on the best qubits of the day by the same step (kingston_run.place).
RUNS        1,000 shots each, twice, next to each other: A B, then B A. On two days, the second whatever the first one shows.
            Job "decoupled": the plain circuits once more, both arms with IBM's dynamical decoupling (its default sequence). IBM does not
            allow it for circuits with conditionals. The other jobs have no error suppression or mitigation.
MEASURE     answer quality as in Section 16.16: 1 for the exact distribution, 0 for a uniform guess. gain = ours - o3 for each circuit, both passes together, mean over the days.
CLAIMS      1. The mean gain over the 40 circuits without error suppression is above 0, with its whole 95% interval (20,000 resamples of circuits). Otherwise it fails.
            2. Judged only if 1 holds: the same for the 20 plain circuits with decoupling in both arms.
ALSO        without a claim: each day, each kind, wins and losses, the largest losses.
VALID       A day counts if all its jobs return complete results. If only one day can be run, the claims are judged on it and the report says so. No circuit is
            removed after results are seen.
LIMITS      One chip, two days, at most 10 qubits. It shows whether the answers are better, not why. The unrestricted outputs of 2.1 (copies of bits, conditions on
            several bits) are not tested.

NOTHING IS SENT TO THE CHIP unless --submit is given and the question that follows is answered with RUN.

  python experiments/v2/kingston_random.py --part draw --workers 4       # cloud, once: draws, compiles and checks the circuits
  python experiments/v2/kingston_random.py --part rehearse               # a simulation with the noise of the stored calibration, no account
  python experiments/v2/kingston_random.py --part check                  # today's calibration, chip time. Sends nothing
  python experiments/v2/kingston_random.py --part day --submit           # one day: three jobs
  python experiments/v2/kingston_random.py --part fetch
  python experiments/v2/kingston_random.py --part summary
"""
import argparse
import gzip
import json
import math
import os
import random
import re

import numpy as np

import kingston_run as K

N, KINDS, SALT, MANY = 20, ("plain", "feedback"), "kingston_random", 100       # MANY: IBM refuses about 120 conditionals and more (Section 16.19)
MAX_ANSWERS, MAX_UNIFORM, CHANCE, GATES = 64, 0.5, (0.30, 0.95), 4
SHOTS, PASSES, DAYS, MOST_ESTIMATE, MOST_SECONDS = 1000, 2, 2, 120, 215        # MOST_SECONDS: IBM's own stop, 1.5 times the estimate and 10 s for each job
REHEARSAL_SHOTS = 100
CIRCUITS, INFO = (os.path.join(K.RESULTS, "kingston_random_circuits." + e) for e in ("qpy.gz", "json"))


# ---------- circuits (cloud only) ----------

def drawn(kind, k, salt=SALT):
    import timing_export as T
    from conditionals_export import seed_of
    from qiskit import QuantumCircuit
    rng = random.Random(seed_of(f"{salt}/{kind}-{k}"))
    if kind == "feedback":
        return T.mixed(k, rng)
    n = rng.randint(5, 10)
    qc = QuantumCircuit(n)
    for _ in range(round(rng.uniform(5, 12) * n)):
        if rng.random() < 0.5:
            qc.cx(*rng.sample(range(n), 2))
        else:
            getattr(qc, rng.choice(("h", "s", "t", "x")))(rng.randrange(n))
    return qc


def accept(circ):
    return not K.not_allowed(circ) and circ.count_ops().get("if_else", 0) <= MANY


def far(a, b):
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def baseline(args):
    """O3's circuit and why the circuit is left out, if it is."""
    kind, k, salt = args
    import final_compare  # noqa: F401  first: sets the paths
    import dynamic_test as D
    import kingston_test as T
    import physical_search as P
    from large_circuits import CLIFFORD_T
    from qiskit import transpile

    from superopt.kingston import BACKEND
    row = {"key": f"{kind}_{k}", "kind": kind}
    pre = transpile(D.finished(drawn(kind, k, salt)), basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=0)
    circ, exact, bits = T.with_answer(pre, row["key"])
    uniform = sum(math.sqrt(p / 2 ** bits) for p in exact.values()) ** 2
    row |= {"qubits": circ.num_qubits, "answer_bits": bits, "uniform": round(uniform, 4), "answers": len(exact)}
    if len(exact) > MAX_ANSWERS:
        return {**row, "out": "too many answers"}, None
    if uniform > MAX_UNIFORM:
        return {**row, "out": "answer near uniform"}, None
    o3 = P.plain(circ, 0)[0]
    if not accept(o3):
        return {**row, "out": "O3's circuit outside IBM's rules"}, None
    chance = K.Chip(BACKEND).expected(K.place(o3, K.Chip(BACKEND)))
    row["chance_o3"] = round(chance, 4)
    if not CHANCE[0] <= chance <= CHANCE[1]:
        return {**row, "out": "O3's chance of no error " + ("below 0.30" if chance < CHANCE[0] else "above 0.95")}, None
    return {**row, "answer": exact}, (circ, o3)


def ours(args):
    """Our circuit, and both arms checked against the exact answer, before and after placement."""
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
    A._forget()
    out, _, report = search_times(circ, hw.TARGET, 0, *g["no copies"], measure=TS._measure, gates=GATES if row["kind"] == "feedback" else 0, feedforward=True, accept=accept)
    assert accept(out)
    row = {**row, "same": out == o3, "refused": sum("refused" in c for c in report["candidates"]), "cz": {}, "us": {}, "if_else": {}, "distance": {}}
    for arm, c in (("o3", o3), ("ours", out)):
        placed = K.place(c, chip)
        row["cz"][arm] = sum(n == "cz" for n, _ in K.walk(c))
        row["us"][arm] = round(length(c, hw.TARGET)[0] * 1e6, 3)
        row["if_else"][arm] = c.count_ops().get("if_else", 0)
        row["distance"][arm] = max(far(T.answer(x), row["answer"]) for x in (c, placed))
    return row, o3, out


def draw(workers, n=N, salt=SALT, circuits=CIRCUITS, info=INFO):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from qiskit import qpy
    os.environ.setdefault("SUPEROPT_THREADS", "1")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    kept, seen = [], []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for kind in KINDS:
            k = have = 0
            while have < n:
                for row, circs in pool.map(baseline, [(kind, j, salt) for j in range(k, k + 4 * workers)]):
                    if have < n:                                     # what comes after the last one kept was not needed
                        seen.append({x: v for x, v in row.items() if x != "answer"})
                        if circs:
                            kept.append((row, circs))
                            have += 1
                k += 4 * workers
        done = list(pool.map(ours, kept))
    with open(circuits, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
        qpy.dump([c for _, a, b in done for c in (a, b)], fh)
    rows = [r for r, _, _ in done]
    with open(info, "w") as fh:
        json.dump({"drawn": seen, "circuits": rows}, fh, indent=1)
        fh.write("\n")
    for kind in KINDS:
        why = [s.get("out", "kept") for s in seen if s["key"].startswith(kind)]
        mine = [r for r in rows if r["kind"] == kind]
        print(kind, {w: why.count(w) for w in sorted(set(why))}, "| same circuit:", sum(r["same"] for r in mine), "| shorter by the model:", sum(r["us"]["ours"] < r["us"]["o3"] for r in mine))
    print("largest distance from the exact answers:", max(max(r["distance"].values()) for r in rows))


def stored():
    """({(key, arm): circuit}, {key: description})"""
    from qiskit import qpy
    with open(INFO) as fh:
        rows = json.load(fh)["circuits"]
    with gzip.open(CIRCUITS, "rb") as fh:
        circs = qpy.load(fh)
    return {(r["key"], a): c for r, pair in zip(rows, zip(circs[::2], circs[1::2])) for a, c in zip(K.ARMS, pair)}, {r["key"]: r for r in rows}


# ---------- plan of a day ----------

def plan(backend):
    """[(job name, shots, [(key, arm, seed, pass, circuit)])]"""
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit
    circs, info = stored()
    chip = K.Chip(backend)
    ready = {(k, a): K.place(c, chip) for (k, a), c in circs.items() if not info[k]["same"]}
    for k, c in ready.items():
        wrong = K.not_allowed(c) or is_isa_circuit(c, backend.target)
        if wrong:
            raise RuntimeError(f"{k}: {wrong}")
    jobs = []
    for name, kind in (("plain", "plain"), ("feedback", "feedback"), ("decoupled", "plain")):
        keys = sorted({k for k, _ in ready if info[k]["kind"] == kind})
        random.Random(0).shuffle(keys)
        jobs.append((name, SHOTS, [(k, a, 0, p, ready[k, a]) for p in range(PASSES) for k in keys for a in (K.ARMS if p % 2 == 0 else K.ARMS[::-1])]))
    return jobs, chip


def sent_days():
    """The dates on which a day's jobs were sent."""
    return sorted({f.split("_")[1] for f in os.listdir(os.path.dirname(K.files(""))) if re.fullmatch(r"random_\d+_\d+\.json", f)})


def check_or_submit(submit):
    import time
    days = sent_days()
    if submit and (len(days) >= DAYS or time.strftime("%Y%m%d") in days):
        raise SystemExit(f"Not sent: jobs were sent on {', '.join(days)} already, and the plan is {DAYS} days with one set of jobs each.")
    service, backend = K.connect()
    jobs, chip = plan(backend)
    K.show(jobs[:2], chip)
    total = sum(K.seconds(backend, jobs))
    if submit and total > MOST_ESTIMATE:
        raise SystemExit(f"Not sent: the estimate is {total:.0f} s, more than the {MOST_ESTIMATE} s of the plan.")
    K.send(service, backend, chip, "random", jobs, submit, MOST_SECONDS, decoupled=("decoupled",))


# ---------- results ----------

def quality(rows, info):
    """{(decoupled, key): gain} of one day; circuits that are the same in both arms have gain 0. Raises if a run is missing."""
    counts = {}
    for r in rows:
        c = counts.setdefault((r["job"] == "decoupled", r["key"], r["arm"]), {"passes": set(), "counts": {}})
        c["passes"].add(r["pass"])
        for bits, n in r["counts"].items():
            c["counts"][bits] = c["counts"].get(bits, 0) + n
    out = {}
    for key, c in info.items():
        for dd in (False, True) if c["kind"] == "plain" else (False,):
            if c["same"]:
                out[dd, key] = 0.0
                continue
            got = [counts.get((dd, key, a)) for a in K.ARMS]
            if any(g is None or len(g["passes"]) != PASSES for g in got):
                raise ValueError(f"{key}: a run is missing")
            o3, mine = (K.fidelity(g["counts"], c["answer"], c["answer_bits"]) for g in got)
            out[dd, key] = mine - o3
    return out


def group(gains):
    return {"mean_gain": round(float(np.mean(gains)), 4), "ci95": K.interval(gains), "better": sum(g > 0 for g in gains), "worse": sum(g < 0 for g in gains), "circuits": len(gains)}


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
    mean = {k: float(np.mean([found[d][k] for d in used])) for k in found[used[0]]}
    pick = lambda g, dd, kind=None: [v for (x, k), v in g.items() if x == dd and kind in (None, info[k]["kind"])]          # noqa: E731
    res = {"days": used, "invalid_days": invalid, "claim_1": group(pick(mean, False)), "claim_2": group(pick(mean, True))}
    first = res["claim_1"]["ci95"][0] > 0
    res["verdict"] = {"1": "holds" if first else "fails", "2": "not judged" if not first else "holds" if res["claim_2"]["ci95"][0] > 0 else "fails"}
    res["by_kind"] = {kind: group(pick(mean, False, kind)) for kind in KINDS}
    res["by_day"] = {d: {"no_suppression": group(pick(found[d], False)), "decoupled": group(pick(found[d], True))} for d in used}
    res["circuits"] = [{"key": k, "decoupled": dd, "gain": round(v, 4), "by_day": [round(found[d][dd, k], 4) for d in used], "same": info[k]["same"], "cz": info[k]["cz"]} for (dd, k), v in sorted(mean.items(), key=lambda x: x[1])]
    print(json.dumps({k: v for k, v in res.items() if k != "circuits"}, indent=1))
    print("largest losses:", [(c["key"], c["decoupled"], c["gain"]) for c in res["circuits"][:5]])
    return res


def rehearse(workers):
    """One day in simulation, with fewer shots. The decoupled job runs without decoupling here: the simulator has no steady errors that it could cancel."""
    import sys
    from concurrent.futures import ProcessPoolExecutor
    sys.path[:0] = [K.ROOT]
    from superopt.kingston import BACKEND as fake
    jobs, chip = plan(fake)
    K.show(jobs[:2], chip)
    print("\nestimates of chip time for one day:", [round(s, 1) for s in K.seconds(fake, jobs)], "s")
    parts = [(name, REHEARSAL_SHOTS, runs[i::4 * workers]) for name, _, runs in jobs for i in range(4 * workers) if runs[i::4 * workers]]
    with ProcessPoolExecutor(workers) as pool:
        rows = [{**r, "job": name} for (name, *_), got in zip(parts, pool.map(K._simulated, [p[1:] for p in parts])) for r in got]
    print("\nTHIS IS A SIMULATION, NOT A RESULT")
    return summary({"simulated": rows})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["draw", "rehearse", "check", "day", "fetch", "summary"])
    ap.add_argument("--submit", action="store_true", help="really send the jobs, after a question")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.part == "draw":
        draw(a.workers)
    elif a.part == "rehearse":
        with open(os.path.join(K.RESULTS, "kingston_random_rehearsal.json"), "w") as fh:
            json.dump({"note": "a simulation with the stored calibration's noise, not a hardware result", **rehearse(a.workers)}, fh, indent=1)
            fh.write("\n")
    elif a.part in ("check", "day"):
        check_or_submit(a.part == "day" and a.submit)
    elif a.part == "fetch":
        K.fetch("random")
    else:
        folder, days = os.path.dirname(K.files("")), {}
        for name in sorted(f for f in os.listdir(folder) if re.fullmatch(r"random_\d+_\d+_results\.json\.gz", f)):
            with gzip.open(K.files(name), "rt") as fh:
                days.setdefault(name.split("_")[1], json.load(fh)["rows"])
        if not days:
            raise SystemExit("No results yet: --part fetch first")
        with open(K.files("random_summary.json"), "w") as fh:
            json.dump(summary(days), fh, indent=1)


if __name__ == "__main__":
    main()
