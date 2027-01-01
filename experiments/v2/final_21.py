"""The final version of 2.1 on all circuits of the paper, three seeds (README Section 16.25).

The report's tables are for version 2.0 (Sections 16.6, 16.7, 16.9 and 16.10). Since then came the rewrites by parities (16.14), conditionals on several qubits (16.13), the
choice by IBM's schedule (16.21) and the step on the slowest path (16.24). Here the version with all of them runs on the circuits of all those tests, side by side with O3.

This is NO NEW EVIDENCE. The claims were decided in the planned tests of their time (Sections 16.9, 16.10, 16.14, 16.21, 16.23 and 16.24), and parts of 2.1 were tuned on circuits
of the suite and the blind test. Nothing in superopt/ is changed because of these results, and all of them are reported, better or worse.

CIRCUITS    suite 180 (Section 12), blind 97 (16.7), wide 100 (16.9), parity 103 (16.14), dynamic 50 (16.10), conditionals 27 (16.13), if_option 58 (16.23); results/final_21_circuits.json
SEEDS       Planned: 0 to 9, one after the other, and if the run has to stop early, the seeds that are complete count. It was stopped after 0, 1 and 2
CLOCK       Kingston's model (hardware.py). A circuit with a conditional is timed by the model of IBM's schedule (feedforward_time.py) in every arm. One circuit has a conditional
            inside a conditional, which that model cannot time; there every arm is timed by the usual model ("clock" in the list)
ARMS        o3        level 3 with the four extra passes, same seed (physical_search.plain)
            final     search_times(critical=True); with a conditional also gates=4 and feedforward=True, as in the main version of 2.1
            normal    with a conditional: final without gates in place of feed-forward (gates=0)
            option    with a conditional: final with the option for conditionals (conditionals=True, Section 16.23)
            qlin      the dynamic circuits that qlin's search could read: its programs through level 3, the faster of its two inputs, as in Sections 16.6 to 16.23. Its programs for 9
                      circuits of the suite were found after the run had started; --part qlin adds that arm to their rows
            o3_time   suite and blind, the first 5 seeds: the fastest of as many level-3 runs with other seeds as fit in the compile time of `final`, at most 300
            2.1 without the step on the slowest path, for every arm and seed ("without"): the step only adds candidates, so the fastest of the others is what the same run gives
                      without it. Seed 0 also runs `final` without the step (arm `no_step`): the two times have to be equal, and this gives its compile time and its CZs.
                      Added during the run: this fails where a candidate has no proof and is dropped ("unproved" is above 0; first seen on ghz_dynamic_64). --part without compiles
                      those outputs again without the step, and that time counts
            Changed during the run, after 25 heavy circuits with seed 0: 5 of the 20 programs without a conditional came out with one, because some rules measure a CNOT's control first and
                      then set the target by the result. Those outputs were timed by the usual clock, which is too short for them (by IBM's schedule 4% to 51% longer). So
                      search_times(feedforward=True) now compiles such a circuit again without these rules, and --part clock repeats every run of a circuit without a conditional
                      whose output, or whose output without the step at seed 0, has one: the arms `final` and `no_step`, and `rules` where it has one. Its rows replace the old ones, better or
                      worse. All other outputs of circuits without a conditional are the same with that option.
                      Four circuits of the dynamic test (color_code_3_2, 3_3 and 3_4, mlqae_3) have no conditional but resets after measurements, which the four extra passes turn into
                      conditionals, in level 3's outputs as well. They are timed by IBM's schedule in every arm now ("clock" in the list; --part schedule repeats their rows)
            PROOF. Changed after all three seeds were seen: conversion_proof.py gave up on a condition that reads more than 10 bits, so on the dynamic GHZ programs with 32 qubits and
                      more faster candidates were dropped. Now it reads a condition that is one XOR of any number of bits. --part proof compiles every arm of a program with a conditional
                      again that had dropped a candidate for want of a proof, for whatever reason, and its rows replace the old ones, better or worse. The proof is asked only at the end, for
                      the fastest candidate first, so all other outputs stay as they are. The rows that came from the laptop are repeated whole, in the cloud
            ORDER.    Changed after all results were seen, on the word of an outside reader: on IBM's schedule the time of a circuit with a conditional depends on the order in which independent
                      instructions are written, and no compiler here chooses that order. Now every finished circuit of every arm is written in time order, also where that is
                      longer, and timed so (feedforward_time.sorted_order): the model of IBM's schedule failed two tests on circuits as the compilers write them (Sections
                      16.28 and 16.29); the choice about resets in the four extra passes is made by the same clock. --part order repeats all
                      rows of the 184 circuits that are timed by IBM's schedule, all arms and seeds, and its rows replace the old ones, better or worse. All other circuits stay as they are
            router, rules     suite and blind, seed 0, to see where the saving comes from: no rule, no rewrite by parities and no step; then with the rules
            quspect, MIRAGE and version 2.0 are not run again: their stored rows count, since the time of a finished circuit does not depend on the machine
RESULTS     The measures of the report's tables, fixed here before the run:
            cut       100 (1 - ours / O3) at the same seed, per circuit the mean over the seeds, per group the mean over its circuits with a 95% interval (families as units: family_interval.py; until 2026-12-31 Student's t over circuits)
            ratio     exp of the mean over circuits of the mean over seeds of ln(ours / other), 95% interval from 20,000 resamples of whole families within each group (wide_test.ratio);
                      won or lost by more than 0.05%. Against O3, O3 with the same compile time, quspect (its runs of the suite, the blind, the wide and the parity test), MIRAGE (suite),
                      qlin, version 2.0, and final against itself without the step (same seed; the test at the same compile time is Section 16.24's)
            option    against final and qlin on the 58 circuits of Section 16.23, and on all circuits with a conditional; its CZs beside its times
            CZs and compile times of all arms
MACHINES    Changed after the first three rows, for speed and memory only: the laptop runs the light circuits and the cloud machine the heavy ones (HEAVY), each circuit on one machine for
            all seeds. A row has all its arms from the same machine
CHECKS      Every output on Kingston's gates and couplers. Inputs with at most 10 qubits and 12 bits: every output of final, normal and option is simulated against its input, from |0...0>
            and from a random product state. Seed 0: also the outputs with up to 22 qubits (--part verify)

  python experiments/v2/final_21.py --part select            # the list; the inputs are those of the sections above
  python experiments/v2/final_21.py --part run --workers 6 --share light --full-speed      # a laptop with little free memory
  python experiments/v2/final_21.py --part run --workers 4 --share heavy                   # a 4-core cloud machine with 16 GB
  python experiments/v2/final_21.py --part without --workers 4
  python experiments/v2/final_21.py --part clock --workers 6 --share light
  python experiments/v2/final_21.py --part schedule --workers 4
  python experiments/v2/final_21.py --part proof --workers 4
  python experiments/v2/final_21.py --part order --workers 4 --seeds 3
  python experiments/v2/final_21.py --part qlin
  python experiments/v2/final_21.py --part verify --workers 4
  python experiments/v2/final_21.py --part summary
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS, TIME_SEEDS, TIMED = 10, 5, ("suite", "blind")
DYNAMIC = {"gates": 4, "feedforward": True}
CHECK_QUBITS, CHECK_BITS, WIDEST, PATIENCE = 10, 12, 22, 600
HUGE = "qec_repetition11"                                            # more than 5 GB of memory each, so only one of them at once
HEAVY = 150                                                          # processor seconds on the cloud machine from which on a circuit counts as heavy
FRESH = 40                                                           # jobs after which a worker is replaced, for its memory


def files():
    import final_compare  # noqa: F401  first: sets the paths
    import physical_search as P
    return {k: os.path.join(P.RESULTS, "final_21" + v) for k, v in {"list": "_circuits.json", "rows": "_rows.jsonl.gz", "verify": "_verify.json", "out": ".json", "suite_qlin": "_qlin_suite.tgz"}.items()} | {
        "raw": os.path.join(P.CKPT, "final_21.jsonl"), "raw_qlin": os.path.join(P.CKPT, "final_21_qlin.jsonl"), "raw_without": os.path.join(P.CKPT, "final_21_without.jsonl"),
        "raw_clock": os.path.join(P.CKPT, "final_21_clock.jsonl"), "raw_schedule": os.path.join(P.CKPT, "final_21_schedule.jsonl"),
        "raw_proof": os.path.join(P.CKPT, "final_21_proof.jsonl"), "raw_order": os.path.join(P.CKPT, "final_21_order.jsonl"), "outputs": os.path.join(P.CKPT, "final_21")}


def listed():
    with open(files()["list"]) as fh:
        return json.load(fh)


# ---------- circuits ----------

def select():
    f = files()
    import blind_test as B
    import hardware as hw
    import mapping_search as M
    import physical_search as P
    from superopt.feedforward_time import length
    found = [{"key": k, "set": "suite", "group": "design" if k in M.DEVELOP else "outside", "family": re.sub(r"_\d+$", "", k)} for k, _ in P.circuits()]
    found += [{"key": c["key"], "set": "blind", "group": c["source"], "family": c["family"]} for c in B.circuits("run")]
    for name in ("wide", "parity", "dynamic", "conditionals", "if_option"):
        with open(os.path.join(P.RESULTS, name + "_test_circuits.json")) as fh:
            circs = json.load(fh)
        found += [{"key": c["key"], "set": name, "group": c.get("half", c.get("group")), "family": c["family"]} for c in (circs["circuits"] if isinstance(circs, dict) else circs)]
    cost = {}                                                        # only for the order of the jobs and for the memory
    for name, arm in (("merged_test", "merged"), ("critical_test", "new")):
        with gzip.open(os.path.join(P.RESULTS, name + "_rows.jsonl.gz"), "rt") as fh:
            for r in map(json.loads, fh):
                if r["seed"] == 0 and r["arm"] == arm and "error" not in r:
                    cost[r["key"]] = r["cpu"] if "cpu" in r else 1.8 * r.get("ours_gates", r["ours"])["s"]
    for c in found:
        circ = P.load(os.path.join(P.PRE, c["key"]))
        c["conditional"], c["qubits"], c["bits"] = "if_else" in circ.count_ops(), circ.num_qubits, circ.num_clbits
        c["qubits_used"] = len({q for i in circ.data if i.operation.name != "barrier" for q in i.qubits})
        c["ops"], c["cost"] = circ.size(), round(cost.get(c["key"], 600), 1)
        usual = P.plain(circ, 0)[0]
        if c["conditional"] or "if_else" in usual.count_ops():
            try:
                length(usual, hw.TARGET)
                c["clock"] = "ibm"
            except KeyError:
                c["clock"] = "usual"
    with open(f["list"], "w") as fh:
        json.dump(found, fh, indent=1)
        fh.write("\n")
    for s in dict.fromkeys(c["set"] for c in found):
        part = [c for c in found if c["set"] == s]
        print(s, len(part), "circuits,", sum(c["conditional"] for c in part), "with a conditional,", round(sum(c["cost"] for c in part)), "s,", sum(c["cost"] >= HEAVY for c in part), "heavy")
    print("timed by the usual model:", [c["key"] for c in found if c.get("clock") == "usual"])


# ---------- runs ----------

def described(out, end, s):
    from superopt.physical_search import gate_pairs
    return {"ns": round(end * 1e9, 1), "s": round(s, 3), "cz": sum(1 for _ in gate_pairs(out)), "if_else": out.count_ops().get("if_else", 0)}


def level_3(circ, seed, ibm):
    """(circuit, seconds on the device, compile seconds) of O3; ibm: timed by the model of IBM's schedule, in time order."""
    import hardware as hw
    import physical_search as P
    from superopt.feedforward_time import fastest
    if not ibm:
        return P.plain(circ, seed)
    from qiskit import transpile
    t = time.perf_counter()
    out = transpile(circ, target=hw.TARGET, optimization_level=3, seed_transpiler=seed)
    s = time.perf_counter() - t
    return *fastest(out, hw.TARGET), s


def qlin_arm(key, seed, ibm):
    """O3 on qlin's programs of a circuit, the fastest; None if there are none."""
    import compare_tools as C
    runs = [described(*level_3(p, seed, ibm)) for n, p in sorted(C.qlin_programs(key).items()) if "fast" not in n]
    return {**min(runs, key=lambda r: r["ns"]), "each_ns": [r["ns"] for r in runs]} if runs else None


def serve():
    """Compiles what comes in on stdin, [key, seed] per line, with all arms."""
    f = files()
    import any_angle as A
    import compare_tools as C
    import conditionals_test_verify as CV
    import hardware as hw
    import physical_search as P
    import time_search as T
    from qiskit import QuantumCircuit, qpy
    from superopt.time_search import search_times
    g, info = P._setup(), {c["key"]: c for c in listed()}
    os.makedirs(f["outputs"], exist_ok=True)

    def compiled(pre, seed, options, ibm=False):
        A._forget()                                                  # no result of an earlier circuit is reused
        cpu, t = time.process_time(), time.perf_counter()
        out, end, rep = search_times(pre, hw.TARGET, seed, g["table"], g["alts"], measure=T._measure_ibm if ibm else T._measure, **options)
        t, cpu = time.perf_counter() - t, time.process_time() - cpu
        best = rep.get("best") or min(rep["candidates"], key=lambda c: c["time"])
        without = min(c["time"] for c in rep["candidates"] if not c.get("critical") and "shallower" not in (c.get("form") or ""))
        return out, {**described(out, end, t), "cpu": round(cpu, 3), "legal": C.legal(out), "without": round(without * 1e9, 1), "unproved": rep.get("unproved", 0),
                     **({"with_conditionals": {k: round(v * 1e9, 1) for k, v in rep["with_conditionals"].items()}} if "with_conditionals" in rep else {}),
                     "best": {k: best.get(k) for k in ("form", "version", "critical") if best.get(k)}}

    def checked(pre, out):
        """Total variation distance between the answers of the input and of the output, from |0...0> and from a random product state."""
        try:
            far, how = CV.compared(pre, out)
        except Exception as e:
            far, how = None, f"{type(e).__name__}: {e}"[:100]
        return {"distance": far} if far else {"distance": None, "why": how}

    def by_the_clock(key, seed, arms):
        """--part clock: these arms of a circuit without a conditional, with feedforward=True."""
        pre, row = P.load(os.path.join(P.PRE, key)), {"key": key, "seed": seed}
        for arm in arms:
            out, row[arm] = compiled(pre, seed, {"feedforward": True, **{"final": {"critical": True}, "no_step": {}, "rules": {"parity": 0}}[arm]})
            if arm == "final":
                if pre.num_qubits <= CHECK_QUBITS and pre.num_clbits <= CHECK_BITS:
                    row[arm] |= checked(pre, out)
                if seed == 0:
                    path = os.path.join(f["outputs"], f"{key}.final.qpy")
                    if os.path.exists(path) and not os.path.exists(path + ".old"):
                        os.replace(path, path + ".old")
                    with open(path, "wb") as fh:
                        qpy.dump(out, fh)
        return row

    def one_arm(key, seed, arm):
        """One arm of a program with a conditional, as in its row."""
        pre, options = P.load(os.path.join(P.PRE, key)), {"final": {"critical": True}, "option": {"critical": True, "conditionals": True}, "no_step": {},
                                                          "router": {"rules": False, "parity": 0}, "rules": {"parity": 0}}[arm]
        out, x = compiled(pre, seed, {**DYNAMIC, **options}, True)
        if seed == 0 and arm in ("final", "option"):
            try:
                with open(os.path.join(f["outputs"], f"{key}.{arm}.qpy"), "wb") as fh:
                    qpy.dump(out, fh)
            except Exception as e:                                   # a condition on more than 63 bits
                x["not_saved"] = f"{type(e).__name__}: {e}"[:100]
        return {arm: x}

    def job(key, seed, again=None, clock=None, proof=None):
        if clock:
            return by_the_clock(key, seed, clock)
        if proof:                                                    # --part proof: these arms, or the whole row
            row = job(key, seed) if proof == "all" else {"key": key, "seed": seed}
            for arm in () if proof == "all" else proof:
                row |= one_arm(key, seed, arm)
            left = [a for a in ("final", "normal", "option") if row.get(a, {}).get("unproved")]
            for a, ns in (job(key, seed, left) if left else {}).items():
                if a in left:
                    row[a]["without"] = ns
            return row
        c, pre = info[key], P.load(os.path.join(P.PRE, key))
        ibm = c.get("clock") == "ibm"
        base = {"feedforward": ibm} if not c["conditional"] else DYNAMIC if ibm else {**DYNAMIC, "feedforward": False}
        if again:                                                    # these arms without the step
            return {"key": key, "seed": seed, **{a: compiled(pre, seed, {**base, **{"final": {}, "normal": {"gates": 0}, "option": {"conditionals": True}}[a]}, ibm)[1]["ns"] for a in again}}
        row = {"key": key, "seed": seed, "o3": described(*level_3(pre, seed, ibm))}
        arms = {"final": {"critical": True}}                         # one_arm has the same options
        if c["conditional"]:
            arms |= {"normal": {"critical": True, "gates": 0}, "option": {"critical": True, "conditionals": True}}
        if seed == 0:
            arms["no_step"] = {}
            if c["set"] in TIMED:
                arms |= {"router": {"rules": False, "parity": 0}, "rules": {"parity": 0}}
        for arm, options in arms.items():
            out, row[arm] = compiled(pre, seed, {**base, **options}, ibm)
            if arm in ("final", "normal", "option"):
                if pre.num_qubits <= CHECK_QUBITS and pre.num_clbits <= CHECK_BITS:
                    row[arm] |= checked(pre, out)
                if seed == 0:
                    try:
                        with open(os.path.join(f["outputs"], f"{key}.{arm}.qpy"), "wb") as fh:
                            qpy.dump(out, fh)
                    except Exception as e:                           # a condition on more than 63 bits
                        row[arm]["not_saved"] = f"{type(e).__name__}: {e}"[:100]
        qlin = qlin_arm(key, seed, ibm)
        if qlin:
            row["qlin"] = qlin
        if seed < TIME_SEEDS and c["set"] in TIMED:
            t, best, n = time.perf_counter(), math.inf, 0
            while n < 1 or (time.perf_counter() - t < row["final"]["s"] and n < C.MAX_RUNS):
                best = min(best, level_3(pre, 10**6 * (seed + 1) + n, ibm)[1])
                n += 1
            row["o3_time"] = {"ns": round(best * 1e9, 1), "runs": n}
        return row
    bell = QuantumCircuit(2, 2)
    bell.h(0), bell.cx(0, 1), bell.measure([0, 1], [0, 1])
    compiled(bell, 0, {"critical": True})                            # loads and compiles our own code; that is nobody's compile time
    print("ready", flush=True)
    for line in sys.stdin:
        key, seed, *again = json.loads(line)
        start = time.perf_counter()
        try:
            row = job(key, seed, *again)
        except Exception as e:
            row = {"key": key, "seed": seed, "error": f"{type(e).__name__}: {e}"[:300], "traceback": traceback.format_exc()[-1500:]}
        print(json.dumps({**row, "wall_s": round(time.perf_counter() - start, 1)}), flush=True)


def full_speed():
    """Windows runs background processes on its slow cores; ask it not to do that with this one."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        state = (ctypes.c_ulong * 3)(1, 1, 0)                        # version, which switch (execution speed), off
        if not kernel.SetProcessInformation(ctypes.c_void_p(kernel.GetCurrentProcess()), 4, ctypes.byref(state), ctypes.sizeof(state)):
            print("could not switch power throttling off", file=sys.stderr)


class Server:
    fast = False

    def __init__(self):
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1", SUPEROPT_THREADS="1")
        self.process = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--part", "serve"] + ["--full-speed"] * self.fast, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
                                        creationflags=0 if self.fast else getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        self.jobs = 0
        self.line("ready")

    def line(self, start):
        for line in self.process.stdout:
            if line.startswith(start):
                return line
        raise RuntimeError("crashed")

    def ask(self, *job):
        self.jobs += 1
        self.process.stdin.write(json.dumps(job) + "\n")
        self.process.stdin.flush()
        return json.loads(self.line("{"))

    def close(self):
        self.process.stdin.close()
        self.process.wait()


def rows_so_far(path):
    rows = {}
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:                                   # a line that was cut off when the run was stopped
                    continue
                if (r["key"], r["seed"]) not in rows or "error" in rows[r["key"], r["seed"]]:
                    rows[r["key"], r["seed"]] = r
    return rows


def run(workers, seeds, heavy, only=None, share=None, raw=None, how=()):
    """The jobs that are not in the raw file yet, seed after seed, within a seed in hash order; at most `heavy` heavy circuits at once. What crashed is tried again, alone.
    how: further arguments of every job."""
    import final_compare as F
    F.stay_awake()
    raw, info = raw or files()["raw"], {c["key"]: c for c in listed() if share is None or (c["cost"] >= HEAVY) == (share == "heavy")}
    order = lambda j: (j[1], hashlib.sha256(f"{j[0]} {j[1]}".encode()).digest())          # noqa: E731
    everything = sorted(((k, s) for k in info for s in range(seeds) if not only or k in only), key=order)
    for at_once in (workers, 1):
        done = {j for j, r in rows_so_far(raw).items() if r.get("error") != "crashed"}
        jobs = [j for j in everything if j not in done]
        total, start, lock, busy = len(jobs), time.time(), threading.Condition(), []
        print(f"{total} jobs, {at_once} at once", flush=True)
        if not jobs:
            return
        with open(raw, "a") as write:
            def take():
                """The next job that may start now; None when there is none left."""
                with lock:
                    while jobs:
                        full, huge = sum(info[k]["cost"] >= HEAVY for k, _ in busy) >= heavy, any(HUGE in k for k, _ in busy)
                        n = next((n for n, (k, _) in enumerate(jobs) if not (full and info[k]["cost"] >= HEAVY or huge and HUGE in k)), None)
                        if n is not None:
                            busy.append(jobs.pop(n))
                            return busy[-1]
                        lock.wait()
                return None

            def loop():
                server = Server()
                while job := take():
                    try:
                        row = server.ask(*job, *how)
                    except (RuntimeError, OSError, ValueError):      # out of memory, say
                        row, server = {"key": job[0], "seed": job[1], "error": "crashed"}, Server()
                    if server.jobs >= FRESH:
                        server.close()
                        server = Server()
                    with lock:
                        write.write(json.dumps(row) + "\n")
                        write.flush()
                        busy.remove(job)
                        lock.notify_all()
                        print(f"{time.time() - start:7.0f} s  {total - len(jobs) - len(busy)}/{total}  {job[0]} {job[1]}  {row.get('error', row.get('wall_s'))}", flush=True)
                server.close()
            threads = [threading.Thread(target=loop) for _ in range(at_once)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()


def without(workers):
    """The outputs with a candidate that was dropped for want of a proof, compiled again without the step."""
    from concurrent.futures import ThreadPoolExecutor
    f = files()
    done = rows_so_far(f["raw_without"])
    jobs = [(*at, [a for a in ("final", "normal", "option") if r.get(a, {}).get("unproved")]) for at, r in sorted(rows_so_far(f["raw"]).items()) if at not in done]
    jobs, lock = [j for j in jobs if j[2]], threading.Lock()
    print(len(jobs), "jobs", flush=True)

    def one(j):
        server = Server()
        row = server.ask(*j)
        server.close()
        with lock, open(f["raw_without"], "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))


def by_the_clock(workers, share=None):
    """The runs of circuits without a conditional whose output got one, repeated with feedforward=True; see CLOCK above."""
    from concurrent.futures import ThreadPoolExecutor
    f, info = files(), {c["key"]: c for c in listed() if share is None or (c["cost"] >= HEAVY) == (share == "heavy")}
    done = {at for at, r in rows_so_far(f["raw_clock"]).items() if "error" not in r}
    rows = {at: r for at, r in rows_so_far(f["raw"]).items() if at[0] in info and not info[at[0]]["conditional"] and "error" not in r}
    new = lambda r, arm: r.get(arm, {}).get("if_else", 0) > 0        # noqa: E731
    circuits = {k for (k, s), r in rows.items() if s == 0 and new(r, "no_step")}
    jobs = [(*at, None, ["final", "no_step"] + ["rules"] * new(r, "rules")) for at, r in rows.items() if at not in done and (at[0] in circuits or new(r, "final") or new(r, "rules"))]
    jobs.sort(key=lambda j: (j[1], -info[j[0]]["cost"]))             # seed after seed
    lock, start = threading.Lock(), time.time()
    print(len(jobs), "jobs,", len({j[0] for j in jobs}), "circuits", flush=True)

    def one(j):
        server = Server()
        try:
            row = server.ask(*j)
        except (RuntimeError, OSError, ValueError):
            row = {"key": j[0], "seed": j[1], "error": "crashed"}
        server.close()
        with lock, open(f["raw_clock"], "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{time.time() - start:7.0f} s ", json.dumps(row)[:400], flush=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))


def by_the_proof(workers):
    """The arms of programs with a conditional that lost a candidate for want of a proof, compiled again with the extended proof; see PROOF above."""
    from concurrent.futures import ThreadPoolExecutor
    f, info = files(), {c["key"]: c for c in listed()}
    done = {at for at, r in rows_so_far(f["raw_proof"]).items() if "error" not in r}
    jobs = []
    for at, r in rows_so_far(f["raw"]).items():
        arms = [a for a, x in r.items() if isinstance(x, dict) and x.get("unproved")]
        if arms and info[at[0]]["conditional"] and at not in done:
            jobs.append((*at, None, None, arms if info[at[0]]["cost"] >= HEAVY else "all"))
    jobs.sort(key=lambda j: -info[j[0]]["cost"])
    lock, start = threading.Lock(), time.time()
    print(len(jobs), "jobs", [(j[0], j[1], j[4]) for j in jobs], flush=True)

    def one(j):
        server = Server()
        try:
            row = server.ask(*j)
        except (RuntimeError, OSError, ValueError):
            row = {"key": j[0], "seed": j[1], "error": "crashed"}
        server.close()
        with lock, open(f["raw_proof"], "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{time.time() - start:7.0f} s ", json.dumps({k: x if not isinstance(x, dict) else {y: x.get(y) for y in ("ns", "unproved", "without")} for k, x in row.items()}), flush=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))


def by_the_schedule(workers, seeds):
    """The rows of the circuits without a conditional that level 3 gives one, with every arm timed by IBM's schedule; see CLOCK above."""
    from concurrent.futures import ThreadPoolExecutor
    f = files()
    done = {at for at, r in rows_so_far(f["raw_schedule"]).items() if "error" not in r}
    jobs = [(c["key"], s) for s in range(seeds) for c in listed() if c.get("clock") == "ibm" and not c["conditional"] and (c["key"], s) not in done]

    def one(j):
        server = Server()
        row = server.ask(*j)
        server.close()
        return row
    with ThreadPoolExecutor(workers) as pool, open(f["raw_schedule"], "a") as fh:
        for row in pool.map(one, jobs):
            fh.write(json.dumps(row) + "\n")
            print(json.dumps(row)[:300], flush=True)


def in_order(workers, seeds, heavy, only=None):
    """--part order: every row of a circuit that is timed by IBM's schedule, with the quicker of the written and the time order for every compiler; see ORDER above."""
    unpack_qlin()
    f, ibm = files(), {c["key"] for c in listed() if c.get("clock") == "ibm"}
    run(workers, seeds, heavy, ibm & only if only else ibm, raw=f["raw_order"], how=(None, None, "all"))


def unpack_qlin():
    """qlin's programs for the circuits of the suite; returns their keys."""
    import tarfile

    f = files()
    import physical_search as P
    with tarfile.open(f["suite_qlin"]) as tar:
        tar.extractall(P.CKPT, filter="data")
        return sorted({os.path.basename(n).split(".")[0] for n in tar.getnames()})


def add_qlin(seeds):
    """The arm qlin for the circuits of the suite: its programs were made for Section 16 and are in results/final_21_qlin_suite.tgz."""
    f, keys = files(), unpack_qlin()
    clock = {c["key"]: c.get("clock") for c in listed()}
    with open(f["raw_qlin"], "w") as fh:
        for key in keys:
            for seed in range(seeds):
                fh.write(json.dumps({"key": key, "seed": seed, "qlin": qlin_arm(key, seed, clock[key] == "ibm")}) + "\n")
            print(key, flush=True)


# ---------- results ----------

def _late(*_):
    raise TimeoutError(f"not done after {PATIENCE} s")


def _verified(job):
    import signal

    import conditionals_test_verify as CV
    import physical_search as P
    from qiskit import qpy
    key, arm = job
    path = os.path.join(files()["outputs"], f"{key}.{arm}.qpy")
    if hasattr(signal, "SIGALRM"):                                   # not on Windows
        signal.signal(signal.SIGALRM, _late)
        signal.alarm(PATIENCE)
    try:
        with open(path, "rb") as fh:
            out = qpy.load(fh)[0]
        far, how = CV.compared(P.load(os.path.join(P.PRE, key)), out)
    except Exception as e:                                           # not saved, or too large for either simulator
        far, how = None, f"{type(e).__name__}: {e}"[:200]
    if hasattr(signal, "SIGALRM"):
        signal.alarm(0)
    return {"key": key, "arm": arm, "distance": far, "method": how}


def verify(workers):
    from concurrent.futures import ProcessPoolExecutor
    circuits = sorted((c for c in listed() if c["qubits_used"] <= WIDEST), key=lambda c: c["qubits_used"])
    jobs = [(c["key"], arm) for c in circuits for arm in (("final", "normal", "option") if c["conditional"] else ("final",))]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(_verified, jobs):
            rows.append(r)
            print(len(rows), len(jobs), json.dumps(r), flush=True)
    far = [r for r in rows if r["distance"]]
    res = {"outputs": len(rows), "simulated": len(far), "largest": max(max(r["distance"]) for r in far),
           "over_1e-9": [[r["key"], r["arm"], r["distance"]] for r in far if max(r["distance"]) > 1e-9],
           "not_simulated": [[r["key"], r["arm"], r["method"]] for r in rows if not r["distance"]]}
    with open(files()["verify"], "w") as fh:
        json.dump({**res, "rows": rows}, fh, indent=1)
        fh.write("\n")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["select", "run", "without", "clock", "schedule", "proof", "order", "qlin", "verify", "summary", "serve"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--heavy", type=int, default=2, help="how many of the heaviest circuits may run at once")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--share", choices=["light", "heavy"], help="only the circuits below, or from, HEAVY")
    ap.add_argument("--full-speed", action="store_true", help="usual priority and, on Windows, no power throttling")
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    if a.part == "run":
        Server.fast = a.full_speed
        run(a.workers, a.seeds, a.heavy, set(a.only) if a.only else None, a.share)
    elif a.part == "without":
        without(a.workers)
    elif a.part == "clock":
        by_the_clock(a.workers, a.share)
    elif a.part == "schedule":
        by_the_schedule(a.workers, a.seeds)
    elif a.part == "proof":
        by_the_proof(a.workers)
    elif a.part == "order":
        in_order(a.workers, a.seeds, a.heavy, set(a.only) if a.only else None)
    elif a.part == "qlin":
        add_qlin(a.seeds)
    elif a.part == "verify":
        verify(a.workers)
    elif a.part == "summary":
        import final_21_summary
        final_21_summary.main()
    else:
        if a.full_speed:
            full_speed()
        {"select": select, "serve": serve}[a.part]()


if __name__ == "__main__":
    main()
