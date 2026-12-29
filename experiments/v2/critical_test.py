"""The step on the slowest path (superopt/critical_path.py, search_times(..., critical=True)) against version 2.1, on known circuits (README Section 16.24).

The step was built and tuned on circuits of MQT Bench and QASMBench, seed 0 (BUILT_WITH below). This file and the list of circuits
(results/critical_test_circuits.json) are committed before anything on that list is compiled with the step, and superopt/ is not changed after that.

QUESTION    Does the step give shorter circuits than 2.1 does in the same compile time? With the same seed it can only win, because every candidate of 2.1
            stays in the race. That comparison shows a size and is no evidence, so 2.1 also gets the compile time that the step uses.
ARMS        old         search_times as in 2.1
            more        old with further seeds (seed + 1000, + 2000, ...) until it has used the processor time that `new` took on the circuit; its fastest result.
                        Its last run is finished, so it gets more time than `new`, not less
            new         critical=True
            A circuit with a conditional is compiled with gates=4 and feedforward=True in all arms, as in the main version of 2.1 (Section 16.21).
CLAIMS      1. On known circuits `new` is shorter than `more`: groups suite and library together. This is the one that decides.
            2. The same on the group suite alone.
            3. The same on the circuits of the group library whose algorithm was not used at all to build the step. Close relatives count as used (ALIKE), all adders among them.
MEASURE     Kingston's model (hardware.py), with a conditional the model of IBM's schedule (feedforward_time.py). x = mean over the seeds of ln(new / other) for each
            circuit, R = exp of the mean of x over the circuits, a 95% interval from 20,000 resamples of whole families within each group (wide_test.ratio). A
            circuit is won or lost by more than 0.05%.
VERDICT     A claim holds if the whole interval of R is below 1 and more circuits are won than lost. Otherwise it does not hold.
            The step is WORTH ADDING if claim 1 holds and its R is at most 0.97, that is 3% shorter on average for the same compile time.
CIRCUITS    suite       the circuits of MQT Bench and QASMBench of Section 12 that were not used to build the step, seeds 0 and 1. Most are other sizes of the same algorithms
            library     named algorithms, arithmetic, ansatz circuits and models of physics from the tests of Sections 16.7, 16.9 and 16.14 (RevLib, Feynman, Qiskit's library,
                        Qualtran, PennyLane, VeriQBench and others), seed 0. None of them was used to build the step
            dynamic     known circuits with a conditional, from the same places and Sections 16.10, 16.13 and 16.23, seed 0. No claim
            random      circuits drawn at random, with and without conditionals, seed 0. No claim: the project counts a gain only if known circuits have it
            All these circuits were in earlier tests of this project, so 2.1 itself is not blind to them. The step is.
BESIDE      Without a claim: every group alone, new against old, CZ gates, compile time, the cut against Qiskit's level 3, losses by name, and new and old against the stored
            runs of quspect on the same circuits (Sections 16.6, 16.7, 16.9 and 16.14; the time of a finished circuit does not depend on the machine).
CORRECT     Every step of an output is proved (critical_path.check). Outputs of `new` with up to 22 qubits (seed 0) are also simulated against their input, from |0...0> and
            from a random state (conditionals_test_verify.compared). A wrong output voids the claims until it is explained.

  python experiments/v2/critical_test.py --part select           # the list; the inputs are those of the sections above
  python experiments/v2/critical_test.py --part run
  python experiments/v2/critical_test.py --part verify
  python experiments/v2/critical_test.py --part summary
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

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = {"suite": (0, 1), "library": (0,), "dynamic": (0,), "random": (0,)}
ORDER = [("suite", 0), ("library", 0), ("dynamic", 0), ("suite", 1), ("random", 0)]
KNOWN, WORTH, DYNAMIC = ("suite", "library"), 0.97, {"gates": 4, "feedforward": True}
BUILT_WITH = """mqt_ae_8 mqt_cdkm_ripple_carry_adder_16 mqt_dj_16 mqt_draper_qft_adder_16 mqt_ghz_32 mqt_graphstate_32 mqt_grover_4 mqt_hrs_cumulative_multiplier_5
    mqt_modular_adder_16 mqt_multiplier_8 mqt_qaoa_8 mqt_qaoa_16 mqt_qft_8 mqt_qft_16 mqt_qftentangled_16 mqt_qnn_16 mqt_qpeexact_8 mqt_qpeinexact_16 mqt_qwalk_4
    mqt_randomcircuit_8 mqt_rg_qft_multiplier_8 mqt_vbe_ripple_carry_adder_10 mqt_vbe_ripple_carry_adder_16 mqt_vqe_real_amp_16 mqt_vqe_su2_16 mqt_vqe_two_local_8
    mqt_vqe_two_local_16 mqt_wstate_16 qasmbench_adder_28 qasmbench_bigadder_18 qasmbench_bv_30 qasmbench_cat_35 qasmbench_dnn_16 qasmbench_ising_34 qasmbench_knn_25
    qasmbench_multiplier_15 qasmbench_qec9xz_17 qasmbench_qf21_15 qasmbench_qft_18 qasmbench_qram_20 qasmbench_sat_11 qasmbench_seca_11 qasmbench_swap_test_25
    qasmbench_wstate_27 qasmbench_cc_12 mqt_dynamic_qft_4 mqt_dynamic_qft_8 mqt_dynamic_qft_16 mqt_dynamic_qft_32 mqt_dynamic_qft_64 mqt_ghz_dynamic_4 mqt_ghz_dynamic_8
    mqt_ghz_dynamic_16 mqt_ghz_dynamic_32 mqt_ghz_dynamic_64 mqt_ghz_dynamic_128 mqt_iqpe_4 mqt_iqpe_8 mqt_iqpe_16 mqt_iqpe_32 mqt_iqpe_64""".split()
RANDOM = {"randomcircuit", "qv", "quantum_volume", "rand_cliff", "random_clifford", "clifford_layers", "supremacy", "queko", "random_iqp", "phase_gradient_iqp",
          "random_pauli_strings", "pennylane_random_layers", "pennylane_qdrift", "cnot_pmh", "cnot_kms", "cnot_phase_aam", "cz_depth_line", "hidden_linear_function",
          "pauli_two_design", "state_preparation", "dicke_exchange", "random_dynamic", "random_blocks"}
SAME = {"ghz": "ghz", "ghz_state": "ghz", "cat": "ghz", "cat_state": "ghz", "qftentangled": "qft", "cdkm_ripple_carry_adder": "cuccaro_adder", "adder": "cuccaro_adder",
        "bigadder": "cuccaro_adder", "adder_n": "cuccaro_adder", "adder_ripple_c04": "cuccaro_adder", "knn": "swap_test", "qpeexact": "qpe", "qpeinexact": "qpe",
        "vqe_real_amp": "vqe", "vqe_su2": "vqe", "vqe_two_local": "vqe", "real_amplitudes_full": "vqe", "n_local_sca": "vqe", "adder_ripple_v95": "vbe_ripple_carry_adder",
        "adder_qft_d00": "draper_qft_adder", "multiplier_cumulative_h18": "hrs_cumulative_multiplier", "multiplier_qft_r17": "rg_qft_multiplier", "grover_operator": "grover",
        "cycle_walk": "qwalk", "ising_model": "ising"}                # one name for one algorithm; the bootstrap draws whole algorithms
ALIKE = {"pennylane_basic_entangler", "pennylane_strongly_entangling", "pennylane_simplified_two_design", "excitation_preserving", "pennylane_qaoa_embedding", "ising_2d",
         "square_root", "full_adder", "half_adder", "mod1024adder", "mod5adder", "adder_ripple_r25", "qcla", "csla", "csum", "qualtran_add", "qualtran_add_constant",
         "qualtran_controlled_add", "qualtran_out_of_place_adder", "qualtran_subtract", "qualtran_subtract_from"}     # relatives: ansatz circuits like VQE's, other adders


def files():
    import final_compare  # noqa: F401  first: sets the paths
    import physical_search as P
    return {k: os.path.join(P.RESULTS, "critical_test" + v) for k, v in {"list": "_circuits.json", "rows": "_rows.jsonl.gz", "verify": "_verify.json", "out": ".json"}.items()} | {
        "raw": os.path.join(P.CKPT, "critical_test.jsonl"), "outputs": os.path.join(P.CKPT, "critical")}


# ---------- circuits ----------

def select():
    f = files()
    import physical_search as P
    found = [(k, re.sub(r"^(mqt|qasmbench)_|_\d+$", "", k), "suite") for k, _ in P.circuits()]
    for name in ("blind_test", "wide_test", "parity_test", "dynamic_test", "conditionals_test", "if_option_test"):
        with open(os.path.join(P.RESULTS, name + "_circuits.json")) as fh:
            circs = json.load(fh)
        found += [(c["key"], c["family"], "library") for c in (circs["circuits"] if isinstance(circs, dict) else circs)]
    used = {SAME.get(fam, fam) for k, fam, _ in found if k in BUILT_WITH}
    out, seen = [], []
    for key, family, group in found:
        if key in BUILT_WITH:
            continue
        circ = P.load(os.path.join(P.PRE, key))
        ops = circ.count_ops()
        if any(circ == other for other in seen):                     # the same circuit in two of the tests
            print("   twice:", key)
            continue
        seen.append(circ)
        chance = family in RANDOM or re.match(r"(qiskit|bqcp)_random", family)
        name = SAME.get(family, family)
        out.append({"key": key, "half": "random" if chance else "dynamic" if "if_else" in ops else group, "family": name, "new_algorithm": name not in used and family not in ALIKE,
                    "conditional": "if_else" in ops, "qubits": len({q for i in circ.data if i.operation.name != "barrier" for q in i.qubits}), "ops": circ.size()})
    with open(f["list"], "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    for g in SEEDS:
        part = [c for c in out if c["half"] == g]
        print(g, len(part), "circuits,", len({c["family"] for c in part}), "families,", sum(c["new_algorithm"] for c in part), "of a new algorithm")


def listed():
    with open(files()["list"]) as fh:
        return json.load(fh)


# ---------- runs ----------

def serve():
    """Compiles what comes in on stdin, [key, seed] per line, with all arms."""
    f = files()
    import any_angle as A
    import compare_tools as C
    import hardware as hw
    import physical_search as P
    import time_search as T
    from qiskit import QuantumCircuit, qpy
    from superopt.time_search import search_times
    g = P._setup()
    os.makedirs(f["outputs"], exist_ok=True)

    def compiled(circ, seed, **options):
        A._forget()                                                  # no result of an earlier circuit is reused
        cpu = time.process_time()
        out, end, rep = search_times(circ, hw.TARGET, seed, g["table"], g["alts"], measure=T._measure, **(DYNAMIC if "if_else" in circ.count_ops() else {}), **options)
        cpu = time.process_time() - cpu
        o3 = next((c["time"] for c in rep["candidates"] if "qiskit" in (c.get("rank"), c.get("mapping"))), None)
        return out, {"ns": round(end * 1e9, 3), "cpu": round(cpu, 3), "o3": o3 and round(o3 * 1e9, 3), "cz": out.count_ops().get("cz", 0), "legal": C.legal(out),
                     "best": {k: v for k, v in rep.get("best", {}).items() if k != "time"}, "steps": rep.get("seconds_by_step")}

    def arms(key, seed):
        circ = P.load(os.path.join(P.PRE, key))
        old, new = compiled(circ, seed)[1], None
        yield "old", old
        out, new = compiled(circ, seed, critical=True)
        if seed == 0:
            try:
                with open(os.path.join(f["outputs"], key + ".qpy"), "wb") as fh:
                    qpy.dump(out, fh)
            except Exception as e:                                   # a condition on more than 63 bits
                new["not_saved"] = f"{type(e).__name__}: {e}"[:200]
        yield "new", new
        used, runs, best = old["cpu"], 1, old
        while used < new["cpu"]:
            row = compiled(circ, seed + 1000 * runs)[1]
            used, runs = used + row["cpu"], runs + 1
            best = min(best, row, key=lambda r: r["ns"])
        yield "more", {**best, "cpu": round(used, 3), "searches": runs}
    bell = QuantumCircuit(2, 2)
    bell.h(0), bell.cx(0, 1), bell.measure([0, 1], [0, 1])
    compiled(bell, 0, critical=True)
    print("ready", flush=True)
    for line in sys.stdin:
        key, seed = json.loads(line)
        try:
            for arm, row in arms(key, seed):
                print(json.dumps({"key": key, "seed": seed, "arm": arm, **row}), flush=True)
        except Exception as e:
            print(json.dumps({"key": key, "seed": seed, "arm": "error", "error": f"{type(e).__name__}: {e}"[:300]}), flush=True)
        print("done", flush=True)


class Server:
    def __init__(self):
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1", SUPEROPT_THREADS="1")
        self.process = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--part", "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        next(self.lines("ready"), None)

    def lines(self, end):
        for line in self.process.stdout:
            if line.startswith(end):
                return
            if line.startswith("{"):
                yield json.loads(line)
        raise RuntimeError("the worker ended")

    def ask(self, *job):
        self.process.stdin.write(json.dumps(job) + "\n")
        self.process.stdin.flush()
        yield from self.lines("done")


def run(workers):
    """The jobs that are not in the raw file yet, in the order of ORDER and within that in hash order."""
    raw, done = files()["raw"], set()
    if os.path.exists(raw):
        with open(raw) as fh:
            done = {(r["key"], r["seed"]) for r in map(json.loads, fh) if r["arm"] == "more"}
    group = {c["key"]: c["half"] for c in listed()}
    jobs = sorted(((k, s) for k, g in group.items() for s in SEEDS[g] if (k, s) not in done), key=lambda j: (ORDER.index((group[j[0]], j[1])), hashlib.sha256(j[0].encode()).digest()))
    lock, write = threading.Lock(), open(raw, "a")

    def loop():
        server = Server()
        while True:
            with lock:
                if not jobs:
                    break
                job = jobs.pop(0)
            try:
                rows = list(server.ask(*job))
            except (RuntimeError, OSError) as e:                     # out of memory, say
                rows, server = [{"key": job[0], "seed": job[1], "arm": "error", "error": str(e)}], Server()
            with lock:
                write.writelines(json.dumps(r) + "\n" for r in rows)
                write.flush()
        server.process.stdin.close()
    threads = [threading.Thread(target=loop) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


# ---------- results ----------

def _verified(key):
    import conditionals_test_verify as CV
    import physical_search as P
    from qiskit import qpy
    path = os.path.join(files()["outputs"], key + ".qpy")
    try:
        with open(path, "rb") as fh:
            out = qpy.load(fh)[0]
        far, how = CV.compared(P.load(os.path.join(P.PRE, key)), out)
    except Exception as e:                                           # not saved, or too large for either simulator
        far, how = None, f"{type(e).__name__}: {e}"[:200]
    return {"key": key, "distance": far, "method": how}


def verify(workers):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_verified, [c["key"] for c in sorted(listed(), key=lambda c: c["qubits"]) if c["qubits"] <= 22]))
    far = [r for r in rows if r["distance"]]
    res = {"outputs": len(rows), "simulated": len(far), "largest": max(max(r["distance"]) for r in far), "over_1e-9": [[r["key"], r["distance"]] for r in far if max(r["distance"]) > 1e-9],
           "not_simulated": [[r["key"], r["method"]] for r in rows if not r["distance"]]}
    with open(files()["verify"], "w") as fh:
        json.dump({**res, "rows": rows}, fh, indent=1)
        fh.write("\n")
    print(json.dumps(res, indent=1))


def quspect():
    """{circuit: mean of ln(ns) over the stored runs of quspect}"""
    out = {}
    for name in ("final_compare", "blind_test", "wide_test", "parity_test"):
        with gzip.open(os.path.join(os.path.dirname(files()["list"]), name + "_rows.jsonl.gz"), "rt") as fh:
            for r in map(json.loads, fh):
                run = r if r.get("arm") == "quspect" else r.get("tool") if r.get("tool_name") == "quspect" else None
                if run and run.get("ns"):
                    out.setdefault(r["key"], []).append(math.log(run["ns"]))
    return {k: sum(v) / len(v) for k, v in out.items()}


def summary():
    import statistics as st
    import wide_test as W
    f, rows, tool = files(), {}, quspect()
    if os.path.exists(f["raw"]):
        with open(f["raw"]) as fh:
            for r in map(json.loads, fh):
                rows.setdefault((r["key"], r["seed"], r["arm"]), r)
        rows = {k: r for k, r in rows.items() if k[2] != "error" or (*k[:2], "more") not in rows}
        with open(f["rows"], "wb") as out, gzip.GzipFile("", "wb", fileobj=out, mtime=0) as fh:
            fh.write("".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)).encode())
    with gzip.open(f["rows"], "rt") as fh:
        rows = {(r["key"], r["seed"], r["arm"]): r for r in map(json.loads, fh)}
    circuits = listed()
    full = lambda c: [s for s in SEEDS[c["half"]] if all((c["key"], s, a) in rows for a in ("old", "new", "more"))]          # noqa: E731

    def group(part):
        part = [c for c in part if full(c)]
        if not part:
            return None
        mean = lambda c, f: st.mean(f(*(rows[c["key"], s, a] for a in ("old", "new", "more"))) for s in full(c))          # noqa: E731
        res = {}
        for arm, base in (("new", "more"), ("new", "old"), ("new", "quspect"), ("old", "quspect")):
            def x(c, o, n, m):
                return math.log((n if arm == "new" else o)["ns"]) - (tool[c["key"]] if base == "quspect" else math.log((m if base == "more" else o)["ns"]))
            got = [{**c, "x": mean(c, lambda *r: x(c, *r))} for c in part if base != "quspect" or c["key"] in tool]
            if not got:
                continue
            for r in got:
                r["result"] = "win" if r["x"] < math.log(1 - 5e-4) else "loss" if r["x"] > -math.log(1 - 5e-4) else "tie"
            res[f"{arm} / {base}"] = {**W.ratio(got), "median": round(math.exp(st.median(r["x"] for r in got)), 4)}
            if base == "more":
                res["losses"] = {r["key"]: round(math.exp(r["x"]), 4) for r in sorted(got, key=lambda r: -r["x"]) if r["result"] == "loss"}
            res[f"per_circuit {arm} / {base}"] = {r["key"]: round(math.exp(r["x"]), 4) for r in sorted(got, key=lambda r: r["x"])}
        res["cut_against_o3"] = {a: round(100 * st.mean(mean(c, lambda *r: 1 - r[i]["ns"] / r[0]["o3"]) for c in part if rows[c["key"], full(c)[0], "old"]["o3"]), 2)
                                 for i, a in enumerate(("old", "new", "more"))}
        res["cz"] = {a: round(st.mean(mean(c, lambda *r: r[i]["cz"]) for c in part), 2) for i, a in enumerate(("old", "new", "more"))}
        res["processor_seconds"] = {a: round(st.mean(mean(c, lambda *r: r[i]["cpu"]) for c in part), 2) for i, a in enumerate(("old", "new", "more"))}
        res["processor_ratio_typical"] = round(math.exp(st.mean(mean(c, lambda o, n, m: math.log(n["cpu"] / o["cpu"])) for c in part)), 2)
        return res
    of = lambda *g: [c for c in circuits if c["half"] in g]          # noqa: E731
    parts = {"known (claim 1)": of(*KNOWN), "suite (claim 2)": of("suite"), "library, new algorithms (claim 3)": [c for c in of("library") if c["new_algorithm"]],
             "library": of("library"), "library, algorithms used to build the step": [c for c in of("library") if not c["new_algorithm"]], "dynamic": of("dynamic"), "random": of("random")}
    jobs = [(c["key"], s) for c in circuits for s in SEEDS[c["half"]]]
    res = {"runs": len(jobs), "missing": [j for j in jobs if (*j, "more") not in rows], "errors": [[*k[:2], r["error"]] for k, r in rows.items() if k[2] == "error"],
           "not_legal": [k for k, r in rows.items() if k[2] != "error" and not r["legal"]], "groups": {name: group(part) for name, part in parts.items()}}
    holds = lambda r: r["ci95"][1] < 1 and r["win"] > r["loss"]          # noqa: E731
    res["verdict"] = {n: "holds" if holds(res["groups"][n]["new / more"]) else "does not hold" for n in list(parts)[:3]}
    first = res["groups"]["known (claim 1)"]["new / more"]
    res["worth_adding"] = holds(first) and first["ratio"] <= WORTH
    with open(f["out"], "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    for k, v in res.items():
        print(k, json.dumps(v) if k != "groups" else "")
        for g, r in (v.items() if k == "groups" else ()):
            print("  ", g, json.dumps({a: b for a, b in r.items() if not a.startswith("per_circuit")}) if r else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["select", "run", "verify", "summary", "serve"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.part in ("run", "verify"):
        globals()[a.part](a.workers)
    else:
        globals()[a.part]()


if __name__ == "__main__":
    main()
