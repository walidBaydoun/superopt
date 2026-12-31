"""The new option for conditionals (search_times(..., conditionals=True), pull request 44) against version 2.1 and against qlin, on fresh circuits (README Section 16.23)

Written and committed before anything here was compiled by one of our versions. It decides how the paper treats the option; plain 2.1 stays the paper's main version either way.

CLAIM 1     The option is CLEARLY BETTER than 2.1. It gets its own row and short section in the paper only if this holds, otherwise one sentence. All three are needed:
              a. R(new / 2.1 with the same compile time) is at most 0.90, that is 10% shorter on average;
              b. its 95% interval is below 1;
              c. without the family that helps it most, R is still at most 0.95, so no single kind of circuit decides.
            Why the same compile time: the option tries everything that 2.1 tries and more, by the same clock, so for the same seed it cannot be longer. Beating a single run of 2.1 would show
            nothing. 2.1 therefore gets more runs with other seeds until the option's compile time is used up, and keeps its shortest.
CLAIM 2     The option is shorter than qlin, by the verdict rule of Section 16.10: "holds" if the interval of R is below 1 and more than half of the circuits are won, "fails" if
            R is 1 or more or fewer are won than lost, "not shown" otherwise. Reported whichever way it goes; it does not decide the row. 2.1 against qlin stands beside it.
MEASURE     x = mean over the seeds of ln(a / b) for each circuit, R = exp of the mean of x over the circuits, 95% interval from 20,000 resamples of whole families within each group (a random
            circuit is its own family). A circuit is won by more than 0.05%.
CLOCK       feedforward_time.length for every arm and every choice between candidates: 2.1's model of IBM's schedule (mean error 1.85% in Section 16.20). Not the chip. Our versions search with this clock
            and qlin searches with its own cost model, which is an advantage for ours that this test cannot remove.
ARMS        o3          Qiskit's level 3
            v21         search_times(gates=4, feedforward=True), the paper's main version
            v21_time    the shortest of v21 and more runs of it (see claim 1)
            new         v21 with conditionals=True
            qlin        level 3 on qlin's program, the shorter of two inputs (tools_qlin.py: its search, its Kingston preset); qlin's own search time is not counted
            qlin_time   the shortest of qlin and more seeds of level 3 until new's compile time is used up
            v21_ibm, new_ibm   the same versions when only circuits within IBM's documented rules may be returned (accept=, no copies of bits)
            Seeds 0, 1, 2.
BESIDE THE TIMES, without a claim: CZ gates of every arm; how many outputs of each arm break IBM's documented rules (kingston_run.not_allowed: a copy of a bit, a condition that is not one bit
            compared with a value); new_ibm against v21_ibm and against qlin; every group alone; compile times.
CORRECT     Every output of v21, new, new_ibm and qlin that is small enough is simulated exactly from |0...0> and compared with its input (all measured bits). A wrong output is reported and voids the claims
            until it is explained.

CIRCUITS    Four groups of at most GROUP circuits, at most FAMILY of one family, drawn by a hash as in dynamic_test.py from the circuits of if_option_export.py:
            random_registers   Qiskit's random_circuit, conditions on whole registers         random_branches   the generator of 1nnocenzo/bqcp, with else parts
            programs    Fourier transform, phase estimation, state preparation, codes, teleportation, measurement patterns
            arithmetic  Qualtran and PennyLane circuits whose ANDs are undone by a measurement
            Every conditional comes from a public library, generator or collection. Left out: a circuit that has no conditional left after level 3 (there both versions are the same program),
            one that equals a circuit of an earlier test, one that qlin cannot compile (at most 12 qubits, or Clifford, within 120 s), and the other limits of dynamic_test.py.
            So the result is about circuits with conditionals that qlin can read, not about all dynamic circuits.

CHANGED AFTER THE FIRST RUN (161 of 174 runs finished; the claims, the circuits and the finished rows stayed):
            * 12 runs, all seeds of four random circuits, stopped in plain 2.1: a conditional with nothing in it (Qiskit's and bqcp's generators write some) crashed the search. Such a
              conditional is now dropped (qiskit_fixes.attach_condition_bits). No other circuit of the list has one, so no finished row can change. These 12 were run again.
            * 1 run stopped in an extra run of plain 2.1 for v21_time (bqcp_random_8_0): the search refused its own result, because inside a conditional block it had used a coupler that the
              chip does not have. An extra run that stops like this now gives no circuit and its time counts. The run was done again; the bug itself is not fixed here.
            The summary also gives the claims without these runs.

REPEATED    after all results were seen, because the time of a circuit with feed-forward depends on the order of independent instructions (Section 16.28): with --sorted all arms run again
            with the present code, and every compiler's circuit is timed as written and in time order, and the shorter one counts. The rows above stay as they are; the repetition has its own files
            (if_option_test_sorted*), and the same measure and rules.

  python experiments/v2/if_option_test.py --part select --circuits DIR --qlin CLONE
  python experiments/v2/if_option_test.py --part programs --qlin CLONE      # after the list is committed
  python experiments/v2/if_option_test.py --part unpack
  python experiments/v2/if_option_test.py --part run --workers 4
  python experiments/v2/if_option_test.py --part summary                       # these two also with --sorted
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

import dynamic_test as D
import blind_test as B
import compare_tools as C
import physical_search as P
import wide_test as W

SEEDS, GATES, ARMS = (0, 1, 2), 4, ("o3", "v21", "v21_time", "new", "qlin", "qlin_time", "v21_ibm", "new_ibm")
MOST, WITHOUT_BEST, GROUPS = 0.90, 0.95, {
    "random_registers": tuple(f"qiskit_random_{n}" for n in range(3, 9)), "random_branches": tuple(f"bqcp_random_{n}" for n in range(3, 9)),
    "programs": ("phase_estimation", "fourier", "partial_fourier", "ghz", "ghz_reset", "veriq_pe", "veriq_qft", "veriq_bitflip_code", "veriq_phaseflip_code", "veriq_state_injection_S",
                 "veriq_state_injection_T", "veriq_teleportation", "qasmbench_inverseqft", "qasmbench_ipea", "qasmbench_qec_sm", "jeff_iqft", "jeff_iqpe", "pattern_ghz", "pattern_qaoa",
                 "pattern_layers", "pattern_swap_test"),
    "arithmetic": ("qualtran_subtract_from", "qualtran_negate", "qualtran_less_than_equal", "qualtran_greater_than_ab", "qualtran_hamming_weight", "qualtran_controlled_greater_than",
                   "pennylane_lookup", "pennylane_and_ladder", "pennylane_wide_adder", "pennylane_toffoli")}
D.GROUPS, D.GROUP, D.FAMILY, D.TOTAL = GROUPS, 15, 3, 60
D.LIST, D.INPUTS, D.PROGRAMS = (os.path.join(P.RESULTS, "if_option_test_" + f) for f in ("circuits.json", "inputs.tgz", "qlin_programs.json"))
D.ORIG = os.path.join(P.CKPT, "if_option", "orig")
ROWS, OUT = os.path.join(P.RESULTS, "if_option_test_rows.jsonl.gz"), os.path.join(P.RESULTS, "if_option_test.json")
RAW, OUTPUTS = os.path.join(P.CKPT, "if_option_test.jsonl"), os.path.join(P.CKPT, "if_option_outputs")
SORTED_FILES = (os.path.join(P.RESULTS, "if_option_test_sorted_rows.jsonl.gz"), os.path.join(P.RESULTS, "if_option_test_sorted.json"), os.path.join(P.CKPT, "if_option_test_sorted.jsonl"),
                os.path.join(P.CKPT, "if_option_sorted_outputs"))
EARLIER = ("blind_test", "dynamic_test", "conditionals_test", "parity_test")


# ---------- the list ----------

def earlier():
    """The circuits of the earlier tests: their committed inputs, and those of the timing and chip tests."""
    import io

    from qiskit import qpy
    out = []
    for name in EARLIER:
        with tarfile.open(os.path.join(P.RESULTS, name + "_inputs.tgz")) as tar:
            for m in tar:
                if m.isfile() and m.name.endswith(".qpy") and "/tools/" not in "/" + m.name:
                    out.append(qpy.load(io.BytesIO(tar.extractfile(m).read()))[0])
    for name in ("feedforward_test_inputs",):
        with gzip.open(os.path.join(P.RESULTS, name + ".qpy.gz"), "rb") as fh:
            out += [B.clifford_t(D.finished(c)) for c in qpy.load(fh)]
    return out


def conditional(circ):
    if "if_else" not in B.clifford_t(D.finished(circ)).count_ops():
        raise ValueError("no conditional after O3")
    return circ


def select(root, qlin_root):
    W.earlier = earlier
    candidates = D.candidates
    D.candidates = lambda *a: {g: {f: [(lib, name, lambda make=make: conditional(make())) for lib, name, make in circs] for f, circs in fams.items()}
                               for g, fams in candidates(*a).items()}
    D.select(root, qlin_root, None)


# ---------- runs ----------

def timed(circ):
    import hardware as hw

    from kingston_run import not_allowed
    from superopt.feedforward_time import length
    ops = circ.count_ops()
    return {"ns": round(length(circ, hw.TARGET)[0] * 1e9, 1), "cz": pairs(circ), "if_else": ops.get("if_else", 0), "measure": ops.get("measure", 0), "not_allowed": not_allowed(circ)}


def pairs(circ):
    """CZ gates, also those inside conditional blocks."""
    from superopt.physical_search import gate_pairs
    return sum(1 for _ in gate_pairs(circ))


def distance(pre, out, where):
    """Total variation distance of the exact answers from |0...0>, over the program's bits; None if too large."""
    import dynamic_pairs as DP
    try:
        bits = list(range(pre.num_clbits))
        return DP.distance(DP.distribution(pre, bits), DP.distribution(out, where))
    except (DP.TooLarge, MemoryError):
        return None


def use_sorted():
    global ROWS, OUT, RAW, OUTPUTS
    ROWS, OUT, RAW, OUTPUTS = SORTED_FILES


def sorted_job(args):
    use_sorted()
    return job(args, True)


def job(args, in_order=False):
    key, seed = args
    start = time.perf_counter()
    try:
        import any_angle as A
        import final_21 as F
        import hardware as hw
        import time_search as TS
        from qiskit import qpy

        from kingston_run import not_allowed
        from superopt.time_search import search_times
        g = P._setup()
        if "no_copy" not in g:
            g["no_copy"], g["alts_no_copy"] = g["table"].without("copy"), g["alts"].without("copy")
        pre, outs, row, failed = P.load(os.path.join(P.PRE, key)), {}, {}, []

        def ours(seed, ibm=False, circ=pre, **options):
            A._forget()
            g["no_copy"].local_options.clear()
            t = time.perf_counter()
            if ibm:
                options["accept"] = lambda c: not not_allowed(c)
            out = search_times(circ, hw.TARGET, seed, g["no_copy" if ibm else "table"], g["alts_no_copy" if ibm else "alts"], measure=TS._measure_ibm if in_order else TS._measure, gates=GATES, feedforward=True, **options)[0]
            return out, time.perf_counter() - t

        def level_3(circs, seed):
            t = time.perf_counter()
            found = [(F.level_3(c, seed, True) if in_order else P.plain(c, seed))[0] for c in circs]
            s = time.perf_counter() - t
            return min(found, key=lambda c: timed(c)["ns"]), s

        def longer(run, first, spent, budget):
            """The shortest of the first run and of more, until the budget is used up."""
            best, runs = first, 1
            while spent < budget and runs < C.MAX_RUNS:
                t = time.perf_counter()
                try:
                    out, s = run(10**6 * (seed + 1) + runs)
                    best = min(best, timed(out), key=lambda r: r["ns"])
                except AssertionError as e:                      # a run that refuses its own result gives no circuit; its time counts
                    s = time.perf_counter() - t
                    failed.append([10**6 * (seed + 1) + runs, str(e)[:100]])
                runs, spent = runs + 1, spent + s
            return {**best, "runs": runs, "s": round(spent, 2)}
        if "warm" not in g:                                      # the first compilation of a process also loads and compiles our own code; that is nobody's compile time
            from qiskit import QuantumCircuit
            small = QuantumCircuit(3, 3)
            for k in range(2):
                small.h(range(3))
                small.cx(0, 1)
                small.t(1)
                small.cx(1, 2)
                small.measure(k, k)
                with small.if_test((small.clbits[k], 1)):
                    small.x(2)
            small.measure(2, 2)
            small = B.clifford_t(small)
            for ibm in (False, True):
                for options in ({}, {"conditionals": True}):
                    ours(0, ibm, small, **options)
            level_3([small], 0)
            g["warm"] = True
        programs = [c for n, c in sorted(C.qlin_programs(key).items())]
        for arm, run in (("o3", lambda s: level_3([pre], s)), ("v21", ours), ("new", lambda s: ours(s, conditionals=True)), ("qlin", lambda s: level_3(programs, s)),
                         ("v21_ibm", lambda s: ours(s, True)), ("new_ibm", lambda s: ours(s, True, conditionals=True))):
            outs[arm], s = run(seed)
            row[arm] = {**timed(outs[arm]), "legal": C.legal(outs[arm]), "s": round(s, 2)}
        for arm, name, run in (("v21", "v21_time", ours), ("qlin", "qlin_time", lambda s: level_3(programs, s))):
            row[name] = longer(run, {k: v for k, v in row[arm].items() if k != "legal"}, row[arm]["s"], row["new"]["s"])
        if failed:
            row["failed_extra_runs"] = failed
        os.makedirs(OUTPUTS, exist_ok=True)
        for arm, out in outs.items():
            with open(os.path.join(OUTPUTS, f"{key}.{seed}.{arm}.qpy"), "wb") as fh:
                qpy.dump([pre, out], fh)
        for arm in ("v21", "new", "new_ibm"):
            row[arm]["distance"] = distance(pre, outs[arm], list(range(pre.num_clbits)))
        return {"key": key, "seed": seed, **row, "wall_s": round(time.perf_counter() - start, 1)}
    except Exception as e:
        return {"key": key, "seed": seed, "error": f"{type(e).__name__}: {e}"[:300], "traceback": traceback.format_exc()[-1500:]}


def run(workers, only=None, work=job):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    for name in ("SUPEROPT_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    done = set()
    if os.path.exists(RAW):
        with open(RAW) as fh:
            done = {(r["key"], r["seed"]) for r in map(json.loads, fh) if "error" not in r}
    todo = [(c["key"], s) for s in SEEDS for c in sorted(D.listed(), key=lambda c: -c["ops"]) if (c["key"], s) not in done and (not only or c["key"] in only)]
    t0 = time.time()
    with open(RAW, "a") as fh, ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for n, f in enumerate(as_completed([pool.submit(work, a) for a in todo]), 1):
            r = f.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{time.time() - t0:6.0f} s {n}/{len(todo)} {r['key']} {r['seed']} {r.get('error', r.get('wall_s'))}", flush=True)


# ---------- summary ----------

def table(per, info, first, second):
    import compare_summary as S
    return [{"key": k, "half": info[k]["group"], "family": k if info[k]["group"].startswith("random") else info[k]["family"],
             "x": st.mean(math.log(r[first]["ns"] / r[second]["ns"]) for r in rs), **S._versus(*([r[a]["ns"] for r in rs] for a in (first, second, "o3")))} for k, rs in per.items()]


def clearly_better(rows):
    whole, families = W.ratio(rows), {}
    for r in rows:
        families.setdefault(r["family"], []).append(r["x"])
    best = min(families, key=lambda f: st.mean(r["x"] for r in rows if r["family"] != f) * -1)       # the family without which R is largest
    rest = math.exp(st.mean(r["x"] for r in rows if r["family"] != best))
    tests = {"a_ratio_at_most_0.90": whole["ratio"] <= MOST, "b_interval_below_1": whole["ci95"][1] < 1, "c_without_best_family_at_most_0.95": rest <= WITHOUT_BEST}
    return {**whole, "best_family": best, "ratio_without_it": round(rest, 4), **tests, "verdict": "clearly better" if all(tests.values()) else "not clearly better"}


def summary():
    if os.path.exists(RAW):
        with open(RAW) as fh:
            last = {(r["key"], r["seed"]): r for r in map(json.loads, fh)}
        with open(ROWS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
            fh.write("".join(json.dumps(last[k]) + "\n" for k in sorted(last)).encode())
    with gzip.open(ROWS, "rt") as fh:
        rows = [json.loads(line) for line in fh]
    info, good = {c["key"]: c for c in D.listed()}, [r for r in rows if "error" not in r]
    per = {k: [r for r in good if r["key"] == k] for k in sorted({r["key"] for r in good})}
    checked = [(r[a]["distance"], r["key"], r["seed"], a) for r in good for a in ("v21", "new", "new_ibm") if r[a].get("distance") is not None]
    res = {"circuits": len(per), "runs": len(good), "errors": [[r["key"], r["seed"], r["error"]] for r in rows if "error" in r], "missing": sorted(set(info) - set(per)),
           "not_legal": [[r["key"], r["seed"], a] for r in good for a in ("v21", "new", "new_ibm", "v21_ibm") if not r[a]["legal"]],
           "simulated": len(checked), "largest_distance": max(checked, default=None)}
    pairs_of = {"claim_1_new_against_v21_same_compile_time": ("new", "v21_time"), "claim_2_new_against_qlin": ("new", "qlin"), "new_against_v21_one_run": ("new", "v21"),
                "new_against_qlin_same_compile_time": ("new", "qlin_time"), "v21_against_qlin": ("v21", "qlin"), "new_ibm_against_v21_ibm": ("new_ibm", "v21_ibm"), "new_ibm_against_qlin": ("new_ibm", "qlin")}
    for name, (a, b) in pairs_of.items():
        t = table(per, info, a, b)
        whole = clearly_better(t) if name.startswith("claim_1") else {**W.ratio(t), "verdict": W.verdict(W.ratio(t))}
        res[name] = {"all": whole, **{g: W.ratio([r for r in t if r["half"] == g]) for g in GROUPS if any(r["half"] == g for r in t)}, "per_circuit": sorted(t, key=lambda r: r["x"])}
    again = {("bqcp_random_4_0", None), ("qiskit_random_3_3", None), ("qiskit_random_7_0", None), ("qiskit_random_7_1", None), ("bqcp_random_8_0", 1)}      # run after the first run, see the docstring
    first = {k: [r for r in rs if not any(k.endswith(name) and seed in (None, r["seed"]) for name, seed in again)] for k, rs in per.items()}
    first = {k: rs for k, rs in first.items() if rs}
    without = {"claim_1": clearly_better(table(first, info, "new", "v21_time")), "claim_2": W.ratio(table(first, info, "new", "qlin"))}
    without["claim_2"]["verdict"] = W.verdict(without["claim_2"])
    res["claims_on_the_first_run_only"] = without
    mean = lambda arm, f: round(st.mean(st.mean(f(r[arm], r) for r in rs) for rs in per.values()), 2)       # noqa: E731
    res["arms"] = {a: {"cut_against_o3_percent": mean(a, lambda x, r: 100 * (1 - x["ns"] / r["o3"]["ns"])), "cz": mean(a, lambda x, r: x["cz"]), "if_else": mean(a, lambda x, r: x["if_else"]),
                       "measure": mean(a, lambda x, r: x["measure"]), "s": mean(a, lambda x, r: x["s"]),
                       "outputs_not_allowed_by_ibm": sum(bool(r[a]["not_allowed"]) for r in good), "circuits_not_allowed_seed_0": sum(bool(r[a]["not_allowed"]) for r in good if r["seed"] == 0)} for a in ARMS}
    res["cz_new_against_v21"] = {"more": sum(st.mean(r["new"]["cz"] - r["v21"]["cz"] for r in rs) > 0 for rs in per.values()), "fewer": sum(st.mean(r["new"]["cz"] - r["v21"]["cz"] for r in rs) < 0 for rs in per.values())}
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps({k: ({g: x for g, x in v.items() if g != "per_circuit"} if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["select", "programs", "unpack", "run", "summary"])
    ap.add_argument("--circuits")
    ap.add_argument("--qlin")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--sorted", action="store_true", help="the repetition with the quicker order for every compiler")
    a = ap.parse_args()
    if a.sorted:
        use_sorted()
    if a.part == "select":
        select(a.circuits, os.path.abspath(a.qlin))
    elif a.part == "programs":
        D.programs(os.path.abspath(a.qlin))
    elif a.part == "unpack":
        with tarfile.open(D.INPUTS) as tar:
            tar.extractall(P.CKPT, filter="data")
    elif a.part == "run":
        run(a.workers, a.only, sorted_job if a.sorted else job)
    else:
        summary()


if __name__ == "__main__":
    main()
