"""Version 2.1 of the optimizer against 2.0 on dynamic circuits, and the qlin comparison with IBM's timing (README Section 16.21)

2.1 is search_times(feedforward=True): it takes the fastest of more candidates by superopt/feedforward_time.py, the timing model that passed its test in Section
16.20. 2.0 chose by the usual model. The option was built on the inputs of the second timing test only. The circuits, the claim and the options were committed
before anything here was compiled.

CIRCUITS    new           NEW below: random dynamic circuits and constructions (timing_export.py) that were never compiled before
            dynamic_test  the 50 circuits of the qlin comparison (Section 16.10), conditionals_test the 27 of Section 16.13. Both are known from earlier versions, but were
                          not used for the option
ARMS        o3, v20, v21 (with gates in place of feed-forward where that is faster, the main version), v20_normal, v21_normal (without), qlin (O3 on the faster of its two
            programs; dynamic_test only). Seeds 0, 1, 2.
MODEL       Lengths by feedforward_time.length for every arm. 2.1 chooses with this clock, from more candidates than 2.0 has, so by
            this clock it hardly can be longer: the model's gain is a size, not evidence. 2.1 also tends to pick circuits that the model underestimates.
CLAIM       Decided by IBM's schedule only, on seed 0 of new and dynamic_test: 2.1 is shorter than 2.0 (v21 against v20). x = ln(v21 / v20) for each circuit, 0 where both
            compile it to the same circuit. R = exp of the mean of x, with a 95% interval from 20,000 resamples of whole families within each of the two sets (a random "mixed" circuit is its own family). "holds" if the interval is
            below 1 and more circuits are won than lost (by more than 0.05%), "fails" if R is 1 or more or more are lost than won, "not shown" otherwise. Circuits that the
            chip does not take in both versions are left out and listed before the job.
ALSO        without a claim: the same for the normal versions, the cuts against O3 on IBM's schedule, the model's error on these outputs, and the qlin comparison of Section 16.10
            by the model: measure and verdict rule as there, reported whichever way it goes. A circuit without a conditional must come out the same as in 2.0 (--part same).

A first run was stopped after 154 rows, when its simulations showed a bug of 2.0 (parity.py could move the copy of a bit to before the readout that it copies). Both versions were run
again from the start with the fix; circuits, options and claim stayed.

REPEATED    after all results were seen, because the time of a circuit with feed-forward depends on the order of independent instructions (Section 16.28): --part sorted runs dynamic_test again
            with the present code, for v21, v21_normal, o3 and qlin, and gives every compiler's circuit the quicker of the written and the time order. The rows above stay as they are; the
            repetition has its own files (feedforward_test_sorted*), the same measure and the same verdict rule.

NOTHING IS SENT TO THE CHIP unless --submit is given and the question that follows is answered with RUN.

  python experiments/v2/feedforward_test.py --part inputs              # writes the new inputs
  python experiments/v2/feedforward_test.py --part unpack
  python experiments/v2/feedforward_test.py --part run --workers 4
  python experiments/v2/feedforward_test.py --part sorted --workers 4  # and --part sorted-summary
  python experiments/v2/feedforward_test.py --part same
  python experiments/v2/feedforward_test.py --part summary             # by the model
  python experiments/v2/feedforward_test.py --part choose              # the circuits of the chip job
  python experiments/v2/feedforward_test.py --part check               # chip time. Sends nothing
  python experiments/v2/feedforward_test.py --part choice --submit     # one job
  python experiments/v2/feedforward_test.py --part fetch
  python experiments/v2/feedforward_test.py --part verdict
"""
import argparse
import gzip
import json
import math
import os
import random
import re
import statistics as st
import time
import traceback

import kingston_run as K

SEEDS, GATES, SHOTS, MOST_SECONDS, MANY = (0, 1, 2), 4, 10, 40, 50
NEW = {"mixed": [(k,) for k in range(24, 60)], "pauli_gadget": [(5, 4, 4), (6, 3, 2), (7, 4, 5)], "ghz_fusion": [(3, 5), (5, 3)], "measured_uncompute": [(3, 4), (5, 2)],
       "random_blocks": [(7, 5), (8, 4), (11, 3), (13, 2)], "cnot_wire": [(6,), (10,)], "cluster": [(4,), (8,)]}
ARMS = {"v20": (GATES, False), "v21": (GATES, True), "v20_normal": (0, False), "v21_normal": (0, True)}
INPUTS = os.path.join(K.RESULTS, "feedforward_test_inputs.qpy.gz")
ROWS, OUT = os.path.join(K.RESULTS, "feedforward_test_rows.jsonl.gz"), os.path.join(K.RESULTS, "feedforward_test.json")
CHIP, CHIP_INFO = (os.path.join(K.RESULTS, "feedforward_test_chip." + e) for e in ("qpy.gz", "json"))
CKPT = os.path.join(K.ROOT, "experiments", "checkpoints", "v2")
RAW, OUTPUTS = os.path.join(CKPT, "feedforward_test.jsonl"), os.path.join(CKPT, "feedforward_test_outputs")
SORTED = {"raw": os.path.join(CKPT, "feedforward_test_sorted.jsonl"), "rows": os.path.join(K.RESULTS, "feedforward_test_sorted_rows.jsonl.gz"), "out": os.path.join(K.RESULTS, "feedforward_test_sorted.json")}


# ---------- circuits ----------

def inputs():
    import conditionals_export as X
    import timing_export as T
    from qiskit import qpy
    circs = []
    for family, sizes in NEW.items():
        for size in sizes:
            assert size not in X.SIZES.get(family, ()) and size not in T.OWN.get(family, ()) and (family != "mixed" or size[0] >= T.MIXED)
            name = f"{family}_{'_'.join(map(str, size))}"
            rng = random.Random(X.seed_of(f"timing2/{name.replace('mixed_', 'mixed-')}"))
            circ = T.mixed(size[0], rng) if family == "mixed" else (getattr(T, family, None) or getattr(X, family))(*size, rng)
            circ.name = name
            circs.append(circ)
    with open(INPUTS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
        qpy.dump(circs, fh)
    print(len(circs), "inputs")


def new_inputs():
    from qiskit import qpy
    with gzip.open(INPUTS, "rb") as fh:
        return {c.name: c for c in qpy.load(fh)}


def info():
    """{key: (set, family)}"""
    import dynamic_test as D
    import order_test as O
    return {**{k: ("new", k if k.startswith("mixed") else re.sub(r"(_\d+)+$", "", k)) for k in new_inputs()},
            **{c["key"]: ("dynamic_test", c["family"]) for c in D.listed()}, **{c["key"]: ("conditionals_test", c["family"]) for c in O.listed(O.CONDITIONALS[0])}}


# ---------- runs ----------

def timed(circ):
    import hardware as hw

    from superopt.feedforward_time import length
    ops = circ.count_ops()
    return {"ibm": round(length(circ, hw.TARGET)[0] * 1e9, 1), "usual": round(hw.duration(circ) * 1e9, 1), "cz": ops.get("cz", 0), "if_else": ops.get("if_else", 0)}


def distance(pre, out):
    """Total variation distance of the exact answers of an input and its output, from a random product state on the program's qubits, except those that the program
    resets first: they start in |0>, and such a reset is dropped. None if too large."""
    import dynamic_pairs as DP
    import numpy as np
    first = {}
    for i in pre.data:
        for q in i.qubits:
            first.setdefault(pre.find_bit(q).index, i.operation.name)
    rng, where = np.random.default_rng(0), out.layout.initial_index_layout(filter_ancillas=True)
    start = {q: rng.uniform(0, math.pi, 3) for q in range(pre.num_qubits) if first.get(q) != "reset"}

    def answers(circ, place):
        new = circ.copy_empty_like()
        for q, a in start.items():
            new.u(*a, place[q])
        for i in circ.data:
            new.append(i)
        return DP.distribution(new, list(range(pre.num_clbits)))
    if pre.num_qubits > 11:
        return None
    try:
        return DP.distance(answers(pre, range(pre.num_qubits)), answers(out, where))
    except (DP.TooLarge, MemoryError):
        return None


def job(args):
    group, key, seed = args
    t = time.perf_counter()
    try:
        import final_compare  # noqa: F401  first: sets the paths
        import any_angle as A
        import compare_tools as C
        import dynamic_test as D
        import hardware as hw
        import physical_search as P
        import time_search as TS
        from large_circuits import CLIFFORD_T
        from qiskit import qpy, transpile

        from superopt.time_search import search_times
        if group == "new":
            pre = transpile(D.finished(new_inputs()[key]), basis_gates=CLIFFORD_T,
                            optimization_level=3, seed_transpiler=0)
        else:
            import order_test as O
            pre = P.o3_circuit(key, dict(O.sets()[group])[key])
        g, outs = P._setup(), {"o3": P.plain(pre, seed)[0]}
        row = {"o3": timed(outs["o3"])}
        for arm, (gates, feedforward) in ARMS.items():
            A._forget()
            start = time.perf_counter()
            outs[arm] = search_times(pre, hw.TARGET, seed, g["table"], g["alts"], measure=TS._measure, gates=gates, feedforward=feedforward)[0]
            row[arm] = {**timed(outs[arm]), "legal": C.legal(outs[arm]), "s": round(time.perf_counter() - start, 2)}
            if seed == 0:
                row[arm]["distance"] = distance(pre, outs[arm])
        if seed == 0:
            os.makedirs(OUTPUTS, exist_ok=True)
            for arm, out in outs.items():
                with open(os.path.join(OUTPUTS, f"{key}.{arm}.qpy"), "wb") as fh:
                    qpy.dump(out, fh)
        found = [timed(P.plain(c, seed)[0]) for n, c in C.qlin_programs(key).items() if "fast" not in n] if group == "dynamic_test" else []
        if found:                                             # by each clock the program that is faster by it
            row["qlin"] = {n: min(f[n] for f in found) for n in ("ibm", "usual")}
        return {"set": group, "key": key, "seed": seed, **row, "wall_s": round(time.perf_counter() - t, 1)}
    except Exception as e:
        return {"set": group, "key": key, "seed": seed, "error": f"{type(e).__name__}: {e}"[:300], "traceback": traceback.format_exc()[-1500:]}


def sorted_job(args):
    key, seed = args
    try:
        import final_compare  # noqa: F401  first: sets the paths
        import any_angle as A
        import compare_tools as C
        import final_21 as F
        import hardware as hw
        import physical_search as P
        import time_search as TS

        from superopt.time_search import search_times
        g, pre, row = P._setup(), P.load(os.path.join(P.PRE, key)), {}
        row["o3"] = timed(F.level_3(pre, seed, True)[0])
        for arm in ("v21", "v21_normal"):
            A._forget()
            start = time.perf_counter()
            out = search_times(pre, hw.TARGET, seed, g["table"], g["alts"], measure=TS._measure_ibm, gates=ARMS[arm][0], feedforward=True)[0]
            row[arm] = {**timed(out), "legal": C.legal(out), "s": round(time.perf_counter() - start, 2)}
            if seed == 0:
                row[arm]["distance"] = distance(pre, out)
        row["qlin"] = {"ibm": min(timed(F.level_3(c, seed, True)[0])["ibm"] for n, c in C.qlin_programs(key).items() if "fast" not in n)}
        return {"key": key, "seed": seed, **row}
    except Exception as e:
        return {"key": key, "seed": seed, "error": f"{type(e).__name__}: {e}"[:300], "traceback": traceback.format_exc()[-1500:]}


def run_sorted(workers):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.environ.setdefault("SUPEROPT_THREADS", "1")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    done = set()
    if os.path.exists(SORTED["raw"]):
        with open(SORTED["raw"]) as fh:
            done = {(r["key"], r["seed"]) for r in map(json.loads, fh) if "error" not in r}
    todo = [(key, s) for s in SEEDS for key, (group, _) in info().items() if group == "dynamic_test" and (key, s) not in done]
    with open(SORTED["raw"], "a") as fh, ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for n, f in enumerate(as_completed([pool.submit(sorted_job, a) for a in todo]), 1):
            r = f.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{n}/{len(todo)} {r['key']} {r['seed']} {r.get('error', '')}", flush=True)


def summary_sorted():
    if os.path.exists(SORTED["raw"]):
        with open(SORTED["raw"]) as fh:
            last = {(r["key"], r["seed"]): r for r in map(json.loads, fh)}
        with open(SORTED["rows"], "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
            fh.write("".join(json.dumps(last[k]) + "\n" for k in sorted(last)).encode())
    with gzip.open(SORTED["rows"], "rt") as fh:
        rows = [json.loads(line) for line in fh]
    good, kinds = [r for r in rows if "error" not in r], info()
    per = {k: [r for r in good if r["key"] == k] for k in sorted({r["key"] for r in good})}
    distances = [r[a]["distance"] for r in good for a in ("v21", "v21_normal") if r[a].get("distance") is not None]
    res = {"runs": len(good), "errors": [[r["key"], r["seed"], r["error"]] for r in rows if "error" in r], "not_legal": [[r["key"], r["seed"]] for r in good if not (r["v21"]["legal"] and r["v21_normal"]["legal"])],
           "simulated_outputs": len(distances), "largest_distance": max(distances, default=None),
           "cut_against_o3": {a: round(100 * st.mean(st.mean(1 - r[a]["ibm"] / r["o3"]["ibm"] for r in rs) for rs in per.values()), 2) for a in ("v21", "v21_normal", "qlin")},
           **{a + "_against_qlin": compared(per, kinds, a, "qlin", "ibm") for a in ("v21", "v21_normal")}}
    with open(SORTED["out"], "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps(res, indent=1))


def run(workers):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.environ.setdefault("SUPEROPT_THREADS", "1")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    done = set()
    if os.path.exists(RAW):
        with open(RAW) as fh:
            done = {(r["key"], r["seed"]) for r in map(json.loads, fh) if "error" not in r}
    todo = [(group, key, s) for s in SEEDS for key, (group, _) in info().items() if (key, s) not in done]
    t0 = time.time()
    with open(RAW, "a") as fh, ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for n, f in enumerate(as_completed([pool.submit(job, a) for a in todo]), 1):
            r = f.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{time.time() - t0:6.0f} s {n}/{len(todo)} {r['key']} {r['seed']} {r.get('error', r.get('wall_s'))}", flush=True)


def same():
    """Circuits without a conditional: the same output with and without the option."""
    import final_compare  # noqa: F401  first: sets the paths
    import any_angle as A
    import hardware as hw
    import physical_search as P
    import time_search as TS

    from superopt.time_search import search_times
    g, seen = P._setup(), 0
    for key, path in P.circuits():
        pre = P.o3_circuit(key, path)
        if "if_else" in pre.count_ops() or pre.size() > 150:
            continue
        outs = []
        for on in (False, True):
            A._forget()
            outs.append(search_times(pre, hw.TARGET, 0, g["table"], g["alts"], measure=TS._measure, gates=GATES, feedforward=on)[:2])
        assert outs[0] == outs[1], key
        seen += 1
        if seen == 30:
            break
    print(seen, "circuits without a conditional: the same output")


# ---------- summary by the model ----------

def rows_stored():
    with gzip.open(ROWS, "rt") as fh:
        return [json.loads(line) for line in fh]


def compared(per, kinds, first, second, clock):
    import compare_summary as S
    import wide_test as W
    table = [{"key": k, "half": kinds[k][0], "family": kinds[k][1], "x": st.mean(math.log(r[first][clock] / r[second][clock]) for r in rs),
              **S._versus([r[first][clock] for r in rs], [r[second][clock] for r in rs], [r["o3"][clock] for r in rs])} for k, rs in per.items() if second in rs[0]]
    whole = W.ratio(table)
    return {**whole, "verdict": W.verdict(whole)}


def summary():
    if os.path.exists(RAW):
        with open(RAW) as fh:
            last = {(r["set"], r["key"], r["seed"]): r for r in map(json.loads, fh)}
        with open(ROWS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
            fh.write("".join(json.dumps(last[k]) + "\n" for k in sorted(last)).encode())
    rows, kinds = rows_stored(), info()
    good = [r for r in rows if "error" not in r]
    distances = [r[a]["distance"] for r in good for a in ARMS if r[a].get("distance") is not None]
    res = {"runs": len(good), "errors": [[r["key"], r["seed"], r["error"]] for r in rows if "error" in r],
           "not_legal": [[r["key"], r["seed"], a] for r in good for a in ARMS if not r[a]["legal"]],
           "simulated_outputs": len(distances), "largest_distance": max(distances, default=None)}
    for group in ("new", "dynamic_test", "conditionals_test"):
        per = {k: [r for r in good if r["key"] == k] for k in sorted({r["key"] for r in good if r["set"] == group})}
        res[group] = {"cut_against_o3": {a: {c: round(100 * st.mean(st.mean(1 - r[a][c] / r["o3"][c] for r in rs) for rs in per.values()), 2) for c in ("ibm", "usual")}
                                         for a in (*ARMS, "qlin") if all(a in rs[0] for rs in per.values())},
                      "seconds": {a: round(st.mean(r[a]["s"] for rs in per.values() for r in rs), 2) for a in ARMS},
                      "v21_against_v20": compared(per, kinds, "v21", "v20", "ibm"), "v21_against_v20_normal": compared(per, kinds, "v21_normal", "v20_normal", "ibm")}
        if group == "dynamic_test":
            for a in ARMS:
                res[group][a + "_against_qlin"] = {c: compared(per, kinds, a, "qlin", c) for c in ("ibm", "usual")}
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps(res, indent=1))


# ---------- chip ----------

def choose():
    """Seed 0 of new and dynamic_test: both versions of every circuit on which 2.0 and 2.1 differ, and O3's."""
    from qiskit import qpy
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit

    from superopt.kingston import BACKEND as fake
    good = {r["key"]: r for r in rows_stored() if "error" not in r and r["seed"] == 0}
    circs, table, same_circuit, left_out = [], [], [], []

    def refused(circ):
        n = circ.count_ops().get("if_else", 0)
        if n > MANY:
            return f"{n} conditionals"
        if any(i.operation.name == "if_else" and not i.qubits for i in circ.data):
            return "a conditional without a qubit"
        return K.not_allowed(circ) or is_isa_circuit(circ, fake.target) or None
    for key, (group, family) in info().items():
        if group == "conditionals_test" or key not in good:
            continue
        outs = {}
        for arm in ("o3", *ARMS):
            with open(os.path.join(OUTPUTS, f"{key}.{arm}.qpy"), "rb") as fh:
                outs[arm] = qpy.load(fh)[0]
        o3 = refused(outs["o3"])
        for new, old in (("v21", "v20"), ("v21_normal", "v20_normal")):
            why = refused(outs[new]) or refused(outs[old])
            if why:
                left_out.append([key, new, why])
            elif outs[new] == outs[old]:
                same_circuit.append([key, new, group, family])
            else:
                for arm in (new, old) + (() if o3 or any(t["key"] == key and t["arm"] == "o3" for t in table) else ("o3",)):
                    circs.append(outs[arm])
                    table.append({"key": key, "arm": arm, "set": group, "family": family, "predicted_us": round(good[key][arm]["ibm"] / 1000, 3),
                                  "usual_us": round(good[key][arm]["usual"] / 1000, 3)})
    with open(CHIP, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
        qpy.dump(circs, fh)
    with open(CHIP_INFO, "w") as fh:
        json.dump({"circuits": table, "same_circuit": same_circuit, "left_out": left_out}, fh, indent=1)
        fh.write("\n")
    print(f"{len(table)} compiled circuits; the same circuit {len(same_circuit)}; left out {len(left_out)}")


def plan(backend):
    from qiskit import qpy
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit
    with open(CHIP_INFO) as fh, gzip.open(CHIP, "rb") as f:
        table, circs = json.load(fh)["circuits"], qpy.load(f)
    chip, runs = K.Chip(backend), []
    for i, c in zip(table, circs):
        if is_isa_circuit(c, backend.target):                    # a coupler that is out of use today
            c = K.place(c, chip)
        wrong = K.not_allowed(c) or is_isa_circuit(c, backend.target)
        if wrong:
            raise RuntimeError(f"{i['key']} {i['arm']}: {wrong}")
        runs.append((i["key"], i["arm"], 0, 0, c))
    return [("choice", SHOTS, runs)], chip


def verdict(rows):
    """The claim, from the rows of the job."""
    import numpy as np
    with open(CHIP_INFO) as fh:
        data = json.load(fh)
    table = {(t["key"], t["arm"]): t for t in data["circuits"]}
    ibm = {(r["key"], r["arm"]): r["ibm_us"] for r in rows if r.get("ibm_us") is not None}
    res = {"runs": len(ibm), "missing": [list(k) for k in table if k not in ibm]}
    for new, old in (("v21", "v20"), ("v21_normal", "v20_normal")):
        x = [(t["set"], t["family"], math.log(ibm[k, new] / ibm[k, old]), k) for (k, a), t in table.items() if a == new and (k, new) in ibm and (k, old) in ibm]
        differ = len(x)
        x += [(group, family, 0.0, k) for k, a, group, family in data["same_circuit"] if a == new]
        rng, total = np.random.default_rng(0), np.zeros(20_000)
        for group in sorted({g for g, *_ in x}):
            fams = {}
            for g, f, v, _ in x:
                if g == group:
                    fams.setdefault(f, []).append(v)
            s, n = np.array([sum(v) for v in fams.values()]), np.array([len(v) for v in fams.values()])
            pick = rng.integers(len(n), size=(len(total), len(n)))
            total += s[pick].sum(1) / n[pick].sum(1) * n.sum()
        lo, hi = np.exp(np.percentile(total / len(x), [2.5, 97.5]))
        r, won, lost = math.exp(st.mean(v for _, _, v, _ in x)), sum(v < -5e-4 for _, _, v, _ in x), sum(v > 5e-4 for _, _, v, _ in x)
        cuts = {a: round(st.mean(1 - ibm[k, a] / ibm[k, "o3"] for _, _, _, k in x if (k, "o3") in ibm and (k, a) in ibm), 4) for a in (new, old)}
        res[new] = {"circuits": len(x), "differ": differ, "ratio": round(r, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "won": won, "lost": lost,
                    "predicted_ratio": round(math.exp(st.mean(math.log(table[k, new]["predicted_us"] / table[k, old]["predicted_us"]) if (k, new) in table else 0.0 for *_, k in x)), 4),
                    "cut_against_o3_where_they_differ": cuts,
                    "verdict": "invalid" if res["missing"] else "fails" if r >= 1 or lost > won else "holds" if hi < 1 and won > lost else "not shown",
                    "losses": [[k, round(math.exp(v) - 1, 4)] for _, _, v, k in sorted(x, key=lambda y: -y[2]) if v > 5e-4]}
    errors = {a: [abs(table[k]["predicted_us"] / v - 1) for k, v in ibm.items() if k[1] == a] for a in ("o3", *ARMS)}
    res["model_error"] = {a: {"circuits": len(e), "mean": round(st.mean(e), 4), "within_5_percent": round(st.mean(v <= 0.05 for v in e), 3)} for a, e in errors.items() if e}
    print(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["inputs", "unpack", "run", "sorted", "sorted-summary", "same", "summary", "choose", "check", "choice", "fetch", "verdict"])
    ap.add_argument("--submit", action="store_true", help="really send the job, after a question")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.part == "unpack":
        import order_test
        order_test.unpack()
    elif a.part == "run":
        run(a.workers)
    elif a.part == "sorted":
        run_sorted(a.workers)
    elif a.part == "sorted-summary":
        summary_sorted()
    elif a.part in ("check", "choice"):
        service, backend = K.connect()
        jobs, chip = plan(backend)
        K.send(service, backend, chip, "choice", jobs, a.part == "choice" and a.submit, MOST_SECONDS)
    elif a.part == "fetch":
        K.fetch("choice")
    elif a.part == "verdict":
        for name in sorted(f for f in os.listdir(os.path.dirname(K.files(""))) if re.fullmatch(r"choice_\d+_\d+_results\.json\.gz", f)):
            with gzip.open(K.files(name), "rt") as fh:
                res = verdict(json.load(fh)["rows"])
            with open(K.files(name.replace("_results.json.gz", "_verdict.json")), "w") as fh:
                json.dump(res, fh, indent=1)
    else:
        {"inputs": inputs, "same": same, "summary": summary, "choose": choose}[a.part]()


if __name__ == "__main__":
    main()
