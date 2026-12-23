"""The joint search with quantum gates in place of measurement and feed-forward among its candidates
(superopt/feedforward.py, search_mappings(gates=GATES)), on the 15 dynamic circuits of the 120 not
used for the joint search's design (compare_tools.py), by Kingston time.

The setting (GATES forms, GATE_FINISH, GATE_TRIES) was chosen on mqt_iqpe_16, mqt_iqpe_32,
mqt_ghz_dynamic_32 and mqt_ghz_dynamic_128 with seeds 1000 and 1001, not on these 15.

Arms, all from the same input (O3's Clifford+T circuit) and with the same seed, in one run:
  o3       Qiskit level 3
  joint    the joint search as in mapping_search.py (gates=0)
  gates    the joint search with the new forms
  forms    level 3 on every form of feedforward.gate_versions, the fastest: what the replacement
           gives without our rules or mapping search
  qlin     level 3 on the programs of qlin's search (compare_tools.py), the fastest of the two
  o3_time, qlin_time   (first TIME_SEEDS seeds) the fastest of as many runs with other seeds as fit in the
           compile time of `gates`
Each arm's row has its time, CZs, conditionals and measurements. Where the state fits, the exact output
distribution of the `gates` circuit is compared with the input's (total variation distance).

  python experiments/v2/gates_for_feedforward.py --part run --seeds 6 --workers 4
  python experiments/v2/gates_for_feedforward.py --part verify --seeds 6 --workers 4
  python experiments/v2/gates_for_feedforward.py --part summary
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
import traceback

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import compare_tools as C  # noqa: E402
import mapping_search as M  # noqa: E402
import physical_search as P  # noqa: E402

GATES, TIME_SEEDS, MAX_RUNS = 4, 3, 300
OUT = os.path.join(P.CKPT, "gates_for_feedforward.jsonl")
ROWS = os.path.join(P.RESULTS, "gates_for_feedforward_rows.jsonl.gz")
SUMMARY = os.path.join(P.RESULTS, "gates_for_feedforward.json")


def circuits():
    return [(k, p) for k, p in C.held_out() if C.is_dynamic(P.o3_circuit(k, p))]


def describe(circ, d):
    ops = circ.count_ops()
    return {"ns": round(d * 1e9, 1), "cz": ops.get("cz", 0), "if_else": ops.get("if_else", 0), "measure": ops.get("measure", 0)}


def plain(circ, seed):
    out, d, _ = P.plain(circ, seed)
    return describe(out, d)


def repeat(circs, seed, budget):
    t, best, n = time.perf_counter(), math.inf, 0
    while n < 1 or (time.perf_counter() - t < budget and n < MAX_RUNS):
        best = min(best, P.plain(circs[n % len(circs)], 10**6 * (seed + 1) + n)[1])
        n += 1
    return {"ns": round(best * 1e9, 1), "runs": n}


def check(pre, out):
    """Total variation distance of the exact output distributions, or why there is none."""
    import dynamic_pairs as D
    used = lambda c: len({q for i in c.data if i.operation.name != "barrier" for q in i.qubits})      # noqa: E731
    if max(used(pre), used(out)) > C.SIM_QUBITS:
        return "too large"
    try:
        bits = list(range(pre.num_clbits))
        return D.distance(D.distribution(pre, bits), D.distribution(out, bits))
    except D.TooLarge:
        return "too large"


def verify(key, path, seed):
    """As check, but from a random product state on the program's qubits (from |0...0> the measured QFT is
    uniform whatever its rotations are), for every form as such and for the `gates` output after mapping."""
    import dynamic_pairs as D
    import hardware as hw
    import numpy as np
    from qiskit import QuantumCircuit
    from superopt.feedforward import gate_versions
    from superopt.mapping_search import search_mappings
    pre = P.o3_circuit(key, path)
    n, bits = pre.num_qubits, list(range(pre.num_clbits))
    angles = np.random.default_rng(seed).uniform(0, math.pi, (n, 3))

    def prepared(circ, where):
        out = QuantumCircuit(circ.num_qubits)
        out.add_bits(circ.clbits)
        for reg in circ.cregs:
            out.add_register(reg)
        for q in range(n):
            out.u(*angles[q], where[q])
        for inst in circ.data:
            out.append(inst.operation, [circ.find_bit(q).index for q in inst.qubits], [circ.find_bit(c).index for c in inst.clbits])
        return out

    def measure(mapped):
        out, d = hw._own_passes(mapped)
        out._layout = mapped._layout                # these passes keep the qubits but drop the layout
        return out, d

    want = D.distribution(prepared(pre, range(n)), bits)
    row = {"key": key, "seed": seed}
    for name, form in gate_versions(pre, hw.TARGET.num_qubits):
        if form.num_qubits <= C.SIM_QUBITS:
            try:
                row[name] = D.distance(want, D.distribution(prepared(form, range(n)), bits))
            except D.TooLarge:
                row[name] = "too large"
    g = P._setup()
    out, _, rep = search_mappings(pre, hw.TARGET, seed, g["table"], g["alts"], measure=measure, gates=GATES)
    where = out.layout.initial_index_layout(filter_ancillas=True)
    row["output"] = D.distance(want, D.distribution(prepared(out, where), bits))
    row["output_version"] = min(rep["candidates"], key=lambda c: c["time"])["version"]
    return row


VERIFY = ("mqt_dynamic_qft_4", "mqt_dynamic_qft_8", "mqt_iqpe_4", "mqt_iqpe_8", "mqt_ghz_dynamic_4", "mqt_ghz_dynamic_8")
VERIFIED = os.path.join(P.RESULTS, "gates_for_feedforward_verify.json")


def _verify(args):
    return verify(*args)


def verify_all(seeds, workers):
    import multiprocessing as mp
    paths = dict(circuits())
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(_verify, [(k, paths[k], s) for k in VERIFY for s in seeds], chunksize=1)
    with open(VERIFIED, "w") as fh:
        json.dump(rows, fh, indent=1)
        fh.write("\n")
    return rows


def job(key, path, seed):
    import hardware as hw
    from superopt.feedforward import gate_versions
    pre = P.o3_circuit(key, path)
    forms = gate_versions(pre, hw.TARGET.num_qubits)
    row = {"forms": [n for n, _ in forms], "o3": plain(pre, seed)}
    out, d, rep = M._joint(pre, seed)
    row["joint"] = {**describe(out, d), "s": round(rep["seconds"], 2)}
    if forms:
        out, d, rep = M._joint(pre, seed, gates=GATES)
        best = min(rep["candidates"], key=lambda c: c["time"])
        row["gates"] = {**describe(out, d), "s": round(rep["seconds"], 2), "version": best["version"]}
        row["candidates"] = [[c["version"], c["mapping"], round(c["time"] * 1e9, 1)] for c in rep["candidates"]]
        row["forms_o3"] = min(({**plain(f, seed), "form": n} for n, f in forms), key=lambda r: r["ns"])
    else:                                                           # nothing to replace: the same search
        row["gates"] = {**row["joint"], "version": "no form"}
    row["distance"] = check(pre, out)
    programs = [c for n, c in C.qlin_programs(key).items() if "fast" not in n]
    if programs:
        row["qlin"] = min((plain(c, seed) for c in programs), key=lambda r: r["ns"])
    if seed < TIME_SEEDS:
        row["o3_time"] = repeat([pre], seed, row["gates"]["s"])
        if programs:
            row["qlin_time"] = repeat(programs, seed, row["gates"]["s"])
    return row


def _job(args):
    key, path, seed = args
    t = time.perf_counter()
    try:
        return {"key": key, "seed": seed, **job(key, path, seed), "wall_s": round(time.perf_counter() - t, 1)}
    except Exception as e:
        return {"key": key, "seed": seed, "error": f"{type(e).__name__}: {e}"[:400], "traceback": traceback.format_exc()[-1500:]}


def run(seeds, workers, only):
    import multiprocessing as mp
    import hardware
    hardware.share_threads(workers)
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            done = {(r["key"], r["seed"]) for r in map(json.loads, fh) if "error" not in r}
    cost = {k: r["joint_s"] + 1e3 * ("_64" in k) for (k, s), r in C.joint_rows().items() if s == 0}
    todo = [(k, p, s) for s in seeds for k, p in sorted(circuits(), key=lambda kp: -cost[kp[0]])
            if (k, s) not in done and (not only or k in only)]
    print(f"{len(todo)} runs, {workers} at once", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool, open(OUT, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(_job, todo), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{time.time() - t0:7.0f} s  {i}/{len(todo)}  {r['key']} {r['seed']}  {r.get('error', r.get('wall_s'))}", flush=True)


def summary():
    """Per circuit: mean time over the seeds for each arm; over circuits: mean cut against level 3. Compile
    times are from the first TIME_SEEDS seeds (part of the others ran while a second copy was running)."""
    with open(OUT) as fh:
        rows = {(r["key"], r["seed"]): r for r in map(json.loads, fh) if "error" not in r}
    rows = [rows[k] for k in sorted(rows)]
    with gzip.GzipFile(ROWS, "wb", mtime=0) as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows).encode())
    mean = lambda xs: sum(xs) / len(xs)                             # noqa: E731
    cut = lambda r, arm, base="o3": 100 * (1 - r[arm]["ns"] / r[base]["ns"])       # noqa: E731
    per = {}
    for key in sorted({r["key"] for r in rows}):
        rs = [r for r in rows if r["key"] == key]
        timed = [r for r in rs if "o3_time" in r]
        e = {"seeds": len(rs)}
        for arm in ("o3", "joint", "gates", "forms_o3", "qlin"):
            if arm in rs[0]:
                e[arm] = {f: round(mean([r[arm][f] for r in rs]), 1) for f in ("ns", "cz", "if_else", "measure")}
                e[arm]["cut_percent"] = round(mean([cut(r, arm) for r in rs]), 2)
        e["joint"]["s"], e["gates"]["s"] = (round(mean([r[a]["s"] for r in timed]), 1) for a in ("joint", "gates"))
        e["gates_vs_joint_percent"] = round(mean([cut(r, "gates", "joint") for r in rs]), 2)
        e["versions"] = sorted({r["gates"]["version"] for r in rs})
        for arm in ("o3_time", "qlin_time"):
            if timed and arm in timed[0]:
                e[arm] = {"ns": round(mean([r[arm]["ns"] for r in timed]), 1),
                          "gates_ns_same_seeds": round(mean([r["gates"]["ns"] for r in timed]), 1)}
        ds = [r["distance"] for r in rs]
        e["checked"] = sum(not isinstance(d, str) for d in ds)
        e["max_distance"] = max((d for d in ds if not isinstance(d, str)), default=None)
        per[key] = e
    longer = [[r["key"], r["seed"]] for r in rows if r["gates"]["ns"] > r["joint"]["ns"] or r["gates"]["ns"] > r["o3"]["ns"]]
    over = {arm: round(mean([e[arm]["cut_percent"] for e in per.values()]), 2) for arm in ("joint", "gates")}
    changed = [e for e in per.values() if "forms_o3" in e]
    over["with_a_form"] = {"circuits": len(changed), **{arm: round(mean([e[arm]["cut_percent"] for e in changed]), 2) for arm in ("joint", "gates", "forms_o3")}}
    q = [e for e in per.values() if "qlin" in e]
    out = {"runs": len(rows), "circuits": len(per), "mean_cut_percent": over,
           "qlin_circuits": {"count": len(q), **{arm: round(mean([e[arm]["cut_percent"] for e in q]), 2) for arm in ("qlin", "joint", "gates") if q}},
           "longer_than_joint_or_o3": longer, "per_circuit": per}
    with open(SUMMARY, "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["run", "verify", "summary"])
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    if args.part == "run":
        run(range(args.seeds), args.workers, args.only)
    elif args.part == "verify":
        print(json.dumps(verify_all(range(args.seeds), args.workers), indent=1))
    else:
        print(json.dumps(summary(), indent=1))


if __name__ == "__main__":
    main()
