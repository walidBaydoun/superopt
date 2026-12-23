"""Rules for rotations by any angle (superopt/angles.py) and the faster joint search, on the 180 suite
circuits, by Kingston time and compile time.

Every circuit and seed runs all arms one after the other in one process, from the same input (O3's
Clifford+T circuit) and with the same seed:
  o3       Qiskit level 3
  joint    the joint search of mapping_search.py, with the speed-ups that change no output
  angles   the same with the any-angle rules
  fast     joint with fast=True (superopt/mapping_search.py), which can change the output
  both     angles and fast
  gates, gates_angles   (circuits with feed-forward) joint and angles with gates in place of
           feed-forward among the versions (gates_for_feedforward.py)
  before   (--before DIR, seed 0) the joint search of the checkout DIR, in a process of its own while
           this one waits: the compile time without the speed-ups, and that `joint` gives the same circuit
What one arm looked up and proved is forgotten before the next one starts, so each compile time is that
of a first compilation with the tables loaded.

verify compares outputs with their input by exact simulation, from a random product state on the
program's qubits, for circuits small enough.

  python experiments/v2/any_angle.py --part run --seeds 3 --workers 4 --before ../superopt_before
  python experiments/v2/any_angle.py --part verify --workers 4
  python experiments/v2/any_angle.py --part summary
"""
import argparse
import gzip
import json
import math
import os
import statistics as st
import subprocess
import sys
import time
import traceback

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(name, "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import mapping_search as M  # noqa: E402
import physical_search as P  # noqa: E402

GATES = 4
ARMS = {"joint": {}, "angles": {"angles": True}, "fast": {"fast": True}, "both": {"angles": True, "fast": True},
        "gates": {"gates": GATES}, "gates_angles": {"gates": GATES, "angles": True}}
OUT = os.path.join(P.CKPT, "any_angle.jsonl")
VERIFIED = os.path.join(P.CKPT, "any_angle_verify.jsonl")
ROWS = os.path.join(P.RESULTS, "any_angle_rows.jsonl.gz")
SUMMARY = os.path.join(P.RESULTS, "any_angle.json")

BEFORE = """
import json, os, sys
root, key, path, seed, ckpt, pre = sys.argv[1:]
sys.path[:0] = [os.path.join(root, "experiments", "v2"), root, os.path.join(root, "benchmarks")]
import physical_search as P
import mapping_search as M
import superopt.mapping_search as S
assert os.path.realpath(S.__file__).startswith(os.path.realpath(root)), S.__file__
P.PRE, P.TABLE, P.ALT = pre, os.path.join(ckpt, os.path.basename(P.TABLE)), os.path.join(ckpt, os.path.basename(P.ALT))
circ = P.o3_circuit(key, path)
P._setup()
P.plain(circ, int(seed))
out, d, rep = M._joint(circ, int(seed))
print("RESULT" + json.dumps({"ns": round(d * 1e9, 1), "s": round(rep["seconds"], 3),
                             "candidates": [round(c["time"] * 1e9, 1) for c in rep["candidates"]]}))
"""


def _forget():
    from superopt import angles, certify, reverify
    angles._PROVED.clear()
    certify._PROVED.clear()
    reverify._CHECKED.clear()
    P._setup()["table"].local_options.clear()


def describe(circ, d):
    ops = circ.count_ops()
    return {"ns": round(d * 1e9, 1), "cz": ops.get("cz", 0), "if_else": ops.get("if_else", 0), "measure": ops.get("measure", 0)}


def before(root, key, path, seed):
    r = subprocess.run([sys.executable, "-c", BEFORE, os.path.abspath(root), key, path or "", str(seed), P.CKPT, P.PRE],
                       capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
    if not lines:
        raise RuntimeError("before: " + r.stderr[-600:])
    return json.loads(lines[0][6:])


def job(key, path, seed, old):
    from superopt.mapping_search import search_mappings  # noqa: F401  (loaded before anything is timed)
    pre = P.o3_circuit(key, path)
    P._setup()
    dynamic = any(i.operation.name == "if_else" for i in pre.data)
    out, d, s = P.plain(pre, seed)
    row = {"dynamic": dynamic, "o3": {**describe(out, d), "s": round(s, 3)}}
    for arm, options in ARMS.items():
        if "gates" in options and not dynamic:
            continue
        _forget()
        t = time.process_time()
        out, d, rep = M._joint(pre, seed, **options)
        cpu = time.process_time() - t
        best = min(rep["candidates"], key=lambda c: c["time"])
        row[arm] = {**describe(out, d), "s": round(rep["seconds"], 3), "cpu_s": round(cpu, 3), "version": best["version"],
                    "candidates": [round(c["time"] * 1e9, 1) for c in rep["candidates"]]}
    if old and seed == 0:
        row["before"] = before(old, key, path, seed)
    return row


def verify(key, path, seed, _=None):
    """Total variation distance of the exact output distributions of the input and each arm's output, from a
    random product state on the program's qubits (from |0...0> many programs hide wrong phases)."""
    import dynamic_pairs as D
    import hardware as hw
    import numpy as np
    from qiskit import QuantumCircuit
    from superopt.mapping_search import search_mappings
    pre = P.o3_circuit(key, path)
    n, bits = pre.num_qubits, list(range(pre.num_clbits))
    if n > MAX_QUBITS:
        return {"skipped": "too large"}
    start = np.random.default_rng(seed).uniform(0, math.pi, (n, 3))

    def prepared(circ, where):
        out = QuantumCircuit(circ.num_qubits)
        out.add_bits(circ.clbits)
        for reg in circ.cregs:
            out.add_register(reg)
        for q in range(n):
            out.u(*start[q], where[q])
        for inst in circ.data:
            out.append(inst.operation, [circ.find_bit(q).index for q in inst.qubits], [circ.find_bit(c).index for c in inst.clbits])
        return out

    def measure(mapped):
        out, d = hw._own_passes(mapped)
        out._layout = mapped._layout                # these passes keep the qubits but drop the layout
        return out, d

    g, row = P._setup(), {}
    try:
        want = D.distribution(prepared(pre, range(n)), bits)
    except D.TooLarge:
        return {"skipped": "too large"}
    for arm in ("angles", "both", "gates_angles"):
        if arm == "gates_angles" and not any(i.operation.name == "if_else" for i in pre.data):
            continue
        out, _, _ = search_mappings(pre, hw.TARGET, seed, g["table"], g["alts"], measure=measure, **ARMS[arm])
        where = out.layout.initial_index_layout(filter_ancillas=True)
        try:
            row[arm] = D.distance(want, D.distribution(prepared(out, where), bits))
        except D.TooLarge:
            row[arm] = None
    return row


MAX_QUBITS = 16


def _job(args):
    func, key, path, seed, old = args
    t = time.perf_counter()
    try:
        return {"key": key, "seed": seed, **func(key, path, seed, old), "wall_s": round(time.perf_counter() - t, 1)}
    except Exception as e:
        return {"key": key, "seed": seed, "error": f"{type(e).__name__}: {e}"[:600], "traceback": traceback.format_exc()[-1500:]}


def _rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [r for r in map(json.loads, fh) if "error" not in r]


def run(func, out, seeds, workers, only, old):
    """Every (circuit, seed), one seed after the other, the longest circuits first."""
    import multiprocessing as mp
    import hardware
    hardware.share_threads(workers)
    done = {(r["key"], r["seed"]) for r in _rows(out)}
    with gzip.open(os.path.join(P.RESULTS, "mapping_search_rows.jsonl.gz"), "rt") as fh:
        cost = {r["key"]: r["joint_s"] for r in map(json.loads, fh) if r["seed"] == 0}
    pick = sorted((kp for kp in P.circuits() if not only or kp[0] in only), key=lambda kp: -cost.get(kp[0], 0))
    todo = [(func, k, p, s, old) for s in seeds for k, p in pick if (k, s) not in done]
    print(f"{len(todo)} runs, {workers} at once", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=20) as pool, open(out, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(_job, todo), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{time.time() - t0:7.0f} s  {i}/{len(todo)}  {r['key']} {r['seed']}  {r.get('error', r.get('wall_s'))}", flush=True)


def summary():
    """results/any_angle.json. Cuts in % against level 3 with the same seed: mean over a circuit's seeds,
    then mean over circuits with its 95% interval. held_out: circuits not used to design the joint search."""
    rows = _rows(OUT)
    if rows:
        with open(ROWS, "wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as fh:
            for r in sorted(rows, key=lambda r: (r["key"], r["seed"])):
                fh.write((json.dumps(r) + "\n").encode())
    else:                                            # no checkpoint here: the published rows
        with gzip.open(ROWS, "rt") as fh:
            rows = [json.loads(x) for x in fh]
    by = {}
    for r in rows:
        by.setdefault(r["key"], []).append(r)
    cut = lambda r, arm, base="o3": 100 * (1 - r[arm]["ns"] / r[base]["ns"])                    # noqa: E731
    circuits = {}
    for k, rs in sorted(by.items()):
        arms = [a for a in ARMS if a in rs[0]]
        circuits[k] = {"seeds": len(rs), "dynamic": rs[0]["dynamic"], "develop": k in M.DEVELOP,
                       "o3_us": round(st.mean(r["o3"]["ns"] for r in rs) / 1000, 2),
                       **{a: round(st.mean(cut(r, a) for r in rs), 2) for a in arms},
                       "angles_vs_joint": round(st.mean(cut(r, "angles", "joint") for r in rs), 2),
                       "s": {a: round(st.mean(r[a]["s"] for r in rs), 2) for a in arms}}

    def group(keys):
        cs = [circuits[k] for k in keys]
        if not cs:
            return {"circuits": 0}
        change = [c["angles_vs_joint"] for c in cs]
        out = {"circuits": len(cs), **{a: M._mean_ci([c[a] for c in cs]) for a in ARMS if all(a in c for c in cs)}}
        return {**out, "gain_points": M._mean_ci([c["angles"] - c["joint"] for c in cs]),
                "angles_vs_joint": M._mean_ci(change), "shorter": sum(x > 0.05 for x in change), "longer": sum(x < -0.05 for x in change)}

    old = [r for r in rows if "before" in r]
    ratio = lambda rs, a, b: {"total": round(sum(r[a]["s"] for r in rs) / sum(r[b]["s"] for r in rs), 2),          # noqa: E731
                              "typical": round(math.exp(st.mean(math.log(r[a]["s"] / r[b]["s"]) for r in rs)), 2)}
    res = {"runs": len(rows), "circuits": len(by), "all": group(circuits),
           "held_out": group([k for k, c in circuits.items() if not c["develop"]]),
           "develop": group([k for k, c in circuits.items() if c["develop"]]),
           "dynamic": group([k for k, c in circuits.items() if c["dynamic"]]),
           "ordinary": group([k for k, c in circuits.items() if not c["dynamic"]]),
           "held_out_dynamic": group([k for k, c in circuits.items() if c["dynamic"] and not c["develop"]]),
           "held_out_ordinary": group([k for k, c in circuits.items() if not c["dynamic"] and not c["develop"]]),
           "longer_than_o3": sum(r[a]["ns"] > r["o3"]["ns"] for r in rows for a in ARMS if a in r),
           "compile": {"mean_s": {a: round(st.mean(r[a]["s"] for r in rows), 2) for a in ("joint", "angles", "fast", "both")},
                       "median_s": {a: round(st.median(r[a]["s"] for r in rows), 2) for a in ("joint", "angles", "fast", "both")}}}
    if old:
        res["compile"].update(
            before_runs=len(old), before_mean_s=round(st.mean(r["before"]["s"] for r in old), 2),
            before_median_s=round(st.median(r["before"]["s"] for r in old), 2),
            same_circuit_times=sum(r["before"]["candidates"] == r["joint"]["candidates"] for r in old),
            times_faster_than_before={a: ratio(old, "before", a) for a in ("joint", "angles", "fast", "both")})
    checked = [r for r in _rows(VERIFIED) if "skipped" not in r]
    if checked:
        d = [r[a] for r in checked for a in ("angles", "both", "gates_angles") if r.get(a) is not None]
        res["verify"] = {"circuits": len({r["key"] for r in checked}), "outputs": len(d), "max_distance": max(d)}
    elif os.path.exists(SUMMARY):
        with open(SUMMARY) as fh:
            res["verify"] = json.load(fh).get("verify")
    res["per_circuit"] = circuits
    with open(SUMMARY, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    return {k: v for k, v in res.items() if k != "per_circuit"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["run", "verify", "summary"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--before", help="a checkout of the code before the speed-ups (1eb83ee)")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    if args.part == "run":
        run(job, OUT, range(args.seeds), args.workers, args.only, args.before)
    elif args.part == "verify":
        run(verify, VERIFIED, [0], args.workers, args.only, None)
    else:
        print(json.dumps(summary(), indent=1))


if __name__ == "__main__":
    main()
