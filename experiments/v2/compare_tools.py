"""Three other compilers against Qiskit level 3 and the joint search (mapping_search.py), on the 120
circuits not used for its design, by Kingston time.

  qlin     (arXiv 2611.19618, github.com/rylanmalarchick/qlin at a1ab992): the 15 dynamic circuits
  quspect  (arXiv 2611.22315, PyPI 0.6.4), level 3: the 105 circuits measured only at the end
  MIRAGE   (arXiv 2308.03874, github.com/Pitt-JonesLab/mirror-gates at 9ee8b1a): the same 105

Every output is a circuit in Kingston's gates (cz, rz, sx, x, measure, reset, if_else) on Kingston's
couplers, gets the baseline's 4 extra passes and is timed by hardware.duration. A tool's own time or
cost estimate is never used. The input is the one every arm of mapping_search.py gets, O3's
Clifford+T circuit (physical_search.o3_circuit); qlin and quspect are also given the suite's own
circuit ("orig"), in case O3's version hides what they look for.

  quspect  maps by itself: transpile(level 3, its other defaults), one run per seed and input,
           without the final measurements (put back afterwards), which gives it shorter circuits
  qlin     has no mapping, so its programs (tools_qlin.py) go through level 3 like the O3 arm. The
           arm is its search (opt); of its two programs per seed ("pre" and "orig") the fastest counts.
           Its fast paths (t = 0, with and without the Pauli sink) are measured for seed 0 only:
           Kingston has no switch, so their case tables become nested ifs, 0.6 us of
           feed-forward each
  MIRAGE   maps by itself (tools_mirage.py, in its authors' environment, CNOT basis, its default
           numbers of trials); level 3's translation and optimization stages, without a new
           mapping, then turn its two-qubit blocks into Kingston's gates. 3 seeds; its routed circuits
           are in results/compare_mirage_routes.tgz (unpack into checkpoints/v2/tools/mirage)

  time arms (first TIME_SEEDS seeds): the fastest of as many runs of the tool as fit in the joint
           search's compile time for that circuit and seed (both inputs, other seeds, at most 300)

O3 and the joint search are run again here (parts "check": O3 for every seed, the joint search for
seed 0; "joint": the joint search for the other seeds), so that every arm gets the same input files.
The published rows of mapping_search.py came from inputs built on the laptop, and these were built on
Linux: 12 of the 120 circuits differ slightly between the two. The compile-time budget is the
published joint_s.

  python experiments/v2/compare_tools.py --part check --workers 5
  python experiments/v2/compare_tools.py --part joint --seeds 6 --workers 5
  python experiments/v2/compare_tools.py --part tools --seeds 6 --workers 5
  python experiments/v2/compare_tools.py --part mirage --workers 5       # after tools_mirage.py
  python experiments/v2/compare_tools.py --part verify --workers 5
  python experiments/v2/compare_tools.py --part summary
"""
import argparse
import glob
import gzip
import json
import math
import os
import re
import sys
import time
import traceback

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import mapping_search as M  # noqa: E402
import physical_search as P  # noqa: E402

TOOLS = os.path.join(P.CKPT, "tools")
TIME_SEEDS, MAX_RUNS, SIM_QUBITS = 3, 300, 22
IN_GATES = ["ccx", "cx", "cz", "cp", "swap", "rzz", "h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "p", "u"]


def held_out():
    return [(k, p) for k, p in P.circuits() if k not in M.DEVELOP]


def is_dynamic(circ):
    from standard_suites import _mid_measure
    return any(i.operation.name in ("if_else", "reset") for i in circ.data) or _mid_measure(circ)


def inputs(key, path):
    """{"pre": O3's Clifford+T circuit, "orig": the suite's circuit in named gates}."""
    from qiskit import transpile
    from standard_suites import _load
    return {"pre": P.o3_circuit(key, path),
            "orig": transpile(_load(path), basis_gates=IN_GATES + ["if_else", "measure", "reset"], optimization_level=0)}


def split_measures(circ):
    """(circuit without its final measurements and barriers, [(qubit, clbit)])."""
    from qiskit import QuantumCircuit
    out, measures, done = QuantumCircuit(circ.num_qubits), [], set()
    for inst in circ.data:
        qs = [circ.find_bit(q).index for q in inst.qubits]
        if inst.operation.name == "barrier":
            continue
        if done & set(qs):
            raise ValueError("a measurement is not final")
        if inst.operation.name == "measure":
            measures.append((qs[0], circ.find_bit(inst.clbits[0]).index))
            done.add(qs[0])
        else:
            out.append(inst.operation, qs)
    return out, measures


# ---------- quspect ----------

def quspect(circ, seed):
    """quspect's level 3 onto Kingston: (mapped circuit, duration in s, compile seconds, start
    positions of the qubits). It gets the circuit without the final measurements, which are put back
    at the end positions it reports: with them its circuits are often longer."""
    import hardware as hw
    import quspect.transpiler as T
    from qiskit import QuantumCircuit, qasm2
    from quspect.ir import qasm2_loads
    unitary, measures = split_measures(circ)
    n = hw.TARGET.num_qubits
    target = T.CompilationTarget.from_coupling_map(n, sorted({tuple(sorted(e)) for e in hw.TARGET["cz"]}),
                                                   native_gates={"cz", "rz", "sx", "x", "measure", "barrier"})
    source = qasm2_loads(qasm2.dumps(unitary))
    t = time.perf_counter()
    res = T.transpile(source, target, optimization_level=3, seed=seed)
    sec = time.perf_counter() - t
    out = QuantumCircuit(n, circ.num_clbits)
    for i in res.circuit.instructions:
        getattr(out, i.gate.name)(*map(float, i.gate.params), *i.qubits)
    start, end = list(res.initial_layout), list(res.final_layout)
    used = {out.find_bit(q).index for i in out.data for q in i.qubits} | set(start) | set(end)
    spare = [q for q in range(n) if q not in used]
    for _ in range(circ.num_qubits - len(start)):            # it drops qubits without gates at the end
        start.append(spare[0])
        end.append(spare.pop(0))
    for q, c in measures:
        out.measure(end[q], c)
    out, d = hw._own_passes(out)
    return out, d, sec, start


# ---------- MIRAGE ----------

def mirage(stem, circ, seed):
    """MIRAGE's routed circuit (tools_mirage.py) in Kingston's gates: (circuit, duration, its routing
    seconds, start positions)."""
    import hardware as hw
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate
    from qiskit.transpiler import Layout, PassManager, generate_preset_pass_manager
    from qiskit.transpiler.passes import ApplyLayout, EnlargeWithAncilla, FullAncillaAllocation, SetLayout
    with open(stem) as fh:
        r = json.load(fh)
    n = hw.TARGET.num_qubits
    start, final = list(r["layout"]), {int(k): v for k, v in (r["final"] or {}).items()}
    where = range(n) if r["embedded"] else list(start)
    end = [final.get(p, p) for p in start]
    for a, b in r["leading"]:
        start = [b if p == a else a if p == b else p for p in start]
    q = QuantumCircuit(n, circ.num_clbits)
    for logical, name, params in r["alone"]:
        getattr(q, name)(*params, start[logical])
    for name, qs, mat in r["gates"]:
        qs = [where[x] for x in qs]
        if name == "swap":
            q.swap(*qs)
        else:
            q.append(UnitaryGate([[complex(*z) for z in row] for row in mat]), qs)
    for a, b in split_measures(circ)[1]:
        q.measure(end[a], b)
    pm = generate_preset_pass_manager(3, target=hw.TARGET, seed_transpiler=seed)
    pm.init = pm.routing = None
    pm.layout = PassManager([SetLayout(Layout.generate_trivial_layout(*q.qregs)), FullAncillaAllocation(hw.TARGET),
                             EnlargeWithAncilla(), ApplyLayout()])
    out = pm.run(q)
    moved = out.layout.initial_index_layout()               # VF2PostLayout may move the whole circuit
    out, d = hw._own_passes(out)
    return out, d, r["seconds"], [moved[p] for p in start]


def mirage_files(key):
    return {int(re.search(r"\.(\d+)\.json$", f).group(1)): f for f in glob.glob(os.path.join(TOOLS, "mirage", f"{key}.*.json"))}


def qlin_programs(key):
    """{input.variant: circuit} for the programs qlin could produce."""
    from qiskit import qpy
    out = {}
    for f in sorted(glob.glob(os.path.join(TOOLS, "qlin", f"{key}.*.qpy"))):
        with open(f, "rb") as fh:
            out[os.path.basename(f)[len(key) + 1:-4]] = qpy.load(fh)[0]
    return out


# ---------- runs ----------

ns = lambda s: round(s * 1e9, 1)                                  # noqa: E731
_JOINT_S = {}


def joint_rows():
    with gzip.open(os.path.join(P.RESULTS, "mapping_search_rows.jsonl.gz"), "rt") as fh:
        return {(r["key"], r["seed"]): r for r in map(json.loads, fh)}


def _cz(circ):
    return circ.count_ops().get("cz", 0)


def joint_job(key, path, seed):
    out, d, rep = M._joint(P.o3_circuit(key, path), seed)
    return {"joint_ns": ns(d), "joint_cz": _cz(out), "joint_s": round(rep["seconds"], 2)}


def check_job(key, path, seed):
    out, d, _ = P.plain(P.o3_circuit(key, path), seed)
    return {"o3_ns": ns(d), "o3_cz": _cz(out), **(joint_job(key, path, seed) if seed == 0 else {})}


def tools_job(key, path, seed):
    if not _JOINT_S:
        _JOINT_S.update({k: r["joint_s"] for k, r in joint_rows().items()})
    budget, circs = _JOINT_S[key, seed], inputs(key, path)
    dynamic = is_dynamic(circs["pre"])
    if dynamic:
        circs = qlin_programs(key)
        run = lambda c, s: P.plain(c, s)[:3]                       # noqa: E731
    else:
        run = lambda c, s: quspect(c, s)[:3]                       # noqa: E731
    row = {"tool": "qlin" if dynamic else "quspect"}
    if not any("fast" not in n for n in circs):
        return {**row, "unsupported": True}
    runs = {}
    for name, c in circs.items():                                  # the fast paths: seed 0 only
        if "fast" in name and seed:
            continue
        out, d, sec = run(c, seed)
        runs[name] = [ns(d), _cz(out), round(sec, 3)]
    row["runs"] = runs
    if seed < TIME_SEEDS:
        t, best, n, names = time.perf_counter(), math.inf, 0, [n for n in circs if "fast" not in n]
        while n < 1 or (time.perf_counter() - t < budget and n < MAX_RUNS):
            best = min(best, run(circs[names[n % len(names)]], 10**6 * (seed + 1) + n)[1])
            n += 1
        row.update(time_ns=ns(best), time_runs=n, budget_s=budget)
    return row


def mirage_job(key, path, seed):
    out, d, sec, _ = mirage(mirage_files(key)[seed], P.o3_circuit(key, path), seed)
    return {"ns": ns(d), "cz": _cz(out), "route_s": round(sec, 1)}


def legal(circ):
    """Every gate is one Kingston has, on qubits that have it. A store is a classical copy, on no qubit."""
    import hardware as hw
    from superopt.physical_search import gate_pairs
    if any(tuple(p) not in hw.TARGET["cz"] and tuple(p)[::-1] not in hw.TARGET["cz"] for p in gate_pairs(circ)):
        return False                                             # also inside conditional blocks
    for inst in circ.data:
        name, qs = inst.operation.name, tuple(circ.find_bit(q).index for q in inst.qubits)
        if name not in ("barrier", "if_else", "store") and qs not in hw.TARGET[name]:
            return False
    return True


def verify_job(key, path, seed):
    """Every output on Kingston's gates and couplers, and, up to SIM_QUBITS qubits, the total variation distance
    between the exact output distributions of the input and of the output: from the program's start,
    and for the tools without knowledge of it from a random product state."""
    import dynamic_pairs as D
    import numpy as np
    pre = P.o3_circuit(key, path)
    row, outs = {}, {}
    if is_dynamic(pre):
        for name, c in qlin_programs(key).items():
            if "fast" in name:
                continue
            outs["qlin." + name] = (P.plain(c, seed)[0], None)
    else:
        for name, c in inputs(key, path).items():
            out, _, _, start = quspect(c, seed)
            outs["quspect." + name] = (out, start)
        for s, f in mirage_files(key).items():
            if s == seed:
                out, _, _, start = mirage(f, pre, seed)
                outs["mirage"] = (out, start)
    row["legal"] = {n: legal(o) for n, (o, _) in outs.items()}
    if pre.num_qubits > SIM_QUBITS:
        return {**row, "too_wide": True}
    rng = np.random.default_rng(seed)
    angles = {i: rng.uniform(0, math.pi, 3) for i in range(pre.num_qubits)}
    for name, (out, start) in outs.items():
        try:
            if start is None:
                if _operations_in_branches(out):
                    row[name] = "not simulated: measurements inside a branch"      # qlin's own check covers it
                    continue
                bits = list(range(pre.num_clbits))
                row[name] = [D.distance(D.distribution(pre, bits), D.distribution(out, bits))]
            else:
                a, b = (M._exact_distribution(c, limit=SIM_QUBITS) for c in (pre, out))
                if b is None:
                    row[name] = None
                    continue
                a2 = M._exact_distribution(pre, angles, SIM_QUBITS)
                b2 = M._exact_distribution(out, {start[i]: v for i, v in angles.items()}, SIM_QUBITS)
                assert a[0] == b[0] and a2[0] == b2[0]
                row[name] = [float(0.5 * np.abs(a[1] - b[1]).sum()), float(0.5 * np.abs(a2[1] - b2[1]).sum())]
        except (D.TooLarge, KeyError, AttributeError) as e:
            row[name] = f"not simulated: {type(e).__name__}"
    return row


def _operations_in_branches(circ):
    """Whether an if-block holds a measurement, reset or another if (dynamic_pairs.distribution has
    blocks of gates only)."""
    return any(i.operation.name in ("measure", "reset", "if_else") for inst in circ.data if inst.operation.name == "if_else"
               for b in inst.operation.blocks if b is not None for i in b.data)


JOBS = {"check": check_job, "joint": joint_job, "tools": tools_job, "mirage": mirage_job, "verify": verify_job}


def _job(args):
    part, key, path, seed = args
    try:
        return {"key": key, "seed": seed, **JOBS[part](key, path, seed)}
    except Exception as e:
        return {"key": key, "seed": seed, "error": f"{type(e).__name__}: {e}"[:400], "traceback": traceback.format_exc()[-1500:]}


def _path(part):
    return os.path.join(P.CKPT, f"compare_{part}.jsonl")


def _rows(part):
    if not os.path.exists(_path(part)):
        return []
    with open(_path(part)) as fh:
        return [r for r in map(json.loads, fh) if "error" not in r]


def run_part(part, seeds, workers, only=None):
    import multiprocessing as mp
    import hardware
    hardware.share_threads(workers)
    cost = {k: r["joint_s"] for (k, s), r in joint_rows().items() if s == 0}
    pick = sorted([(k, p) for k, p in held_out() if not only or k in only], key=lambda kp: -cost[kp[0]])
    done = {(r["key"], r["seed"]) for r in _rows(part)}
    todo = [(part, k, p, s) for s in seeds for k, p in pick
            if (k, s) not in done and (part != "mirage" or s in mirage_files(k))]
    print(f"{part}: {len(todo)} runs, {workers} at once", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=40) as pool, open(_path(part), "a") as fh:
        for i, r in enumerate(pool.imap_unordered(_job, todo), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{time.time() - t0:7.0f} s  {i}/{len(todo)}  {r['key']} {r['seed']}  {r.get('error', 'ok')}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=[*JOBS, "summary"])
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    if args.part == "summary":
        import compare_summary
        print(json.dumps(compare_summary.summary(), indent=1))
        return
    seeds = range(1) if args.part == "verify" else range(args.part == "joint", args.seeds)     # "check" has the joint search's seed 0
    run_part(args.part, seeds, args.workers, set(args.only) if args.only else None)


if __name__ == "__main__":
    main()
