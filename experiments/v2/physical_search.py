"""Where Kingston time goes on the standard suites, and the search after routing.

The circuits are the 180 of standard_suites.py (MQT Bench 2.4.0 and QASMBench, 2 to 151
qubits, at most 3,000 instructions after O3; the ones with a "matched" row in
results/standard_suites.csv.gz). Each is compiled as there: Qiskit O3 into the Clifford+T
basis ("O3's circuit"). The baseline is hardware.to_device's: O3 onto Kingston with seeds 0-2,
then Qiskit's 4 dynamic-circuit passes, the shortest kept. Kingston time only.

Parts
  --part timeloss   per circuit: the baseline; the same mapping onto an all-to-all device with
                    Kingston's median gate times (no routing needed); and the baseline's
                    critical path split by kind (CZ, 1-qubit gates, measurement, reset,
                    feed-forward wait, conditional body). Also caches O3's circuit.
  --part evaluate   three inputs (O3's circuit, greedy's output, the search with alternatives'
                    output; search_mode.py's greedy5 and search_alt), each mapped with seeds 0-2
                    plainly (the baseline's steps) and with superopt/physical_search.py after
                    routing (alternatives taken only when they shorten the local part, beam 1,
                    explicit |0> only on routing ancillas), then the 4 passes; and O3's circuit
                    with seeds 0-11 (the control for more mapping tries).
  --part ablation   O3's circuit through the physical search with parts switched off: SWAP gates
                    only expanded into 3 CX (no search); the search without alternatives and
                    without ancilla resets; with alternatives, without ancilla resets; without
                    alternatives, with ancilla resets; and, excluded from every other number,
                    the search with every qubit reset at the start (the program's own qubits
                    too: it simplifies a program on its all-|0> input, close to known-value
                    propagation).
  --part mechanism  after evaluate: for the seed where the physical search is shortest, the
                    baseline's and its device circuits, op counts and critical path by kind
  --part tries      after evaluate: the physical search on O3's circuit with seeds 3-11 (the
                    control at equal mapping tries: 12 with it against 12 without)
  --part summary    the tables of the README (results/physical_search.json, .csv.gz) and every
                    row of every part (results/physical_search_rows.jsonl.gz)

Every output of every rule pass is proved: windows re-proved exactly, records replayed by
certify.Checker (inside PhysicalSearchPass with check=True, and for the two logical passes
here), and every two-qubit gate of a physical search's output is on a Kingston coupler.

    python experiments/v2/physical_search.py --part timeloss --workers 3
    python experiments/v2/physical_search.py --part evaluate --workers 4
    python experiments/v2/physical_search.py --part ablation --workers 4
    python experiments/v2/physical_search.py --part mechanism --workers 4
    python experiments/v2/physical_search.py --part tries --workers 4
    python experiments/v2/physical_search.py --part summary
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE, os.path.join(ROOT, "benchmarks")]
RESULTS = os.path.join(HERE, "results")
CKPT = os.path.join(ROOT, "experiments", "checkpoints", "v2")
PRE = os.path.join(CKPT, "physical", "pre")
TABLE = os.path.join(CKPT, "packed_clifford_t_4q_ecc_kingston5_rules.npz")      # five_ops.packed(NEW_TABLE[4], 4)
ALT = os.path.join(CKPT, "alternatives_clifford_t_4q.npz")                      # alternatives.py
ONE = {"alt_strict": True, "beam": 1, "local_beam": 1, "children": 1}          # search_alt's setting
SEEDS = (0, 1, 2)
CONTROL_SEEDS = 12
ABLATION = {  # label: (search options, prepend_resets)
    "expand": ({"max_passes": 0}, False),
    "search_noreset": ({}, False),
    "alt_noreset": ({"alternatives": True, **ONE}, False),
    "search_anc": ({}, "ancillas"),
    "alt_allreset": ({"alternatives": True, **ONE}, True),
}
MED = {"sx": 32e-9, "x": 32e-9, "id": 32e-9, "cz": 68e-9, "measure": 2280e-9, "reset": 2312e-9}
_G = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------- circuits ----------

def circuits():
    """(key, path) of the 180 circuits of standard_suites.py's results."""
    import standard_suites as SS
    with gzip.open(os.path.join(RESULTS, "standard_suites.csv.gz"), "rt") as fh:
        keep = {f"{r['suite']}_{r['family']}_{r['width']}" for r in csv.DictReader(fh) if r["pipeline"] == "matched"}
    return [(f"{s}_{f}_{w}", p) for s, f, w, p in SS.circuits() if f"{s}_{f}_{w}" in keep]


def save(circ, stem):
    """QPY, or pickle where QPY cannot hold the circuit (register conditions above 2^63)."""
    from qiskit import qpy
    try:
        with open(stem + ".qpy", "wb") as fh:
            qpy.dump(circ, fh)
    except Exception:
        os.remove(stem + ".qpy")
        with open(stem + ".pkl", "wb") as fh:
            pickle.dump(circ, fh)


def load(stem):
    from qiskit import qpy
    if os.path.exists(stem + ".qpy"):
        with open(stem + ".qpy", "rb") as fh:
            return qpy.load(fh)[0]
    with open(stem + ".pkl", "rb") as fh:
        return pickle.load(fh)


def o3_circuit(key, path):
    """O3's Clifford+T circuit (standard_suites.py's), cached."""
    stem = os.path.join(PRE, key)
    if os.path.exists(stem + ".qpy") or os.path.exists(stem + ".pkl"):
        return load(stem)
    from qiskit import transpile
    from large_circuits import CLIFFORD_T
    from standard_suites import _load
    pre = transpile(_load(path), basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=0)
    os.makedirs(PRE, exist_ok=True)
    save(pre, stem)
    return pre


# ---------- where the time goes ----------

def a2a_target(n):
    """A device with Kingston's median gate times and a coupler between every pair."""
    from qiskit.circuit import IfElseOp, Measure, Parameter, Reset
    from qiskit.circuit.library import CZGate, IGate, RZGate, SXGate, XGate
    from qiskit.transpiler import InstructionProperties, Target
    t = Target(num_qubits=n)
    one = lambda d: {(q,): InstructionProperties(duration=d, error=0.0) for q in range(n)}  # noqa: E731
    for g, d in ((SXGate(), MED["sx"]), (XGate(), MED["x"]), (IGate(), MED["id"]), (RZGate(Parameter("t")), 0.0),
                 (Measure(), MED["measure"]), (Reset(), MED["reset"])):
        t.add_instruction(g, one(d))
    t.add_instruction(CZGate(), {(a, b): InstructionProperties(duration=MED["cz"], error=0.0)
                                 for a in range(n) for b in range(n) if a != b})
    t.add_instruction(IfElseOp, name="if_else")
    return t


def duration_with(circ, dur):
    """hardware.duration with gate times dur(name) (seconds)."""
    import hardware as hw
    from superopt.qiskit_fixes import condition_clbits
    qt, bt = [0.0] * circ.num_qubits, [0.0] * circ.num_clbits

    def sched(cc, qmap, cmap, floor):
        for inst in cc.data:
            op = inst.operation
            qs = [qmap[cc.find_bit(q).index] for q in inst.qubits]
            cs = [cmap[cc.find_bit(c).index] for c in inst.clbits]
            if op.name in ("barrier", "delay"):
                continue
            if op.name == "if_else":
                ready = max([bt[c] for c in cs] + [bt[cmap[cc.find_bit(c).index]] for c in condition_clbits(op)] or [0.0])
                start = max([qt[q] for q in qs] + [ready + hw.T_FF, floor])
                end = start
                for b in op.blocks:
                    if b is None:
                        continue
                    saved = qt[:]
                    for q in qs:
                        qt[q] = start
                    sched(b, qs, cs, start)
                    end = max([end] + [qt[q] for q in qs])
                    qt[:] = saved
                for q in qs:
                    qt[q] = end
                continue
            start = max([qt[q] for q in qs] + [floor])
            if op.name == "measure":
                start = max(start, bt[cs[0]])
                end = start + dur("measure")
                bt[cs[0]] = end
            else:
                end = start + dur(op.name)
            for q in qs:
                qt[q] = end
    sched(circ, list(range(circ.num_qubits)), list(range(circ.num_clbits)), 0.0)
    return max(qt + bt)


def critical_path(circ):
    """Seconds on the critical path of hardware.duration's schedule (top level), by kind."""
    import hardware as hw
    from superopt.qiskit_fixes import condition_clbits
    nq, nc = circ.num_qubits, circ.num_clbits
    qt, bt, qlast, blast, recs = [0.0] * nq, [0.0] * nc, [None] * nq, [None] * nc, []

    def body_len(block):
        tmp = {}
        for inst in block.data:
            bq = [block.find_bit(q).index for q in inst.qubits]
            s = max([tmp.get(k, 0.0) for k in bq] or [0.0])
            name = inst.operation.name
            e = s + (0.0 if name in ("rz", "barrier", "delay") else MED.get(name, MED["cz"] if len(bq) == 2 else MED["sx"]))
            for k in bq:
                tmp[k] = e
        return max(tmp.values() or [0.0])

    for inst in circ.data:
        op = inst.operation
        if op.name == "store":                                   # a classical copy (rules' copy op)
            dst, src = circ.find_bit(op.lvalue.var).index, circ.find_bit(op.rvalue.var).index
            start, pred = max((bt[dst], blast[dst]), (bt[src], blast[src]), key=lambda x: x[0])
            i = len(recs)
            recs.append((start, start + hw.T_COPY, "copy", pred, None))
            bt[dst], blast[dst] = start + hw.T_COPY, i
            continue
        qs = [circ.find_bit(q).index for q in inst.qubits]
        cs = [circ.find_bit(c).index for c in inst.clbits]
        if op.name in ("barrier", "delay"):
            continue
        cands = [(qt[q], qlast[q], None) for q in qs]
        if op.name == "if_else":
            bits = set(cs) | {circ.find_bit(c).index for c in condition_clbits(op)}
            cands += [(bt[c] + hw.T_FF, blast[c], "feed_forward") for c in bits]
            start, pred, gap = max(cands, key=lambda x: x[0]) if cands else (0.0, None, None)
            end, kind = start + max(body_len(b) for b in op.blocks if b is not None), "conditional_body"
        else:
            if op.name == "measure":
                cands += [(bt[cs[0]], blast[cs[0]], None)]
            start, pred, gap = max(cands, key=lambda x: x[0]) if cands else (0.0, None, None)
            end = start + (0.0 if op.name == "rz" else hw._dur(op.name, qs))
            kind = {"cz": "cz", "sx": "one_qubit", "x": "one_qubit", "measure": "measure", "reset": "reset",
                    "rz": "rz"}.get(op.name, op.name)
        i = len(recs)
        recs.append((start, end, kind, pred, gap))
        for q in qs:
            qt[q], qlast[q] = end, i
        if op.name == "measure":
            bt[cs[0]], blast[cs[0]] = end, i
    out, span = {}, 0.0
    if recs:
        i = max(range(len(recs)), key=lambda k: recs[k][1])
        span = recs[i][1]
        while i is not None:
            s, e, kind, pred, gap = recs[i]
            out[kind] = out.get(kind, 0.0) + (e - s)
            pe = recs[pred][1] if pred is not None else 0.0
            if s - pe > 1e-15:
                out[gap or "idle"] = out.get(gap or "idle", 0.0) + (s - pe)
            i = pred
    return out, span


def _timeloss(key, path):
    import hardware as hw
    from qiskit import transpile
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import RemoveResetInZeroState
    from standard_suites import _mid_measure
    pre = o3_circuit(key, path)
    row = {"key": key, "qubits": pre.num_qubits, "o3_ops": pre.size(),
           "dynamic": int(any(i.operation.name in ("if_else", "reset") for i in pre.data) or _mid_measure(pre))}
    best = None
    for s in SEEDS:
        out, d = hw._own_passes(transpile(pre, target=hw.TARGET, optimization_level=3, seed_transpiler=s))
        if best is None or d < best[1]:
            best = (out, d)
    base, bd = best
    row["base_ns"] = round(bd * 1e9, 1)
    row["device_cz"] = int(base.count_ops().get("cz", 0))
    row["o3_cx"] = int(pre.count_ops().get("cx", 0))
    cp, span = critical_path(base)
    assert abs(span - bd) < 1e-12
    row["critical_ns"] = {k: round(v * 1e9, 1) for k, v in cp.items() if k != "rz"}
    tg = a2a_target(pre.num_qubits)
    dur = lambda name: 0.0 if name == "rz" else MED[name]   # noqa: E731
    a2a = []
    for s in SEEDS:
        out = PassManager([RemoveResetInZeroState()]).run(transpile(pre, target=tg, optimization_level=3, seed_transpiler=s))
        a2a.append(duration_with(out, dur))
    row["all_to_all_ns"] = round(min(a2a) * 1e9, 1)
    return row


# ---------- the search after routing ----------

def _setup():
    if not _G:
        from superopt.packed_table import PackedTable
        from superopt.search_rewrite import Alternatives
        _G["table"] = PackedTable.from_file(TABLE, 4)
        _G["alts"] = Alternatives(ALT)
    return _G


def _opts(opts):
    return {k: (_setup()["alts"] if k == "alternatives" and v is True else v) for k, v in opts.items()}


def physical(circ, seed, opts, prepend):
    """circ through Qiskit O3 onto Kingston with the physical search after routing, then the 4
    passes: (mapped circuit, duration in s, pass stats, compile seconds)."""
    import hardware as hw
    from superopt.physical_search import with_physical_search
    pm, sp = with_physical_search(hw.TARGET, seed, _setup()["table"], _opts(opts), prepend_resets=prepend, check=True)
    t = time.perf_counter()
    out = pm.run(circ)
    sec = time.perf_counter() - t
    out, d = hw._own_passes(out)
    return out, d, sp.stats, sec


def plain(circ, seed):
    import hardware as hw
    from qiskit import transpile
    t = time.perf_counter()
    out = transpile(circ, target=hw.TARGET, optimization_level=3, seed_transpiler=seed)
    sec = time.perf_counter() - t
    out, d = hw._own_passes(out)
    return out, d, sec


def logical(pre, label):
    """search_mode.py's greedy5 or search_alt on O3's circuit, proved; (output, pass ms)."""
    from qiskit.transpiler import PassManager
    from superopt.certify import Checker
    from superopt.reverify import check_windows
    from superopt.rewrite_pass import DynamicRulesPass
    g = _setup()
    if label == "greedy5":
        rp = DynamicRulesPass(g["table"], matcher="graph", objective="duration")
    else:
        rp = DynamicRulesPass(g["table"], matcher="search", objective="duration",
                              search_options={"alternatives": g["alts"], **ONE})
    pm = PassManager([rp])
    t = time.perf_counter()
    out = pm.run(pre.copy())
    ms = (time.perf_counter() - t) * 1000
    if not check_windows(pm.property_set["dynamic_rules_log"] or []):
        raise AssertionError(label + ": a rewrite window failed exact re-verification")
    Checker().check(pm.property_set["dynamic_rules_certificate"])
    return out, ms


PHYS = ({"alternatives": True, **ONE}, "ancillas")


def _evaluate(key, path):
    pre = o3_circuit(key, path)
    row = {"key": key, "ops": pre.size()}
    inputs = {"o3": pre}
    for lab in ("greedy5", "search_alt"):
        inputs[lab], ms = logical(pre, lab)
        row[lab + "_pass_ms"] = round(ms, 1)
    for lab, circ in inputs.items():
        for s in SEEDS:
            _, d, sec = plain(circ, s)
            row.setdefault(lab + "_plain_ns", []).append(round(d * 1e9, 1))
            row.setdefault(lab + "_plain_s", []).append(round(sec, 2))
            _, d, st, sec = physical(circ, s, *PHYS)
            row.setdefault(lab + "_phys_ns", []).append(round(d * 1e9, 1))
            row.setdefault(lab + "_phys_s", []).append(round(sec, 2))
            row.setdefault(lab + "_phys_rewrites", []).append(st.get("rewrites", 0))
            row.setdefault(lab + "_phys_dropped", []).append(st.get("replay_rejected", 0))
    row["o3_seeds_ns"] = [round(plain(pre, s)[1] * 1e9, 1) for s in range(CONTROL_SEEDS)]
    assert row["o3_seeds_ns"][:3] == row["o3_plain_ns"], "the seeded mapping changed between runs"
    return row


def _ablation(key, path):
    pre = o3_circuit(key, path)
    row = {"key": key}
    for s in SEEDS:
        row.setdefault("o3_plain_ns", []).append(round(plain(pre, s)[1] * 1e9, 1))
        for lab, (opts, prepend) in ABLATION.items():
            _, d, st, sec = physical(pre, s, opts, prepend)
            row.setdefault(lab + "_ns", []).append(round(d * 1e9, 1))
            row.setdefault(lab + "_s", []).append(round(sec, 2))
            row.setdefault(lab + "_rewrites", []).append(st.get("rewrites", 0))
    return row


def _mechanism(key, path):
    """Where the physical search saves time: for the seed where it is shortest (evaluate's
    rows), the baseline's and the physical search's device circuits, op counts and critical path by kind."""
    pre = o3_circuit(key, path)
    ev = _rows("evaluate")[key]
    s = min(range(len(SEEDS)), key=lambda i: (ev["o3_phys_ns"][i], i))
    a, da, _ = plain(pre, SEEDS[s])
    b, db, _, _ = physical(pre, SEEDS[s], *PHYS)
    assert round(da * 1e9, 1) == ev["o3_plain_ns"][s] and round(db * 1e9, 1) == ev["o3_phys_ns"][s], "not reproduced"
    row = {"key": key, "seed": SEEDS[s], "plain_ns": round(da * 1e9, 1), "phys_ns": round(db * 1e9, 1)}
    for lab, c, d in (("plain", a, da), ("phys", b, db)):
        cp, span = critical_path(c)
        assert abs(span - d) < 1e-12
        row[lab + "_critical_ns"] = {k: round(v * 1e9, 1) for k, v in cp.items() if k != "rz"}
        row[lab + "_ops"] = {k: int(v) for k, v in c.count_ops().items()}
    return row


def _tries(key, path):
    """The physical search on O3's circuit with seeds 3-11, for the control at equal mapping tries
    (with evaluate's seeds 0-2: 12 tries, against O3's circuit with 12 plain tries)."""
    pre = o3_circuit(key, path)
    row = {"key": key, "seeds": list(range(len(SEEDS), CONTROL_SEEDS))}
    for s in row["seeds"]:
        _, d, st, sec = physical(pre, s, *PHYS)
        row.setdefault("phys_ns", []).append(round(d * 1e9, 1))
        row.setdefault("phys_s", []).append(round(sec, 2))
    return row


PARTS = {"timeloss": _timeloss, "evaluate": _evaluate, "ablation": _ablation, "mechanism": _mechanism,
         "tries": _tries}


def _job(args):
    part, key, path, mem_gb = args
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (int(mem_gb * 2**30), int(mem_gb * 2**30)))
    except (ImportError, ValueError):
        pass
    try:
        return PARTS[part](key, path)
    except Exception as e:
        return {"key": key, "error": f"{type(e).__name__}: {e}"[:400], "traceback": traceback.format_exc()[-2000:]}


def run_part(part, workers, mem_gb, only=None):
    import multiprocessing as mp
    import hardware
    hardware.share_threads(workers)
    ck = os.path.join(CKPT, f"physical_{part}.jsonl")
    done = set()
    if os.path.exists(ck):
        with open(ck) as fh:
            done = {r["key"] for r in map(json.loads, fh) if "error" not in r}
    todo = [(k, p) for k, p in circuits() if k not in done and (only is None or k in only)]
    size = {}
    tl = os.path.join(CKPT, "physical_timeloss.jsonl")
    if os.path.exists(tl):
        with open(tl) as fh:
            size = {r["key"]: r.get("o3_ops", 0) for r in map(json.loads, fh) if "error" not in r}
    todo.sort(key=lambda kp: -size.get(kp[0], 0))                 # long ones first
    log(f"{part}: {len(done)} done, {len(todo)} to run")
    if part != "timeloss" and todo:
        _setup()                                                   # loaded once, shared by the forked workers
    ctx = mp.get_context("fork" if os.name != "nt" else "spawn")
    with ctx.Pool(workers, maxtasksperchild=1) as pool, open(ck, "a") as fh:
        for r in pool.imap_unordered(_job, [(part, k, p, mem_gb) for k, p in todo]):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            log(r["key"], "ERROR " + r["error"] if "error" in r else "ok")


# ---------- tables ----------

def _rows(part):
    ck = os.path.join(CKPT, f"physical_{part}.jsonl")
    if not os.path.exists(ck):
        return {}
    with open(ck) as fh:
        return {r["key"]: r for r in map(json.loads, fh) if "error" not in r}


def _split(key):
    suite, rest = key.split("_", 1)
    fam, w = rest.rsplit("_", 1)
    return suite, fam, int(w)


def _gain_block(base, cand):
    from population import interval
    b, d = np.asarray(base, float), np.asarray(cand, float)
    g = (b - d) / b * 100
    mean, half = interval(g) if len(g) > 1 else (float(g[0]), float("nan"))
    return {"mean_pct": round(mean, 2), "ci95_pct": round(half, 2), "median_pct": round(float(np.median(g)), 2),
            "aggregate_pct": round(float((b.sum() - d.sum()) / b.sum() * 100), 2),
            "shorter_same_longer": [int((d < b - 1e-6).sum()), int((abs(d - b) <= 1e-6).sum()), int((d > b + 1e-6).sum())]}


def pipelines(r):
    """Per circuit, the duration (ns) of every pipeline; each takes the shortest over its mapping tries."""
    o3p, o3f = r["o3_plain_ns"], r["o3_phys_ns"]
    p = {"baseline": min(o3p), "physical": min(o3f),
         "physical_checked": min(min(a, b) for a, b in zip(o3p, o3f)),
         "greedy": min(r["greedy5_plain_ns"]), "greedy_physical": min(r["greedy5_phys_ns"]),
         "search_alt": min(r["search_alt_plain_ns"]), "search_alt_physical": min(r["search_alt_phys_ns"])}
    p["keep_fastest"] = min(p["baseline"], p["greedy"], p["search_alt"])
    p["keep_fastest_physical"] = min(p["keep_fastest"], p["physical"], p["greedy_physical"], p["search_alt_physical"])
    p["o3_9_tries"] = min(r["o3_seeds_ns"][:9])
    p["o3_12_tries"] = min(r["o3_seeds_ns"][:12])
    return p


LABELS = ("physical", "physical_checked", "greedy", "greedy_physical", "search_alt", "search_alt_physical",
          "keep_fastest", "keep_fastest_physical", "o3_9_tries", "o3_12_tries")


def summary():
    tl, ev, ab = _rows("timeloss"), _rows("evaluate"), _rows("ablation")
    out = {}
    # where the time goes
    if tl:
        rows = list(tl.values())
        b = np.array([r["base_ns"] for r in rows])
        a = np.array([r["all_to_all_ns"] for r in rows])
        part = {"circuits": len(rows),
                "lattice_share_aggregate_pct": round(float((1 - a.sum() / b.sum()) * 100), 1),
                "lattice_share_mean_pct": round(float(np.mean(1 - a / b) * 100), 1),
                "kingston_over_all_to_all_median": round(float(np.median(b / a)), 2),
                "kingston_over_all_to_all_max": round(float(np.max(b / a)), 2)}
        for name, dyn in (("unitary", 0), ("dynamic", 1)):
            sel = [r for r in rows if r["dynamic"] == dyn]
            tot = {}
            for r in sel:
                for k, v in r["critical_ns"].items():
                    tot[k] = tot.get(k, 0.0) + v
            T = sum(r["base_ns"] for r in sel)
            part[name] = {"circuits": len(sel),
                          "critical_path_pct": {k: round(v / T * 100, 1) for k, v in sorted(tot.items(), key=lambda x: -x[1])},
                          "lattice_share_aggregate_pct": round(float((1 - sum(r["all_to_all_ns"] for r in sel) / T) * 100), 1)}
        part["largest_lattice_factor"] = [
            {"circuit": r["key"], "kingston_ns": r["base_ns"], "all_to_all_ns": r["all_to_all_ns"],
             "factor": round(r["base_ns"] / r["all_to_all_ns"], 2)}
            for r in sorted(rows, key=lambda r: -r["base_ns"] / r["all_to_all_ns"])[:10]]
        out["timeloss"] = part
    # evaluation
    if ev:
        rows = []
        for k, r in ev.items():
            s, f, w = _split(k)
            info = tl.get(k, {})
            rows.append({"key": k, "suite": s, "family": f, "width": w, "qubits": info.get("qubits"),
                         "dynamic": info.get("dynamic"), **pipelines(r),
                         "physical_extra_s": round(sum(r["o3_phys_s"]) - sum(r["o3_plain_s"]), 2),
                         # compile time beyond the baseline's 3 mappings: the two rule passes and the other mappings
                         "keep_fastest_extra_s": round((r["greedy5_pass_ms"] + r["search_alt_pass_ms"]) / 1000
                                                       + sum(r["greedy5_plain_s"]) + sum(r["search_alt_plain_s"]), 2),
                         "keep_fastest_physical_extra_s": round(
                             (r["greedy5_pass_ms"] + r["search_alt_pass_ms"]) / 1000
                             + sum(sum(r[f"{i}_{m}_s"]) for i in ("o3", "greedy5", "search_alt") for m in ("plain", "phys"))
                             - sum(r["o3_plain_s"]), 2)})
        cats = {"all": lambda r: True, "MQT Bench": lambda r: r["suite"] == "mqt",
                "QASMBench": lambda r: r["suite"] == "qasmbench", "dynamic": lambda r: r["dynamic"] == 1,
                "unitary": lambda r: r["dynamic"] == 0, "2-16 qubits": lambda r: (r["qubits"] or 0) <= 16,
                "17-64 qubits": lambda r: 17 <= (r["qubits"] or 0) <= 64, "65-156 qubits": lambda r: (r["qubits"] or 0) >= 65}
        ev_out = {}
        for name, f in cats.items():
            sel = [r for r in rows if f(r)]
            if not sel:
                continue
            base = [r["baseline"] for r in sel]
            ev_out[name] = {"circuits": len(sel), **{lab: _gain_block(base, [r[lab] for r in sel]) for lab in LABELS}}
            for x in ("physical_extra_s", "keep_fastest_extra_s", "keep_fastest_physical_extra_s"):
                ev_out[name][x + "_mean"] = round(float(np.mean([r[x] for r in sel])), 2)
            ev_out[name]["keep_fastest_physical_vs_o3_9_tries"] = _gain_block([r["o3_9_tries"] for r in sel],
                                                                              [r["keep_fastest_physical"] for r in sel])
            ev_out[name]["keep_fastest_physical_vs_keep_fastest"] = _gain_block([r["keep_fastest"] for r in sel],
                                                                                [r["keep_fastest_physical"] for r in sel])
        out["evaluate"] = ev_out
        # by whether routing added SWAP gates (the baseline has more CZ than O3's circuit has CX)
        if tl:
            byr = {}
            for name, f in (("unitary, routing added SWAPs", lambda t: t["dynamic"] == 0 and t["device_cz"] > t["o3_cx"]),
                            ("unitary, no SWAP", lambda t: t["dynamic"] == 0 and t["device_cz"] <= t["o3_cx"]),
                            ("dynamic", lambda t: t["dynamic"] == 1)):
                sel = [r for r in rows if r["key"] in tl and f(tl[r["key"]])]
                over = [(tl[r["key"]]["base_ns"], tl[r["key"]]["all_to_all_ns"], r["physical"]) for r in sel
                        if tl[r["key"]]["base_ns"] > tl[r["key"]]["all_to_all_ns"]]
                byr[name] = {"circuits": len(sel),
                             "physical": _gain_block([r["baseline"] for r in sel], [r["physical"] for r in sel]),
                             "keep_fastest_physical": _gain_block([r["baseline"] for r in sel], [r["keep_fastest_physical"] for r in sel]),
                             # share of the lattice's extra time (Kingston minus all-to-all) that the physical search removes
                             "lattice_time_recovered_pct": round(sum(b - p for b, a, p in over) / sum(b - a for b, a, p in over) * 100, 1)
                             if over else None}
            out["by_routing"] = byr
        fam = {}
        for r in rows:                                           # per named family, then per width
            fam.setdefault(f'{r["suite"]}_{r["family"]}', []).append(r)
        out["families"] = {}
        for name, sel in sorted(fam.items()):
            sel.sort(key=lambda r: r["width"])
            pct = lambda lab: [round((r["baseline"] - r[lab]) / r["baseline"] * 100, 1) for r in sel]  # noqa: E731
            out["families"][name] = {"widths": [r["width"] for r in sel], "baseline_ns": [r["baseline"] for r in sel],
                                     **{lab + "_pct": pct(lab) for lab in LABELS}}
        out["per_circuit"] = sorted(rows, key=lambda r: (r["suite"], r["family"], r["width"]))
        with gzip.open(os.path.join(RESULTS, "physical_search.csv.gz"), "wt", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            for r in out["per_circuit"]:
                w.writerow(r)
    if ab:
        keys = sorted(ab)
        base = [min(ab[k]["o3_plain_ns"]) for k in keys]
        out["ablation"] = {"circuits": len(keys),
                           **{lab: _gain_block(base, [min(ab[k][lab + "_ns"]) for k in keys]) for lab in ABLATION}}
        if ev:
            both = [k for k in keys if k in ev]
            out["ablation"]["physical_same_circuits"] = _gain_block([min(ab[k]["o3_plain_ns"]) for k in both],
                                                                    [min(ev[k]["o3_phys_ns"]) for k in both])
            out["ablation"]["physical_vs_expand"] = _gain_block([min(ab[k]["expand_ns"]) for k in both],
                                                                [min(ev[k]["o3_phys_ns"]) for k in both])
    tr = _rows("tries")
    if tr and ev:
        keys = sorted(k for k in tr if k in ev)
        p12 = [min(ev[k]["o3_phys_ns"] + tr[k]["phys_ns"]) for k in keys]
        o12 = [min(ev[k]["o3_seeds_ns"][:CONTROL_SEEDS]) for k in keys]
        base = [min(ev[k]["o3_plain_ns"]) for k in keys]
        out["tries"] = {"circuits": len(keys), "o3_12_tries": _gain_block(base, o12),
                        "physical_12_tries": _gain_block(base, p12),
                        "physical_12_vs_o3_12": _gain_block(o12, p12)}
        for name, f in (("unitary", 0), ("dynamic", 1)):
            sel = [i for i, k in enumerate(keys) if tl.get(k, {}).get("dynamic") == f]
            if sel:
                out["tries"][name] = {"circuits": len(sel),
                                      "physical_12_vs_o3_12": _gain_block([o12[i] for i in sel], [p12[i] for i in sel])}
    me = _rows("mechanism")
    if me:
        rows = list(me.values())
        mech = {"circuits": len(rows), "saved_ns": round(sum(r["plain_ns"] - r["phys_ns"] for r in rows), 1)}
        for name, sel in (("all", rows), ("unitary", [r for r in rows if tl.get(r["key"], {}).get("dynamic") == 0]),
                          ("dynamic", [r for r in rows if tl.get(r["key"], {}).get("dynamic") == 1])):
            kinds = sorted({k for r in sel for lab in ("plain", "phys") for k in r[lab + "_critical_ns"]})
            ops = sorted({k for r in sel for lab in ("plain", "phys") for k in r[lab + "_ops"]})
            mech[name] = {
                "circuits": len(sel),
                "critical_path_ns": {k: [round(sum(r[lab + "_critical_ns"].get(k, 0.0) for r in sel), 1)
                                         for lab in ("plain", "phys")] for k in kinds},
                "device_ops": {k: [sum(r[lab + "_ops"].get(k, 0) for r in sel) for lab in ("plain", "phys")] for k in ops}}
        out["mechanism"] = mech
    # every row of every part, per seed (the checkpoints are not committed)
    with gzip.open(os.path.join(RESULTS, "physical_search_rows.jsonl.gz"), "wt") as fh:
        for part in PARTS:
            for k, r in sorted(_rows(part).items()):
                fh.write(json.dumps({"part": part, **r}) + "\n")
    with open(os.path.join(RESULTS, "physical_search.json"), "w") as fh:
        json.dump({k: v for k, v in out.items() if k != "per_circuit"}, fh, indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=[*PARTS, "summary"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mem-gb", type=float, default=8.0)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    if args.part == "summary":
        res = summary()
        print(json.dumps({k: v for k, v in res.items() if k != "per_circuit"}, indent=1))
        return
    run_part(args.part, args.workers, args.mem_gb, set(args.only) if args.only else None)


if __name__ == "__main__":
    main()
