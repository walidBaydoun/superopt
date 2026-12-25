"""Do our rules help whichever tool you start from? (README Section 16.11)

The finished Kingston circuits of Qiskit's level 3, quspect and qlin, as wide_test.py and dynamic_test.py keep them, go through our optimizer
with the rules on and with the rules off. The plan was written before any of the three tests had run; no result entered it.

THE CLAIMS  One for each start: on circuits that START has finished, our optimizer with its rules is shorter than the same optimizer without them.
            qiskit    level 3, on the circuits of both tests       quspect   its level 3, on the circuits of wide_test.py
            qlin      its programs mapped by level 3, on the circuits of dynamic_test.py
            "The rules help whichever tool you start from" is said only if all three hold.

INPUT       The start's circuit of the same seed (for a tool, the faster of its two inputs), without its idle qubits, in the gates that our optimizer
            reads (blind_test.clifford_t, which runs level 3 without a device). Both arms get exactly this circuit.
ARMS        on       search_times at its default settings, any-angle rules included, no gates in place of feed-forward
            off      the same with every rule off (rules=False, angles=False, versions=("input",)): layout, routing and level 3 only
            control  the fastest of off and more runs of off with other seeds, until the compile time of on is used up (at most
                     compare_tools.MAX_RUNS). With the rules on, three versions of the circuit are routed instead of one, so on also gets
                     more tries at the routing. The control gets that time too, so a gain by luck does not count for the rules.
MEASURE     x = mean over the seeds of ln(on / control). The rest is as in wide_test.py: R = exp of the mean of x over circuits, a 95% interval from
            20,000 resamples of whole families within each group (the two halves there, the groups of dynamic_test.py), a win is more than 0.05%.
VERDICT     As there, for each claim: "holds" if the whole interval is below 1 and more than half of the circuits are won, "fails" if R is 1 or more or
            fewer are won than lost, "not shown" otherwise. on against off, and both against the start's own circuit, are reported beside it.

  python experiments/v2/rules_test.py --part run --seeds 3 --workers 4      # after the other two, with their KEEP_OUTPUTS folder
  python experiments/v2/rules_test.py --part summary
"""
import argparse
import glob
import gzip
import json
import math
import os
import statistics as st

import final_compare as F  # first: sets the paths
import blind_test as B
import compare_tools as C
import physical_search as P
import wide_test as W

STARTS = ("qiskit", "quspect", "qlin")
KEPT = os.environ.get("KEEP_OUTPUTS") or os.path.join(P.CKPT, "kept_outputs")
RAW = os.path.join(P.CKPT, "rules_test_run.jsonl")
ROWS, OUT = os.path.join(P.RESULTS, "rules_test_rows.jsonl.gz"), os.path.join(P.RESULTS, "rules_test.json")


def start_circuit(path):
    """(the kept circuit without idle qubits, in our optimizer's gates; its own time)."""
    import hardware as hw
    from qiskit import QuantumCircuit, QuantumRegister, qpy
    with gzip.open(path, "rb") as fh:
        full = qpy.load(fh)[0]
    busy = {full.find_bit(q).index for i in full.data if i.operation.name not in ("barrier", "delay") for q in i.qubits}
    where = {q: k for k, q in enumerate(sorted(busy))}
    out = QuantumCircuit(QuantumRegister(len(where), "q"), full.clbits, *full.cregs)
    out.global_phase = full.global_phase
    for i in full.data:
        if i.operation.name not in ("barrier", "delay"):
            out.append(i.operation, [where[full.find_bit(q).index] for q in i.qubits], i.clbits)
    return B.clifford_t(out), round(hw.duration(full) * 1e9, 1)


def optimized(circ, seed, rules):
    """(our circuit, its time, seconds)"""
    import any_angle as A
    import hardware as hw
    import time_search as T
    from superopt.time_search import search_times
    g = P._setup()
    A._forget()                                                    # no result cached by an earlier run
    off = {} if rules else {"rules": False, "angles": False, "versions": ("input",)}
    out, d, rep = search_times(circ, hw.TARGET, seed, g["table"], g["alts"], measure=T._measure, **off)
    return out, d, rep["seconds"]


def run_job(key, path, seed):
    """key: CIRCUIT/START; path: its kept circuit."""
    import time_search as T
    circ, own = start_circuit(path)
    row = {"qubits": circ.num_qubits, "start": {"ns": own}}
    for arm in ("on", "off"):
        out, d, s = optimized(circ, seed, arm == "on")
        row[arm] = {**F.describe(out, d, s), "legal": C.legal(out)}
        if circ.num_qubits <= F.CHECK_QUBITS and circ.num_clbits <= F.CHECK_BITS:
            row[arm]["distance"] = T.distance(circ, out, seed)
    left = row["on"]["s"] - row["off"]["s"]
    row["control"] = dict(row["off"])
    if left > 0:
        more = F.repeat(lambda c, s: optimized(c, s, False), [circ], seed, left)
        row["control"] = {"ns": min(more["ns"], row["off"]["ns"]), "runs": more["runs"] + 1}
    return row


F.run_job = run_job                                              # here, so that the worker processes, which import this file, have it too


def info():
    """{circuit: (half or group, family)} of both tests."""
    import dynamic_test as D
    F.run_job = run_job
    out = {c["key"]: (c["half"], c["family"]) for c in wide()}
    return {**out, **{c["key"]: (c["group"], c["family"]) for c in D.listed()}}


def wide():
    with open(os.path.join(P.RESULTS, "wide_test_circuits.json")) as fh:
        return json.load(fh)["circuits"]


def jobs(seeds):
    known, out = info(), []
    for path in glob.glob(os.path.join(KEPT, "*.qpy.gz")):
        key, seed, arm = os.path.basename(path)[:-7].rsplit(".", 2)
        if key in known and int(seed) < seeds:
            out.append((f"{key}/{'qiskit' if arm == 'o3' else 'quspect' if key.startswith('wide_') else 'qlin'}", path, int(seed)))
    return sorted(out, key=lambda j: (j[2], -os.path.getsize(j[1])))


def run(seeds, workers):
    import time

    import hardware
    hardware.share_threads(workers)
    F.stay_awake()
    done = set()
    if os.path.exists(RAW):
        with open(RAW) as fh:
            done = {(r["key"], r["seed"]) for r in map(json.loads, fh) if "error" not in r or r["error"] == "crashed"}
    todo = [("run", *j) for j in jobs(seeds) if (j[0], j[2]) not in done]
    total, finished, t0 = len(todo), 0, time.time()
    print(f"{total} jobs, {workers} at once", flush=True)
    with open(RAW, "a") as fh:
        def write(r):
            nonlocal finished
            finished += 1
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{time.time() - t0:7.0f} s  {finished}/{total}  {r['key']} {r['seed']}  {r.get('error', r.get('wall_s'))}", flush=True)
        while todo:
            left, stopped = F.batch(todo[:200], workers, write)
            todo = left + todo[200:]
            for job in stopped:
                if F.batch([job], 1, write)[1]:
                    write({"key": job[1], "seed": job[3], "error": "crashed"})


def summary():
    import compare_summary as S
    if os.path.exists(RAW):
        last = {}
        with open(RAW) as fh:
            for r in map(json.loads, fh):
                last[r["key"], r["seed"]] = r
        with open(ROWS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
            fh.write("".join(json.dumps(last[k]) + "\n" for k in sorted(last)).encode())
    with gzip.open(ROWS, "rt") as fh:
        rows = [json.loads(line) for line in fh]
    good, known = [r for r in rows if "error" not in r], info()
    res = {"runs": len(good), "errors": [[r["key"], r["seed"], r["error"]] for r in rows if "error" in r],
           "not_legal": [[r["key"], r["seed"], a] for r in good for a in ("on", "off") if not r[a]["legal"]],
           "distance_max": max((r[a]["distance"] for r in good for a in ("on", "off") if "distance" in r[a]), default=None)}
    for start in STARTS:
        mine = [r for r in good if r["key"].endswith("/" + start)]
        want = {k for k in known if start == "qiskit" or k.startswith("wide_") == (start == "quspect")}
        res[start] = {"missing": sorted(want - {r["key"].split("/")[0] for r in mine})}
        for name, a, b in (("on_against_control", "on", "control"), ("on_against_off", "on", "off"), ("on_against_start", "on", "start"), ("off_against_start", "off", "start")):
            table = []
            for key in sorted({r["key"] for r in mine}):
                rs = [r for r in mine if r["key"] == key]
                x, y, z = ([r[arm]["ns"] for r in rs] for arm in (a, b, "start"))
                half, family = known[key.split("/")[0]]
                table.append({"key": key, "half": half, "family": family, "x": round(st.mean(math.log(p / q) for p, q in zip(x, y)), 5), **S._versus(x, y, z)})
            if table:
                res[start][name] = {**W.ratio(table), "per_circuit": sorted(table, key=lambda r: r["x"])}
        res[start]["verdict"] = W.verdict(res[start]["on_against_control"]) if mine else "not run"
    res["all_three"] = all(res[s]["verdict"] == "holds" for s in STARTS)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps({k: ({g: ({a: c for a, c in x.items() if a != "per_circuit"} if isinstance(x, dict) else x) for g, x in v.items()} if isinstance(v, dict) else v)
                      for k, v in res.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["run", "summary"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    summary() if a.part == "summary" else run(a.seeds, a.workers)


if __name__ == "__main__":
    main()
