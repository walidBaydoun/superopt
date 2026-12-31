"""The time router (superopt/time_router.py, superopt/time_search.py) on the 180 suite circuits, by Kingston
time and compile time, and how much time is left to save.

Every circuit and seed runs all arms one after the other in one process, from the same input (O3's
Clifford+T circuit) and with the same seed:
  o3       Qiskit level 3
  joint    the joint search before the time router: search_mappings with angles=True, fast=True
  router   search_times without any rule: only the new routing
  time     search_times
  joint_gates, time_gates   (circuits with feed-forward) joint and time with gates in place of
           feed-forward among the versions (gates_for_feedforward.py)

room asks what a perfect compiler could still save. For every circuit:
  measure  the time of one measurement if the circuit measures, else 0: no output can be faster
  no_swap  the fastest version (input or proved rewrites) if every pair of qubits had a coupler. It is not a
           bound, because other rewrites may exist, but no routing of these versions can do better than about this.

verify compares outputs with their input by exact simulation, from a random product state on the
program's qubits, for circuits small enough.

  python experiments/v2/time_search.py --part run --seeds 1 --workers 3
  python experiments/v2/time_search.py --part room --workers 3
  python experiments/v2/time_search.py --part verify --workers 3
  python experiments/v2/time_search.py --part summary
"""
import argparse
import gzip
import json
import math
import os
import statistics as st

import any_angle as A
import mapping_search as M
import physical_search as P
from rule_length import family

GATES = 4
ARMS = ("joint", "router", "time", "joint_gates", "time_gates")
OUT = os.path.join(P.CKPT, "time_search.jsonl")
ROOM = os.path.join(P.CKPT, "time_search_room.jsonl")
VERIFIED = os.path.join(P.CKPT, "time_search_verify.jsonl")
ROWS = os.path.join(P.RESULTS, "time_search_rows.jsonl.gz")
SUMMARY = os.path.join(P.RESULTS, "time_search.json")


def _measure(mapped):
    import hardware as hw
    out, d = hw._own_passes(mapped)
    out._layout = mapped._layout                    # these passes keep the qubits but drop the layout
    return out, d


def _measure_ibm(mapped):
    """The same by IBM's schedule, in the written or the time order, whichever is shorter (feedforward_time.fastest): for circuits with a conditional."""
    import hardware as hw
    from superopt.feedforward_time import fastest
    out, d = fastest(mapped, hw.TARGET)
    out._layout = mapped._layout
    return out, d


def compile_arm(arm, pre, seed):
    """(circuit, seconds on the device, report) of one arm."""
    import hardware as hw
    from superopt.time_search import search_times
    gates = GATES if arm.endswith("_gates") else 0
    if arm.startswith("joint"):
        return M._joint(pre, seed, angles=True, fast=True, gates=gates)
    g = P._setup()
    return search_times(pre, hw.TARGET, seed, g["table"], g["alts"], measure=_measure, rules=arm != "router", gates=gates)


def _arms(pre):
    dynamic = any(i.operation.name == "if_else" for i in pre.data)
    return [a for a in ARMS if dynamic or not a.endswith("_gates")]


def _entry(out, d, rep):
    best = min(rep["candidates"], key=lambda c: c["time"])
    return {**A.describe(out, d), "s": round(rep["seconds"], 3), "version": best["version"],
            **({"s_by_step": rep["seconds_by_step"]} if "seconds_by_step" in rep else {})}


def job(key, path, seed, _=None):
    pre = P.o3_circuit(key, path)
    P._setup()
    out, d, s = P.plain(pre, seed)
    row = {"dynamic": len(_arms(pre)) == len(ARMS), "qubits": pre.num_qubits, "o3": {**A.describe(out, d), "s": round(s, 3)}}
    for arm in _arms(pre):
        A._forget()
        row[arm] = _entry(*compile_arm(arm, pre, seed))
    return row


def room(key, path, seed, _=None):
    import hardware as hw
    import numpy as np
    from superopt.mapping_search import VERSIONS, circuit_versions
    from superopt.time_router import Device, Problem, search
    from superopt.time_search import _prepared
    pre, g = P.o3_circuit(key, path), P._setup()
    device, n = Device(hw.TARGET), max(2, pre.num_qubits)
    device.cz = np.full((n, n), float(np.median(device.cz[device.cz > 0])))
    device.distance = 1 - np.eye(n, dtype=np.int64)
    device.near = np.array([[b for b in range(n) if b != a] for a in range(n)], np.int64)
    device.size, times = n, {}
    for name, version in circuit_versions(pre, g["table"], g["alts"], VERSIONS, True, True):
        problem = Problem(_prepared(version, hw.TARGET, seed))
        if problem.known:
            times[name] = search(problem, device, seed, 0.02, 1)[0][0]
    return {"measure": P.MED["measure"] * 1e9 if "measure" in pre.count_ops() else 0.0, "no_swap": min(times.values(), default=None)}


def distance(pre, out, seed):
    """Total variation distance of the exact output distributions of an input and its output, from a random
    product state on the program's qubits (from |0...0> many programs hide wrong phases); None if too large."""
    import dynamic_pairs as D
    import numpy as np
    from qiskit import QuantumCircuit
    n, bits = pre.num_qubits, list(range(pre.num_clbits))
    if n > A.MAX_QUBITS:
        return None
    start = np.random.default_rng(seed).uniform(0, math.pi, (n, 3))

    def prepared(circ, where):
        new = QuantumCircuit(circ.num_qubits)
        new.add_bits(circ.clbits)
        for reg in circ.cregs:
            new.add_register(reg)
        for q in range(n):
            new.u(*start[q], where[q])
        for i in circ.data:
            new.append(i.operation, [circ.find_bit(q).index for q in i.qubits], [circ.find_bit(c).index for c in i.clbits])
        return new

    try:
        want = D.distribution(prepared(pre, range(n)), bits)
        return D.distance(want, D.distribution(prepared(out, out.layout.initial_index_layout(filter_ancillas=True)), bits))
    except (D.TooLarge, MemoryError):
        return None


def verify(key, path, seed, _=None):
    pre = P.o3_circuit(key, path)
    if pre.num_qubits > A.MAX_QUBITS:
        return {"skipped": "too large"}
    return {arm: distance(pre, compile_arm(arm, pre, seed)[0], seed) for arm in _arms(pre) if not arm.startswith("joint")}


def summary():
    """results/time_search.json. Cuts in % against level 3 with the same seed: mean over a circuit's seeds,
    then mean over circuits with its 95% interval. held_out: circuits not used to design the joint search."""
    rows = A._rows(OUT)
    if rows:
        left = {r["key"]: {k: r[k] for k in ("measure", "no_swap")} for r in A._rows(ROOM)}
        rows = [{**r, "room": left.get(r["key"])} for r in sorted(rows, key=lambda r: (r["key"], r["seed"]))]
        with open(ROWS, "wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as fh:
            for r in rows:
                fh.write((json.dumps(r) + "\n").encode())
    else:                                           # no checkpoint here: the published rows
        with gzip.open(ROWS, "rt") as fh:
            rows = [json.loads(x) for x in fh]
    by = {}
    for r in rows:
        by.setdefault(r["key"], []).append(r)
    circuits = {}
    for k, rs in sorted(by.items()):
        arms = [a for a in ARMS if a in rs[0]]
        mean = lambda f: round(st.mean(f(r) for r in rs), 2)                                    # noqa: E731
        c = circuits[k] = {"seeds": len(rs), "dynamic": rs[0]["dynamic"], "develop": k in M.DEVELOP, "family": family(k),
                           "o3_us": mean(lambda r: r["o3"]["ns"] / 1000),
                           **{a: mean(lambda r: 100 * (1 - r[a]["ns"] / r["o3"]["ns"])) for a in arms},
                           "time_vs_joint": mean(lambda r: 100 * (1 - r["time"]["ns"] / r["joint"]["ns"])),
                           "s": {a: mean(lambda r: r[a]["s"]) for a in ["o3", *arms]}}
        if rs[0]["room"]:
            for name in ("measure", "no_swap"):
                c["cut_if_" + name] = mean(lambda r: 100 * (1 - min(r["room"][name], r["o3"]["ns"]) / r["o3"]["ns"]))
        c["best"] = max(c["time"], c.get("time_gates", c["time"]))

    def group(cs):
        ci = lambda name: M._mean_ci([c[name] for c in cs])                                     # noqa: E731
        times = [100 / (100 - c["time"]) for c in cs]
        return {"circuits": len(cs), **{a: ci(a) for a in ARMS if all(a in c for c in cs)},
                **{a: ci(a) for a in ("cut_if_measure", "cut_if_no_swap") if all(a in c for c in cs)},
                "gain_points": M._mean_ci([c["time"] - c["joint"] for c in cs]),
                "shorter": sum(c["time_vs_joint"] > 0.05 for c in cs), "longer": sum(c["time_vs_joint"] < -0.05 for c in cs),
                "times_faster": {f"{x}x": sum(t >= x for t in times) for x in (1.5, 2, 3, 5, 10)}, "most": round(max(times), 2)}

    pick = lambda f: group([c for c in circuits.values() if f(c)])                              # noqa: E731
    res = {"runs": len(rows), "all": pick(lambda c: True), "held_out": pick(lambda c: not c["develop"]),
           "develop": pick(lambda c: c["develop"]), "dynamic": pick(lambda c: c["dynamic"]), "ordinary": pick(lambda c: not c["dynamic"]),
           "held_out_dynamic": pick(lambda c: c["dynamic"] and not c["develop"]),
           "held_out_ordinary": pick(lambda c: not c["dynamic"] and not c["develop"]),
           "o3_over_measure": {f"{x}x": sum(100 >= x * (100 - c["cut_if_measure"]) for c in circuits.values()) for x in (2, 5, 10)}
           if all("cut_if_measure" in c for c in circuits.values()) else None,
           "families": {f: group([c for c in circuits.values() if c["family"] == f]) for f in sorted({c["family"] for c in circuits.values()})
                        if sum(c["family"] == f for c in circuits.values()) >= 4},
           "longer_than_o3": sum(r[a]["ns"] > r["o3"]["ns"] + 0.05 for r in rows for a in ARMS if a in r),
           "compile": {f.__name__ + "_s": {a: round(f([r[a]["s"] for r in rows if a in r]), 2) for a in ("o3", *ARMS)}
                       for f in (st.mean, st.median)}}
    steps = [r["time"]["s_by_step"] for r in rows]
    res["compile"]["time_by_step_mean_s"] = {k: round(st.mean(s[k] for s in steps), 2) for k in steps[0]}
    checked = [r for r in A._rows(VERIFIED) if "skipped" not in r]
    if checked:
        d = {(r["key"], a): r[a] for r in checked for a in ARMS if r.get(a) is not None}
        res["verify"] = {"circuits": len({k for k, _ in d}), "outputs": len(d), "max_distance": max(d.values()),
                         "above_1e-9": {f"{k} {a}": v for (k, a), v in sorted(d.items()) if v > 1e-9}}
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
    ap.add_argument("--part", required=True, choices=["run", "room", "verify", "summary"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    if args.part == "run":
        A.run(job, OUT, range(args.seeds), args.workers, args.only, None)
    elif args.part == "summary":
        print(json.dumps(summary(), indent=1))
    else:
        A.run({"room": room, "verify": verify}[args.part], {"room": ROOM, "verify": VERIFIED}[args.part], [0], args.workers, args.only, None)


if __name__ == "__main__":
    main()
