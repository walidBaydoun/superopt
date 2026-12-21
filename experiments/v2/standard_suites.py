"""Greedy, search and search with alternative pieces on MQT Bench and QASMBench circuits.

The random circuits and the 100 benchmarks are our own; this runs the same comparison on
two standard suites that other work reports on:

  MQT Bench 2.4.0   28 families at the algorithm level, widths 4 to 130 qubits
                    (suites_generate.py writes them; it needs its own environment)
  QASMBench         the medium and large circuits of at most 156 qubits (Kingston's size)
                    and 250 kB, at commit 357b942 of github.com/pnnl/QASMBench
                    (qasmbench_files.json; suites_generate.py --qasmbench fetches them)

Every circuit goes through the same steps as in search_mode.py: Qiskit O3 into the
Clifford+T basis (h, s, sdg, x, z, t, tdg, rz, cx, measure, reset, if_else; rotations by
other angles stay rz, which the rules treat as opaque), then each pipeline, then the final
mapping step hardware.to_device (Qiskit O3 onto Kingston, best of transpiler seeds 0-2,
then Qiskit's 4 dynamic-circuit passes that O3 does not run). The baseline is the O3
circuit through that same mapping step. Reported: Kingston duration, reduction against the
baseline, and the rule pass's run time. Time only, no noise. Every output: every rewrite
window re-proved exactly and the record replayed by certify.py.

Circuits whose O3 Clifford+T form has more than --max-ops instructions are left out and
listed (the search takes about 0.06 s per instruction); Grover at 32 qubits and wider,
which MQT Bench did not generate within 2 minutes, is not in the index.

Each circuit runs in its own process, which is stopped if it holds more than --mem-gb of
memory or runs longer than --timeout-min; the circuit is then listed with the reason.

    python experiments/v2/standard_suites.py --workers 6 --max-ops 3000
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import search_mode as SM  # noqa: E402

RESULTS, CKPT = SM.RESULTS, SM.CKPT
SUITES = os.path.join(CKPT, "suites")
LABELS = ("greedy5", "search", "search_alt")
KINGSTON_QUBITS = 156


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def circuits():
    """(suite, family, size, file) for every circuit of both suites that fits on Kingston. The
    size is the suite's own size parameter: the number of qubits, except for MQT Bench's iqpe
    (2 qubits at every size; the size is its number of phase bits plus one)."""
    out = []
    with open(os.path.join(SUITES, "index.json")) as fh:
        for e in json.load(fh):
            if e["qubits"] <= KINGSTON_QUBITS:
                out.append(("mqt", e["family"], e["width"], os.path.join(SUITES, e["file"])))
    qb = os.path.join(SUITES, "qasmbench")
    with open(os.path.join(qb, "source.json")) as fh:
        for p in json.load(fh)["files"]:
            name = p.split("/")[1]
            m = re.match(r"(.+?)_n(\d+)$", name)
            if int(m.group(2)) <= KINGSTON_QUBITS:
                out.append(("qasmbench", m.group(1), int(m.group(2)), os.path.join(qb, p)))
    return out


def _load(path):
    if path.endswith(".qpy"):
        from qiskit import qpy
        with open(path, "rb") as fh:
            return qpy.load(fh)[0]
    from qiskit import qasm2
    return qasm2.load(path, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)


def _init(path, pipes):
    try:
        import psutil                                  # leave the machine to its user first
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass
    SM._init(path, pipes)


def _job(job):
    suite, family, width, path, max_ops = job
    from qiskit import transpile
    from large_circuits import CLIFFORD_T
    t = time.perf_counter()
    try:
        qc = _load(path)
    except Exception as e:                             # a file Qiskit's OpenQASM 2 reader rejects
        return [{"suite": suite, "family": family, "width": width, "o3_ops": None, "pipeline": "unreadable",
                 "error": f"{type(e).__name__}: {e}"[:300]}]
    pre = transpile(qc, basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=0)
    head = {"suite": suite, "family": family, "width": width, "qubits": qc.num_qubits,
            "o3_ops": pre.size(), "o3_seconds": round(time.perf_counter() - t, 1),
            "dynamic": int(any(i.operation.name in ("if_else", "reset") for i in pre.data)
                           or _mid_measure(pre))}
    if pre.size() > max_ops:
        return [{**head, "pipeline": "skipped"}]
    res = SM._run_pipelines(pre)
    return [{**head, "pipeline": k, **v} for k, v in res.items()]


def _child(conn, job, path, pipes):
    _init(path, pipes)
    try:
        conn.send(("ok", _job(job)))
    except BaseException as e:                           # a failed proof must stop the run
        conn.send(("error", f"{type(e).__name__}: {e}"))


def _guarded(job, mem_gb, timeout_s):
    """_job in its own process, stopped above mem_gb of memory or after timeout_s."""
    import psutil
    ctx = get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    pipes = {k: SM.PIPELINES[k] for k in LABELS}
    p = ctx.Process(target=_child, args=(child, job, SM._table_path(), pipes))
    p.start()
    child.close()
    proc = psutil.Process(p.pid)
    t, peak, reason = time.time(), 0.0, None
    while True:
        if parent.poll(0.5):
            status, out = parent.recv()
            p.join()
            if status == "error":
                raise RuntimeError(f"{job[:3]}: {out}")
            return out, peak
        try:
            peak = max(peak, proc.memory_info().rss / 2**30)
        except psutil.NoSuchProcess:
            pass
        if peak > mem_gb:
            reason = "memory_limit"
        elif time.time() - t > timeout_s:
            reason = "timeout"
        elif not p.is_alive() and not parent.poll(0):
            reason = "crashed"
        if reason:
            p.kill()
            p.join()
            suite, family, width = job[:3]
            return [{"suite": suite, "family": family, "width": width, "o3_ops": None, "pipeline": reason,
                     "peak_gb": round(peak, 2), "seconds": round(time.time() - t)}], peak


def _mid_measure(qc):
    """A measurement followed by an operation on its qubit."""
    measured = set()
    for i in qc.data:
        qs = {qc.find_bit(q).index for q in i.qubits}
        if i.operation.name == "measure":
            measured |= qs
        elif i.operation.name != "barrier" and qs & measured:
            return True
    return False


def _gains(rows_by, keys, label):
    b = np.array([rows_by[k]["matched"]["device_ns"] for k in keys])
    d = np.array([rows_by[k][label]["device_ns"] for k in keys])
    return (b - d) / b * 100, b, d


def _block(rows_by, keys):
    from population import interval
    out = {"circuits": len(keys)}
    if not keys:
        return out
    for label in LABELS:
        g, b, d = _gains(rows_by, keys, label)
        mean, half = interval(g) if len(keys) > 1 else (float(g[0]), 0.0)
        out[label] = {"mean_gain_pct": round(float(mean), 2), "ci95_pct": round(float(half), 2),
                      "median_gain_pct": round(float(np.median(g)), 2),
                      "aggregate_gain_pct": round(float((b.sum() - d.sum()) / b.sum() * 100), 2),
                      "shorter_same_longer": [int(np.sum(d < b - 1e-6)), int(np.sum(abs(d - b) <= 1e-6)),
                                              int(np.sum(d > b + 1e-6))],
                      "mean_pass_s": round(float(np.mean([rows_by[k][label]["pass_ms"] for k in keys])) / 1000, 2)}
    s = np.array([rows_by[k]["search"]["device_ns"] for k in keys])
    a = np.array([rows_by[k]["search_alt"]["device_ns"] for k in keys])
    gr = np.array([rows_by[k]["greedy5"]["device_ns"] for k in keys])
    out["search_alt_vs_search"] = [int(np.sum(a < s - 1e-6)), int(np.sum(abs(a - s) <= 1e-6)), int(np.sum(a > s + 1e-6))]
    out["search_alt_vs_greedy5"] = [int(np.sum(a < gr - 1e-6)), int(np.sum(abs(a - gr) <= 1e-6)),
                                    int(np.sum(a > gr + 1e-6))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-ops", type=int, default=3000)
    ap.add_argument("--mem-gb", type=float, default=2.0)
    ap.add_argument("--timeout-min", type=float, default=30)
    args = ap.parse_args()
    t0 = time.time()
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass
    # MQT circuits already known (suites sizes) to exceed the cap are not transpiled again
    known = {}
    sizes = os.path.join(SUITES, "sizes.json")
    if os.path.exists(sizes):
        with open(sizes) as fh:
            known = {(e["family"], e["width"]): e["o3_ops"] for e in json.load(fh) if isinstance(e["o3_ops"], int)}
    ck = os.path.join(CKPT, f"standard_suites_{args.max_ops}.jsonl")
    done = {}
    if os.path.exists(ck):
        with open(ck) as fh:
            for line in fh:
                r = json.loads(line)
                done.setdefault((r["suite"], r["family"], r["width"]), []).append(r)
    jobs, pre_skipped = [], []
    for suite, family, width, path in circuits():
        if (suite, family, width) in done:
            continue
        if suite == "mqt" and known.get((family, width), 0) > args.max_ops:
            pre_skipped.append({"suite": suite, "family": family, "width": width,
                                "o3_ops": known[(family, width)], "pipeline": "skipped"})
            continue
        jobs.append((suite, family, width, path, args.max_ops))
    jobs.sort(key=lambda j: -known.get((j[1], j[2]), 1000))           # long ones first
    log(f"{len(done)} circuits from the checkpoint, {len(jobs)} to run, {len(pre_skipped)} over the cap")
    from multiprocessing.pool import ThreadPool
    with ThreadPool(args.workers) as pool, open(ck, "a") as fh:
        for r in pre_skipped:
            fh.write(json.dumps(r) + "\n")
            done[(r["suite"], r["family"], r["width"])] = [r]
        go = lambda j: _guarded(j, args.mem_gb, args.timeout_min * 60)[0]   # noqa: E731
        for k, rows in enumerate(pool.imap_unordered(go, jobs)):
            r0 = rows[0]
            done[(r0["suite"], r0["family"], r0["width"])] = rows
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            note = "" if r0["pipeline"] == "matched" else ", " + r0["pipeline"]
            log(f"  {k + 1}/{len(jobs)} {r0['suite']} {r0['family']} {r0['width']} "
                f"({r0['o3_ops']} ops{note}) {time.time() - t0:.0f}s")
    rows = sorted((r for rs in done.values() for r in rs),
                  key=lambda r: (r["suite"], r["family"], r["width"], r["pipeline"]))
    with gzip.open(os.path.join(RESULTS, "standard_suites.csv.gz"), "wt", newline="") as fh:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    rows_by = {}
    for r in rows:
        rows_by.setdefault((r["suite"], r["family"], r["width"]), {})[r["pipeline"]] = r
    run = sorted(k for k, v in rows_by.items() if "matched" in v)
    skipped = sorted(((k[0], k[1], k[2], v["skipped"]["o3_ops"]) for k, v in rows_by.items() if "skipped" in v))
    unreadable = sorted(((k[0], k[1], k[2], v["unreadable"]["error"]) for k, v in rows_by.items() if "unreadable" in v))
    stopped = sorted(((k[0], k[1], k[2], p, v[p]["peak_gb"], v[p]["seconds"]) for k, v in rows_by.items()
                      for p in ("memory_limit", "timeout", "crashed") if p in v))
    per_circuit = []
    for k in run:
        v = rows_by[k]
        per_circuit.append({"suite": k[0], "family": k[1], "width": k[2], "qubits": v["matched"]["qubits"],
                            "o3_ops": v["matched"]["o3_ops"],
                            "dynamic": v["matched"]["dynamic"],
                            "baseline_us": round(v["matched"]["device_ns"] / 1000, 2),
                            **{label: {"gain_pct": round((1 - v[label]["device_ns"] / v["matched"]["device_ns"]) * 100, 2),
                                       "pass_s": round(v[label]["pass_ms"] / 1000, 2)} for label in LABELS}})
    groups = {
        "all": run,
        "MQT Bench": [k for k in run if k[0] == "mqt"],
        "QASMBench": [k for k in run if k[0] == "qasmbench"],
        "dynamic (mid-circuit measurement, reset or feed-forward)": [k for k in run if rows_by[k]["matched"]["dynamic"]],
        "unitary (measurements only at the end)": [k for k in run if not rows_by[k]["matched"]["dynamic"]],
        "2-16 qubits": [k for k in run if rows_by[k]["matched"]["qubits"] <= 16],
        "17-64 qubits": [k for k in run if 16 < rows_by[k]["matched"]["qubits"] <= 64],
        "65-156 qubits": [k for k in run if rows_by[k]["matched"]["qubits"] > 64],
    }
    summary = {
        "suites": {"mqt": "MQT Bench 2.4.0, BenchmarkLevel.ALG (suites_generate.py)",
                   "qasmbench": "github.com/pnnl/QASMBench @ 357b942, medium and large, <= 156 qubits"},
        "metric": "Kingston duration after mapping (hardware.to_device: O3 onto Kingston, best of transpiler seeds "
                  "0-2, then Qiskit's 4 dynamic-circuit passes) vs the O3 circuit through the same step; "
                  "run time of the rule pass alone; time only",
        "checks": "every rewrite window re-proved exactly and every record replayed by certify.py",
        "max_ops": args.max_ops,
        "all_certified": all(r.get("certified", True) for r in rows),
        "groups": {name: _block(rows_by, keys) for name, keys in groups.items()},
        "circuits": per_circuit,
        "left_out_over_cap": [{"suite": s, "family": f, "width": w, "o3_ops": o} for s, f, w, o in skipped],
        "unreadable": [{"suite": s, "family": f, "width": w, "error": e} for s, f, w, e in unreadable],
        "stopped": [{"suite": s, "family": f, "width": w, "reason": p, "peak_gb": g, "seconds": t}
                    for s, f, w, p, g, t in stopped],
        "limits": {"memory_gb_per_circuit": args.mem_gb, "minutes_per_circuit": args.timeout_min},
        "seconds_this_run": round(time.time() - t0, 1)}
    with open(os.path.join(RESULTS, "standard_suites.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    for name, b in summary["groups"].items():
        if b["circuits"]:
            log(f"{name}: {b['circuits']} circuits; " + ", ".join(
                f"{k} {b[k]['mean_gain_pct']}% ({b[k]['mean_pass_s']} s)" for k in LABELS))


if __name__ == "__main__":
    main()
