"""Exact random-input simulation of every rewritten output that MQT QCEC did not decide.

qcec_check.py asks QCEC whether each distinct rewritten output is the same channel as its
input; on wide circuits it runs out of time or reports no information. This script takes
exactly those pairs (from qcec_check.py's checkpoints) and compares the two circuits by
superopt/modcheck.py: the channel output on a random input and random read-outs, computed
exactly in arithmetic modulo a prime (Schwartz-Zippel: a difference is missed with
probability below 1e-6 per probe; two probes). modcheck shares no code with the rule
tables, the matchers or the certificates; it reads the Qiskit circuits directly.

Modes, tried in order while they fit in memory (modcheck.equivalent):
  operator    a random operator input (all quantum inputs at once), cost 4**n per
              classical value reached;
  vector      random rank-one inputs, cost 2**n per Kraus branch;
  zero_input  the input the circuits run on, |0...0>, whole output state (coherences
              included), cost 2**n per branch.
A mode is skipped when one state of it would not fit in memory (the dense state of n
qubits); a circuit for which no mode fits, or that runs past the time limit, is reported
as such. Control: every pair found equal is checked again with one extra X on a data
qubit at the end of the output (qcec_check._mutant), which must come out unequal.

    python experiments/v2/random_sim_check.py [--workers 5] [--timeout 300]
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from multiprocessing import get_context  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(1, ROOT)
RESULTS = os.path.join(HERE, "results")
CKPT = os.path.join(ROOT, "experiments", "checkpoints", "v2")
PARTS = ("benchmarks", "random", "large")
MEMORY = 1.5e9            # bytes per worker for the probe states


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def equivalent(a, b, probes=2, seed=435):
    """modcheck.equivalent, skipping the modes whose single state does not fit in memory."""
    from superopt import modcheck
    modcheck.MEMORY = MEMORY
    if (a.num_qubits, a.num_clbits) != (b.num_qubits, b.num_clbits):
        return "not_equivalent", None
    n = a.num_qubits
    fits = {"operator": 8 * 4 ** n <= MEMORY, "vector": 24 * 2 ** n <= MEMORY,
            "zero_input": 24 * 2 ** n <= MEMORY}
    for mode, verdict in (("operator", "equivalent"), ("vector", "equivalent"),
                          ("zero_input", "equivalent_on_zero_input")):
        if not fits[mode]:
            continue
        try:
            for k in range(probes):
                if modcheck.fingerprint(a, seed + k, mode) != modcheck.fingerprint(b, seed + k, mode):
                    return "not_equivalent", mode
            return verdict, mode
        except modcheck.TooLarge:
            continue
    return "too_large", None


def _run(conn, data, control):
    from qcec_check import _load, _mutant
    pre, post = _load(data)
    if control:
        post = _mutant(post)
    t = time.perf_counter()
    try:
        verdict, mode = equivalent(pre, post)
    except MemoryError:
        verdict, mode = "too_large", None
    conn.send((verdict, mode, round(time.perf_counter() - t, 3)))
    conn.close()


def _timed(ctx, data, control, timeout):
    """Run one check in its own process, killed at the time limit."""
    recv, send = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_run, args=(send, data, control))
    p.start()
    send.close()
    if recv.poll(timeout):
        out = recv.recv()
    else:
        out = ("timeout", None, float(timeout))
    p.join(5)
    if p.is_alive():
        p.kill()
        p.join()
    return out


def _job(args):
    part, k, data, timeout = args
    ctx = get_context("spawn")
    row = {"part": part, "pair": k}
    row["sim"], row["mode"], row["sim_s"] = _timed(ctx, data, False, timeout)
    if row["sim"].startswith("equivalent"):
        row["control"], _, row["control_s"] = _timed(ctx, data, True, timeout)
    else:
        row["control"], row["control_s"] = "skipped", 0.0
    return row


def undecided(part):
    """[(pair index, qubits, pipeline, circuit, qpy data)] of the pairs QCEC did not prove."""
    with open(os.path.join(CKPT, f"qcec_{part}_pairs.pkl"), "rb") as fh:
        saved = pickle.load(fh)
    verdict = {}
    with open(os.path.join(CKPT, f"qcec_{part}_checks.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if verdict.get(r["pair"]) != "equivalent":
                verdict[r["pair"]] = r["qcec"]
    out = []
    for r in saved["rows"]:
        if "pair" in r and verdict[r["pair"]] != "equivalent":
            out.append((r["pair"], r["qubits"], r["pipeline"], r["circuit"], verdict[r["pair"]],
                        saved["pairs"][r["pair"]]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()
    t0 = time.time()
    done_file = os.path.join(CKPT, "random_sim_checks.jsonl")
    done = {}
    if os.path.exists(done_file):
        with open(done_file) as fh:
            for line in fh:
                r = json.loads(line)
                done[(r["part"], r["pair"])] = r
    meta, todo = {}, []
    for part in PARTS:
        for k, q, pipe, circ, qv, data in undecided(part):
            meta[(part, k)] = {"qubits": q, "pipeline": pipe, "circuit": circ, "qcec": qv}
            if (part, k) not in done:
                todo.append((part, k, data, args.timeout))
    todo.sort(key=lambda x: meta[(x[0], x[1])]["qubits"])
    log(f"{len(meta)} outputs QCEC did not decide; {len(done)} already checked, {len(todo)} to run")
    from multiprocessing.pool import ThreadPool   # each check runs in its own process (_timed)
    with ThreadPool(args.workers) as pool, open(done_file, "a") as out:
        for r in pool.imap_unordered(_job, todo):
            out.write(json.dumps(r) + "\n")
            out.flush()
            done[(r["part"], r["pair"])] = r
            if len(done) % 25 == 0 or len(done) == len(meta):
                log(f"  {len(done)}/{len(meta)}: {dict(Counter(x['sim'] for x in done.values()))} "
                    f"({time.time() - t0:.0f}s)")
    rows = [dict(meta[key], **done[key]) for key in sorted(meta)]

    def tally(rs):
        return {"outputs": len(rs), "sim": dict(Counter(r["sim"] for r in rs)),
                "mode": dict(Counter(str(r["mode"]) for r in rs)),
                "control": dict(Counter(r["control"] for r in rs)),
                "sim_seconds_max": max((r["sim_s"] for r in rs), default=None)}
    summary = {"method": "superopt/modcheck.py, 2 probes, modulus 2013265921; memory per state "
                         f"{MEMORY:.0e} bytes; time limit {args.timeout} s per check",
               "all": tally(rows),
               "by_part": {p: tally([r for r in rows if r["part"] == p]) for p in PARTS},
               "by_qubits": {q: tally([r for r in rows if r["qubits"] == q])
                             for q in sorted({r["qubits"] for r in rows})},
               "seconds_this_run": round(time.time() - t0, 1)}
    import csv
    with open(os.path.join(RESULTS, "random_sim_check.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["part", "pair", "circuit", "pipeline", "qubits", "qcec", "sim",
                                            "mode", "sim_s", "control", "control_s"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(RESULTS, "random_sim_check.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    log(f"done: {json.dumps(summary['all'])}")


if __name__ == "__main__":
    main()
