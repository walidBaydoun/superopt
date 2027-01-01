"""The test on the real ibm_kingston: placement on today's calibration, chip-time estimate, submission, results (README Section 16.16).

The circuits are made and fixed by kingston_test.py; its docstring has the plan and the claims. This file needs Python, requirements.txt and an IBM
account saved on this computer (QiskitRuntimeService.save_account). It never reads, prints or stores the API key, and writes no account detail.

NOTHING IS SENT TO THE CHIP unless --submit is given and the question that follows is answered with RUN.

  python experiments/v2/kingston_run.py --part check                 # today's calibration, placement, IBM's rules, chip time. Sends nothing
  python experiments/v2/kingston_run.py --part pilot --submit        # one small job: does IBM accept the dynamic circuits, and is the time estimate right?
  python experiments/v2/kingston_run.py --part run --submit          # the test, two jobs
  python experiments/v2/kingston_run.py --part fetch                 # when the jobs are done: saves the counts and IBM's schedules
  python experiments/v2/kingston_run.py --part summary               # the claims
Rehearsal without an account, on a simulator with the noise of the stored calibration:
  python experiments/v2/kingston_run.py --part rehearse
"""
import argparse
import gzip
import json
import math
import os
import random
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(HERE, "results")
CIRCUITS, INFO = os.path.join(RESULTS, "kingston_test_circuits.qpy.gz"), os.path.join(RESULTS, "kingston_test_circuits.json")
BACKEND, ARMS, T_FF = "ibm_kingston", ("o3", "ours"), 600e-9
SHOTS, PASSES = 2000, 2                     # shots per run; every compiled circuit runs once in each pass
PILOT_SHOTS, REHEARSAL_SHOTS = 100, 500
MOST_SECONDS = 300                          # no job plan above this much chip time is submitted (the free plan has 600 s in 28 days)
WIDEST = 40_000                             # partial placements kept while searching


# ---------- circuits ----------

def _index(circ, bits):
    return [circ.find_bit(b).index for b in bits]


def walk(circ, qubits=None):
    """(gate name, physical qubits) of every operation, also inside conditional blocks."""
    qubits = list(range(circ.num_qubits)) if qubits is None else qubits
    for i in circ.data:
        qs = [qubits[k] for k in _index(circ, i.qubits)]
        if i.operation.name == "if_else":
            for b in i.operation.blocks:
                if b is not None:
                    yield from walk(b, qs)
        elif i.operation.name not in ("barrier", "delay", "store"):
            yield i.operation.name, tuple(qs)


def not_allowed(circ):
    """What IBM's documented rules for dynamic circuits, or our stricter reading of them, forbid in circ; [] if nothing. Our reading: a condition is
    one bit compared with a value. The documentation does not say whether conditions on an XOR of bits, or copies of bits, are accepted."""
    from qiskit.circuit import Clbit
    found = set()
    if sum(r.size for r in circ.cregs) != circ.num_clbits:
        found.add("a bit outside the registers")
    for i in circ.data:
        name = i.operation.name
        if name == "store":
            found.add("a copy of a bit")
        if name in ("for_loop", "while_loop", "switch_case", "box"):
            found.add(name)
        if name == "if_else":
            cond = i.operation.condition
            if not (isinstance(cond, tuple) and isinstance(cond[0], Clbit)):
                found.add("a condition that is not one bit")
            for b in i.operation.blocks:
                for j in (b.data if b is not None else ()):
                    if j.operation.name in ("measure", "reset", "if_else", "store"):
                        found.add(f"{j.operation.name} inside an if")
    return sorted(found)


def timeline(circ, target, t_ff=T_FF, log=None):
    """(end of the circuit, {qubit: [first start, last end, time in operations]}) in seconds. The schedule of benchmarks/hardware.duration (as
    soon as possible, T_FF after a condition's bit is measured), with the durations of `target`. log: a list that gets (start, end) of every operation."""
    from qiskit.circuit.classical import expr
    from qiskit.circuit.controlflow import condition_resources
    qt, bt, use = {}, {}, {}

    def go(cc, qs, cs, floor):
        for i in cc.data:
            name = i.operation.name
            if name == "barrier":
                raise ValueError("a barrier: finished circuits have none")
            if name == "store":                                  # a copy of a bit, or of an expression of bits: known when they are
                to, of = ([cs[k] for k in _index(cc, condition_resources(x).clbits)] for x in (i.operation.lvalue, expr.lift(i.operation.rvalue)))
                bt.update(dict.fromkeys(to, max([floor] + [bt.get(x, 0.0) for x in of])))
                continue
            q, c = [qs[k] for k in _index(cc, i.qubits)], [cs[k] for k in _index(cc, i.clbits)]
            start = max([qt.get(x, 0.0) for x in q] + [floor])
            if name == "if_else":
                read = condition_resources(i.operation.condition).clbits
                start = max([start] + [bt.get(x, 0.0) + t_ff for x in {*(cs[k] for k in _index(cc, read)), *c}])
                ends, before = dict.fromkeys(q, start), {x: qt.get(x, 0.0) for x in q}
                for b in i.operation.blocks:
                    if b is not None:
                        qt.update(dict.fromkeys(q, start))
                        go(b, q, c, start)
                        ends = {x: max(ends[x], qt[x]) for x in q}
                qt.update(before)
                end = max(ends.values())
            else:
                if name == "measure":
                    start = max(start, bt.get(c[0], 0.0))
                if name == "delay":                              # only in the circuits of kingston_wait.py
                    span = i.operation.duration * target.dt
                else:
                    p = target[name].get(tuple(q)) or target[name].get(tuple(q[::-1]))
                    span = 0.0 if name == "rz" else p.duration
                end = start + span
                if name == "measure":
                    bt[c[0]] = end
                if span and name != "delay":
                    for x in q:
                        use.setdefault(x, [start, end, 0.0])[2] += span
            if cc is circ and log is not None:
                log.append((start, end))
            for x in q:
                qt[x] = end
                if x in use:
                    use[x][1] = max(use[x][1], end)
    go(circ, list(range(circ.num_qubits)), list(range(circ.num_clbits)), 0.0)
    return max([*qt.values(), *bt.values(), 0.0]), use


# ---------- placement ----------

class Chip:
    """What today's calibration says: errors of the gates and measurements, and T1, T2."""

    def __init__(self, backend):
        self.backend, self.target = backend, backend.target
        n = self.target.num_qubits
        lost = lambda e: -math.log(max(1e-9, 1 - e)) if e is not None and e < 1 else math.inf          # noqa: E731
        self.one = np.array([lost(self.target["sx"][(q,)].error) if (q,) in self.target["sx"] and self.target["sx"][(q,)] else math.inf for q in range(n)])
        self.read = np.array([lost(self.target["measure"][(q,)].error) if (q,) in self.target["measure"] and self.target["measure"][(q,)] else math.inf for q in range(n)])
        self.two = np.full((n, n), math.inf)
        for (a, b), p in self.target["cz"].items():
            if p is not None:
                self.two[a, b] = self.two[b, a] = min(self.two[a, b], lost(p.error))
        props = [backend.qubit_properties(q) for q in range(n)]
        t1 = [getattr(p, "t1", None) or 0 for p in props]
        t2 = [getattr(p, "t2", None) or 0 for p in props]
        middle = [float(np.median([t for t in ts if t])) for ts in (t1, t2)]
        self.t1 = np.array([t or middle[0] for t in t1])
        self.t2 = np.array([t or middle[1] for t in t2])
        self.near = [np.flatnonzero(np.isfinite(self.two[q])) for q in range(n)]

    def wait_loss(self, q, t):
        """Average infidelity of a qubit that waits t seconds, as a loss."""
        return -np.log(np.maximum(1e-9, 0.5 + np.exp(-t / self.t2[q]) / 3 + np.exp(-t / self.t1[q]) / 6))

    def expected(self, circ):
        """Rough chance that nothing goes wrong: errors of all operations and of the waiting, taken as independent."""
        loss = 0.0
        for name, q in walk(circ):
            loss += self.two[q] if name == "cz" else self.read[q[0]] if name in ("measure", "reset") else self.one[q[0]] if name in ("sx", "x") else 0.0
        for q, (a, b, busy) in timeline(circ, self.target)[1].items():
            loss += self.wait_loss(q, max(0.0, b - a - busy))
        return math.exp(-loss)


def place(circ, chip):
    """The same circuit on the qubits of the chip where `expected` is highest. Both compilers' circuits go through this, so neither gains from a lucky
    or a stale choice of qubits. Every way to lay the circuit's couplings on the chip is tried (the WIDEST best partial ones, if there are more);
    the 50 best by gate, readout and waiting errors are scored in full. The circuit itself, its gates and its order, stays as it is."""
    pairs, ones, reads = {}, {}, {}
    for name, q in walk(circ):
        if name == "cz":
            pairs[frozenset(q)] = pairs.get(frozenset(q), 0) + 1
        elif name in ("measure", "reset"):
            reads[q[0]] = reads.get(q[0], 0) + 1
        elif name in ("sx", "x"):
            ones[q[0]] = ones.get(q[0], 0) + 1
    use = timeline(circ, chip.target)[1]
    todo = {q for p in pairs for q in p} | set(ones) | set(reads)
    order, wait = [], {q: max(0.0, use[q][1] - use[q][0] - use[q][2]) if q in use else 0.0 for q in todo}
    links = {q: {r for p in pairs if q in p for r in p if r != q} for q in todo}
    while len(order) < len(todo):                               # neighbours of what is placed first
        order.append(max(todo - set(order), key=lambda q: (len(links[q] & set(order)), len(links[q]), -q)))
    n = chip.target.num_qubits
    everywhere = np.arange(n)
    own = {q: chip.wait_loss(everywhere, wait[q]) + (ones[q] * chip.one if q in ones else 0) + (reads[q] * chip.read if q in reads else 0) for q in todo}
    rows, cost = np.zeros((1, 0), int), np.zeros(1)
    for k, q in enumerate(order):
        placed = [order.index(r) for r in links[q] if r in order[:k]]
        total = cost[:, None] + own[q][None, :]
        for j in placed:
            total = total + pairs[frozenset((q, order[j]))] * chip.two[rows[:, j]]
        for j in range(k):
            total[np.arange(len(rows)), rows[:, j]] = math.inf
        at, new = np.nonzero(np.isfinite(total))
        cost = total[at, new]
        rows = np.column_stack([rows[at], new])
        if len(rows) > WIDEST:
            best = np.argpartition(cost, WIDEST)[:WIDEST]
            rows, cost = rows[best], cost[best]
    if not len(rows):
        raise RuntimeError("the circuit does not fit on the chip's working qubits")
    found = []
    for r in np.argsort(cost, kind="stable")[:50]:
        moved = relabel(circ, dict(zip(order, map(int, rows[r]))), chip.target)
        found.append((chip.expected(moved), moved))
    return max(found, key=lambda f: f[0])[1]


def relabel(circ, where, target):
    from qiskit import QuantumCircuit
    out = QuantumCircuit(target.num_qubits, name=circ.name, global_phase=circ.global_phase)
    for r in circ.cregs:
        out.add_register(r)
    for i in circ.data:
        if i.operation.name in ("barrier", "delay"):
            continue
        old = _index(circ, i.qubits)
        if not all(q in where for q in old):                    # a qubit with virtual rotations only
            continue
        qs = [where[q] for q in old]
        if i.operation.name == "cz" and tuple(qs) not in target["cz"]:
            qs.reverse()                                         # a CZ is symmetric
        out.append(i.operation, qs, i.clbits)                    # the bits themselves: their numbers can differ in the new circuit
    return out


# ---------- plan of a run ----------

def stored():
    """({(key, arm, seed): compiled circuit}, {key: description})"""
    from qiskit import qpy
    with open(INFO) as fh:
        info = json.load(fh)
    with gzip.open(CIRCUITS, "rb") as fh:
        circs = qpy.load(fh)
    return dict(zip([tuple(k) for k in info["order"]], circs)), {c["key"]: c for c in info["circuits"]}


def plan(backend, part):
    """[(job name, shots, [(key, arm, seed, pass, circuit)])], each circuit on today's best qubits. The runs of the two compilers for the same circuit
    and seed are next to each other, and the second pass has them the other way round (A B ... B A), so a slow drift of the chip hits both alike."""
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit
    circs, info = stored()
    chip, t = Chip(backend), time.time()
    if part == "pilot":
        circs = {k: c for k, c in circs.items() if info[k[0]]["dynamic"] and k[2] == 0}
    ready = {k: place(c, chip) for k, c in circs.items()}
    for k, c in ready.items():
        wrong = not_allowed(c) or is_isa_circuit(c, backend.target)
        if wrong:
            raise RuntimeError(f"{k}: {wrong}")
    print(f"placed {len(ready)} circuits in {time.time() - t:.0f} s")
    jobs = []
    for name, dynamic in (("ordinary", False), ("dynamic", True)):
        pairs = sorted({(k, s) for k, _, s in ready if info[k]["dynamic"] == dynamic})
        random.Random(0).shuffle(pairs)
        runs = [(k, a, s, p, ready[k, a, s]) for p in range(1 if part == "pilot" else PASSES) for k, s in pairs for a in (ARMS if p % 2 == 0 else ARMS[::-1])]
        if runs:
            jobs.append((name, PILOT_SHOTS if part == "pilot" else SHOTS, runs))
    return jobs, chip


def seconds(backend, jobs):
    """IBM's formula, for each job: 2 s + shots x (delay between shots + length of the circuit), and at least 2 s + 0.35 ms for every shot."""
    delay = getattr(backend, "default_rep_delay", None) or 250e-6
    return [2 + shots * sum(max(350e-6, delay + timeline(r[4], backend.target)[0]) for r in runs) for _, shots, runs in jobs]


def show(jobs, chip):
    rows = {}
    for _, _, runs in jobs:
        for k, a, s, p, c in runs:
            if p == 0:
                rows.setdefault(k, {}).setdefault(a, []).append((timeline(c, chip.target)[0] * 1e6, sum(n == "cz" for n, _ in walk(c)), chip.expected(c), len({q for _, qs in walk(c) for q in qs})))
    print(f"\n{'circuit':38} {'qubits O3/ours':>15} {'time O3/ours (us)':>18} {'CZ gates O3/ours':>17} {'rough chance of no error O3/ours':>33}")
    for k, r in rows.items():
        t, z, e, n = ([np.mean([x[j] for x in r[a]]) for a in ARMS] for j in range(4))
        print(f"{k:38} {n[0]:8.1f} / {n[1]:4.1f} {t[0]:9.2f} / {t[1]:6.2f} {z[0]:8.1f} / {z[1]:6.1f} {e[0]:17.2f} / {e[1]:.2f}")


def options(sampler, cap, tag, timing=True, decoupling=False):
    """No error suppression or mitigation of any kind: the raw answers are compared. decoupling: except dynamical decoupling with IBM's default sequence."""
    o = sampler.options
    o.dynamical_decoupling.enable = decoupling
    o.twirling.enable_gates = o.twirling.enable_measure = False
    o.max_execution_time = cap
    o.environment.job_tags = [tag]
    if timing:
        o.experimental = {"execution": {"scheduler_timing": True}}


def files(name):
    folder = os.path.join(ROOT, "experiments", "checkpoints", "v2", "kingston")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, name)


def connect():
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()
    return service, service.backend(BACKEND)


def left(service):
    """Chip seconds left in the plan's window, or None if IBM does not say."""
    try:
        return service.usage().get("usage_remaining_seconds")
    except Exception as e:
        print("IBM did not say how much chip time is left:", type(e).__name__)
        return None


def check_or_submit(part, submit):
    service, backend = connect()
    jobs, chip = plan(backend, "pilot" if part == "pilot" else "run")
    show(jobs, chip)
    send(service, backend, chip, part, jobs, part != "check" and submit)


def send(service, backend, chip, part, jobs, submit, most=MOST_SECONDS, decoupled=()):
    """Prints what the jobs cost, and with `submit` sends them after a question. decoupled: names of the jobs with dynamical decoupling."""
    from qiskit import qpy
    from qiskit_ibm_runtime import SamplerV2
    est, have = seconds(backend, jobs), left(service)
    calibrated = str(getattr(backend.properties(), "last_update_date", None))
    print(f"\ncalibration of {calibrated}, {backend.status().pending_jobs} jobs waiting on the chip")
    for (name, shots, runs), s in zip(jobs, est):
        print(f"job {name}: {len(runs)} runs of {shots} shots, about {s:.0f} s of chip time")
    print(f"total: about {sum(est):.0f} s; left in your plan: {'unknown' if have is None else f'{have:.0f} s'}")
    if not submit:
        print("\nNothing was sent to the chip.")
        return
    caps = [int(math.ceil(1.5 * s + 10)) for s in est]               # IBM stops a job that goes over
    if sum(caps) > most or have is not None and sum(caps) > have:
        raise SystemExit(f"Not sent: the jobs could take up to {sum(caps)} s, more than allowed here ({most} s) or left in the plan.")
    if input(f"\nThis uses about {sum(est):.0f} s, at most {sum(caps)} s, of your chip time and cannot be undone. Type RUN to send it: ").strip() != "RUN":
        print("Nothing was sent to the chip.")
        return
    stamp = time.strftime("%Y%m%d_%H%M%S")
    sent = {"part": part, "backend": BACKEND, "calibration": calibrated, "sent": stamp, "jobs": []}
    for (name, shots, runs), s, cap in zip(jobs, est, caps):
        with gzip.open(files(f"{part}_{stamp}_{name}.qpy.gz"), "wb") as fh:
            qpy.dump([r[4] for r in runs], fh)
        sampler = SamplerV2(mode=backend)
        options(sampler, cap, f"superopt_{part}", decoupling=name in decoupled)
        job = sampler.run([(r[4],) for r in runs], shots=shots)
        sent["jobs"].append({"name": name, "id": job.job_id(), "shots": shots, "estimate_s": round(s, 1), "runs": [list(r[:4]) for r in runs],
                             "model_us": [round(timeline(r[4], chip.target)[0] * 1e6, 4) for r in runs], "chance": [round(chip.expected(r[4]), 4) for r in runs]})
        with open(files(f"{part}_{stamp}.json"), "w") as fh:         # after every job, so that no job is lost
            json.dump(sent, fh, indent=1)
        print(f"sent {name}: {job.job_id()}")
    print("Queueing can take hours. Then: --part fetch")


# ---------- results ----------

def schedule_us(text, dt):
    """Length in microseconds of the program in IBM's own schedule: from the end of the preparation of the qubits (INIT_) to the start of the end of
    the shot (FINI_), which IBM adds to every circuit. The wait after a readout counts, as it does in the calibration's measurement time."""
    before, after = [], []
    for line in text.strip().splitlines():
        part = [x.strip() for x in line.split(",")]
        if len(part) < 6 or part[1].startswith("barrier"):
            continue
        t, d = int(part[-3]), int(part[-2])
        if part[1].startswith("INIT_"):
            before.append(t + d)
        elif part[1].startswith("FINI_"):
            after.append(t)
    return (min(after) - max(before)) * dt * 1e6 if before and after else None


def collected(runs, result, dt):
    rows = []
    for (key, arm, seed, p, *_), one in zip(runs, result):
        row = {"key": key, "arm": arm, "seed": seed, "pass": p, "counts": one.data.out.get_counts() if hasattr(one.data, "out") else None}
        got = one.metadata.get("compilation", {}).get("scheduler_timing")
        if got:
            row["ibm_us"] = schedule_us(got["timing"], dt)
            row["ibm_duration_dt"], row["timing"] = got.get("circuit_duration"), got["timing"]
        rows.append(row)
    return rows


def fetch(kinds="run|pilot"):
    service, backend = connect()
    folder = os.path.dirname(files(""))
    for name in sorted(f for f in os.listdir(folder) if re.fullmatch(rf"({kinds})_\d+_\d+\.json", f)):
        out = files(name.replace(".json", "_results.json.gz"))
        if os.path.exists(out):
            continue
        with open(files(name)) as fh:
            sent = json.load(fh)
        rows, waiting = [], []
        for j in sent["jobs"]:
            job = service.job(j["id"])
            if str(job.status()) in ("ERROR", "CANCELLED"):
                print(f"{name} {j['name']}: no results, {job.status()}: {job.error_message() or ''}")
                continue
            if str(job.status()) != "DONE":
                waiting.append(f"{j['name']} is {job.status()}: {job.error_message() or ''}")
                continue
            used = job.usage()
            print(f"{name} {j['name']}: estimated {j['estimate_s']} s, IBM counted {used} s")
            new = collected(j["runs"], job.result(), backend.dt)
            rows += [{**r, "job": j["name"], "model_us": m, "chance": c} for r, m, c in zip(new, j["model_us"], j["chance"])]
        if waiting:
            print(name, "is not complete yet:", *waiting, sep="\n  ")
            continue
        with gzip.open(out, "wt") as fh:
            json.dump({k: v for k, v in sent.items() if k != "jobs"} | {"rows": rows}, fh)
        print("saved", out)


def fidelity(counts, ideal, bits):
    """Hellinger fidelity to the exact answer, rescaled so that a uniformly random answer gives 0 and the exact one 1."""
    total = sum(counts.values())
    f = sum(math.sqrt(p * counts.get(k, 0) / total) for k, p in ideal.items()) ** 2
    u = sum(math.sqrt(p / 2 ** bits) for p in ideal.values()) ** 2
    return (f - u) / (1 - u)


def interval(x, draws=20_000):
    rng = np.random.default_rng(0)
    means = np.asarray(x)[rng.integers(0, len(x), (draws, len(x)))].mean(1)
    return [round(float(v), 4) for v in np.quantile(means, (0.025, 0.975))]


def summary(rows):
    """The numbers for the claims in kingston_test.py's docstring."""
    info = {c["key"]: c for c in json.load(open(INFO))["circuits"]}
    per, both = {}, {}
    for r in rows:                                                   # the two passes of a compiled circuit are one sample
        both.setdefault((r["key"], r["arm"], r["seed"]), []).append(r)
    for (key, arm, _), parts in both.items():
        counts = {}
        for r in parts:
            for k, v in r["counts"].items():
                counts[k] = counts.get(k, 0) + v
        c = info[key]
        per.setdefault(key, {}).setdefault(arm, []).append({**parts[0], "f": fidelity(counts, c["answer"], c["answer_bits"])})
    table = []
    for k, arms in per.items():
        mean = lambda a, x: float(np.mean([r[x] for r in arms[a]])) if all(r.get(x) is not None for r in arms[a]) else None          # noqa: E731
        by_seed = [np.mean([r["f"] for r in arms["ours"] if r["seed"] == s]) - np.mean([r["f"] for r in arms["o3"] if r["seed"] == s]) for s in sorted({r["seed"] for r in arms["ours"]})]
        table.append({"key": k, "dynamic": info[k]["dynamic"], "cz": info[k]["cz"], **{f"{x}_{a}": mean(a, x) for x in ("f", "model_us", "ibm_us", "chance") for a in ARMS},
                      "gain": float(np.mean(by_seed)), "gain_by_seed": [round(float(g), 4) for g in by_seed]})
    gains = [t["gain"] for t in table]
    res = {"accuracy": {"mean_gain": round(float(np.mean(gains)), 4), "ci95": interval(gains), "ours_better": sum(g > 0 for g in gains), "circuits": len(gains)}}
    for name, some in (("more_cz", [t for t in table if t["cz"]["ours"] > t["cz"]["o3"]]), ("dynamic", [t for t in table if t["dynamic"]])):
        res["accuracy"][name] = {"circuits": len(some), "mean_gain": round(float(np.mean([t["gain"] for t in some])), 4), "ours_better": sum(t["gain"] > 0 for t in some)} if some else None
    timed = [t for t in table if t["ibm_us_o3"] and t["ibm_us_ours"]]
    if timed:
        off = [abs(math.log((t["ibm_us_ours"] / t["ibm_us_o3"]) / (t["model_us_ours"] / t["model_us_o3"]))) for t in timed]
        res["time"] = {"circuits": len(timed), "ours_shorter_on_ibm": sum(t["ibm_us_ours"] < t["ibm_us_o3"] for t in timed), "typical_ratio_error": round(float(np.median(off)), 4)}
    res["verdict"] = {"1_time": len(timed) == len(table) == res["time"]["ours_shorter_on_ibm"] and res["time"]["typical_ratio_error"] <= 0.1 if timed else None,
                      "2_accuracy": res["accuracy"]["ci95"][0] > 0 and 2 * res["accuracy"]["ours_better"] > len(gains)}
    res["circuits"] = table
    print(f"{'circuit':38} {'answer quality O3 -> ours':>26} {'gain by seed':>28} {'model us':>15} {'IBM us':>15}")
    for t in table:
        pair = lambda x: f"{t[x + '_o3']:.2f}/{t[x + '_ours']:.2f}" if t[x + "_o3"] else "-"          # noqa: E731
        print(f"{t['key']:38} {t['f_o3']:17.3f} -> {t['f_ours']:.3f} {str(t['gain_by_seed']):>28} {pair('model_us'):>15} {pair('ibm_us'):>15}")
    print(json.dumps({k: v for k, v in res.items() if k != "circuits"}, indent=1))
    return res


def noisy(circ, chip):
    """(circ on its own qubits only, with T1 and T2 decay wherever a qubit waits on the model's schedule, noise model of its gates and readouts)."""
    import hardware as hw
    from qiskit import QuantumCircuit
    from qiskit_aer.noise import thermal_relaxation_error
    log, free = [], {}
    timeline(circ, chip.target, log=log)
    used = sorted({q for _, qs in walk(circ) for q in qs})
    out = QuantumCircuit(len(used))
    for r in circ.cregs:
        out.add_register(r)
    for i, (start, end) in zip(circ.data, log):
        old = _index(circ, i.qubits)
        if not set(old) <= set(used) or i.operation.name == "delay":
            continue
        for q in old:
            if q in free and start - free[q] > 1e-12:
                out.append(thermal_relaxation_error(chip.t1[q], min(chip.t2[q], 2 * chip.t1[q]), start - free[q]), [used.index(q)])
            if end > start or q in free:                     # a qubit in |0> does not decay before its first gate
                free[q] = end
        out.append(i.operation, [used.index(q) for q in old], i.clbits)
    return out, hw.noise_model(used)


def rehearse(workers):
    """Everything but the account: plan, placement, rules, estimate and the real Sampler call, on a simulator with the stored calibration's noise."""
    from concurrent.futures import ProcessPoolExecutor
    sys.path[:0] = [ROOT]
    from superopt.kingston import BACKEND as fake
    jobs, chip = plan(fake, "run")
    show(jobs, chip)
    print("\nestimates of chip time:", [round(s) for s in seconds(fake, jobs)], "s")
    parts = [(REHEARSAL_SHOTS, runs[i::4 * workers]) for _, _, runs in jobs for i in range(4 * workers)]
    with ProcessPoolExecutor(workers) as pool:
        rows = [{**r, "model_us": timeline(c, chip.target)[0] * 1e6, "chance": chip.expected(c)}
                for part, got in zip(parts, pool.map(_simulated, parts)) for r, (*_, c) in zip(got, part[1])]
    print("\nTHIS IS A SIMULATION, NOT A RESULT")
    return summary(rows)


def _simulated(part):
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime import SamplerV2
    sys.path[:0] = [ROOT, os.path.join(ROOT, "benchmarks")]
    from superopt.kingston import BACKEND as fake
    (shots, runs), rows, chip = part, [], Chip(fake)
    for run in runs:
        circ, noise = noisy(run[4], chip)
        sampler = SamplerV2(mode=AerSimulator(noise_model=noise, max_parallel_threads=1, method="statevector", precision="single"))
        options(sampler, MOST_SECONDS, "superopt_rehearsal", timing=False)
        rows += collected([run], sampler.run([(circ,)], shots=shots).result(), None)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["check", "pilot", "run", "fetch", "summary", "rehearse"])
    ap.add_argument("--submit", action="store_true", help="really send the jobs, after a question")
    ap.add_argument("--workers", type=int, default=4, help="processes of the rehearsal")
    a = ap.parse_args()
    if a.part in ("check", "pilot", "run"):
        check_or_submit(a.part, a.submit)
    elif a.part == "fetch":
        fetch()
    elif a.part == "rehearse":
        res = rehearse(a.workers)
        with open(os.path.join(RESULTS, "kingston_test_rehearsal.json"), "w") as fh:
            json.dump({"note": "a simulation with the stored calibration's noise, not a hardware result", **res}, fh, indent=1)
            fh.write("\n")
    else:
        found = sorted(f for f in os.listdir(os.path.dirname(files(""))) if re.fullmatch(r"run_\d+_\d+_results\.json\.gz", f))
        if not found:
            raise SystemExit("No results yet: --part fetch first")
        for name in found:                                          # each day's run on its own
            print("\n" + name)
            with gzip.open(files(name), "rt") as fh:
                res = summary(json.load(fh)["rows"])
            with open(files(name.replace("_results.json.gz", "_summary.json")), "w") as fh:
                json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
