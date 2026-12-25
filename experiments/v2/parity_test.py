"""The rewrites by parities (superopt/parity.py) on new circuits, against the version before them and against quspect (README Section 16.14).

quspect was the better tool on small reversible circuits (Sections 16.8 and 16.9). The parity rewrites were built and tuned on circuits of
the earlier tests (the suite of Section 12 and those circuits that quspect had won). The claims, the verdict rule and the list of circuits are committed
before anything runs on them, and superopt/ is not changed after that.

ARMS        old        time_search.search_times at commit OLD, the version of all tests before
            more       `old` with one seed after the other until it has used the processor time that `new` took on the circuit, the fastest result
                       kept: to tell a better method from a longer search. Its last run is finished, so it gets a little more time than `new`
            new        time_search.search_times of this commit
            quspect    quspect 0.6.4, its level 3, the faster of two inputs, as in Sections 16.8 and 16.9
CLAIMS      1. The circuits of `new` are shorter than those of `old` on average.
            2. The circuits of `new` are shorter than those of `more` on average (seed 0).
            3. The circuits of `new` are shorter than quspect's on average.
MEASURE     As in the tests before: x = mean over the seeds of ln(new / other) on Kingston's model, R = exp of the mean over circuits, a 95% interval from
            20,000 resamples of whole families within each group; a circuit is won by more than 0.05%.
VERDICT     A claim holds if the whole interval of R is below 1 and more circuits are won than lost. Otherwise it does not hold.
            Claims 1 to 3 are about the groups revlib, library and new together. Each group is shown as well, whatever it says.
            Compile time has no claim: `new` does more work than `old`. Processor time is measured in all runs (one thread each), waiting time for
            TIMED circuits one at a time on an idle machine with 4 cores.
CIRCUITS    revlib    RevLib's circuits in github.com/iic-jku/ibm_qx_mapping that the blind test did not take, the first REVLIB of them in hash order:
                      quspect's strongest field
            library   the families of the wide-circuit test that come from Qiskit's library (wide_test.builders), one circuit each at other widths
            new       further families of Qiskit's library (`more`), two circuits each
            dynamic   circuits with measurement and feed-forward (conditionals_export.py) at new sizes, for information: quspect cannot read them
            Left out: over MAX_OPS operations or under 4 two-qubit gates as O3's Clifford+T circuit, over 156 qubits, circuits of earlier tests.
            LIMITS, known before the run: many RevLib circuits have relatives (the same function, built otherwise) among those that the rewrites were
            tuned on, and the library families were in earlier tests. The families of `new` and `dynamic` were used at other widths in a test of
            a change that was dropped; the results of `old` on those were seen.

  python experiments/v2/parity_test.py --part select --revlib DIR         # DIR: a clone of ibm_qx_mapping
  python experiments/v2/parity_test.py --part unpack                      # the committed inputs
  python experiments/v2/parity_test.py --part run --old DIR               # DIR: a checkout of OLD with the same checkpoints folder
  python experiments/v2/parity_test.py --part time --old DIR              # after `run`, on an idle machine
  python experiments/v2/parity_test.py --part verify                      # simulates seed 0's outputs of `new`
  python experiments/v2/parity_test.py --part summary
  python experiments/v2/parity_test.py --part both                        # added after the results: `new` against the shorter of `old` and quspect
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tarfile
import threading
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
OLD, SEEDS, TIMED = "1d2ee96", (0, 1, 2), 30
REVLIB, MAX_OPS, WIDTHS = 40, 2000, (6, 10, 18, 34, 48, 60, 90)
PER_FAMILY = {"revlib": 99, "library": 1, "new": 2, "dynamic": 2}
DYNAMIC = {"pauli_gadget": ((6, 3, 4), (8, 4, 3)), "ghz_fusion": ((2, 7), (4, 4)), "logical_teleport": ((3,), (5,)),
           "measured_uncompute": ((3, 6), (6, 2)), "random_blocks": ((6, 3), (10, 2))}
GROUPS = ("revlib", "library", "new")


def files():
    import final_compare  # noqa: F401  first: sets the paths
    import physical_search as P
    return {k: os.path.join(P.RESULTS, "parity_test_" + v) for k, v in {"list": "circuits.json", "inputs": "inputs.tgz", "rows": "rows.jsonl.gz", "verify": "verify.json"}.items()} | {
        "out": os.path.join(P.RESULTS, "parity_test.json"), "raw": os.path.join(P.CKPT, "parity_test.jsonl"),
        "orig": os.path.join(P.CKPT, "parity", "orig"), "outputs": os.path.join(P.CKPT, "parity", "out")}


# ---------- circuits ----------

def more():
    """{family: f(size, seed) -> circuit}: families of Qiskit's library that no test before 25 December 2026 had."""
    import numpy as np
    import qiskit.circuit.library as L
    import qiskit.synthesis as Y
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import random_clifford
    from wide_test import _bound
    rng = np.random.default_rng

    def grover(n, s):
        oracle = QuantumCircuit(n)
        zeros = [q for q in range(n) if rng(s).integers(0, 2, n)[q]]
        oracle.x(zeros)
        oracle.append(L.ZGate().control(n - 1), range(n))
        oracle.x(zeros)
        out = QuantumCircuit(n)
        out.h(range(n))
        return out.compose(L.grover_operator(oracle))

    def state(n, s):
        if n > 10:
            raise ValueError("a random state on that many qubits")
        v = rng(s).normal(size=(2, 2 ** n))
        v = v[0] + 1j * v[1]
        out = QuantumCircuit(n)
        out.append(L.StatePreparation(v / np.linalg.norm(v)), range(n))
        return out

    def dicke(n, s):
        """A W state from controlled rotations, then a layer of random exchanges."""
        out, g = QuantumCircuit(n), rng(s)
        out.x(0)
        for i in range(n - 1):
            out.cry(2 * math.acos(math.sqrt(1 / (n - i))), i, i + 1)
            out.cx(i + 1, i)
        for a, b in g.permutation(n)[:n // 2 * 2].reshape(-1, 2):
            out.append(L.XXPlusYYGate(float(g.uniform(0.2, 3))), [int(a), int(b)])
        return out

    def walk(n, s):
        """Three steps of a quantum walk on a cycle, the coin on the first qubit."""
        out = QuantumCircuit(n)
        for _ in range(3):
            out.ry(float(rng(s).uniform(0.3, 2)), 0)
            for k in range(n - 1, 0, -1):
                out.mcx(list(range(k)), k)
            out.x(0)
        return out
    return {"quantum_volume": lambda n, s: L.quantum_volume(n, min(n, 6), seed=s),
            "real_amplitudes_full": lambda n, s: _bound(L.real_amplitudes(n, entanglement="full", reps=1), s),
            "n_local_sca": lambda n, s: _bound(L.n_local(n, ["ry", "rz"], "cx", entanglement="sca", reps=3), s),
            "random_clifford": lambda n, s: Y.synth_clifford_full(random_clifford(n, seed=s)),
            "clifford_layers": lambda n, s: Y.synth_clifford_depth_lnn(random_clifford(n, seed=s)),
            "adder_qft_d00": lambda n, s: Y.adder_qft_d00(n // 2, "half"),
            "phase_gradient_iqp": lambda n, s: L.iqp((lambda m: (m + m.T).tolist())(np.triu(rng(s).integers(0, 8, (n, n))))),
            "grover_operator": grover, "state_preparation": state, "dicke_exchange": dicke, "cycle_walk": walk}

def digest(name):
    return hashlib.sha256(f"parity/{name}".encode()).hexdigest()


def candidates(revlib):
    """{group: {family: [(name, f() -> circuit)]}}, each family's circuits in hash order."""
    import blind_test as B
    import conditionals_export as X
    import wide_test as W
    from qiskit import qasm2
    seed = lambda name: zlib.crc32(f"parity/{name}".encode())          # noqa: E731

    def built(make, name, w):
        for size in range(2, w + 2):
            try:
                circ = make(size, seed(name))
            except Exception:                                    # too small for this builder
                continue
            if circ.num_qubits >= w:
                return W.compact(circ)
        raise ValueError("no size with that many qubits")
    out, taken = {g: {} for g in PER_FAMILY}, {c["key"] for c in B.circuits(None)}
    for path, family in B.files("revlib", revlib):
        name = "revlib_" + re.sub(r"[^A-Za-z0-9]+", "_", os.path.basename(path)[:-5])
        if "blind_" + name not in taken:
            out["revlib"].setdefault(family, []).append((name, lambda p=os.path.join(revlib, path): W.compact(qasm2.load(p, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS))))
    for group, makers in (("library", {f: make for f, (_, make) in W.builders().items()}), ("new", more())):
        for f, make in makers.items():
            out[group][f] = [(f"{f}_{w}", lambda m=make, n=f"{f}_{w}", w=w: built(m, n, w)) for w in WIDTHS]
    for f, sizes in DYNAMIC.items():
        names = {f + "_" + "_".join(map(str, s)): s for s in sizes}
        out["dynamic"][f] = [(n, lambda f=f, n=n, s=s: getattr(X, f)(*s, random.Random(seed(n)))) for n, s in names.items()]
    for fams in out.values():
        for circs in fams.values():
            circs.sort(key=lambda c: digest(c[0]))
    return out


def select(revlib):
    import final_compare  # noqa: F401  first: sets the paths
    import blind_test as B
    import compare_tools as C
    import conditionals_test as K
    import physical_search as P
    import wide_test as W
    from qiskit import qpy, transpile
    f = files()
    W.P, W.LIST = P, os.path.join(P.RESULTS, "wide_test_circuits.json")
    os.makedirs(P.PRE, exist_ok=True)
    os.makedirs(f["orig"], exist_ok=True)
    seen = W.earlier() + [P.load(os.path.join(P.PRE, c["key"])) for c in W.listed() + K.DYNAMIC + K.D.listed()]
    chosen, left_out = [], []
    for group, fams in candidates(revlib).items():
        order = [(family, circ) for family, circs in fams.items() for circ in circs]
        if group == "revlib":                                    # one queue for all of them
            order.sort(key=lambda c: digest(c[1][0]))
        taken = {}
        for family, (name, make) in order:
            if taken.get(family, 0) == PER_FAMILY[group] or group == "revlib" and sum(taken.values()) == REVLIB:
                continue
            try:
                circ = make()
                if circ.size() > 20 * MAX_OPS:
                    raise ValueError(f"{circ.size()} operations as given")
                pre = B.clifford_t(circ)
                busy = len({q for i in pre.data if i.operation.name not in ("measure", "barrier") for q in i.qubits})
                pairs = sum(len(i.qubits) == 2 and i.operation.name not in ("barrier", "measure") for i in pre.data)
                if pre.size() > MAX_OPS or pairs < 4 or pre.num_qubits > 156:
                    raise ValueError(f"after O3 {busy} qubits used, {pre.size()} operations, {pairs} two-qubit gates")
                if any(pre == other for other in seen):
                    raise ValueError("same circuit as an earlier one")
                if group != "dynamic":
                    with open(os.path.join(f["orig"], f"parity_{name}.qpy"), "wb") as fh:
                        qpy.dump(transpile(circ, basis_gates=C.IN_GATES + ["measure"], optimization_level=0), fh)
            except Exception as e:
                left_out.append([group, family, name, f"{type(e).__name__}: {e}"[:200]])
                print("   left out", *left_out[-1], flush=True)
                continue
            seen.append(pre)
            taken[family] = taken.get(family, 0) + 1
            P.save(pre, os.path.join(P.PRE, "parity_" + name))
            chosen.append({"key": "parity_" + name, "half": group, "family": family, "qubits": busy, "ops": pre.size(), "two_qubit": pairs})
            print(json.dumps(chosen[-1]), flush=True)
    commit = subprocess.run(["git", "-C", revlib, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    with open(f["list"], "w") as fh:
        json.dump({"ibm_qx_mapping": commit, "circuits": chosen, "left_out": left_out}, fh, indent=1)
        fh.write("\n")
    keys = {c["key"] for c in chosen}
    with tarfile.open(f["inputs"], "w:gz") as tar:
        for d in (P.PRE, f["orig"]):
            for name in sorted(os.listdir(d)):
                if name.rsplit(".", 1)[0] in keys:
                    tar.add(os.path.join(d, name), os.path.relpath(os.path.join(d, name), P.CKPT).replace(os.sep, "/"))


def listed():
    with open(files()["list"]) as fh:
        return json.load(fh)["circuits"]


# ---------- runs ----------

def serve(root, version):
    """Compiles what comes in on stdin, [key, seed, arm, threads, processor time for `more`] per line, with the checkout `root`."""
    sys.path[:0] = [root, os.path.join(root, "experiments", "v2"), os.path.join(root, "benchmarks")]
    import any_angle as A
    import compare_tools as C
    import hardware as hw
    import physical_search as P
    import superopt
    import time_search as T
    from qiskit import qpy
    from superopt.time_search import search_times
    assert os.path.realpath(superopt.__file__).startswith(os.path.realpath(root) + os.sep), superopt.__file__
    g, f = P._setup(), files()

    def ours(key, seed):
        circ = P.load(os.path.join(P.PRE, key))
        A._forget()                                              # no result of an earlier circuit is reused
        wall, cpu = time.perf_counter(), time.process_time()
        out, end, rep = search_times(circ, hw.TARGET, seed, g["table"], g["alts"], measure=T._measure)
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
        o3 = next(c["time"] for c in rep["candidates"] if "qiskit" in (c.get("rank"), c.get("mapping")))
        return out, end, {"wall": round(wall, 3), "cpu": round(cpu, 3), "o3": round(o3 * 1e9, 3), "best": {k: v for k, v in rep["best"].items() if k != "time"}, "steps": rep["seconds_by_step"]}

    def longer(key, seed, budget):
        used, runs, best = 0.0, 0, None
        while used < budget:
            out, end, row = ours(key, seed + 1000 * runs)
            used, runs = used + row["cpu"], runs + 1
            if best is None or end < best[1]:
                best = out, end, row
        return *best[:2], {**best[2], "cpu": round(used, 3), "searches": runs}

    def tool(key, seed):
        with open(os.path.join(f["orig"], key + ".qpy"), "rb") as fh:
            circs = {"orig": qpy.load(fh)[0], "pre": P.load(os.path.join(P.PRE, key))}
        found = {}
        for name, circ in circs.items():
            cpu = time.process_time()
            try:
                out, end = C.quspect(circ, seed)[:2]
                found[name] = (end, name, out, time.process_time() - cpu)
            except Exception as e:
                found[name] = (math.inf, name, None, f"{type(e).__name__}: {e}"[:200])
        end, name, out, cpu = min(found.values(), key=lambda x: x[:2])
        if out is None:
            raise RuntimeError(str({n: x[3] for n, x in found.items()}))
        return out, end, {"cpu": round(cpu, 3), "input": name, "failed": {n: x[3] for n, x in found.items() if x[2] is None}}

    def one(key, seed, arm, threads, budget):
        os.environ["SUPEROPT_THREADS"] = str(threads)
        out, end, rest = tool(key, seed) if arm == "quspect" else longer(key, seed, budget) if arm == "more" else ours(key, seed)
        if seed == 0 and arm == "new":
            os.makedirs(f["outputs"], exist_ok=True)
            with open(os.path.join(f["outputs"], key + ".qpy"), "wb") as fh:
                qpy.dump(out, fh)
        return {"key": key, "seed": seed, "arm": arm, "ns": round(end * 1e9, 3), "cz": out.count_ops().get("cz", 0), "legal": C.legal(out), **rest}
    ours("mqt_dj_4", 0)
    print("ready", flush=True)
    for line in sys.stdin:
        key, seed, arm, threads, budget = json.loads(line)
        try:
            row = one(key, seed, arm, threads, budget)
        except Exception as e:
            row = {"key": key, "seed": seed, "arm": arm, "error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(row), flush=True)


class Server:
    def __init__(self, version, old):
        root = old if version == "old" else os.path.dirname(os.path.dirname(HERE))
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        self.process = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--part", "serve", "--old", os.path.abspath(root), "--version", version],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self._line("ready")

    def _line(self, start):
        for line in self.process.stdout:
            if line.startswith(start):
                return line
        raise RuntimeError("a worker ended")

    def ask(self, *job):
        self.process.stdin.write(json.dumps(job) + "\n")
        self.process.stdin.flush()
        return json.loads(self._line("{"))


def run(old, timed, workers):
    """The jobs that are not in the raw file yet. timed: old and new only, one at a time, right after one another."""
    raw, done = files()["raw"], {}
    if os.path.exists(raw):
        with open(raw) as fh:
            done = {(r["key"], r["seed"], r["arm"], r["timed"]): r["cpu"] for r in map(json.loads, fh) if "error" not in r}
    circuits = sorted(listed(), key=lambda c: digest(c["key"]))
    if timed:
        jobs = [(c, 0, ("old", "new")) for c in [c for c in circuits if c["half"] in GROUPS][:TIMED]]
    else:
        jobs = [(c, s, ("old", "new") + (("more",) if s == 0 else ()) + (("quspect",) if c["half"] in GROUPS else ())) for s in SEEDS for c in circuits]
    lock, write = threading.Lock(), open(raw, "a")

    def loop():
        servers = {v: Server(v, old) for v in ("old", "new")}
        while True:
            with lock:
                if not jobs:
                    break
                circ, seed, arms = jobs.pop(0)
            for arm in arms:
                if (circ["key"], seed, arm, timed) not in done:
                    row = {**servers["old" if arm in ("old", "more") else "new"].ask(circ["key"], seed, arm, os.cpu_count() if timed else 1, done.get((circ["key"], seed, "new", False), 0)), "timed": timed}
                    with lock:
                        done[circ["key"], seed, arm, timed] = row.get("cpu", 0)
                        write.write(json.dumps(row) + "\n")
                        write.flush()
        for server in servers.values():
            server.process.stdin.close()
    threads = [threading.Thread(target=loop) for _ in range(1 if timed else workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


# ---------- results ----------

def _verified(key):
    import conditionals_test_verify as CV
    import physical_search as P
    from qiskit import qpy
    with open(os.path.join(files()["outputs"], key + ".qpy"), "rb") as fh:
        out = qpy.load(fh)[0]
    try:
        far, how = CV.compared(P.load(os.path.join(P.PRE, key)), out)
    except Exception as e:                                       # too large for either simulator
        far, how = None, f"{type(e).__name__}: {e}"[:200]
    return {"key": key, "distance": far, "method": how}


def verify():
    """Simulates seed 0's outputs of `new` against the input (conditionals_test_verify.compared), from |0...0> and from a random state."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(_verified, [c["key"] for c in sorted(listed(), key=lambda c: c["qubits"]) if c["qubits"] <= 22]))
    far = [r for r in rows if r["distance"]]
    res = {"outputs": len(rows), "simulated": len(far), "largest": max(max(r["distance"]) for r in far), "not_simulated": [[r["key"], r["method"]] for r in rows if not r["distance"]]}
    with open(files()["verify"], "w") as fh:
        json.dump({**res, "rows": rows}, fh, indent=1)
        fh.write("\n")
    print(json.dumps(res, indent=1))


def summary():
    import statistics as st
    import wide_test as W
    f = files()
    if os.path.exists(f["raw"]):
        rows = {}
        with open(f["raw"]) as fh:
            for r in map(json.loads, fh):
                at = (r["key"], r["seed"], r["arm"], r["timed"])
                if at not in rows or "error" in rows[at]:
                    rows[at] = r
        with open(f["rows"], "wb") as out, gzip.GzipFile("", "wb", fileobj=out, mtime=0) as fh:
            fh.write("".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)).encode())
    with gzip.open(f["rows"], "rt") as fh:
        rows = {(r["key"], r["seed"], r["arm"], r["timed"]): r for r in map(json.loads, fh)}
    info, good = {c["key"]: c for c in listed()}, {k: r for k, r in rows.items() if "error" not in r}

    def against(arm, base, groups):
        per = {}
        for (key, seed, a, timed), r in good.items():
            other = good.get((key, seed, base, False))
            if a == arm and not timed and other and info[key]["half"] in groups:
                per.setdefault(key, []).append(math.log(r["ns"] / other["ns"]))
        out = [{**info[k], "x": st.mean(x)} for k, x in per.items()]
        for r in out:
            r["result"] = "win" if r["x"] < math.log(1 - 5e-4) else "loss" if r["x"] > -math.log(1 - 5e-4) else "tie"
        return {**W.ratio(out), "per_circuit": {r["key"]: round(math.exp(r["x"]), 4) for r in out}}

    def seconds(arm, what, timed):
        got = [(good[k, 0, "old", timed][what], good[k, 0, arm, timed][what]) for k in info if (k, 0, "old", timed) in good and (k, 0, arm, timed) in good]
        return {"circuits": len(got), "old_mean": round(st.mean(a for a, _ in got), 2), f"{arm}_mean": round(st.mean(b for _, b in got), 2),
                "typical_ratio": round(math.exp(st.mean(math.log(b / a) for a, b in got)), 2)} if got else None

    def cut(arm, groups=GROUPS):
        per = {}
        for (key, seed, a, timed), r in good.items():
            if a == arm and not timed and info[key]["half"] in groups and (key, seed, "old", False) in good:
                per.setdefault(key, []).append(1 - r["ns"] / good[key, seed, "old", False]["o3"])
        return round(100 * st.mean(st.mean(x) for x in per.values()), 2)
    res = {"runs": len(good), "errors": [[*k, r["error"]] for k, r in rows.items() if "error" in r], "not_legal": [k for k, r in good.items() if not r["legal"]]}
    for arm, base in (("new", "old"), ("new", "more"), ("new", "quspect"), ("old", "quspect"), ("more", "old")):
        res[f"{arm} / {base}"] = {"all": against(arm, base, GROUPS), **{g: against(arm, base, (g,)) for g in GROUPS + (("dynamic",) if base != "quspect" else ())}}
    res["cut_against_o3"] = {arm: cut(arm) for arm in ("old", "new", "quspect")}
    res["processor_seconds"] = {arm: seconds(arm, "cpu", False) for arm in ("new", "more", "quspect")}
    res["waiting_seconds_4_cores"] = seconds("new", "wall", True)
    good_claim = lambda r: r["ci95"][1] < 1 and r["win"] > r["loss"]          # noqa: E731
    res["verdict"] = {str(i): good_claim(res[f"new / {base}"]["all"]) for i, base in enumerate(("old", "more", "quspect"), 1)}
    with open(f["out"], "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    show = lambda v: {a: b for a, b in v.items() if a != "per_circuit"}          # noqa: E731
    for k, v in res.items():
        print(k, json.dumps({g: show(x) for g, x in v.items()} if " / " in k else v))


def both():
    """Added after the results were seen: `new` holds quspect's two steps inside our search. Is that better than running `old` and quspect and keeping the
    shorter circuit? From the rows of the test, per seed."""
    import statistics as st
    import wide_test as W
    f = files()
    with gzip.open(f["rows"], "rt") as fh:
        rows = {(r["key"], r["seed"], r["arm"]): r for r in map(json.loads, fh) if not r["timed"]}
    circuits, res = [c for c in listed() if c["half"] in GROUPS], {}
    ns = lambda c, s, arm: min(ns(c, s, a) for a in ("old", "quspect")) if arm == "both" else rows[c["key"], s, arm]["ns"]          # noqa: E731
    for name, groups in (("all", GROUPS), *((g, (g,)) for g in GROUPS)):
        part, res[name] = [c for c in circuits if c["half"] in groups], {}
        res[name]["cut_against_o3"] = {arm: round(100 * st.mean(1 - ns(c, s, arm) / rows[c["key"], s, "old"]["o3"] for c in part for s in SEEDS), 2) for arm in ("old", "quspect", "both", "new")}
        for a, b in (("new", "both"), ("both", "old"), ("both", "quspect")):
            out = [{**c, "x": st.mean(math.log(ns(c, s, a) / ns(c, s, b)) for s in SEEDS)} for c in part]
            for r in out:
                r["result"] = "win" if r["x"] < math.log(1 - 5e-4) else "loss" if r["x"] > -math.log(1 - 5e-4) else "tie"
            res[name][f"{a} / {b}"] = W.ratio(out)
            if (name, b) == ("all", "both"):
                per = {r["key"]: round(math.exp(r["x"]), 4) for r in out}
    res["processor_seconds"] = {a: round(st.mean(sum(rows[c["key"], s, x]["cpu"] for x in arms) for c in circuits for s in SEEDS), 2)
                                for a, arms in (("old", ("old",)), ("quspect", ("quspect",)), ("both", ("old", "quspect")), ("new", ("new",)))}
    res["per_circuit"] = per                                     # new / both
    with open(f["out"].replace(".json", "_both.json"), "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps({k: v for k, v in res.items() if k != "per_circuit"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["select", "unpack", "run", "time", "verify", "summary", "both", "serve"])
    ap.add_argument("--revlib")
    ap.add_argument("--old")
    ap.add_argument("--version")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.part == "serve":
        serve(a.old, a.version)
    elif a.part == "select":
        select(a.revlib)
    elif a.part == "unpack":
        import final_compare  # noqa: F401  first: sets the paths
        import physical_search as P
        with tarfile.open(files()["inputs"]) as tar:
            tar.extractall(P.CKPT, filter="data")
    elif a.part in ("run", "time"):
        run(a.old, a.part == "time", a.workers)
    else:
        {"verify": verify, "summary": summary, "both": both}[a.part]()


if __name__ == "__main__":
    main()
