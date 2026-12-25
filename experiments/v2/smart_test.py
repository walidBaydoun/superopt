"""The smart search (superopt/smart_search.py) against the version before it, on new circuits (README Section 16.14).

The smart search was designed and tuned on the 180 circuits of Section 12 only. The claims, the verdict rule and the list of circuits
are committed before anything runs on them, and superopt/ is not changed after that.

VERSIONS    old        time_search.search_times at commit OLD, as in all tests before
            fast       smart_search.search_smart as it is
            thorough   the same with THOROUGH: more work for the race, two routings finished
CLAIMS      1. Compile time: on a machine with 4 cores, `fast` needs at most a fifth of the old version's waiting time, summed over the circuits.
            2. Circuit time: the circuits of `fast` are at most 2% longer than the old version's on average.
            3. Circuit time: the circuits of `thorough` are shorter than the old version's on average, and it needs less compile time.
MEASURE     Circuit time: as in the tests before, x = mean over the seeds of ln(new / old) on Kingston's model, R = exp of the mean over circuits, a 95%
            interval from 20,000 resamples of whole families within each group; a circuit is won by more than 0.05%.
            Compile time: seed 0, one circuit at a time, the versions right after one another on the same idle machine, each in a process that has already
            compiled another circuit. Waiting time and processor time are both reported, in total and for a typical circuit (geometric mean of
            the ratios). The old version uses one core whatever the machine has; `fast` and `thorough` use all of them for the routing.
VERDICT     1 holds if total old / total fast is 5 or more. 2 holds if the whole interval of R is below 1.02. 3 holds if the whole interval of R is below 1
            and more circuits are won than lost and both total times are lower. Otherwise the claim does not hold.
            Whatever the verdicts are, typical waiting time and processor time are reported next to them.
CIRCUITS    library   the families of the wide-circuit test that come from Qiskit's library (wide_test.builders), at other widths and random numbers
            new       further families of Qiskit's library that no test had (`more`)
            dynamic   the five families of conditionals_export.py that were written for the test before, at new sizes
            PER_FAMILY circuits of every family, in the order of a hash over the sizes. Left out: over MAX_OPS operations or under 4 two-qubit gates
            as O3's Clifford+T circuit, over 156 qubits, and circuits of earlier tests. For the dynamic group the gates option is run too,
            for information.
            LIMITS, known before the run: the library and dynamic families were used in earlier tests of the old version, not in the design of the
            new one. The compile times are those of one cloud machine.

  python experiments/v2/smart_test.py --part select
  python experiments/v2/smart_test.py --part unpack                          # the committed inputs
  python experiments/v2/smart_test.py --part time --old DIR                  # DIR: a checkout of OLD with the same checkpoints folder
  python experiments/v2/smart_test.py --part run --old DIR --seeds 1 2       # further seeds, four circuits at once, for the circuit time only
  python experiments/v2/smart_test.py --part verify                          # simulates the outputs of seed 0
  python experiments/v2/smart_test.py --part summary
  python experiments/v2/smart_test.py --part control --old DIR               # added after the results, see CONTROLS
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tarfile
import threading
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
OLD, THOROUGH, GATES = "1d2ee96", {"effort": 3.0, "finish": 2}, 2
PER_FAMILY, MAX_OPS, WIDTHS = 2, 3000, (8, 13, 28, 70, 110)
DYNAMIC = {"pauli_gadget": ((5, 4, 4), (7, 3, 5), (9, 5, 3)), "ghz_fusion": ((2, 5), (3, 5), (5, 3)), "logical_teleport": ((4,), (6,), (7,)),
           "measured_uncompute": ((3, 4), (5, 3), (7, 2)), "random_blocks": ((7, 2), (9, 3), (12, 3))}
VERSIONS = ("old", "fast", "thorough")
# Added after the results were seen: the old version with less work, to tell a better search from a shorter one.
CONTROLS = {"old_a": {"effort": 0.15, "finish": 1}, "old_b": {"effort": 0.5, "finish": 2}}


def files():
    import final_compare  # noqa: F401  first: sets the paths
    import physical_search as P
    return {k: os.path.join(P.RESULTS, "smart_test_" + v) for k, v in {"list": "circuits.json", "inputs": "inputs.tgz", "rows": "rows.jsonl.gz", "verify": "verify.json", "control": "control.json"}.items()} | {
        "out": os.path.join(P.RESULTS, "smart_test.json"), "raw": os.path.join(P.CKPT, "smart_test.jsonl")}


# ---------- circuits ----------

def more():
    """{family: f(size, seed) -> circuit}: families of Qiskit's library that no earlier test had."""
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
    return hashlib.sha256(f"smart/{name}".encode()).hexdigest()


def candidates():
    """{group: {family: [(name, f() -> circuit)]}}, each family's circuits in hash order."""
    import conditionals_export as X
    import wide_test as W
    seed = lambda name: zlib.crc32(f"smart/{name}".encode())          # noqa: E731

    def built(make, name, w):
        for size in range(2, w + 2):
            try:
                circ = make(size, seed(name))
            except Exception:                                    # too small for this builder
                continue
            if circ.num_qubits >= w:
                return W.compact(circ)
        raise ValueError("no size with that many qubits")
    out = {"library": {}, "new": {}, "dynamic": {}}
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


def select():
    import final_compare  # noqa: F401  first: sets the paths
    import blind_test as B
    import conditionals_test as K
    import physical_search as P
    import wide_test as W
    W.P, W.LIST = P, os.path.join(P.RESULTS, "wide_test_circuits.json")
    os.makedirs(P.PRE, exist_ok=True)
    seen = W.earlier() + [P.load(os.path.join(P.PRE, c["key"])) for c in W.listed() + K.DYNAMIC + K.D.listed()]
    chosen, left_out = [], []
    for group, fams in candidates().items():
        for family, circs in fams.items():
            taken = 0
            for name, make in circs:
                if taken == PER_FAMILY:
                    break
                try:
                    pre = B.clifford_t(make())
                    busy = len({q for i in pre.data if i.operation.name not in ("measure", "barrier") for q in i.qubits})
                    pairs = sum(len(i.qubits) == 2 and i.operation.name not in ("barrier", "measure") for i in pre.data)
                    if pre.size() > MAX_OPS or pairs < 4 or pre.num_qubits > 156:
                        raise ValueError(f"after O3 {busy} qubits used, {pre.size()} operations, {pairs} two-qubit gates")
                    if any(pre == other for other in seen):
                        raise ValueError("same circuit as an earlier one")
                except Exception as e:
                    left_out.append([group, family, name, f"{type(e).__name__}: {e}"[:200]])
                    print("   left out", *left_out[-1], flush=True)
                    continue
                seen.append(pre)
                taken += 1
                P.save(pre, os.path.join(P.PRE, "smart_" + name))
                chosen.append({"key": "smart_" + name, "half": group, "family": family, "qubits": busy, "ops": pre.size(), "two_qubit": pairs})
                print(json.dumps(chosen[-1]), flush=True)
    with open(files()["list"], "w") as fh:
        json.dump({"circuits": chosen, "left_out": left_out}, fh, indent=1)
        fh.write("\n")
    keys = {c["key"] for c in chosen}
    with tarfile.open(files()["inputs"], "w:gz") as tar:
        for f in sorted(os.listdir(P.PRE)):
            if f.rsplit(".", 1)[0] in keys:
                tar.add(os.path.join(P.PRE, f), os.path.relpath(os.path.join(P.PRE, f), P.CKPT).replace(os.sep, "/"))


def listed():
    with open(files()["list"]) as fh:
        return json.load(fh)["circuits"]


# ---------- runs ----------

def worker(root, version):
    """Compiles what comes in on stdin, [key, seed, gates] per line, with `version` of the checkout `root`."""
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    sys.path[:0] = [root, os.path.join(root, "experiments", "v2"), os.path.join(root, "benchmarks")]
    import any_angle as A
    import compare_tools as C
    import hardware as hw
    import physical_search as P
    import superopt
    import time_search as T
    assert os.path.realpath(superopt.__file__).startswith(os.path.realpath(root) + os.sep), superopt.__file__
    if version.startswith("old"):
        from superopt.time_search import search_times as search
        options = CONTROLS.get(version, {})
    else:
        from superopt.smart_search import search_smart as search
        options = THOROUGH if version == "thorough" else {}
    g = P._setup()

    def one(key, seed, gates):
        circ = P.load(os.path.join(P.PRE, key))
        A._forget()                                              # no result of an earlier circuit is reused
        wall, cpu = time.perf_counter(), time.process_time()
        out, end, rep = search(circ, hw.TARGET, seed, g["table"], g["alts"], measure=T._measure, gates=gates, **options)
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
        o3 = next(c["time"] for c in rep["candidates"] if "qiskit" in (c.get("rank"), c.get("mapping")))
        return out, {"key": key, "seed": seed, "gates": gates, "version": version, "ns": round(end * 1e9, 3), "wall": round(wall, 3), "cpu": round(cpu, 3),
                     "o3": round(o3 * 1e9, 3), "cz": out.count_ops().get("cz", 0), "best": {k: v for k, v in rep["best"].items() if k != "time"},
                     "steps": rep["seconds_by_step"], "legal": C.legal(out)}
    return one


def serve(root, version):
    one = worker(root, version)
    one("mqt_dj_4", 0, 0)
    print("ready", flush=True)
    for line in sys.stdin:
        key, seed, gates = json.loads(line)
        try:
            row = one(key, seed, gates)[1]
        except Exception as e:
            row = {"key": key, "seed": seed, "gates": gates, "version": version, "error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(row), flush=True)


class Server:
    def __init__(self, version, old, threads=None):
        root = old if version == "old" else os.path.dirname(os.path.dirname(HERE))
        env = dict(os.environ, **({"SUPEROPT_THREADS": str(threads)} if threads else {}))
        self.process = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--part", "serve", "--old", os.path.abspath(root), "--version", version],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self._line("ready")

    def _line(self, start):
        for line in self.process.stdout:
            if line.startswith(start):
                return line
        raise RuntimeError("a worker ended")

    def ask(self, job):
        self.process.stdin.write(json.dumps(job) + "\n")
        self.process.stdin.flush()
        return json.loads(self._line("{"))


def run(old, seeds, timed, workers):
    """The jobs that are not in the raw file yet. timed: one at a time, the versions right after one another."""
    raw, done = files()["raw"], set()
    if os.path.exists(raw):
        with open(raw) as fh:
            done = {(r["key"], r["seed"], r["gates"], r["version"]) for r in map(json.loads, fh) if "error" not in r and (r["timed"] or not timed)}
    jobs = [(c["key"], s, g) for s in seeds for c in sorted(listed(), key=lambda c: digest(c["key"])) for g in ((0, GATES) if c["half"] == "dynamic" else (0,))]
    lock, write = threading.Lock(), open(raw, "a")

    def loop(threads):
        servers = {v: Server(v, old, threads) for v in VERSIONS}
        while True:
            with lock:
                if not jobs:
                    break
                job = jobs.pop(0)
            for version, server in servers.items():
                if (*job, version) not in done:
                    row = {**server.ask(job), "timed": timed}
                    with lock:
                        write.write(json.dumps(row) + "\n")
                        write.flush()
        for server in servers.values():
            server.process.stdin.close()
    threads = [threading.Thread(target=loop, args=(None if timed else 1,)) for _ in range(1 if timed else workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


# ---------- results ----------

def verify():
    """Simulates seed 0's outputs of `fast` against the input (conditionals_test_verify.compared), from |0...0> and from a random state."""
    from concurrent.futures import ProcessPoolExecutor
    keys = [(c["key"], g) for c in sorted(listed(), key=lambda c: c["qubits"]) for g in ((0, GATES) if c["half"] == "dynamic" else (0,)) if c["qubits"] <= 22]
    rows = []
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(_verified, keys):
            rows.append(r)
            print(r, flush=True)
    far = [r for r in rows if r["distance"]]
    res = {"outputs": len(rows), "simulated": len(far), "largest": max(max(r["distance"]) for r in far), "not_simulated": [[r["key"], r["gates"], r["method"]] for r in rows if not r["distance"]]}
    with open(files()["verify"], "w") as fh:
        json.dump({**res, "rows": rows}, fh, indent=1)
        fh.write("\n")
    print(json.dumps(res, indent=1))


_WORKER = []


def _verified(job):
    import conditionals_test_verify as CV
    import physical_search as P
    if not _WORKER:
        os.environ["SUPEROPT_THREADS"] = "1"
        _WORKER.append(worker(os.path.dirname(os.path.dirname(HERE)), "fast"))
    key, gates = job
    out, row = _WORKER[0](key, 0, gates)
    try:
        far, how = CV.compared(P.load(os.path.join(P.PRE, key)), out)
    except Exception as e:                                       # too large for either simulator
        far, how = None, f"{type(e).__name__}: {e}"[:200]
    return {"key": key, "gates": gates, "ns": row["ns"], "distance": far, "method": how}


def control(old, seed=1):
    """The old version with CONTROLS on one seed, four circuits at once like the rows of that seed: circuit time and processor time."""
    import statistics as st
    from concurrent.futures import ProcessPoolExecutor
    import wide_test as W
    f = files()
    with gzip.open(f["rows"], "rt") as fh:
        rows = {(r["key"], r["gates"], r["version"]): r for r in map(json.loads, fh) if r["seed"] == seed}
    info = {c["key"]: c for c in listed()}
    jobs = [(os.path.realpath(old), v, k, seed) for k in sorted(info, key=lambda k: -rows[k, 0, "old"]["cpu"]) for v in CONTROLS]
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(_controlled, jobs):
            assert r["legal"], r
            rows[r["key"], 0, r["version"]] = r
    res = {"seed": seed, "controls": CONTROLS, "cpu_mean": {v: round(sum(rows[k, 0, v]["cpu"] for k in info) / len(info), 3) for v in (*VERSIONS, *CONTROLS)}}
    for new, base in (("fast", "old_a"), ("thorough", "old_b"), ("fast", "old_b"), ("old_a", "old"), ("old_b", "old")):
        out = [{**info[k], "x": math.log(rows[k, 0, new]["ns"] / rows[k, 0, base]["ns"])} for k in info]
        for r in out:
            r["result"] = "win" if r["x"] < math.log(1 - 5e-4) else "loss" if r["x"] > -math.log(1 - 5e-4) else "tie"
        res[f"{new} / {base}"] = W.ratio(out)
    res["ns"] = {k: {v: rows[k, 0, v]["ns"] for v in (*VERSIONS, *CONTROLS)} for k in sorted(info)}
    with open(f["control"], "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps({k: v for k, v in res.items() if k != "ns"}, indent=1))


def _controlled(job):
    root, version, key, seed = job
    if version not in _CONTROL:
        _CONTROL[version] = worker(root, version)
        _CONTROL[version]("mqt_dj_4", 0, 0)
    return _CONTROL[version](key, seed, 0)[1]


_CONTROL = {}


def summary():
    import statistics as st
    import wide_test as W
    f = files()
    if os.path.exists(f["raw"]):
        rows = {}
        with open(f["raw"]) as fh:
            for r in map(json.loads, fh):
                at = (r["key"], r["seed"], r["gates"], r["version"])
                if at not in rows or "error" in rows[at]:
                    rows[at] = r
        with open(f["rows"], "wb") as out, gzip.GzipFile("", "wb", fileobj=out, mtime=0) as fh:
            fh.write("".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)).encode())
    with gzip.open(f["rows"], "rt") as fh:
        rows = {(r["key"], r["seed"], r["gates"], r["version"]): r for r in map(json.loads, fh)}
    info = {c["key"]: c for c in listed()}
    good = {k: r for k, r in rows.items() if "error" not in r}

    def against(version, gates, group=None):
        per = {}
        for (key, seed, g, v), r in good.items():
            if v == version and g == gates and (key, seed, g, "old") in good and group in (None, info[key]["half"]):
                per.setdefault(key, []).append(math.log(r["ns"] / good[key, seed, g, "old"]["ns"]))
        out = [{**info[k], "x": st.mean(x)} for k, x in per.items()]
        for r in out:
            r["result"] = "win" if r["x"] < math.log(1 - 5e-4) else "loss" if r["x"] > -math.log(1 - 5e-4) else "tie"
        return {**W.ratio(out), "per_circuit": {r["key"]: round(math.exp(r["x"]), 4) for r in out}}

    def times(version, gates, group=None):
        keys = [k for k in info if group in (None, info[k]["half"]) and all((k, 0, gates, v) in good and good[k, 0, gates, v]["timed"] for v in ("old", version))]
        out = {"circuits": len(keys)}
        for what in ("wall", "cpu"):
            a, b = ([good[k, 0, gates, v][what] for k in keys] for v in ("old", version))
            out[what] = {"old_mean": round(st.mean(a), 3), "new_mean": round(st.mean(b), 3), "old_median": round(st.median(a), 3), "new_median": round(st.median(b), 3),
                         "total": round(sum(a) / sum(b), 2), "typical": round(math.exp(st.mean(math.log(x / y) for x, y in zip(a, b))), 2)}
        return out
    res = {"runs": len(good), "seeds": sorted({k[1] for k in good}), "errors": [[*k, r["error"]] for k, r in rows.items() if "error" in r],
           "not_legal": [k for k, r in good.items() if r["legal"] is False], "circuit_time": {}, "compile_time": {}, "cut_against_o3": {}}
    for v in VERSIONS:
        cut = {}
        for (key, seed, g, w), r in good.items():
            if w == v and g == 0:
                cut.setdefault(key, []).append(1 - r["ns"] / good[key, seed, 0, "old"]["o3"])
        res["cut_against_o3"][v] = round(100 * st.mean(st.mean(x) for x in cut.values()), 2)
    for v in ("fast", "thorough"):
        for name, gates, group in ((v, 0, None), *((f"{v}, {g}", 0, g) for g in ("library", "new", "dynamic")), (f"{v}, dynamic, gates option", GATES, "dynamic")):
            res["circuit_time"][name] = against(v, gates, group)
            res["compile_time"][name] = times(v, gates, group)
    c, t = res["circuit_time"], res["compile_time"]
    res["verdict"] = {"1": t["fast"]["wall"]["total"] >= 5, "2": c["fast"]["ci95"][1] < 1.02,
                      "3": c["thorough"]["ci95"][1] < 1 and c["thorough"]["win"] > c["thorough"]["loss"] and min(t["thorough"][w]["total"] for w in ("wall", "cpu")) > 1}
    with open(f["out"], "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps({k: ({n: {a: b for a, b in x.items() if a != "per_circuit"} for n, x in v.items()} if k == "circuit_time" else v) for k, v in res.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["select", "unpack", "time", "run", "verify", "summary", "control", "serve"])
    ap.add_argument("--old")
    ap.add_argument("--version", choices=VERSIONS)
    ap.add_argument("--seeds", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.part == "serve":
        return serve(a.old, a.version)
    if a.part == "unpack":
        import physical_search as P
        with tarfile.open(files()["inputs"]) as tar:
            tar.extractall(P.CKPT, filter="data")
    elif a.part in ("time", "run"):
        run(a.old, [0] if a.part == "time" else a.seeds, a.part == "time", a.workers)
    elif a.part == "control":
        control(a.old)
    else:
        {"select": select, "verify": verify, "summary": summary}[a.part]()


if __name__ == "__main__":
    main()
