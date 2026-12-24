"""The blind test: the best version, unchanged, on circuits that were never used in this project.

The list was fixed and committed before any compiler ran on it, and superopt/ is the version of README Section
16.6 (superopt2.0 at adfc1d5). Four public sources, at most 25 circuits each:

  feynman  the reversible and arithmetic circuits of the Feynman tool (github.com/meamy/feynman, benchmarks/qasm)
  revlib   RevLib functions as mapped by Zulehner et al. (github.com/iic-jku/ibm_qx_mapping, examples)
  veriq    VeriQBench (github.com/Veri-Q/Benchmark): quantum volume, random Clifford, random circuits of the
           supremacy test, Hartree-Fock VQE, QCNN, QUEKO, small ansatzes, and small dynamic circuits
  qlin     the dynamic programs that qlin's authors test it on (github.com/rylanmalarchick/qlin, benchmarks)

The rule (select): a file is left out if
  * its algorithm is one of the 180 suite circuits' (SEEN: QFT, phase estimation, Grover, ripple-carry adders, GHZ, ...), or
  * it has a loop, more than 156 qubits, or more than 3,000 operations as O3's Clifford+T circuit, or cannot be read, or
  * that Clifford+T circuit equals an earlier one of the list.
The rest are ordered by the SHA-256 of "source/path", and within a source the families take turns (families in the order of
their first file), until 25 are taken or none is left; the next 6 are for the trial. No result of any compiler enters the rule. Circuits without measurements get
a measurement of every qubit at the end.

  python experiments/v2/blind_test.py --part select --feynman DIR --revlib DIR --veriq DIR --qlin DIR   # Linux
  python experiments/v2/blind_test.py --part programs --qlin DIR          # after the list is committed: qlin's programs, on Linux
  python experiments/v2/blind_test.py --part unpack                       # the committed inputs, on the test machine
  python experiments/v2/blind_test.py --part trial --workers 4            # circuits outside the list, for the time
  python experiments/v2/blind_test.py --part run --seeds 10 --workers 4
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import time

import final_compare as F  # first: sets the paths
import compare_tools as C
import physical_search as P

LIST = os.path.join(P.RESULTS, "blind_test_circuits.json")
INPUTS = os.path.join(P.RESULTS, "blind_test_inputs.tgz")
ORIG = os.path.join(P.CKPT, "blind", "orig")
PER_SOURCE, MAX_OPS, MAX_QUBITS = 25, 3000, 156
TRIAL = 6                                                        # circuits after the 25 of each source, for the trial

SEEN = re.compile(r"^(qft|iqft|qpe|ipe|iqpe|pe|bv|grover|ghz|ising_model|square_root|ground_state|adder|rc_adder|vbe_adder|"
                  r"qft-adder|QAOA|EfficientSU2|dqc_pe|dqc_qft)")


def files(source, root):
    """[(path in the source, family)]."""
    out = []
    if source == "feynman":
        for f in os.listdir(os.path.join(root, "benchmarks", "qasm")):
            out.append((f"benchmarks/qasm/{f}", re.split(r"[_^\d-]", f[:-5])[0] or f[:-5]))
    if source == "revlib":
        for f in os.listdir(os.path.join(root, "examples")):
            out.append((f"examples/{f}", re.sub(r"[-_](v\d+|bdd|e\d+).*|_\d+$", "", f[:-5])))
    if source == "veriq":
        for d, fam in (("combinational/qv", "qv"), ("combinational/rand_cliff", "rand_cliff"), ("combinational/supre_circuit", "supremacy"),
                       ("combinational/qubit_mapping", "queko"), ("variational/HFVQE", "hfvqe"), ("variational/QCNN", "qcnn"),
                       ("variational/examples", "ansatz"), ("dynamic", "dynamic")):
            for top, dirs, names in os.walk(os.path.join(root, d)):
                if d == "dynamic":
                    dirs.clear()                                 # its subfolders are QFT and phase estimation
                out += [(os.path.relpath(os.path.join(top, f), root).replace(os.sep, "/"), fam) for f in names]
    if source == "qlin":
        for d in ("dynamarq", "hand", "qec", "jeff"):
            for f in os.listdir(os.path.join(root, "benchmarks", d)):
                if not f.endswith("_noisy.qlin"):                # the same programs with random errors put in
                    out.append((f"benchmarks/{d}/{f}", re.split(r"[_\d]", f[:-5])[0]))
    return [(p, fam) for p, fam in out if p.endswith((".qasm", ".qlin"))]


def read(source, root, path, bridge):
    from qiskit import qasm2
    full = os.path.join(root, path)
    if source == "qlin":
        circ = bridge.to_qiskit(json.loads(bridge.qlin("json", full)), switch_as_if=True)
    else:
        circ = qasm2.load(full, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    if {"while_loop", "for_loop", "switch_case"} & set(circ.count_ops()):
        raise ValueError("a loop or switch, which Kingston's model here does not have")
    if "measure" not in circ.count_ops():
        circ.measure_all(add_bits=not circ.num_clbits or circ.num_clbits < circ.num_qubits)
    return circ


def clifford_t(circ):
    """What physical_search.o3_circuit makes of a suite circuit."""
    from large_circuits import CLIFFORD_T
    from qiskit import transpile
    return transpile(circ, basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=0)


def key_of(source, path):
    return "blind_" + source + "_" + re.sub(r"[^A-Za-z0-9]+", "_", path.split("/", 1)[1].rsplit(".", 1)[0].replace("qasm/", ""))


def select(roots):
    from qiskit import qpy
    sys.path.insert(0, os.path.join(roots["qlin"], "bench"))
    import qlin_qiskit as Q
    os.makedirs(ORIG, exist_ok=True)
    os.makedirs(P.PRE, exist_ok=True)
    chosen, left_out, seen = [], [], []
    for source, root in roots.items():
        commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        queues = {}
        for path, fam in sorted(files(source, root), key=lambda f: hashlib.sha256(f"{source}/{f[0]}".encode()).hexdigest()):
            if SEEN.match(os.path.basename(path)) or SEEN.match(fam):
                left_out.append([source, path, "algorithm already in the suite"])
            else:
                queues.setdefault(fam, []).append(path)
        taken = 0
        while taken < PER_SOURCE + TRIAL and any(queues.values()):
            for fam in list(queues):
                while queues[fam] and taken < PER_SOURCE + TRIAL:
                    path = queues[fam].pop(0)
                    try:
                        if os.path.getsize(os.path.join(root, path)) > 10**6:
                            raise ValueError("file over 1 MB")
                        circ = read(source, root, path, Q)
                        if circ.num_qubits > MAX_QUBITS:
                            raise ValueError(f"{circ.num_qubits} qubits")
                        pre = clifford_t(circ)
                        if pre.size() > MAX_OPS:
                            raise ValueError(f"{pre.size()} operations")
                        if any(pre == other for other in seen):
                            raise ValueError("same circuit as an earlier one")
                    except Exception as e:
                        left_out.append([source, path, f"{type(e).__name__}: {e}"[:200]])
                        continue
                    seen.append(pre)
                    key = key_of(source, path)
                    P.save(pre, os.path.join(P.PRE, key))
                    with open(os.path.join(ORIG, key + ".qpy"), "wb") as fh:
                        qpy.dump(circ, fh)
                    chosen.append({"key": key, "source": source, "commit": commit, "path": path, "family": fam, "qubits": circ.num_qubits, "ops": pre.size(),
                                   "dynamic": C.is_dynamic(pre), "part": "run" if taken < PER_SOURCE else "trial"})
                    print(json.dumps(chosen[-1]), flush=True)
                    taken += 1
                    break
    with open(LIST, "w") as fh:
        json.dump({"circuits": chosen, "left_out": left_out}, fh, indent=1)
        fh.write("\n")


def pack():
    """Inputs of every arm, and qlin's programs, in one archive."""
    keys = [c["key"] for c in circuits(None)]
    with tarfile.open(INPUTS, "w:gz") as tar:
        for d in (P.PRE, ORIG, os.path.join(C.TOOLS, "qlin")):
            for f in sorted(os.listdir(d)):
                if f.split(".")[0] in keys and f.endswith((".qpy", ".pkl")):
                    tar.add(os.path.join(d, f), os.path.relpath(os.path.join(d, f), P.CKPT).replace(os.sep, "/"))


def circuits(part):
    with open(LIST) as fh:
        return [c for c in json.load(fh)["circuits"] if part is None or c["part"] == part]


def programs(qlin_root):
    """qlin's search on the dynamic circuits, as in tools_qlin.py."""
    import pathlib
    import tempfile

    import tools_qlin as T
    sys.path.insert(0, os.path.join(qlin_root, "bench"))
    import qlin_qiskit as Q
    Q.ROOT = pathlib.Path(tempfile.mkdtemp())
    (Q.ROOT / "target").mkdir()
    T.VARIANTS = {"opt": T.VARIANTS["opt"]}
    out = os.path.join(C.TOOLS, "qlin")
    os.makedirs(out, exist_ok=True)
    rows = []
    for c in circuits(None):
        if c["dynamic"]:
            rows += T.programs(c["key"], os.path.join(ORIG, c["key"] + ".qpy"), out, Q)
    with open(os.path.join(P.RESULTS, "blind_test_qlin_programs.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


def out_file(part):
    return os.path.join(P.CKPT, f"blind_test_{part}.jsonl")


def run(part, seeds, workers, only=None):
    import hardware
    hardware.share_threads(workers)
    F.stay_awake()
    done = set()
    if os.path.exists(out_file(part)):
        with open(out_file(part)) as fh:
            done = {(r["key"], r["seed"]) for r in map(json.loads, fh) if "error" not in r or r["error"] == "crashed"}
    todo = [("run", c["key"], os.path.join(ORIG, c["key"] + ".qpy"), s) for s in range(seeds)
            for c in sorted(circuits(part), key=lambda c: -c["ops"]) if (c["key"], s) not in done and (not only or c["key"] in only)]
    total, finished, t0 = len(todo), 0, time.time()
    print(f"{part}: {total} jobs, {workers} at once", flush=True)
    with open(out_file(part), "a") as fh:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["select", "programs", "unpack", "trial", "run"])
    for s in ("feynman", "revlib", "veriq", "qlin"):
        ap.add_argument("--" + s)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", help="keys, to split the run over machines; every arm of a circuit runs on one machine")
    a = ap.parse_args()
    if a.part == "select":
        roots = {s: os.path.abspath(getattr(a, s)) for s in ("feynman", "revlib", "veriq", "qlin")}
        select(roots)
    elif a.part == "programs":
        programs(os.path.abspath(a.qlin))
        pack()
    elif a.part == "unpack":
        with tarfile.open(INPUTS) as tar:
            tar.extractall(P.CKPT, filter="data")
    else:
        run(a.part, 1 if a.part == "trial" else a.seeds, a.workers, a.only)


if __name__ == "__main__":
    main()
