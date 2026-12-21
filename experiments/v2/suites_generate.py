"""Write the MQT Bench circuits of standard_suites.py as QPY files.

Run with an environment that has mqt.bench 2.4.0 (it needs mqt-core 4, which the main
environment's mqt.qcec 3.12 does not allow, so a separate virtual environment):

    python -m venv mqtbench_env
    mqtbench_env/Scripts/python -m pip install mqt.bench==2.4.0
    mqtbench_env/Scripts/python experiments/v2/suites_generate.py

Each family is generated at the algorithm level (BenchmarkLevel.ALG, what the algorithm
is before any compilation) at widths 4, 8, 16, 32, 64 and 128 qubits; a family that
rejects a width (adders need an even or odd number of qubits, and so on) is tried at the
next width up. Parameterized families get MQT Bench's random parameters, from a NumPy seed
fixed per circuit. A circuit that takes longer than 120 s to generate is skipped.
Arithmetic gates whose QPY form the main environment's Qiskit 2.6.2 cannot read back
(ModularAdderGate, MultiplierGate) are replaced by their definitions (one decompose step).
`--families a b` regenerates only those families and keeps the rest of the index.
`--qasmbench` instead downloads the QASMBench files of qasmbench_files.json (its medium and
large circuits of at most 156 qubits and 250 kB) at the commit given there.
Output: experiments/checkpoints/v2/suites/mqt_<family>_<n>.qpy and an index.json.
"""
import json
import multiprocessing as mp
import os
import random
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "experiments", "checkpoints", "v2", "suites")
WIDTHS = (4, 8, 16, 32, 64, 128)
FAMILIES = [
    # textbook and state preparation
    "ghz", "graphstate", "wstate", "bv", "dj",
    # Fourier and phase estimation
    "qft", "qftentangled", "qpeexact", "qpeinexact", "ae",
    # variational and machine learning
    "qaoa", "vqe_real_amp", "vqe_su2", "vqe_two_local", "qnn",
    # arithmetic
    "cdkm_ripple_carry_adder", "draper_qft_adder", "vbe_ripple_carry_adder", "modular_adder",
    "multiplier", "hrs_cumulative_multiplier", "rg_qft_multiplier",
    # search and walks
    "grover", "qwalk", "randomcircuit",
    # dynamic circuits (mid-circuit measurement and feed-forward)
    "ghz_dynamic", "dynamic_qft", "iqpe",
]
TIMEOUT = 120
DECOMPOSE = ["ModularAdder", "Multiplier"]


def _make(family, n, path, q):
    import numpy as np
    from mqt.bench import BenchmarkLevel, get_benchmark
    from qiskit import qpy
    seed = zlib.crc32(f"{family}_{n}".encode())
    np.random.seed(seed)
    random.seed(seed)
    try:
        qc = get_benchmark(family, BenchmarkLevel.ALG, n)
    except ValueError as e:
        q.put(("reject", str(e)))
        return
    if any(i.operation.name in DECOMPOSE for i in qc.data):
        qc = qc.decompose(gates_to_decompose=DECOMPOSE)
    with open(path, "wb") as fh:
        qpy.dump(qc, fh)
    q.put(("ok", {"qubits": qc.num_qubits, "clbits": qc.num_clbits, "ops": qc.size()}))


def fetch_qasmbench():
    import urllib.request
    with open(os.path.join(HERE, "qasmbench_files.json")) as fh:
        src = json.load(fh)
    out = os.path.join(OUT, "qasmbench")
    for p in src["files"]:
        dst = os.path.join(out, p)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        for k in range(4):
            try:
                urllib.request.urlretrieve(f"https://raw.githubusercontent.com/pnnl/QASMBench/{src['commit']}/{p}", dst)
                break
            except OSError:
                time.sleep(2 * (k + 1))
        else:
            raise OSError(f"could not fetch {p}")
    with open(os.path.join(out, "source.json"), "w") as fh:
        json.dump(src, fh, indent=1)
    print(len(src["files"]), "QASMBench files")


def main():
    if "--qasmbench" in sys.argv:
        return fetch_qasmbench()
    os.makedirs(OUT, exist_ok=True)
    only = sys.argv[sys.argv.index("--families") + 1:] if "--families" in sys.argv else None
    index = []
    if only:
        with open(os.path.join(OUT, "index.json")) as fh:
            index = [e for e in json.load(fh) if e["family"] not in only]
    for family in (only or FAMILIES):
        for target in WIDTHS:
            for n in range(target, target + 3):
                path = os.path.join(OUT, f"mqt_{family}_{n}.qpy")
                q = mp.Queue()
                p = mp.Process(target=_make, args=(family, n, path, q))
                t = time.time()
                p.start()
                p.join(TIMEOUT)
                if p.is_alive():
                    p.kill()
                    p.join()
                    print(family, n, "timeout", flush=True)
                    status = "timeout"
                    break
                status, info = q.get() if not q.empty() else ("error", None)
                if status == "ok":
                    index.append({"suite": "mqt", "family": family, "width": n, "file": os.path.basename(path),
                                  "seconds": round(time.time() - t, 1), **info})
                    print(family, n, info, flush=True)
                    break
            if status == "timeout":
                break                                   # wider ones would take longer still
    with open(os.path.join(OUT, "index.json"), "w") as fh:
        json.dump(index, fh, indent=1)
    print(len(index), "circuits")


if __name__ == "__main__":
    sys.exit(main())
