"""qlin's programs for the dynamic circuits of the test in compare_tools.py.

Runs qlin's own command line (github.com/rylanmalarchick/qlin at a1ab992, `cargo build --release`) and
its own Qiskit bridge (bench/qlin_qiskit.py) on each circuit, once from O3's Clifford+T circuit
("pre") and once from the suite's own ("orig"), with its Kingston cost model at the measurement time
used here (2280 ns):

  opt              its search (qlin opt)
  fast0, fast0s    its constant-depth fast path at t = 0 (qlin fastpath), without and with the Pauli sink

Every program is compared with its source by qlin's own checker (qlin check). Programs go to
experiments/checkpoints/v2/tools/qlin/<key>.<input>.<variant>.qpy, what happened to each one to
results/compare_qlin_programs.json.

  python experiments/v2/tools_qlin.py --qlin PATH_TO_QLIN_CLONE
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import compare_tools as C  # noqa: E402
import physical_search as P  # noqa: E402

MODEL = ["--preset", "heron_kingston", "--tmeas", "2280"]
VARIANTS = {"opt": ["opt"], "fast0": ["fastpath", "--t", "0"], "fast0s": ["fastpath", "--t", "0", "--sink"]}
LIMIT_S = 120


def programs(key, path, out, Q):
    from qiskit import qpy
    rows = []
    for name, circ in C.inputs(key, path).items():
        src = os.path.join(out, f"{key}.{name}.qlin")
        with open(src, "w") as fh:
            fh.write(Q.from_qiskit(circ))
        for variant, cmd in VARIANTS.items():
            row, t = {"key": key, "input": name, "variant": variant}, time.time()
            stem = os.path.join(out, f"{key}.{name}.{variant}")
            try:
                p = subprocess.run([str(Q.QLIN), *cmd, *MODEL, src], capture_output=True, text=True, timeout=LIMIT_S)
                row["seconds"] = round(time.time() - t, 3)
                if p.returncode:
                    row["error"] = p.stderr.strip()[:200]
                else:
                    with open(stem + ".qlin", "w") as fh:
                        fh.write(p.stdout)
                    circ2 = Q.to_qiskit(json.loads(Q.qlin("json", stem + ".qlin")), switch_as_if=True)
                    with open(stem + ".qpy", "wb") as fh:
                        qpy.dump(circ2, fh)
                    check = subprocess.run([str(Q.QLIN), "check", src, stem + ".qlin"], capture_output=True, text=True, timeout=LIMIT_S)
                    row.update(qubits=circ2.num_qubits, check=(check.stdout + check.stderr).strip()[:200])
            except subprocess.TimeoutExpired:
                row["error"] = f"over {LIMIT_S} s"
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qlin", required=True)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(args.qlin, "bench"))
    import qlin_qiskit as Q
    Q.ROOT = pathlib.Path(tempfile.mkdtemp())                 # its bridge writes temporary files to ROOT/target
    (Q.ROOT / "target").mkdir()
    out = os.path.join(C.TOOLS, "qlin")
    os.makedirs(out, exist_ok=True)
    rows = []
    for key, path in C.held_out():
        if (not args.only or key in args.only) and C.is_dynamic(P.o3_circuit(key, path)):
            rows += programs(key, path, out, Q)
    if not args.only:
        with open(os.path.join(P.RESULTS, "compare_qlin_programs.json"), "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
