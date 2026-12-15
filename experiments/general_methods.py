"""Which whole-program method helps on the general circuits? (companion of general_circuits.py)

For the first 20 circuits of experiments/general_circuits.py (Qiskit's random_circuit), start
from o3_4 in logical qubits and apply one group of methods at a time, then the same final
compile onto Kingston:
  local    rules that hold for any input (dyn_optimize with every assumption off)
  known    + known values: qubits start in |0>, bits at 0
  dead     + only the classical output matters (the full dyn_optimize of the pipeline)
  defer    Pauli-correction deferral alone
Durations only (every method's output is checked exactly in general_circuits.py).

    python experiments/general_methods.py        # ~15 min -> experiments/general_methods.csv
"""
import csv
import importlib.util
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import hardware as hw  # noqa: E402
import run_benchmarks as rb  # noqa: E402
from dynopt import defer_pauli_corrections, dyn_optimize  # noqa: E402

spec = importlib.util.spec_from_file_location("general_circuits", os.path.join(ROOT, "experiments", "general_circuits.py"))
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)


def dur(c):
    return round(hw.duration(hw.to_device(c)) * 1e9)


def dyn(c, **flags):
    for _ in range(2):
        c = rb.best_transpile(dyn_optimize(c, **flags))
    return c


def main(n=20):
    rows = []
    for seed in range(n):
        qubits, depth, circ = gc.circuit(seed)
        lb4 = rb.logical_o3_4(circ)
        row = dict(seed=seed, qubits=qubits, depth=depth, o3_4=dur(lb4),
                   local=dur(dyn(lb4, assume_zero_start=False, bits_zero_start=False, classical_output=False)),
                   known=dur(dyn(lb4, assume_zero_start=True, bits_zero_start=True, classical_output=False)),
                   dead=dur(dyn(lb4, assume_zero_start=True, bits_zero_start=True, classical_output=True)))
        d = defer_pauli_corrections(lb4)
        row["defer"] = dur(rb.best_transpile(d[0])) if d is not None and d[1].n_corrections > 0 else row["o3_4"]
        rows.append(row)
        print(row, flush=True)
    with open(os.path.join(ROOT, "experiments", "general_methods.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    base = sum(r["o3_4"] for r in rows)
    for k in ("local", "known", "dead", "defer"):
        tot = sum(r[k] for r in rows)
        print(f"{k:6} {100 * (1 - tot / base):5.1f}% shorter in total, faster on "
              f"{sum(r[k] < r['o3_4'] for r in rows)} of {len(rows)}")


if __name__ == "__main__":
    main()
