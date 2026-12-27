"""Compile one small dynamic circuit with Qiskit and with this compiler, and compare the scheduled times.

    python examples/compile_circuit.py

To try your own circuit, change build(). It takes about 40 seconds the first time: 15 to load the rules,
the rest to compile the C++ part of the search and to run it.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

from qiskit import QuantumCircuit, transpile  # noqa: E402

import hardware as hw  # noqa: E402  (the model of IBM Kingston)
from superopt.packed_table import PackedTable  # noqa: E402
from superopt.time_search import search_times  # noqa: E402

RULES = ROOT / "experiments/v2/rules/clifford_t_4q/ecc_kingston5_rules.json.gz"
SEED = 0


def build():
    """Entangle five qubits, measure the first, and flip qubit 3 if the outcome is 1."""
    qc = QuantumCircuit(5, 5)
    qc.h(0)
    for q in range(1, 5):
        qc.cx(0, q)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(3)
    qc.measure(range(1, 5), range(1, 5))
    return qc


def measure(circuit):
    """Qiskit's extra passes for dynamic circuits, then the scheduled time in seconds. Both compilers get them."""
    out, seconds = hw._own_passes(circuit)
    out._layout = circuit._layout
    return out, seconds


def compile_both(circuit):
    """((circuit, seconds) from Qiskit level 3, (circuit, seconds) from this compiler)"""
    qiskit = measure(transpile(circuit, target=hw.TARGET, optimization_level=3, seed_transpiler=SEED))
    table = PackedTable.from_file(str(RULES), 4)
    out, seconds, _ = search_times(circuit, hw.TARGET, SEED, table, measure=measure)
    return qiskit, (out, seconds)


if __name__ == "__main__":
    circuit = build()
    print(circuit)
    print("Loading the rules and compiling ...", flush=True)
    results = compile_both(circuit)
    for name, (out, seconds) in zip(("Qiskit level 3", "This compiler"), results):
        print(f"{name:15} {seconds * 1e6:5.2f} us  {dict(out.count_ops())}")
    print(f"{100 * (1 - results[1][1] / results[0][1]):.0f}% less time on the chip model")
