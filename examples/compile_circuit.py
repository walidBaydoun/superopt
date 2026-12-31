"""Compile one small dynamic circuit with Qiskit and with this compiler, and compare the scheduled times.

    python examples/compile_circuit.py

To try your own circuit, change build(). The first run on a machine takes about half a minute, later ones a few seconds.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "superopt/__init__.py").exists():
    sys.path.insert(0, str(ROOT))

from qiskit import QuantumCircuit  # noqa: E402

from superopt import optimize  # noqa: E402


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


if __name__ == "__main__":
    circuit = build()
    print(circuit)
    result = optimize(circuit)
    for name, out, seconds in (("Qiskit level 3", result.qiskit_circuit, result.qiskit_time), ("This compiler", result.circuit, result.time)):
        print(f"{name:15} {seconds * 1e6:5.2f} us  {dict(out.count_ops())}")
    print(f"{100 * result.saving:.0f}% less time on the chip model")
    print("Same answers in an exact simulation:", result.check())
