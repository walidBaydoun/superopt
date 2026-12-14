from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from superopt.baseline import (
    baseline_o3,
    baseline_dynamic
)

from superopt.qiskit_io import cost


def test_o3_cancellation():
    qc = QuantumCircuit(3, 2)

    qc.cx(0, 1)
    qc.cx(0, 1)

    optimized = baseline_o3(qc)

    assert cost(optimized)["cx"] == 0


def test_dynamic_baseline():
    qc = QuantumCircuit(3, 2)

    qc.x(0)
    qc.measure(0, 0)
    qc.reset(0)
    qc.measure(0, 1)

    optimized = baseline_dynamic(
        qc,
        initially_zero=True
    )

    sim = AerSimulator()

    original_counts = sim.run(
        qc, shots=128
    ).result().get_counts()

    optimized_counts = sim.run(
        optimized, shots=128
    ).result().get_counts()

    assert original_counts == {"01": 128}
    assert optimized_counts == original_counts


def test_arbitrary_input_baseline():
    qc = QuantumCircuit(3, 2)

    qc.reset(0)

    optimized = baseline_dynamic(
        qc,
        initially_zero=False
    )

    assert cost(optimized)["reset"] == 1


from qiskit_aer import AerSimulator
from superopt.qiskit_io import to_qiskit

def test_copy_transpilation():
    qc = to_qiskit((
        ("x", 0),
        ("measure", 0, 0),
        ("copy", 0, 1),
    ))

    optimized = baseline_o3(qc)

    counts = AerSimulator().run(
        optimized, shots=128
    ).result().get_counts()

    assert counts == {"11": 128}
