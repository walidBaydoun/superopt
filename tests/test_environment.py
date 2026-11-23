"""Smoke test: Qiskit 2.x dynamic circuits run on Aer with the bit ordering we use."""
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


def test_if_test_runs_on_aer():
    # measure q0 -> c0; if (c0) x q1; measure q1 -> c1
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    qc.measure(1, 1)
    sim = AerSimulator()
    counts = sim.run(transpile(qc, sim), shots=100, seed_simulator=1).result().get_counts()
    # both bits are 1; Qiskit prints c1 on the left
    assert counts == {"11": 100}


def test_classical_bit_order():
    # x q0; measure q0 -> c1: the 1 must land in classical bit 1 (v = c0 + 2*c1 = 2)
    qc = QuantumCircuit(1, 2)
    qc.x(0)
    qc.measure(0, 1)
    sim = AerSimulator()
    counts = sim.run(qc, shots=10, seed_simulator=1).result().get_counts()
    assert counts == {"10": 10}
    assert int("10", 2) == 2
