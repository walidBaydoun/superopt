"""The dynamic and normal constructions of experiments/v2/dynamic_pairs.py give the same output, and
its simulator agrees with Qiskit's Statevector and handles reset, feed-forward and XOR conditions."""
import os
import sys

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.classical import expr
from qiskit.quantum_info import Statevector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2")]
import dynamic_pairs as D  # noqa: E402

OWN = [("ghz", ("middle", "tree", "dyn_layers"), 8), ("bv", ("middle", "tree", "dyn_reuse", "dyn_fanout"), 7),
       ("fanout", ("star", "ladder", "middle", "tree", "dyn"), 5), ("parity", ("ladder", "middle", "dyn"), 4),
       ("mcx", ("toffoli", "relative", "dyn_toffoli", "dyn_relative"), 3)]


@pytest.mark.parametrize("task,versions,n", OWN)
def test_constructions_agree(task, versions, n):
    ds = []
    for v in versions:
        qc = D.build(task, v, n, seed=5)
        ds.append(D.distribution(qc, D.output_bits(task, qc)))
        assert sum(ds[-1].values()) == pytest.approx(1)
    assert all(D.distance(ds[0], d) < 1e-9 for d in ds[1:])


def test_a_missing_correction_is_seen():
    qc = D.build("fanout", "dyn", 3)
    broken = qc.copy_empty_like()
    skipped = False
    for inst in qc.data:
        if inst.operation.name == "if_else" and not skipped:
            skipped = True
            continue
        broken.append(inst)
    bits = D.output_bits("fanout", qc)
    assert D.distance(D.distribution(qc, bits), D.distribution(broken, bits)) > 1e-3


def test_simulator_matches_statevector():
    rng = np.random.default_rng(1)
    qc = QuantumCircuit(4, 4)
    for _ in range(30):
        a, b = rng.choice(4, 2, replace=False)
        qc.u(*rng.uniform(0, 3, 3), int(a))
        qc.cx(int(a), int(b))
    p = Statevector(qc).probabilities()
    qc.measure(range(4), range(4))
    got = D.distribution(qc, list(range(4)))
    for i in range(16):
        assert got.get(np.array([i >> k & 1 for k in range(4)], np.uint8).tobytes(), 0) == pytest.approx(p[i], abs=1e-12)


def test_simulator_reset_and_xor():
    qc = QuantumCircuit(2, 3)
    qc.h(0)
    qc.measure(0, 0)
    qc.reset(0)
    qc.h(0)
    qc.measure(0, 1)
    with qc.if_test(expr.bit_xor(qc.clbits[0], qc.clbits[1])):
        qc.x(1)
    qc.measure(1, 2)
    got = D.distribution(qc, list(range(3)))
    assert {tuple(np.frombuffer(k, np.uint8)) for k in got} == {(a, b, a ^ b) for a in (0, 1) for b in (0, 1)}
    assert all(v == pytest.approx(0.25) for v in got.values())
