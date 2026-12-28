"""conversion_proof.py: proves the converters' circuits, and refuses changed ones."""
import math
import random

import pytest
from qiskit import QuantumCircuit
from test_conditionals import _program

from superopt import conditionals as C
from superopt import conversion_proof as P
from superopt import feedforward as F


@pytest.mark.parametrize("seed", range(30))
def test_every_conversion_is_proved(seed):
    circuit, _ = _program(random.Random(500 + seed))
    split, proofs = F.one_qubit_conditionals(circuit), {}
    P.check_separate(circuit, split)
    F.gate_versions(split, 100, proofs)
    for args in proofs.values():
        P.check(*args)
    proofs.clear()
    C.versions(circuit, 100, proofs)
    for args in proofs.values():
        P.check(*args)
    splits = {}
    P.check(circuit, C.simple(circuit, splits), None, splits, True)


def _deferred(angle=0.7, control=0, late=True):
    qc = QuantumCircuit(2, 1)
    if not late:
        qc.measure(0, 0)
    qc.rz(angle / 2, 1)
    qc.cx(control, 1 - control)
    qc.rz(-angle / 2, 1)
    qc.cx(control, 1 - control)
    if late:
        qc.measure(0, 0)
    return qc


def test_deferred_measurement():
    qc = QuantumCircuit(2, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.rz(0.7, 1)
    P.check(qc, _deferred())
    P.check(qc, _deferred(late=False))
    P.check(qc, _deferred(0.7 + 4 * math.pi))
    unread = QuantumCircuit(2, 1)
    unread.compose(_deferred(), inplace=True)
    unread.data.pop()                                           # without the readout
    for wrong in (_deferred(0.7 + 1e-6), _deferred(-0.7), _deferred(control=1), unread):
        with pytest.raises(P.NotProved):
            P.check(qc, wrong)


def test_the_environment_counts():
    """A reset, a readout that is thrown away, and nothing are three things, of which the first two differ in the qubit and the third keeps coherence."""
    nothing, read = QuantumCircuit(1, 1), QuantumCircuit(1, 1)
    read.measure(0, 0)
    read.reset(0)
    reset = QuantumCircuit(1, 1)
    reset.reset(0)
    twice = QuantumCircuit(1, 1)
    twice.reset(0)
    twice.reset(0)
    P.check(reset, twice)
    for a, b in ((nothing, reset), (read, reset), (nothing, read)):
        with pytest.raises(P.NotProved):
            P.check(a, b)


def test_a_wrong_hint_proves_nothing():
    qc = QuantumCircuit(2, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.rx(0.4, 1)
    splits = {}
    new, where, _ = C.replace(qc, splits=splits)
    P.check(qc, new, where, splits)
    for bits, truth, steps in [splits[1][0]]:
        for hint in ([(bits, tuple(1 - t for t in truth), steps)], [(bits, truth, steps[:-1])], [(bits, truth, steps + [("core", {1: 0.1})])]):
            with pytest.raises(P.NotProved):
                P.check(qc, new, where, {1: hint})
    with pytest.raises(P.NotProved):
        P.check(qc, new, where[::-1], splits)
