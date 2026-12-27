"""superopt/time_order.py: conditionals start in the written order, and a circuit written in time order loses nothing."""
import random

import pytest
from qiskit import QuantumCircuit

import benchmarks.hardware as hw
from superopt.time_order import in_time_order, same_circuit, serial_duration

A, B = next(q for q in hw.TARGET["cz"])                     # a coupled pair
FAR = [q for q in range(hw.TARGET.num_qubits) if q not in (A, B)][:2]
NS = 1e-9


def conditional(c, bit, q, gate="x"):
    with c.if_test((c.clbits[bit], 1)):
        getattr(c, gate)(q) if gate != "rz" else c.rz(1.0, q)


def two_rounds():
    """Two rounds of feed-forward on separate qubits, the second conditional of the first bit written after the second round's."""
    c = QuantumCircuit(hw.TARGET.num_qubits, 3)
    c.measure(A, 0)
    c.measure(FAR[0], 1)
    conditional(c, 0, B)
    c.measure(B, 2)
    conditional(c, 2, A)
    conditional(c, 1, FAR[1])                               # its bit is ready after the first round
    c.sx(FAR[1])
    c.measure(FAR[1], 1)
    return c


def random_circuit(seed):
    rng, c = random.Random(seed), QuantumCircuit(hw.TARGET.num_qubits, 3)
    for _ in range(40):
        kind, q = rng.choice(["sx", "rz", "cz", "measure", "if", "if", "reset", "barrier"]), rng.choice([A, B, *FAR])
        if kind == "sx":
            c.sx(q)
        elif kind == "rz":
            c.rz(rng.random(), q)
        elif kind == "cz":
            c.cz(A, B)
        elif kind == "measure":
            c.measure(q, rng.randrange(3))
        elif kind == "reset":
            c.reset(q)
        elif kind == "barrier":
            c.barrier(A, FAR[0])
        else:
            conditional(c, rng.randrange(3), q, rng.choice(["x", "sx", "rz"]))
    return c


def test_a_conditional_waits_for_those_written_earlier():
    c = two_rounds()
    late = serial_duration(c, hw.TARGET) - hw.duration(c)
    assert late > 2000 * NS                                 # a whole readout
    assert serial_duration(in_time_order(c, hw.TARGET), hw.TARGET) == pytest.approx(hw.duration(c), abs=1e-3 * NS)


@pytest.mark.parametrize("seed", range(40))
def test_time_order_is_the_same_circuit_and_as_short_as_the_usual_schedule(seed):
    c = random_circuit(seed)
    out = in_time_order(c, hw.TARGET)
    assert same_circuit(c, out)
    assert hw.duration(out) == pytest.approx(hw.duration(c), abs=1e-3 * NS)
    assert hw.duration(c) <= serial_duration(c, hw.TARGET) + 1e-3 * NS
    if not c.count_ops().get("barrier"):                    # the schedule ignores barriers, the order keeps them
        assert serial_duration(out, hw.TARGET) == pytest.approx(hw.duration(c), abs=1e-3 * NS)


def test_without_conditionals_both_times_agree():
    c = QuantumCircuit(hw.TARGET.num_qubits, 2)
    c.sx(A), c.cz(A, B), c.measure(A, 0), c.sx(A), c.measure(B, 1)
    assert serial_duration(c, hw.TARGET) == pytest.approx(hw.duration(c), abs=1e-3 * NS)


def test_same_circuit_sees_a_real_change():
    a, b = QuantumCircuit(2, 1), QuantumCircuit(2, 1)
    a.x(0), a.measure(0, 0)
    b.measure(0, 0), b.x(0)
    assert not same_circuit(a, b)
    c, d = QuantumCircuit(2, 1), QuantumCircuit(2, 1)       # a condition's bit counts as a wire
    c.measure(0, 0), conditional(c, 0, 1)
    conditional(d, 0, 1), d.measure(0, 0)
    assert not same_circuit(c, d)
