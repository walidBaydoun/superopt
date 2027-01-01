"""superopt/time_order.py: conditionals start in the written order, and a circuit written in time order loses nothing."""
import os
import random
import sys

import pytest
from qiskit import QuantumCircuit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks"))
import hardware as hw  # noqa: E402

from superopt.time_order import T_BRANCH, _schedule, in_time_order, same_circuit, written_duration  # noqa: E402
from test_search_rewrite import alternatives, table  # noqa: E402, F401 (fixtures)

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


def free(c):
    """The length when conditionals need not wait for those written earlier."""
    return _schedule(c, hw.TARGET, False, hw.T_FF, hw.T_COPY, T_BRANCH)[1]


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
    late = written_duration(c, hw.TARGET) - free(c)
    assert late > 2000 * NS                                 # a whole readout
    assert written_duration(in_time_order(c, hw.TARGET), hw.TARGET) == pytest.approx(free(c), abs=1e-3 * NS)


@pytest.mark.parametrize("seed", range(40))
def test_time_order_is_the_same_circuit_and_never_waits(seed):
    c = random_circuit(seed)
    out = in_time_order(c, hw.TARGET)
    assert same_circuit(c, out)
    assert hw.duration(out) == pytest.approx(hw.duration(c), abs=1e-3 * NS)
    assert hw.duration(c) <= free(c) + 1e-3 * NS <= written_duration(c, hw.TARGET) + 2e-3 * NS
    if not c.count_ops().get("barrier"):                    # the schedule ignores barriers, the order keeps them
        assert written_duration(out, hw.TARGET) == pytest.approx(free(c), abs=1e-3 * NS)


@pytest.mark.parametrize("seed", range(12))
def test_time_order_gives_the_same_answers(seed):
    """Exact output distribution, on four qubits, by an independent simulator (benchmarks/program_sim.py is not used)."""
    from qiskit_aer import AerSimulator
    small, big = QuantumCircuit(4, 3), random_circuit(seed)
    place = {A: 0, B: 1, FAR[0]: 2, FAR[1]: 3}
    outs = []
    for circ in (big, in_time_order(big, hw.TARGET)):
        c = small.copy()
        for i in circ.data:
            c.append(i.operation, [place[circ.find_bit(q).index] for q in i.qubits], [circ.find_bit(b).index for b in i.clbits])
        c.save_density_matrix()
        outs.append(c)
    shots = 1500
    a, b = (AerSimulator(method="density_matrix", seed_simulator=1).run(c, shots=shots).result().data()["density_matrix"].data for c in outs)
    assert abs(a - b).max() < 0.1


def test_conditionals_that_read_one_bit_may_change_places():
    c = QuantumCircuit(hw.TARGET.num_qubits, 3)
    c.measure(A, 0)
    for _ in range(50):
        conditional(c, 0, B)                                # keeps B busy
    conditional(c, 0, FAR[0])                               # reads the same bit, on a free qubit
    c.measure(FAR[0], 1)
    conditional(c, 1, FAR[1])
    out = in_time_order(c, hw.TARGET)
    assert same_circuit(c, out)
    assert written_duration(out, hw.TARGET) == pytest.approx(free(c), abs=1e-3 * NS)
    assert free(c) < written_duration(c, hw.TARGET) - 1000 * NS


def test_entering_and_leaving_a_conditional_takes_time():
    c = QuantumCircuit(hw.TARGET.num_qubits, 1)
    c.measure(A, 0), conditional(c, 0, B), conditional(c, 0, B), c.sx(B)
    assert written_duration(c, hw.TARGET) - hw.duration(c) == pytest.approx(3 * T_BRANCH, abs=1e-3 * NS)


def test_without_conditionals_both_times_agree():
    c = QuantumCircuit(hw.TARGET.num_qubits, 2)
    c.sx(A), c.cz(A, B), c.measure(A, 0), c.sx(A), c.measure(B, 1)
    assert written_duration(c, hw.TARGET) == pytest.approx(hw.duration(c), abs=1e-3 * NS)


def test_same_circuit_sees_a_real_change():
    a, b = QuantumCircuit(2, 1), QuantumCircuit(2, 1)
    a.x(0), a.measure(0, 0)
    b.measure(0, 0), b.x(0)
    assert not same_circuit(a, b)
    c, d = QuantumCircuit(2, 1), QuantumCircuit(2, 1)       # a condition's bit counts as a wire
    c.measure(0, 0), conditional(c, 0, 1)
    conditional(d, 0, 1), d.measure(0, 0)
    assert not same_circuit(c, d)
    e, f = QuantumCircuit(1, 2), QuantumCircuit(1, 2)       # which bit is read
    e.measure(0, 0), conditional(e, 0, 0)
    f.measure(0, 0), conditional(f, 1, 0)
    assert not same_circuit(e, f)


def test_an_empty_conditional_is_kept():
    """O3 can leave a conditional without a qubit."""
    def circ(bit):
        c = QuantumCircuit(hw.TARGET.num_qubits, 2)
        c.measure(A, 0), c.measure(B, 1)
        c.if_test((c.clbits[bit], 1), QuantumCircuit(0), [], []), conditional(c, 0, FAR[0])
        return c
    assert same_circuit(circ(0), in_time_order(circ(0), hw.TARGET))
    assert not same_circuit(circ(0), circ(1))


def test_the_optimizer_writes_its_output_in_time_order(table, alternatives):  # noqa: F811
    """Two chains of feed-forward on separate qubits, written one after the other."""
    from superopt.time_search import search_times
    c = QuantumCircuit(4, 6)
    for a, b, first in ((0, 1, 0), (2, 3, 3)):
        for k in range(first, first + 3):
            c.ry(0.7 + k, b), c.cx(b, a), c.measure(a, k), conditional(c, k, b, "h"), c.reset(a)
    times, outs = [], []
    for on in (False, True):
        out, end, _ = search_times(c, hw.TARGET, 0, table, alternatives, effort=0.02, measure=lambda x: (x, hw.duration(x)), time_order=on)
        times.append(end), outs.append(out)
    assert times[0] == times[1] and same_circuit(*outs)
    assert written_duration(outs[1], hw.TARGET) == pytest.approx(free(outs[1]), abs=1e-3 * NS)
    assert outs[0].count_ops()["if_else"] >= 6
    assert written_duration(outs[1], hw.TARGET) < written_duration(outs[0], hw.TARGET) - 100 * NS


def test_conditionals_without_a_qubit_may_change_places_but_not_pass_a_write_of_their_bit():
    from qiskit.circuit import IfElseOp

    def circ(first, second, late=False):
        c = QuantumCircuit(156, 2)
        c.measure(0, 0)
        c.measure(4, 1)

        def empty(b):
            c.append(IfElseOp((c.clbits[b], 1), QuantumCircuit([], [c.clbits[b]])), [], [c.clbits[b]])
        empty(first)
        if late:
            c.measure(0, 0)
        empty(second)
        if not late:
            c.measure(0, 0)
        return c
    assert same_circuit(circ(0, 1), circ(1, 0))
    assert not same_circuit(circ(1, 0), circ(1, 0, late=True))
    assert not same_circuit(circ(0, 1), circ(1, 1))
    assert same_circuit(circ(0, 1), in_time_order(circ(0, 1), hw.TARGET))
