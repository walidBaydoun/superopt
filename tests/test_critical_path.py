"""The step on the slowest path (superopt/critical_path.py): every result ends earlier on the device's clock, is equal to its input by an independent
simulation and stays on the couplers; its proof passes, and a proof or a circuit with one thing changed does not."""
import cmath
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit.library import CXGate, CZGate, SXGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import InstructionProperties, Target
from test_mapping_search import timed
from test_physical_search import EDGES, small_target
from test_search_rewrite import alternatives, table  # noqa: F401 (fixtures)

from superopt import critical_path as C
from superopt import native
from superopt.critical_path import check, shorten
from superopt.kingston import TARGET
from superopt.parity import CX, CZ, H, OTHER, RZ, X
from superopt.time_search import search_times

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / part) for part in ("experiments/v2", "benchmarks")]
import dynamic_pairs as D  # noqa: E402
import hardware as hw  # noqa: E402

pytestmark = pytest.mark.skipif(native.library() is None, reason="needs the compiled library")
HARDER = ({}, {"rounds": 4, "loose": 20})               # the usual effort, and one with other orders of the circuit and steps without a gain
ANGLES = [0.3, -0.3, 1.1, math.pi / 4, math.pi / 2, math.pi, -math.pi / 4]


def device_circuit(seed, gates=60, n=5, dynamic=False):
    """Random gates of the device on small_target's couplers among the first n qubits, with many CNOTs in a row, as routed circuits have them."""
    rng = random.Random(seed)
    edges = [e for e in EDGES if max(e) < n]
    qc = QuantumCircuit(7, 3 if dynamic else 0)
    names = ["cx"] * 6 + ["cz", "cz", "swap", "rz", "rz", "sx", "x", "h"] + ["measure", "reset", "if", "if", "store", "barrier"] * dynamic
    for _ in range(gates):
        g, (a, b), q, c = rng.choice(names), rng.choice(edges), rng.randrange(n), rng.randrange(3)
        if rng.random() < 0.5:
            a, b = b, a
        if g in ("cx", "swap"):
            for x, y in ((a, b), (b, a), (a, b))[:1 if g == "cx" else 3]:
                for part in (0, 1, 2):
                    if part == 1:
                        qc.cz(x, y)
                    else:
                        qc.rz(math.pi / 2, y), qc.sx(y), qc.rz(math.pi / 2, y)
        elif g == "cz":
            qc.cz(a, b)
        elif g == "h":
            qc.rz(math.pi / 2, q), qc.sx(q), qc.rz(math.pi / 2, q)
        elif g == "rz":
            qc.rz(rng.choice(ANGLES), q)
        elif g == "measure":
            qc.measure(q, c)
        elif g == "if":
            with qc.if_test((qc.clbits[c], rng.randrange(2))) as other:
                rng.choice([qc.x, qc.sx])(q)
            if rng.random() < 0.3:
                with other:
                    qc.cz(a, b)
        elif g == "store":
            qc.store(qc.clbits[c], qc.clbits[(c + 1) % 3])
        elif g == "barrier":
            qc.barrier(a, b)
        else:
            getattr(qc, g)(q)
    return qc


def on_couplers(circuit, target):
    return all(tuple(circuit.find_bit(q).index for q in i.qubits) in target["cz"] for i in circuit.data if i.operation.name == "cz")


@pytest.mark.parametrize("seed", range(40))
def test_equal_proved_and_shorter(seed):
    target, qc = small_target(), device_circuit(seed, 10 + 3 * seed, 3 + seed % 5)
    found = shorten(qc, target, seed, **HARDER[seed % 2])
    if found is None:
        return
    out, proof = found
    check(*proof)
    assert Operator(out).equiv(Operator(qc), atol=1e-7)
    assert out.estimate_duration(target) < qc.estimate_duration(target)
    assert set(out.count_ops()) <= {"rz", "sx", "x", "cz"} and on_couplers(out, target)


def test_it_finds_something():
    assert sum(shorten(device_circuit(seed), small_target(), seed) is not None for seed in range(10)) >= 8


def on_a_path(small, start):
    """A circuit on small_target's first four qubits, which are a path, on the device's qubits from `start` on. The bits stay the same objects."""
    qc = QuantumCircuit(TARGET.num_qubits)
    qc.add_bits(small.clbits)
    for inst in small.data:
        qc.append(inst.operation, [start + small.find_bit(q).index for q in inst.qubits], inst.clbits)
    return qc


PATHS = [q for q in range(TARGET.num_qubits - 3) if all((q + i, q + i + 1) in TARGET["cz"] for i in range(3))]


def outcomes(circuit, start, seed):
    """The joint distribution of all bits and of a measurement of every qubit in a random basis, from a random product state: some mistakes do not show
    from |0...0>."""
    rng, qc = random.Random(seed), QuantumCircuit(4)
    qc.add_bits(circuit.clbits)
    qc.add_register(ClassicalRegister(4))
    for q in range(4):
        qc.u(rng.uniform(0, 3), rng.uniform(0, 6), 0, q)
    for inst in circuit.data:
        qc.append(inst.operation, [circuit.find_bit(q).index - start for q in inst.qubits], inst.clbits)
    for q in range(4):
        qc.u(rng.uniform(0, 3), rng.uniform(0, 6), rng.uniform(0, 6), q)
        qc.measure(q, circuit.num_clbits + q)
    return D.distribution(qc, range(qc.num_clbits))


@pytest.mark.parametrize("seed", range(60))
def test_dynamic_circuits_do_the_same_and_end_earlier(seed):
    """Measurements, resets, conditionals, copies of bits; the search's clock is that of benchmarks/hardware.py."""
    start = PATHS[seed % len(PATHS)]
    qc = on_a_path(device_circuit(seed, 20 + seed, 4, True), start)
    before, after, *_ = C._search(qc, TARGET, seed, **HARDER[seed % 2])
    assert before <= round(hw.duration(qc) * 1e9)       # pulses side by side are one pulse for the search
    found = shorten(qc, TARGET, seed, **HARDER[seed % 2])
    if found is None:
        assert after == before
        return
    out, proof = found
    check(*proof)
    assert after == round(hw.duration(out) * 1e9) < before and on_couplers(out, TARGET)
    assert C._search(out, TARGET, seed)[0] == after
    assert D.distance(outcomes(qc, start, seed), outcomes(out, start, seed)) < 1e-9


@pytest.mark.parametrize("seed", range(20))
def test_before_routing(seed):
    """Any two qubits may meet, and other gates on one qubit are read as well."""
    rng, qc = random.Random(seed), QuantumCircuit(5)
    for _ in range(60):
        g, (a, b) = rng.choice(["cx"] * 5 + ["h", "t", "ry", "u", "swap"]), rng.sample(range(5), 2)
        if g in ("cx", "swap"):
            getattr(qc, g)(a, b)
        elif g == "ry":
            qc.ry(rng.choice(ANGLES), a)
        elif g == "u":
            qc.u(rng.choice(ANGLES), rng.choice(ANGLES), 0.2, a)
        else:
            getattr(qc, g)(a)
    out, proof = shorten(qc, small_target(), seed, routed=False)
    check(*proof)
    assert Operator(out).equiv(Operator(qc), atol=1e-7)
    assert shorten(qc, small_target(), seed) is None        # but as a routed circuit it is refused: most of its gates have no coupler


def test_what_the_target_does_not_know_is_left_alone():
    qc = QuantumCircuit(3)
    qc.cz(0, 1), qc.sx(0), qc.ccx(0, 1, 2), qc.cz(0, 1)
    assert shorten(qc, small_target()) is None and shorten(qc, small_target(), routed=False) is None
    assert shorten(QuantumCircuit(2), small_target()) is None


def test_another_target_is_left_alone():
    """No CZ on it at all, or no times."""
    qc = QuantumCircuit(3)
    for q in (0, 1, 0, 1):
        qc.cz(q, q + 1), qc.sx(q)
    other, timeless = Target(num_qubits=3), Target(num_qubits=3)
    other.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=1e-7), (1, 2): InstructionProperties(duration=1e-7)})
    timeless.add_instruction(CZGate(), {(0, 1): None, (1, 2): None})
    timeless.add_instruction(SXGate(), {(q,): None for q in range(3)})
    for target in (other, timeless):
        assert shorten(qc, target) is None and shorten(qc, target, routed=False) is None


# ---------- the proof ----------

def matrix(ops, n, others=()):
    """The unitary of a list of ops; others[k] is a matrix on the wires of other number k."""
    one = {H: np.array([[1, 1], [1, -1]]) / math.sqrt(2), X: np.array([[0, 1], [1, 0]])}
    u = np.eye(2**n, dtype=complex).reshape([2] * (2 * n))

    def on(m, qs):
        nonlocal u
        k = len(qs)
        u = np.moveaxis(np.tensordot(m.reshape([2] * (2 * k)), u, (range(k, 2 * k), qs)), range(k), qs)
    for kind, a, b, angle in ops:
        if kind == RZ:
            on(np.diag([1, cmath.exp(1j * angle)]), [a])
        elif kind == CZ:
            on(np.diag([1, 1, 1, -1]), [a, b])
        elif kind == CX:
            on(np.eye(4)[[0, 1, 3, 2]], [a, b])
        elif kind == OTHER:
            on(*others[b])
        else:
            on(one[kind], [a])
    return u.reshape(2**n, 2**n)


def same(u, v):
    return abs(abs(np.vdot(u, v)) - len(u)) < 1e-9 * len(u)


def random_unitary(rng, k):
    return np.linalg.qr(np.array([[rng.gauss(0, 1) + 1j * rng.gauss(0, 1) for _ in range(2**k)] for _ in range(2**k)]))[0]


def form(ops, wires):
    czs, met, rx, rz, stops = C._normal(ops, wires)
    angle = lambda t: round(math.remainder(t, 2 * math.pi) % (2 * math.pi - 1e-7), 6)                   # noqa: E731
    return frozenset(czs), frozenset(met), frozenset((k, angle(t)) for k, t in rx.items()), frozenset((k, angle(t)) for k, t in rz.items() if angle(t)), frozenset(stops)


TWO = [(H, 0, 0, 0.0), (H, 1, 0, 0.0), (X, 0, 0, 0.0), (RZ, 0, 0, math.pi / 4), (CZ, 0, 1, 0.0), (OTHER, 0, 0, 0.0), (OTHER, 0, 1, 0.0)]
THREE = [(H, 1, 0, 0.0), (X, 1, 0, 0.0), (RZ, 1, 0, math.pi / 2), (CZ, 0, 1, 0.0), (CZ, 1, 2, 0.0), (CZ, 0, 2, 0.0), (OTHER, 0, 1, 0.0)]


@pytest.mark.parametrize("n, ops", [(2, TWO), (3, THREE)])
def test_one_normal_form_means_one_circuit(n, ops):
    """All 19,607 lists of up to five of these ops: two that have the same normal form are the same unitary, whatever the two others are."""
    rng = random.Random(5)
    wires, others = [[0], [0, 1]], [(random_unitary(rng, 1), [0]), (random_unitary(rng, 2), [0, 1])]
    steps, seen, lists, merged = [matrix([op], n, others) for op in ops], {}, [((), np.eye(2**n, dtype=complex))], 0
    for _ in range(5):
        longer = []
        for done, u in lists:
            for op, m in zip(ops, steps):
                now, v = (*done, op), m @ u
                first = seen.setdefault(form(now, wires), v)
                assert same(first, v), now
                merged += first is not v
                longer.append((now, v))
        lists = longer
    assert merged > 5000 and len(lists) == 7**5


def shuffled(rng, ops, wires, n):
    """The same circuit, written differently: pairs that cancel go in, and neighbours that commute change places."""
    ops = list(ops)
    for _ in range(40):
        i, q = rng.randrange(len(ops) + 1), rng.randrange(n)
        pick = rng.random()
        if pick < 0.1:
            ops[i:i] = rng.choice([[(H, q, 0, 0.0)] * 2, [(X, q, 0, 0.0)] * 2, [(RZ, q, 0, 0.7), (RZ, q, 0, -0.7)], [(X, q, 0, 0.0), (H, q, 0, 0.0), (RZ, q, 0, math.pi), (H, q, 0, 0.0)],
                                   [(RZ, q, 0, math.pi / 2), (H, q, 0, 0.0), (RZ, q, 0, math.pi / 2), (H, q, 0, 0.0), (RZ, q, 0, math.pi / 2), (H, q, 0, 0.0)]])
        elif i + 1 < len(ops):
            (k, a, b, t), (k2, a2, b2, t2) = first, second = ops[i:i + 2]
            on = lambda op: set(op[1:3] if op[0] == CZ else wires[op[2]] if op[0] == OTHER else op[1:2])           # noqa: E731
            if not on(first) & on(second) or {k, k2} <= {RZ, CZ}:
                ops[i:i + 2] = second, first
            elif k == X and k2 == CZ:
                ops[i:i + 2] = second, first, (RZ, b2 if a == a2 else a2, 0, math.pi)
            elif k == X and k2 == RZ:
                ops[i:i + 2] = (RZ, a, 0, -t2), first
    return ops


@pytest.mark.parametrize("seed", range(60))
def test_the_same_circuit_written_differently(seed):
    rng, wires = random.Random(seed), [[0], [1, 2], [2]]
    ops = []
    for _ in range(rng.randrange(5, 60)):
        kind, (a, b) = rng.choice([H, H, RZ, RZ, X, CZ, CZ, CZ]), rng.sample(range(3), 2)
        ops.append((kind, a, b if kind == CZ else 0, rng.choice(ANGLES) if kind == RZ else 0.0))
    for k in range(3):
        ops.insert(rng.randrange(len(ops) + 1), (OTHER, wires[k][0], k, 0.0))
    other = shuffled(rng, ops, wires, 3)
    others = [(random_unitary(rng, len(w)), w) for w in wires]
    u = matrix(ops, 3, others)
    assert same(u, matrix(other, 3, others))
    C._joined(ops, other, wires)
    for _ in range(20):                                 # one op changed or left out
        i = rng.randrange(len(other))
        kind, a, b, angle = other[i]
        worse = other[:i] + rng.choice([[], [(kind, a, b, angle + 0.5)] if kind == RZ else [(X if kind == H else H, a, 0, 0.0)]]) + other[i + 1:]
        if kind == OTHER or same(u, matrix(worse, 3, others)):
            continue
        with pytest.raises(ValueError):
            C._joined(ops, worse, wires)


@pytest.mark.parametrize("seed", range(20))
def test_damaged_proofs_and_outputs_are_refused(seed):
    rng, target = random.Random(seed), small_target()
    qc = device_circuit(seed, 60, 5)
    out, (circuit, (sizes, ints, angles), _) = shorten(qc, target, seed)
    used = sum(sizes[4::6]) + sum(sizes[5::6])          # after these comes the circuit at the end, which the check does not read
    for _ in range(15):
        i, worse_ints, worse_angles = rng.randrange(used), list(ints), list(angles)
        if ints[3 * i] == RZ:
            worse_angles[i] += 0.1
        elif ints[3 * i] in (H, X):
            worse_ints[3 * i] = H + X - ints[3 * i]
        else:
            worse_ints[3 * i] = CX + CZ - ints[3 * i]
        with pytest.raises(ValueError):
            check(circuit, (sizes, worse_ints, worse_angles), out)
    for _ in range(15):
        i, worse = rng.randrange(len(out.data)), out.copy_empty_like()
        for k, inst in enumerate(out.data):
            if k != i:
                worse.append(inst)
            elif inst.operation.name == "rz" and rng.random() < 0.5:
                worse.rz(inst.operation.params[0] + 0.1, inst.qubits[0])
        with pytest.raises(ValueError):
            check(circuit, (sizes, ints, angles), worse)


def test_a_conditional_keeps_its_condition_and_its_place():
    qc = QuantumCircuit(7, 2)
    qc.sx(0), qc.measure(0, 0), qc.measure(1, 1)
    for q in (0, 1, 0, 1, 0, 1):
        qc.cz(q, q + 1), qc.sx(q + 1), qc.rz(1.0, q + 1), qc.sx(q + 1), qc.cz(q, q + 1), qc.sx(q + 1)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(2)
    qc.cz(1, 2)
    target = small_target()
    before, after, *_ = C._search(qc, target)
    out, proof = shorten(qc, target)
    check(*proof)
    assert after < before
    other, moved = out.copy_empty_like(), out.copy_empty_like()
    for inst in out.data:
        if inst.operation.name == "if_else":
            with other.if_test((other.clbits[1], 1)):
                other.x(2)
            continue
        other.append(inst)
    for inst in [i for i in out.data if i.operation.name == "if_else"] + [i for i in out.data if i.operation.name != "if_else"]:
        moved.append(inst)
    for wrong in (other, moved):
        with pytest.raises(ValueError):
            check(*proof[:2], wrong)


def test_tiny_angles():
    """An angle off by rounding: a word of many pulses that comes close to a plain rotation once gave an angle wrong in the sixth digit."""
    target, rng = small_target(), random.Random(0)
    for seed in range(40):
        qc = QuantumCircuit(7)
        for inst in device_circuit(seed, 50, 5).data:
            if inst.operation.name == "rz":
                qc.rz(inst.operation.params[0] + rng.choice([-1, 1]) * 10 ** rng.uniform(-13, -10.5), inst.qubits[0]._index)
            else:
                qc.append(inst.operation, [q._index for q in inst.qubits])
        found = shorten(qc, target, seed)
        if found:
            check(*found[1])
            assert Operator(found[0]).equiv(Operator(qc), atol=1e-7)


# ---------- in the optimizer ----------

@pytest.mark.parametrize("seed", range(3))
def test_in_the_joint_search(table, alternatives, seed):  # noqa: F811
    target, qc = small_target(), QuantumCircuit(4, 4)
    qc.h(range(4))
    for a, b, c in ((0, 1, 2), (1, 2, 3), (0, 1, 2), (3, 2, 0)):
        qc.ccx(a, b, c)
        qc.t(c)
    qc = qc.decompose()
    qc.measure(range(4), range(4))
    _, plain, _ = search_times(qc, target, seed, table, alternatives, timed(target), effort=0.02)
    out, end, report = search_times(qc, target, seed, table, alternatives, timed(target), effort=0.02, critical=True)
    assert end < plain and report["best"]["critical"] and report["unproved"] == 0
    assert end == pytest.approx(out.estimate_duration(target)) and on_couplers(out, target)
    assert D.distance(D.distribution(qc, range(4)), D.distribution(out, range(4))) < 1e-9


def test_threads_do_not_change_the_result(table, alternatives, monkeypatch):  # noqa: F811
    qc = QuantumCircuit(5)
    for a, b in ((0, 1), (1, 2), (3, 4), (0, 3), (2, 4), (1, 4), (0, 2)):
        qc.cp(0.4, a, b), qc.h(b)
    qc.measure_all()
    ends = []
    for threads in ("1", "4"):
        monkeypatch.setenv("SUPEROPT_THREADS", threads)
        out, end, report = search_times(qc.decompose(), small_target(), 1, table, alternatives, timed(small_target()), effort=0.02, critical=True)
        ends.append((end, out.count_ops(), [(c["version"], c["time"]) for c in report["candidates"]]))
    assert ends[0] == ends[1]


def test_without_the_library(monkeypatch):
    qc = device_circuit(0)
    monkeypatch.setattr(C, "library", lambda: None)
    assert shorten(qc, small_target()) is None
