"""The deferred-measurement lowering is the same channel as the circuit it lowers."""
import itertools

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.classical import expr

from qiskit.circuit.library import XGate
from qiskit.quantum_info import Operator

from superopt.deferred import Unsupported, _value, lower, lowered_pair


def _full(op, qargs, n):
    qc = QuantumCircuit(n)
    qc.append(op, qargs)
    return Operator(qc).data


def channel(circuit, rho):
    """Dense cq-channel of a dynamic circuit: {bit values: unnormalized data state}."""
    n, m = circuit.num_qubits, circuit.num_clbits
    states = {(0,) * m: rho}
    return _run(circuit, states, list(range(n)), list(range(m)), n)


def _bit(n, q):
    return (np.arange(2 ** n) >> q) & 1


def _add(out, b, X):
    out[b] = out[b] + X if b in out else X


def _run(circuit, states, qmap, cmap, n):
    for inst in circuit.data:
        op = inst.operation
        qs = [qmap[circuit.find_bit(x).index] for x in inst.qubits]
        cs = [cmap[circuit.find_bit(x).index] for x in inst.clbits]
        out = {}
        if op.name == "measure":
            for b, X in states.items():
                for v in (0, 1):
                    P = np.diag((_bit(n, qs[0]) == v).astype(float))
                    nb = list(b)
                    nb[cs[0]] = v
                    _add(out, tuple(nb), P @ X @ P)
        elif op.name == "reset":
            P0 = np.diag((_bit(n, qs[0]) == 0).astype(float))
            P1 = np.diag((_bit(n, qs[0]) == 1).astype(float))
            Xq = _full(XGate(), [qs[0]], n)
            for b, X in states.items():
                _add(out, b, P0 @ X @ P0 + Xq @ P1 @ X @ P1 @ Xq)
        elif op.name == "store":
            dst = cmap[circuit.find_bit(op.lvalue.var).index]
            for b, X in states.items():
                v = int(bool(_value(circuit, op.rvalue, {i: b[cmap[i]] for i in range(circuit.num_clbits)})))
                nb = list(b)
                nb[dst] = v
                _add(out, tuple(nb), X)
        elif op.name == "if_else":
            inner_q = [qmap[circuit.find_bit(x).index] for x in inst.qubits]
            inner_c = [cmap[circuit.find_bit(x).index] for x in inst.clbits]
            for b, X in states.items():
                taken = _value(circuit, op.condition, {i: b[cmap[i]] for i in range(circuit.num_clbits)})
                body = op.blocks[0] if taken else (op.blocks[1] if len(op.blocks) > 1 else None)
                res = {b: X} if body is None else _run(body, {b: X}, inner_q, inner_c, n)
                for nb, Y in res.items():
                    _add(out, nb, Y)
        else:
            U = _full(op, qs, n)
            for b, X in states.items():
                _add(out, b, U @ X @ U.conj().T)
        states = out
    return states


def lowered_channel(lowered, n, m, rho, U=None):
    """The lowered circuit on rho (x) |0..0>, bit qubits read, other extra qubits traced out."""
    N = lowered.num_qubits
    if U is None:
        U = Operator(lowered).data
    V = U[:, :2 ** n]                      # extra qubits (the high ones) start in |0>
    out = V @ rho @ V.conj().T
    T = out.reshape([2] * (2 * N))         # axes: out bits N-1..0, then in bits N-1..0
    res = {}
    g = N - n - m
    for vals in itertools.product((0, 1), repeat=m):
        idx = [slice(None)] * (2 * N)
        for c, v in enumerate(vals):       # qubit n+c is axis N-1-(n+c)
            idx[N - 1 - (n + c)] = v
            idx[2 * N - 1 - (n + c)] = v
        A = T[tuple(idx)]                  # axes: garbage (g), data (n), garbage (g), data (n)
        A = A.reshape(2 ** g, 2 ** n, 2 ** g, 2 ** n)
        res[vals] = np.einsum("gagb->ab", A)
    return res


def same_channel(circuit, lowered, n, m):
    """Equal on every input |i><j| (a basis of the data operators), within 1e-9."""
    U = Operator(lowered).data
    for i in range(2 ** n):
        for j in range(2 ** n):
            rho = np.zeros((2 ** n, 2 ** n), dtype=complex)
            rho[i, j] = 1
            a, b = channel(circuit, rho), lowered_channel(lowered, n, m, rho, U)
            for key in set(a) | set(b):
                x = a.get(key, 0)
                y = b.get(key, 0)
                if not np.allclose(x, y, atol=1e-9):
                    return False
    return True


def random_circuit(rng, n=2, m=2, depth=9):
    qc = QuantumCircuit(n, m)
    c = qc.clbits
    for _ in range(depth):
        kind = rng.choice(["1q", "cx", "measure", "reset", "if", "ifelse", "store"],
                          p=[0.25, 0.15, 0.15, 0.1, 0.15, 0.1, 0.1])
        q = int(rng.integers(n))
        if kind == "1q":
            getattr(qc, str(rng.choice(["h", "s", "sdg", "t", "tdg", "x", "z"])))(q)
        elif kind == "cx":
            qc.cx(0, 1)
        elif kind == "measure":
            qc.measure(q, int(rng.integers(m)))
        elif kind == "reset":
            qc.reset(q)
        elif kind == "store":
            src = expr.lift(c[int(rng.integers(m))])
            if rng.random() < 0.5:
                src = expr.logic_not(src)
            qc.store(c[int(rng.integers(m))], src)
        else:
            cond = rng.choice(["bit", "tuple0", "not", "xor", "and"])
            b = c[int(rng.integers(m))]
            cond = {"bit": expr.lift(b), "tuple0": (b, 0), "not": expr.logic_not(b),
                    "xor": expr.bit_xor(c[0], c[1]), "and": expr.bit_and(c[0], c[1])}[str(cond)]
            gate = str(rng.choice(["x", "z", "h", "s", "t"]))
            if kind == "if":
                with qc.if_test(cond):
                    getattr(qc, gate)(q)
            else:
                with qc.if_test(cond) as else_:
                    getattr(qc, gate)(q)
                with else_:
                    qc.cx(q, 1 - q)
    return qc


@pytest.mark.parametrize("seed", range(40))
def test_lowering_is_the_same_channel(seed):
    rng = np.random.default_rng(seed)
    qc = random_circuit(rng)
    low, n, m = lower(qc)
    if low.num_qubits > 10:
        pytest.skip("too wide for the dense check")
    assert not {i.operation.name for i in low.data} & {"measure", "reset", "if_else", "store"}
    assert same_channel(qc, low, n, m)


def test_lowering_detects_a_changed_channel():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    bad = qc.copy()
    bad.z(1)
    low, n, m = lower(bad)
    assert same_channel(bad, low, n, m)
    assert not same_channel(qc, low, n, m)


def test_pair_has_one_width_and_layout():
    a = QuantumCircuit(2, 2)
    a.measure(0, 0)
    a.reset(0)
    a.measure(1, 1)
    b = QuantumCircuit(2, 2)
    b.measure(1, 1)
    la, lb, n, m = lowered_pair(a, b)
    assert la.num_qubits == lb.num_qubits >= 2 + 2 + 3
    assert (n, m) == (2, 2)


def test_measure_inside_if_is_refused():
    qc = QuantumCircuit(1, 1)
    with qc.if_test((qc.clbits[0], 1)):
        qc.measure(0, 0)
    with pytest.raises(Unsupported):
        lower(qc)


def _tc():
    a = QuantumCircuit(2, 2)
    a.h(0)
    a.measure(0, 0)
    with a.if_test((a.clbits[0], 1)):
        a.x(1)
    return a


def _known_pairs():
    """(name, a, b, same channel?) on cases where the dilations differ or a phase hides."""
    a, c = _tc(), _tc()
    c.z(1)
    r1, r2 = QuantumCircuit(1, 1), QuantumCircuit(1, 1)
    for r in (r1, r2):
        r.reset(0)
        r.h(0)
    r2.z(0)
    d1, d2 = QuantumCircuit(1, 1), QuantumCircuit(1, 1)
    d1.measure(0, 0)
    d1.z(0)
    d2.measure(0, 0)
    m1, m2 = QuantumCircuit(1, 1), QuantumCircuit(1, 1)
    m1.measure(0, 0)
    m1.reset(0)
    m2.measure(0, 0)
    with m2.if_test((m2.clbits[0], 1)):
        m2.x(0)
    o1, o2 = QuantumCircuit(1, 2), QuantumCircuit(1, 2)
    o1.measure(0, 0)
    o1.measure(0, 0)
    o1.h(0)
    o2.measure(0, 0)
    o2.h(0)
    return [("Z after a conditional X", a, c, False), ("same circuit", a, _tc(), True),
            ("Z after reset and H", r1, r2, False), ("Z after a measurement", d1, d2, True),
            ("reset after a measurement", m1, m2, True), ("measured twice", o1, o2, True)]


@pytest.mark.parametrize("case", range(6))
def test_qcec_channel_mode_on_known_pairs(case):
    pytest.importorskip("mqt.qcec")
    from superopt.reverify import qcec_lowered
    name, a, b, same = _known_pairs()[case]
    assert qcec_lowered(a, b, mode="channel") == ("equivalent" if same else "not_equivalent"), name
    if not same:
        assert qcec_lowered(a, b, mode="exact") == "not_equivalent"


def _perturbed(qc, rng):
    """qc with one random gate inserted, or with an h h pair inserted (same channel)."""
    out = QuantumCircuit(qc.num_qubits, qc.num_clbits)
    k = int(rng.integers(len(qc.data) + 1))
    q = int(rng.integers(qc.num_qubits))
    same = rng.random() < 0.3
    for i, inst in enumerate(qc.data + [None]):
        if i == k:
            if same:
                out.h(q)
                out.h(q)
            else:
                getattr(out, str(rng.choice(["x", "z", "s", "t", "h"])))(q)
        if inst is not None:
            out.append(inst)
    return out


@pytest.mark.parametrize("seed", range(30))
def test_qcec_channel_mode_agrees_with_dense_channels(seed):
    """QCEC's verdict in channel mode equals the dense comparison of the two channels."""
    pytest.importorskip("mqt.qcec")
    from superopt.reverify import qcec_lowered
    rng = np.random.default_rng(1000 + seed)
    a = random_circuit(rng, depth=7)
    b = _perturbed(a, rng)
    la, n, m = lower(a)
    lb, _, _ = lower(b)
    if max(la.num_qubits, lb.num_qubits) > 10:
        pytest.skip("too wide for the dense check")
    truth = True
    for i in range(2 ** n):
        for j in range(2 ** n):
            rho = np.zeros((2 ** n, 2 ** n), dtype=complex)
            rho[i, j] = 1
            x, y = channel(a, rho), channel(b, rho)
            if any(not np.allclose(x.get(key, 0), y.get(key, 0), atol=1e-9) for key in set(x) | set(y)):
                truth = False
    assert qcec_lowered(a, b, mode="channel") == ("equivalent" if truth else "not_equivalent")
    if qcec_lowered(a, b, mode="exact") == "equivalent":
        assert truth


@pytest.mark.parametrize("kind", ["xor", "and_or", "register", "not_xor", "store_xor"])
def test_many_bit_conditions_are_the_same_channel(kind):
    """Conditions on more than 3 bits take the linear-size path, and stay exact."""
    from qiskit.circuit import ClassicalRegister, QuantumRegister
    q, c = QuantumRegister(2), ClassicalRegister(4)
    qc = QuantumCircuit(q, c)
    qc.h(0)
    qc.measure(0, 0)
    qc.h(1)
    qc.measure(1, 1)
    qc.h(0)
    qc.measure(0, 3)          # bit 2 stays 0
    b = qc.clbits
    xor4 = expr.bit_xor(expr.bit_xor(expr.bit_xor(b[0], b[1]), b[2]), b[3])
    cond = {"xor": xor4,
            "and_or": expr.logic_or(expr.logic_and(b[0], b[1]), expr.logic_and(b[2], expr.logic_not(b[3]))),
            "register": expr.equal(c, 9),
            "not_xor": expr.logic_not(xor4)}.get(kind)
    if kind == "store_xor":
        qc.store(b[0], xor4)
        with qc.if_test((b[0], 1)):
            qc.s(1)
    else:
        with qc.if_test(cond) as else_:
            qc.x(1)
        with else_:
            qc.h(1)
    low, n, m = lower(qc)
    assert same_channel(qc, low, n, m)
