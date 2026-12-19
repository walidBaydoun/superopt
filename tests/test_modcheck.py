"""Tests for the whole-circuit modular check (modcheck.py), against the exact channel verifier."""
import math
import random

import pytest
from qiskit import QuantumCircuit

from superopt import modcheck
from superopt.circuit import all_ops
from superopt.space import Space

OPS = all_ops(3, 2, ("h", "s", "x", "t", "tdg"))


def to_qc(ops, n=3, m=2):
    qc = QuantumCircuit(n, m)
    for op in ops:
        name = op[0]
        if name == "measure":
            qc.measure(op[1], op[2])
        elif name in ("if_x", "if_z"):
            with qc.if_test((qc.clbits[op[1]], 1)):
                getattr(qc, name[3:])(op[2])
        elif name == "copy":
            qc.store(qc.clbits[op[2]], qc.clbits[op[1]])
        else:
            getattr(qc, name)(*op[1:])
    return qc


@pytest.mark.parametrize("seed", range(3))
def test_agrees_with_exact_verifier(seed):
    rng = random.Random(seed)
    sp = Space(3, 2, "clifford+t")
    n_equal = n_caught = 0
    for _ in range(60):
        a = tuple(rng.choice(OPS) for _ in range(rng.randrange(1, 7)))
        if rng.random() < 0.5:
            b = tuple(rng.choice(OPS) for _ in range(rng.randrange(1, 7)))
        else:
            q, i = rng.randrange(3), rng.randrange(len(a) + 1)
            b = a[:i] + rng.choice([(("t", q), ("tdg", q)), (("h", q), ("h", q)), (("s", q), ("s", q), ("s", q), ("s", q))]) + a[i:]
        exact = sp.equivalent(a, b)
        # the classical register starts at 0 in modcheck; prepend resets of nothing: compare from a = 0 only
        verdict = modcheck.equivalent(to_qc(a), to_qc(b))
        if exact:
            assert verdict == "equivalent", (a, b)
        n_equal += exact
        # modcheck fixes the classical input to 0, so it may call circuits equal that differ on other inputs
        if verdict == "not_equivalent":
            assert not exact
            n_caught += 1
    assert n_equal > 10
    assert n_caught >= 0.8 * (60 - n_equal)      # most differences show up from classical input 0


def test_rz_angles_are_symbols():
    a = QuantumCircuit(2, 1)
    a.rz(0.3, 0)
    a.cx(0, 1)
    a.measure(1, 0)
    b = a.copy()
    b.rz(1.1, 1)
    b.rz(-1.1, 1)
    assert modcheck.equivalent(a, b) == "equivalent"
    c = a.copy()
    c.rz(1.1, 0)
    assert modcheck.equivalent(a, c) == "not_equivalent"
    d = QuantumCircuit(2, 1)
    d.rz(0.3 + 1e-6, 0)
    d.cx(0, 1)
    d.measure(1, 0)
    assert modcheck.equivalent(a, d) == "not_equivalent"
    # rz(pi/4) is t up to a global phase
    e = QuantumCircuit(1)
    e.rz(math.pi / 4, 0)
    f = QuantumCircuit(1)
    f.t(0)
    assert modcheck.equivalent(e, f) == "equivalent"


def test_dynamic_identities():
    m1 = QuantumCircuit(1, 1)
    m1.h(0)
    m1.measure(0, 0)
    with m1.if_test((m1.clbits[0], 1)):
        m1.x(0)
    m2 = QuantumCircuit(1, 1)
    m2.h(0)
    m2.measure(0, 0)
    m2.reset(0)
    m3 = QuantumCircuit(1, 1)
    m3.h(0)
    m3.reset(0)
    assert modcheck.equivalent(m1, m2) == "equivalent"
    assert modcheck.equivalent(m1, m3) == "not_equivalent"     # the bit differs


def test_operator_and_rank_one_modes_agree():
    rng = random.Random(11)
    for _ in range(80):
        a = to_qc(tuple(rng.choice(OPS) for _ in range(rng.randrange(1, 8))))
        b = to_qc(tuple(rng.choice(OPS) for _ in range(rng.randrange(1, 8))))
        for x, y in ((a, b), (a, a.copy())):
            same_op = modcheck.fingerprint(x, 3, "operator") == modcheck.fingerprint(y, 3, "operator")
            same_vec = modcheck.fingerprint(x, 3, "vector") == modcheck.fingerprint(y, 3, "vector")
            assert same_op == same_vec


def test_expression_conditions():
    from qiskit.circuit.classical import expr
    a = QuantumCircuit(3, 2)
    a.h(0)
    a.h(1)
    a.measure(0, 0)
    a.measure(1, 1)
    with a.if_test(expr.bit_xor(a.clbits[0], a.clbits[1])):
        a.x(2)
    b = QuantumCircuit(3, 2)
    b.h(0)
    b.h(1)
    b.measure(0, 0)
    b.measure(1, 1)
    with b.if_test((b.clbits[0], 1)):
        b.x(2)
    with b.if_test((b.clbits[1], 1)):
        b.x(2)
    c = b.copy()
    c.store(c.clbits[1], c.clbits[0])          # copy c0 -> c1 changes the classical output
    assert modcheck.equivalent(a, b) == "equivalent"
    assert modcheck.equivalent(a, c) == "not_equivalent"
