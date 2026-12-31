"""Splitting conditionals and the rules of free_phases.py: exact on random programs with every kind of condition and block (superopt/conditionals.py)."""
import math
import random

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.classical import expr
from qiskit.quantum_info import Operator

from superopt import conditionals as C
from superopt import free_phases as F


def test_the_shortest_circuit_for_one_bit_is_the_hand_written_deferral_rule():
    rules = {(r["truth"], r["gate"]): r for r in F.discover(1)}
    assert rules[(0, 1), "rz"]["cx"] == 2 and rules[(0, 1), "rzz"]["cx"] == 4 and rules[(0, 1), "cp"]["cx"] == 6


def test_a_wrong_rule_is_refused():
    circuit = [("phase", 1, F.Fraction(1, 2)), ("cx", 0, 1), ("phase", 1, F.Fraction(1, 2)), ("cx", 0, 1)]
    assert not F.prove(2, 1, (0, 1), [1], {2: F.Fraction(1)}, circuit)
    circuit[2] = ("phase", 1, F.Fraction(-1, 2))
    assert F.prove(2, 1, (0, 1), [1], {2: F.Fraction(1)}, circuit)


def _blocks(r, qc, n):
    for _ in range(r.randint(1, 3)):
        g = r.choice(("cx", "cz", "cp", "crz", "rzz", "x", "z", "h", "s", "t", "y", "rz", "rx", "ry"))
        angle = [r.uniform(-3, 3)] if g in ("cp", "crz", "rzz", "rz", "rx", "ry") else []
        getattr(qc, g)(*angle, *(r.sample(range(n), 2) if g in C._TWO else [r.randrange(n)]))


@pytest.mark.parametrize("seed", range(40))
def test_read(seed):
    """Unconditional parts cancel when the condition is false; all parts together are the block, up to a phase."""
    r = random.Random(seed)
    block = QuantumCircuit(3)
    _blocks(r, block, 3)
    for on in (True, False):
        out = QuantumCircuit(3)
        for s in C.read(block):
            if s[0] == "gate":
                C._put(out, s[1], s[2], list(s[3]))
            elif on:
                out.append(Operator(np.diag([np.exp(1j * sum(a * ((x & k).bit_count() & 1) for k, a in s[1].items())) for x in range(8)])).to_instruction(), range(3))
        assert Operator(out).equiv(block if on else QuantumCircuit(3), atol=1e-8)


def _program(r):
    n, c = r.randint(2, 3), ClassicalRegister(3, "c")
    qc = QuantumCircuit(QuantumRegister(n), c, ClassicalRegister(n, "o"))
    for _ in range(r.randint(5, 11)):
        u, q = r.random(), r.randrange(n)
        if u < 0.3:
            getattr(qc, r.choice(("h", "t", "x", "s")))(q)
        elif u < 0.4:
            qc.cx(*r.sample(range(n), 2))
        elif u < 0.6:
            qc.measure(q, c[r.randrange(3)])
        elif u < 0.66:
            qc.reset(q)
        else:
            a, b = r.sample(range(3), 2)
            cond = r.choice(((c[a], 1), (c[a], 0), (c, r.randrange(8)), expr.lift(c[a]), expr.bit_xor(c[a], c[b]), expr.logic_and(c[a], expr.logic_not(c[b]))))
            with qc.if_test(cond):
                _blocks(r, qc, n)
    return qc, n


def _answers(circuit, n, where, start):
    from qiskit_aer import AerSimulator
    from qiskit import transpile
    pre = circuit.copy_empty_like()
    out = pre.compose(circuit)
    for q, (a, b) in enumerate(start):
        out.ry(a, where[q])
        out.rz(b, where[q])
        out.h(where[q])
        out.measure(where[q], 3 + q)
    shots = 6000
    sim = AerSimulator(seed_simulator=7, enable_truncation=False)
    counts = sim.run(transpile(out, sim, optimization_level=0), shots=shots).result().get_counts()
    return {k: v / shots for k, v in counts.items()}


@pytest.mark.parametrize("seed", range(12))
def test_whole_programs(seed):
    r = random.Random(100 + seed)
    circuit, n = _program(r)
    start = [(r.uniform(0, 3), r.uniform(0, 3)) for _ in range(n)]
    want = _answers(circuit, n, range(n), start)
    versions = [(C.simple(circuit), range(n))] + [C.replace(circuit, w, reuse, most)[:2] for w in (None, 1) for reuse in (False, True) for most in (4, 1)]
    for new, where in versions:
        got = _answers(new, n, where, start)
        assert sum(abs(want.get(k, 0) - got.get(k, 0)) for k in {*want, *got}) / 2 < 0.05 + 0.5 * math.sqrt(len({*want, *got}) / 6000)
