"""Extension 1: T and T^dagger in the gate set, with an exact verifier over Z[w]."""
import os
import sys

import numpy as np
import pytest

from superopt import zeta8 as z
from superopt.circuit import all_ops, is_valid_op
from superopt.semantics import apply_op, channel, op_channel, probabilities, random_state
from superopt.space import Space
from superopt.verifier import equivalent, exact_channel, exact_channel_pair

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
import program_sim  # noqa: E402  (independent simulator built on Qiskit's gate matrices)

T_OPS = [op for op in all_ops(gates="clifford+t") if op[0] in ("t", "tdg")]
SPACE_T = Space(3, 2, "clifford+t")


def test_alphabet_sizes():
    assert len(all_ops()) == 38                                   # published alphabet unchanged
    assert len(all_ops(gates="clifford+t")) == 44
    assert len(all_ops(4, 2, "clifford+t")) == 62
    assert all(op in all_ops(gates="clifford+t") for op in all_ops())
    assert is_valid_op(("t", 2)) and is_valid_op(("tdg", 0))
    assert not is_valid_op(("t", 3)) and not is_valid_op(("rz", 0))


# ---------- ring arithmetic ----------

def test_zeta8_ring_matches_complex_numbers():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = tuple(int(x) for x in rng.integers(-9, 10, 4))
        b = tuple(int(x) for x in rng.integers(-9, 10, 4))
        assert np.isclose(z.to_complex(z.mul(a, b)), z.to_complex(a) * z.to_complex(b))
        assert np.isclose(z.to_complex(z.conj(a)), np.conj(z.to_complex(a)))
        alpha, beta = z.to_pair(a)
        assert np.isclose(alpha + beta * z.W_FLOAT, z.to_complex(a))
    assert z.mul(z.W, z.W) == z.I and z.mul(z.I, z.I) == z.neg(z.ONE)


# ---------- semantics of T ----------

@pytest.mark.parametrize("op", T_OPS)
def test_t_channel_matches_qiskit(op):
    """Exact Z[w] channel, evaluated numerically, equals the channel from Qiskit's T matrix."""
    from superopt.qiskit_io import to_qiskit
    ours = SPACE_T.op_float(op)
    qiskit = program_sim.channel(to_qiskit((op,)), 3, 2)
    assert np.allclose(ours, qiskit, atol=1e-12)
    assert np.allclose(channel((op,)), qiskit, atol=1e-12)       # floating-point semantics.py too


@pytest.mark.parametrize("op", T_OPS)
def test_t_is_a_valid_channel(op):
    rng = np.random.default_rng(1)
    s = random_state(rng)
    out = apply_op(op, s)
    assert np.isclose(probabilities(out).sum(), 1)
    assert np.allclose(out, out.conj().transpose(0, 2, 1))


def test_exact_space_equals_published_semantics_on_all_38_ops():
    """The independent n-qubit construction reproduces semantics.py exactly (bit for bit)."""
    sp = Space(3, 2, "clifford")
    for op in all_ops():
        a, b = sp.op_pair(op)
        assert b is None
        assert np.array_equal(a.toarray(), op_channel(op, exact=True)), op


@pytest.mark.parametrize("op", all_ops(gates="clifford+t"))
def test_every_op_matches_qiskit(op):
    from superopt.qiskit_io import to_qiskit
    assert np.allclose(SPACE_T.op_float(op), program_sim.channel(to_qiskit((op,)), 3, 2), atol=1e-12)


def test_exact_paths_refuse_t():
    with pytest.raises(ValueError):
        op_channel(("t", 0), exact=True)
    with pytest.raises(ValueError):
        exact_channel((("t", 0),))


def test_exact_channel_pair_is_integral_and_exact():
    a, b = exact_channel_pair((("h", 0), ("t", 0), ("cx", 0, 1), ("tdg", 1), ("measure", 1, 1), ("if_z", 1, 0)))
    for m in (a, b):
        z.assert_exact(m)
    num = z.pair_to_float((a, b), 1)
    ref = channel((("h", 0), ("t", 0), ("cx", 0, 1), ("tdg", 1), ("measure", 1, 1), ("if_z", 1, 0)))
    assert np.allclose(num, ref, atol=1e-12)


# ---------- exact verifier with T ----------

T = lambda q: ("t", q)       # noqa: E731
TD = lambda q: ("tdg", q)    # noqa: E731
MUST_PASS = [
    ((T(0),) * 8, (), None),                                     # T^8 = I
    ((T(0), T(0)), (("s", 0),), None),                           # T^2 = S
    ((T(0),) * 4, (("s", 0), ("s", 0)), None),                   # T^4 = Z = S^2
    ((T(1), TD(1)), (), None),
    ((TD(2),) * 2 + (("s", 2),), (), None),                      # Tdg^2 S = I
    ((("x", 0), T(0), ("x", 0)), (TD(0),), None),                # X T X = w Tdg: equal up to global phase
    ((T(0), ("measure", 0, 0)), (("measure", 0, 0),), None),     # diagonal gate before a Z measurement
    ((("measure", 0, 1), T(0)), (("measure", 0, 1),), None),     # ... and after it (collapsed state)
    ((T(0), ("cx", 0, 1)), (("cx", 0, 1), T(0)), None),          # T commutes through a CX control
    ((T(0), ("reset", 0)), (("reset", 0),), None),
    ((("if_z", 0, 1), T(1)), (T(1), ("if_z", 0, 1)), None),      # diagonal gates commute
    ((("h", 0), T(0), T(0), ("h", 0)), (("h", 0), ("s", 0), ("h", 0)), None),
]
MUST_FAIL = [
    ((T(0),), (), None),
    ((T(0),), (("s", 0),), None),
    ((T(0),), (TD(0),), None),
    ((T(1), ("cx", 0, 1)), (("cx", 0, 1), T(1)), None),          # not through a CX target
    ((("h", 0), T(0), ("h", 0)), (T(0),), None),
    ((("if_x", 0, 1), T(1)), (T(1), ("if_x", 0, 1)), None),      # X and T do not commute
    ((T(0),) * 3, (TD(0),), None),                               # T^3 != Tdg (T^4 = Z != I)
]


@pytest.mark.parametrize("method", ["exact", "numeric", "both"])
@pytest.mark.parametrize("a, b, discard", MUST_PASS)
def test_t_equivalent(a, b, discard, method):
    assert equivalent(a, b, discard, method)
    assert equivalent(b, a, discard, method)
    assert SPACE_T.equivalent(a, b, discard)


@pytest.mark.parametrize("method", ["exact", "numeric", "both"])
@pytest.mark.parametrize("a, b, discard", MUST_FAIL)
def test_t_not_equivalent(a, b, discard, method):
    assert not equivalent(a, b, discard, method)
    assert not SPACE_T.equivalent(a, b, discard)


def test_t_rules_agree_with_independent_simulator():
    from superopt.qiskit_io import to_qiskit
    for a, b, d in MUST_PASS + MUST_FAIL:
        expected = (a, b, d) in MUST_PASS
        got = program_sim.equivalent_rule(to_qiskit(a), to_qiskit(b), 3, 2, discard_bits=() if d is None else (d,))
        assert got == expected, (a, b)


def test_exactness_independent_of_float_tolerance():
    """The exact test uses no tolerance: T^k == T^(k+8) and T^k != T^(k+1) for every k."""
    for k in range(9):
        assert equivalent((T(0),) * k, (T(0),) * (k + 8), method="exact")
        assert not equivalent((T(0),) * k, (T(0),) * (k + 1), method="exact")


# ---------- fingerprints and rule extraction with T ----------

def test_fingerprints_with_t_are_equal_for_equivalent_circuits():
    from superopt.enumerate import Alphabet, fingerprints, group_ids
    alpha = Alphabet(gates="clifford+t")
    rows, lens, fp = fingerprints(alpha, max_len=2)
    g = group_ids(fp)
    key = {tuple(alpha.decode(r)): gi for r, gi in zip(rows, g)}
    assert key[(T(0), T(0))] == key[(("s", 0),)]
    assert key[(T(0), TD(0))] == key[()]
    assert key[(T(0),)] != key[(("s", 0),)]


def test_extract_with_t_finds_and_verifies_t_rules():
    from superopt.rules import extract
    rules, stats = extract(max_len=2, gates="clifford+t", log=lambda *a: None)
    pairs = {(tuple(map(tuple, r["lhs"])), tuple(map(tuple, r["rhs"])), r["discard"]) for r in rules}
    assert ((T(0), T(0)), (("s", 0),), None) in pairs
    assert ((T(0), TD(0)), (), None) in pairs
    for r in rules:
        assert equivalent(r["lhs"], r["rhs"], r["discard"])
