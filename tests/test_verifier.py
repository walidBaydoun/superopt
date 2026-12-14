import numpy as np
import pytest

from superopt.semantics import apply, discard_bit, random_state
from superopt.verifier import equivalent, exact_channel

METHODS = ["exact", "numeric", "both"]

# (a, b, discard) that must be equivalent
MUST_PASS = [
    ((("h", 0), ("h", 0)), (), None),
    ((("s", 1),) * 4, (), None),
    ((("cx", 0, 1), ("cx", 0, 1)), (), None),
    ((("x", 2), ("x", 2)), (), None),
    # proposal rule 2: measure q->c; if(c) x t  ==  cx q,t; measure q->c
    ((("measure", 0, 0), ("if_x", 0, 1)), (("cx", 0, 1), ("measure", 0, 0)), None),
    # proposal rule 3 (c unused afterwards): measure q->c; if(c) x q  ==  reset q
    ((("measure", 0, 0), ("if_x", 0, 0)), (("reset", 0),), 0),
    # measuring twice into the same bit = measuring once
    ((("measure", 0, 0), ("measure", 0, 0)), (("measure", 0, 0),), None),
    # measure q->c; if(c) z q  ==  measure q->c   (Z on |1> is only a phase)
    ((("measure", 0, 0), ("if_z", 0, 0)), (("measure", 0, 0),), None),
    # equal up to a global phase counts as equal: S S = Z, here X Z X Z = (XZ)^2 = -I
    ((("x", 0), ("s", 0), ("s", 0), ("x", 0), ("s", 0), ("s", 0)), (), None),
    # gates on different qubits commute
    ((("h", 0), ("x", 1)), (("x", 1), ("h", 0)), None),
]

# (a, b, discard) that must NOT be equivalent
MUST_FAIL = [
    # rule 3 without discarding the bit
    ((("measure", 0, 0), ("if_x", 0, 0)), (("reset", 0),), None),
    # rule 2 with the CX reversed
    ((("measure", 0, 0), ("if_x", 0, 1)), (("cx", 1, 0), ("measure", 0, 0)), None),
    # H is not the identity
    ((("h", 0),), (), None),
    # measuring into different bits
    ((("measure", 0, 0),), (("measure", 0, 1),), None),
    # order matters for gates on the same qubit
    ((("h", 0), ("s", 0)), (("s", 0), ("h", 0)), None),
    # a measurement is not the identity, even on the qubits alone
    ((("measure", 0, 0),), (), 0),
    # reset is not a measurement
    ((("reset", 0),), (("measure", 0, 0),), 0),
]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("a, b, discard", MUST_PASS)
def test_equivalent(a, b, discard, method):
    assert equivalent(a, b, discard, method)
    assert equivalent(b, a, discard, method)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("a, b, discard", MUST_FAIL)
def test_not_equivalent(a, b, discard, method):
    assert not equivalent(a, b, discard, method)


def test_exact_channel_is_gaussian_integer():
    m = exact_channel((("h", 0), ("cx", 0, 1), ("measure", 1, 1), ("if_z", 1, 0))).toarray()
    assert np.array_equal(m.real, np.round(m.real)) and np.array_equal(m.imag, np.round(m.imag))


def test_discard_agrees_with_semantics():
    # equivalent with discard must mean equal states after discard_bit, on random inputs
    rng = np.random.default_rng(1)
    a = (("measure", 1, 1), ("if_x", 1, 1))
    b = (("reset", 1),)
    for _ in range(3):
        s = random_state(rng)
        assert np.allclose(discard_bit(apply(a, s), 1), discard_bit(apply(b, s), 1))
    assert equivalent(a, b, discard=1)


def test_rule_kinds():
    from superopt.enumerate import circuit_cost, circuit_depth
    from superopt.rules import classify
    k = lambda lhs, rhs: classify(circuit_cost(rhs), circuit_cost(lhs))
    assert k((("cx", 0, 1), ("cx", 0, 1)), ()) == "pure"
    assert k((("h", 0), ("h", 0)), ()) == "secondary"
    assert k((("cx", 0, 1), ("measure", 0, 0)), (("measure", 0, 0), ("if_x", 0, 1))) == "trade"
    assert k((("measure", 0, 0), ("if_x", 0, 0)), (("reset", 0),)) == "pure"
    assert circuit_depth((("h", 0), ("h", 1), ("cx", 0, 1), ("measure", 1, 0), ("if_x", 0, 2))) == 4
