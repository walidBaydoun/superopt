import numpy as np
import pytest

from superopt.circuit import all_ops
from superopt.semantics import (
    SHAPE, apply, apply_op, basis_state, channel, count_h, discard_bit,
    probabilities, random_state,
)

RNG = np.random.default_rng(435)
STATES = [random_state(RNG) for _ in range(3)]


def same(a, b):
    return np.allclose(a, b, atol=1e-12)


# ---------- every op is a valid channel ----------

@pytest.mark.parametrize("op", all_ops())
def test_every_op_preserves_trace_and_hermiticity(op):
    for s in STATES:
        out = apply_op(op, s)
        assert out.shape == SHAPE
        assert np.isclose(probabilities(out).sum(), 1)
        assert same(out, out.conj().transpose(0, 2, 1))   # each block stays Hermitian


@pytest.mark.parametrize("op", all_ops())
def test_channel_matches_apply(op):
    s = STATES[0]
    assert same(channel((op,)) @ s.reshape(-1), apply((op,), s).reshape(-1))


# ---------- unitary gates ----------

@pytest.mark.parametrize("circuit", [
    (("h", 0), ("h", 0)),
    (("s", 1),) * 4,
    (("x", 2), ("x", 2)),
    (("cx", 0, 2), ("cx", 0, 2)),
])
def test_identities(circuit):
    assert same(channel(circuit), np.eye(256))


def test_exact_channel_is_gaussian_integer_and_scaled():
    circ = (("h", 0), ("h", 0))
    m = channel(circ, exact=True)
    assert np.array_equal(m, np.round(m))                 # integer entries, exactly
    assert np.array_equal(m, 2 ** count_h(circ) * np.eye(256))


def test_x_flips_qubit():
    out = apply((("x", 1),), basis_state())
    assert same(out, basis_state(qubits=0b010))


def test_cx_control_and_target():
    out = apply((("x", 0), ("cx", 0, 2)), basis_state())
    assert same(out, basis_state(qubits=0b101))
    out = apply((("x", 2), ("cx", 0, 2)), basis_state())   # control 0 is |0>: nothing
    assert same(out, basis_state(qubits=0b100))


# ---------- measurement, reset, feed-forward ----------

def test_bit_order_matches_qiskit():
    # The Thursday check with Rayen: x q0; measure q0 -> c1 puts the 1 in bit 1 (v = 2).
    out = apply((("x", 0), ("measure", 0, 1)), basis_state())
    assert same(out, basis_state(qubits=0b001, clbits=0b10))


def test_measure_overwrites_its_bit():
    out = apply((("measure", 0, 1),), basis_state(qubits=0, clbits=0b11))
    assert same(out, basis_state(qubits=0, clbits=0b01))


def test_measure_superposition_splits_blocks():
    out = apply((("h", 0), ("measure", 0, 0)), basis_state())
    assert np.allclose(probabilities(out), [0.5, 0.5, 0, 0])
    assert same(out[0] * 2, basis_state()[0])               # outcome 0: qubit in |0>
    assert same(out[1] * 2, basis_state(qubits=1)[0])       # outcome 1: qubit in |1>


def test_reset_sends_qubit_to_zero_and_keeps_bits():
    for s in STATES:
        out = apply((("reset", 1),), s)
        for v in range(4):
            assert np.allclose(np.diag(out[v])[[2, 3, 6, 7]], 0)   # qubit 1 never |1>
        assert np.allclose(probabilities(out), probabilities(s))


def test_if_x_acts_only_when_bit_is_one():
    out = apply((("if_x", 0, 2),), basis_state(clbits=0b01))
    assert same(out, basis_state(qubits=0b100, clbits=0b01))
    out = apply((("if_x", 1, 2),), basis_state(clbits=0b01))
    assert same(out, basis_state(clbits=0b01))


# ---------- the proposal's test rules, checked by hand on random states ----------

def test_rule2_measure_then_conditional_x_equals_cx_then_measure():
    lhs = (("measure", 0, 0), ("if_x", 0, 1))
    rhs = (("cx", 0, 1), ("measure", 0, 0))
    assert same(channel(lhs), channel(rhs))


def test_rule2_fails_with_cx_reversed():
    lhs = (("measure", 0, 0), ("if_x", 0, 1))
    rhs = (("cx", 1, 0), ("measure", 0, 0))
    assert not same(channel(lhs), channel(rhs))


def test_rule3_measure_and_flip_is_reset_when_bit_discarded():
    lhs = (("measure", 0, 0), ("if_x", 0, 0))
    rhs = (("reset", 0),)
    for s in STATES:
        assert same(discard_bit(apply(lhs, s), 0), discard_bit(apply(rhs, s), 0))


def test_rule3_fails_without_discard():
    lhs = (("measure", 0, 0), ("if_x", 0, 0))
    rhs = (("reset", 0),)
    assert not same(channel(lhs), channel(rhs))


def test_conditional_z_after_measure_does_nothing():
    # measure q->c; if(c) z q  ==  measure q->c   (Z on |1> is only a phase)
    assert same(channel((("measure", 0, 0), ("if_z", 0, 0))), channel((("measure", 0, 0),)))
