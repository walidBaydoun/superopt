
import pytest

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from superopt.circuit import all_ops
from superopt.qiskit_io import to_qiskit, cost


def simulate(qc):
    sim = AerSimulator()

    return sim.run(
        qc,
        shots=128,
        seed_simulator=42
    ).result().get_counts()


@pytest.mark.parametrize("op", all_ops())
def test_conversion(op):
    qc = to_qiskit((op,))

    assert qc.num_qubits == 3
    assert qc.num_clbits == 2
    assert len(qc.data) == 1

    if op[0].startswith("if_"):
        expected = "if_else"
    elif op[0] == "copy":
        expected = "store"
    else:
        expected = op[0]

    assert qc.data[0].operation.name == expected


def test_invalid_operation():
    with pytest.raises(ValueError):
        to_qiskit((("cx", 0, 0),))


def test_bit_order():
    qc = to_qiskit((
        ("x", 0),
        ("measure", 0, 1)
    ))

    assert simulate(qc) == {"10": 128}


def test_conditional_x():
    qc = to_qiskit((
        ("x", 0),
        ("measure", 0, 0),
        ("if_x", 0, 1),
        ("measure", 1, 1)
    ))

    assert simulate(qc) == {"11": 128}


def test_conditional_z():
    qc = to_qiskit((
        ("x", 0),
        ("measure", 0, 0),
        ("h", 1),
        ("if_z", 0, 1),
        ("h", 1),
        ("measure", 1, 1)
    ))

    assert simulate(qc) == {"11": 128}


def test_reset():
    qc = to_qiskit((
        ("x", 0),
        ("reset", 0),
        ("measure", 0, 0)
    ))

    assert simulate(qc) == {"00": 128}


def test_cost():
    qc = QuantumCircuit(3, 2)

    qc.cx(0, 1)
    qc.measure(0, 0)
    qc.reset(0)

    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
        qc.z(2)

    assert cost(qc) == {
        "cx": 1,
        "meas": 1,
        "reset": 1,
        "cond": 2
    }



def test_copy_one():
    qc = to_qiskit((
        ("x", 0),
        ("measure", 0, 0),
        ("copy", 0, 1)
    ))

    assert simulate(qc) == {"11": 128}


def test_copy_zero():
    qc = to_qiskit((
        ("x", 0),
        ("measure", 0, 1),
        ("copy", 0, 1)
    ))

    assert simulate(qc) == {"00": 128}

