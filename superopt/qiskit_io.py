
from qiskit import QuantumCircuit

from .circuit import N_QUBITS, N_CLBITS, is_valid_op


def to_qiskit(circuit):
    """Convert an internal circuit into a Qiskit QuantumCircuit."""

    qc = QuantumCircuit(N_QUBITS, N_CLBITS)

    for op in circuit:

        # Support tuples and operations loaded from JSON.
        op = tuple(op)

        if not is_valid_op(op):
            raise ValueError(f"Invalid operation: {op}")

        name = op[0]

        if name == "h":
            qc.h(op[1])

        elif name == "s":
            qc.s(op[1])

        elif name == "x":
            qc.x(op[1])

        elif name == "cx":
            qc.cx(op[1], op[2])

        elif name == "measure":
            qc.measure(op[1], op[2])

        elif name == "reset":
            qc.reset(op[1])

        elif name == "if_x":
            c, q = op[1], op[2]

            with qc.if_test((qc.clbits[c], 1)):
                qc.x(q)

        elif name == "if_z":
            c, q = op[1], op[2]

            with qc.if_test((qc.clbits[c], 1)):
                qc.z(q)

    return qc
