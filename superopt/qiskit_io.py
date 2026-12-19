from qiskit.circuit import Gate
from qiskit import QuantumCircuit

from .circuit import N_QUBITS, N_CLBITS, is_valid_op


def to_qiskit(circuit, n_qubits=N_QUBITS, n_clbits=N_CLBITS):
    """Convert an internal circuit into a Qiskit QuantumCircuit."""

    qc = QuantumCircuit(n_qubits, n_clbits)

    for op in circuit:

        # Support tuples and operations loaded from JSON.
        op = tuple(op)

        if not is_valid_op(op, n_qubits, n_clbits):
            raise ValueError(f"Invalid operation: {op}")

        name = op[0]

        if name == "h":
            qc.h(op[1])

        elif name == "s":
            qc.s(op[1])

        elif name == "t":
            qc.t(op[1])

        elif name == "tdg":
            qc.tdg(op[1])

        elif name == "copy":
            src, dst = op[1], op[2]
            qc.store(qc.clbits[dst], qc.clbits[src])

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



def circuit_metrics(qc):
    """Count structural metrics of a quantum circuit."""

    counts = {
        "cx": 0,
        "meas": 0,
        "reset": 0,
        "cond": 0,
        "single_qubit": 0,
        "conditional_blocks": 0,
        "total_ops": 0,
        "copy": 0
    }

    def visit(circuit, conditional=False):
        for instruction in circuit.data:
            op = instruction.operation

            if op.name == "if_else":
                counts["conditional_blocks"] += 1

                for block in op.blocks:
                    visit(block, conditional=True)

                continue

            if op.name == "barrier":
                continue

            counts["total_ops"] += 1

            if op.name in ("cx", "cz", "ecr"):      # two-qubit gate (Kingston's native gate is cz)
                counts["cx"] += 1

            elif op.name == "measure":
                counts["meas"] += 1

            elif op.name == "store":
                counts["copy"] += 1

            elif op.name == "reset":
                counts["reset"] += 1

            if isinstance(op, Gate):
                if op.num_qubits == 1:
                    counts["single_qubit"] += 1

                if conditional:
                    counts["cond"] += 1

    visit(qc)

    counts["depth"] = qc.depth()

    return counts


def cost(qc):
    """Return the four primary optimization costs."""

    metrics = circuit_metrics(qc)

    return {
        key: metrics[key]
        for key in ("cx", "meas", "reset", "cond")
    }
