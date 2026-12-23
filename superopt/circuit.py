"""
A circuit is a tuple of ops on 3 qubits (0-2) and 2 classical bits (0-1):

    ("h", q)  ("s", q)  ("x", q)  ("t", q)  ("tdg", q)  ("cx", ctrl, tgt)
    ("measure", q, c)  ("reset", q)  ("if_x", c, q)  ("if_z", c, q) ("copy", source, destination)

Ordering convention (same as Qiskit): qubit 0 is the least significant bit,
and the classical index is v = c0 + 2*c1.

Gate sets
---------
CLIFFORD_GATES = (h, s, x) is the alphabet of the published rule database (38 ops on
3 qubits and 2 bits). CLIFFORD_T_GATES adds T = diag(1, e^{i pi/4}) and T^dagger
(44 ops), which makes the gate set universal. ``all_ops`` takes the gate set; its
default is the published 38-op alphabet, in the published order.
"""

N_QUBITS = 3
N_CLBITS = 2

CLIFFORD_GATES = ("h", "s", "x")
CLIFFORD_T_GATES = ("h", "s", "x", "t", "tdg")
GATE_SETS = {"clifford": CLIFFORD_GATES, "clifford+t": CLIFFORD_T_GATES}
ONE_QUBIT_GATES = CLIFFORD_T_GATES

# op name -> argument kinds, in order ("q" = qubit, "c" = classical bit)
OP_ARGS = {
    "h": ("q",),
    "s": ("q",),
    "x": ("q",),
    "t": ("q",),
    "tdg": ("q",),
    "cx": ("q", "q"),
    "measure": ("q", "c"),
    "reset": ("q",),
    "if_x": ("c", "q"),
    "if_z": ("c", "q"),
    "copy": ("c", "c"),
}
# rotations by any angle (angles.py): the wires, then the angle. They are not in any alphabet.
ANGLE_ARGS = {"rz": ("q",), "if_rz": ("c", "q")}
# "phase" and "if_phase" are the same at a multiple of pi/4, for the exact prover (kraus.py)
ALL_ARGS = OP_ARGS | ANGLE_ARGS | {"phase": ("q",), "if_phase": ("c", "q")}


def gate_set(gates):
    """A gate-set name ("clifford", "clifford+t") or a tuple of one-qubit gate names."""
    if isinstance(gates, str):
        return GATE_SETS[gates]
    gates = tuple(gates)
    unknown = [g for g in gates if g not in ONE_QUBIT_GATES]
    if unknown:
        raise ValueError(f"unknown one-qubit gates: {unknown}")
    return gates


def is_valid_op(op, n_qubits=N_QUBITS, n_clbits=N_CLBITS):
    """True if op is a well-formed operation in the shared format."""
    if not isinstance(op, tuple) or not op or op[0] not in OP_ARGS:
        return False
    kinds = OP_ARGS[op[0]]
    args = op[1:]
    if len(args) != len(kinds):
        return False
    for kind, a in zip(kinds, args):
        limit = n_qubits if kind == "q" else n_clbits
        if not isinstance(a, int) or not 0 <= a < limit:
            return False
    if op[0] in ("cx", "copy") and args[0] == args[1]:
        return False
    return True


def all_ops(n_qubits=N_QUBITS, n_clbits=N_CLBITS, gates=CLIFFORD_GATES):
    """Every single operation over n_qubits qubits and n_clbits bits.

    With the defaults this is the published 38-op alphabet (3 qubits, 2 bits, Clifford);
    with gates="clifford+t" it has 44 ops. The order is fixed: enumeration indices,
    canonical forms and tie-breaking depend on it.
    """
    gates = gate_set(gates)
    ops = []
    for q in range(n_qubits):
        ops += [(g, q) for g in gates] + [("reset", q)]
    for a in range(n_qubits):
        for b in range(n_qubits):
            if a != b:
                ops.append(("cx", a, b))
    for q in range(n_qubits):
        for c in range(n_clbits):
            ops += [("measure", q, c), ("if_x", c, q), ("if_z", c, q)]
    for src in range(n_clbits):
        for dst in range(n_clbits):
            if src != dst:
                ops.append(("copy", src, dst))
    return ops
