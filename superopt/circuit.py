"""
A circuit is a tuple of ops on 3 qubits (0-2) and 2 classical bits (0-1):

    ("h", q)  ("s", q)  ("x", q)  ("cx", ctrl, tgt)
    ("measure", q, c)  ("reset", q)  ("if_x", c, q)  ("if_z", c, q) ("copy", source, destination)

Ordering convention (same as Qiskit): qubit 0 is the least significant bit,
and the classical index is v = c0 + 2*c1.

"""

N_QUBITS = 3
N_CLBITS = 2

# op name -> argument kinds, in order ("q" = qubit, "c" = classical bit)
OP_ARGS = {
    "h": ("q",),
    "s": ("q",),
    "x": ("q",),
    "cx": ("q", "q"),
    "measure": ("q", "c"),
    "reset": ("q",),
    "if_x": ("c", "q"),
    "if_z": ("c", "q"),
    "copy": ("c", "c"),
}


def is_valid_op(op):
    """True if op is a well-formed operation in the shared format."""
    if not isinstance(op, tuple) or not op or op[0] not in OP_ARGS:
        return False
    kinds = OP_ARGS[op[0]]
    args = op[1:]
    if len(args) != len(kinds):
        return False
    for kind, a in zip(kinds, args):
        limit = N_QUBITS if kind == "q" else N_CLBITS
        if not isinstance(a, int) or not 0 <= a < limit:
            return False
    if op[0] in ("cx", "copy") and args[0] == args[1]:
        return False
    return True


def all_ops():
    """Every single operation over 3 qubits and 2 bits (38 in total)."""
    ops = []
    for q in range(N_QUBITS):
        ops += [("h", q), ("s", q), ("x", q), ("reset", q)]
    for a in range(N_QUBITS):
        for b in range(N_QUBITS):
            if a != b:
                ops.append(("cx", a, b))
    for q in range(N_QUBITS):
        for c in range(N_CLBITS):
            ops += [("measure", q, c), ("if_x", c, q), ("if_z", c, q)]
    for src in range(N_CLBITS):
        for dst in range(N_CLBITS):
            if src != dst:
                ops.append(("copy", src, dst))
    return ops
