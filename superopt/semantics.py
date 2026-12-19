"""Semantics of the ops (38 Clifford, plus T and T^dagger) as linear maps on classical-quantum states.

State layout
------------
A state of 3 qubits and 2 classical bits is a complex array of shape (4, 8, 8).
``state[v]`` is the unnormalized 8x8 density matrix of the qubits in the "world"
where the classical bits read v = c0 + 2*c1. Its trace is the probability of v,
and the four traces add up to 1.

Bit conventions (same as Qiskit): qubit q is bit q of the row/column index
(qubit 0 = least significant), and classical bit c is bit c of v.

Every op is a linear map on this array (a quantum channel), so a circuit is the
composition of its ops and ``channel(circuit)`` is a 256x256 matrix acting on
``state.reshape(256)``, with the last op on the left.

Exact mode
----------
With ``exact=True``, H is the unnormalized matrix [[1, 1], [1, -1]]. Every op's
channel then has entries in {0, 1, -1, i, -i}, so a circuit's channel holds
Gaussian integers (stored exactly in complex128), scaled by 2**count_h(circuit).
The verifier uses this to compare channels exactly.

T and T^dagger (Clifford+T gate set) have the phase w = e^{i pi/4}, which is not a
Gaussian integer, so ``exact=True`` refuses them; their exact channels are built over
Z[w] in space.py / zeta8.py, and the verifier uses those. ``exact=False`` (floating
point, for simulation and tests) supports them.
"""
from functools import lru_cache

import numpy as np

from .circuit import N_CLBITS, N_QUBITS

DIM = 2**N_QUBITS          # 8: qubit basis states
NCL = 2**N_CLBITS          # 4: classical values
SHAPE = (NCL, DIM, DIM)    # (4, 8, 8)
SIZE = NCL * DIM * DIM     # 256

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
TDG = T.conj().T
H_EXACT = np.array([[1, 1], [1, -1]], dtype=complex)
H = H_EXACT / np.sqrt(2)


# ---------- 8x8 operators on the qubits ----------

def embed(u, q):
    """The 2x2 matrix u acting on qubit q, as an 8x8 matrix on all three qubits."""
    out = np.ones((1, 1), dtype=complex)
    for k in reversed(range(N_QUBITS)):      # kron order: qubit 2, 1, 0 (qubit 0 = LSB)
        out = np.kron(out, u if k == q else I2)
    return out


def cx_matrix(ctrl, tgt):
    """CX as an 8x8 permutation: flip bit tgt of the index when bit ctrl is 1."""
    m = np.zeros((DIM, DIM), dtype=complex)
    for i in range(DIM):
        j = i ^ (1 << tgt) if (i >> ctrl) & 1 else i
        m[j, i] = 1
    return m


def projector(q, outcome):
    """|outcome><outcome| on qubit q, identity on the others (8x8)."""
    return np.diag([1.0 + 0j if ((i >> q) & 1) == outcome else 0j for i in range(DIM)])


def _conj(u, state):
    """u rho u^dagger on every classical block at once."""
    return u @ state @ u.conj().T


# ---------- one op on a state ----------

def apply_op(op, state, exact=False):
    """Apply one op (in the shared circuit format) to a (4, 8, 8) state."""
    name = op[0]

    if name in ("h", "s", "x"):
        u = {"h": H_EXACT if exact else H, "s": S, "x": X}[name]
        return _conj(embed(u, op[1]), state)

    if name in ("t", "tdg"):
        if exact:
            raise ValueError("T has no Gaussian-integer channel; use superopt.space (exact over Z[w])")
        return _conj(embed(T if name == "t" else TDG, op[1]), state)

    if name == "cx":
        return _conj(cx_matrix(op[1], op[2]), state)

    if name == "measure":
        # Split each block by the outcome m on qubit q, and move that part to the
        # block whose bit c is overwritten with m (the old value of c is lost).
        q, c = op[1], op[2]
        new = np.zeros_like(state)
        for v in range(NCL):
            for m in (0, 1):
                p = projector(q, m)
                w = (v & ~(1 << c)) | (m << c)
                new[w] += p @ state[v] @ p
        return new

    if name == "reset":
        # Kraus operators |0><0| and |0><1| on qubit q: both branches end in |0>.
        q = op[1]
        k0 = embed(np.array([[1, 0], [0, 0]], dtype=complex), q)
        k1 = embed(np.array([[0, 1], [0, 0]], dtype=complex), q)
        return _conj(k0, state) + _conj(k1, state)

    if name in ("if_x", "if_z"):
        # Feed-forward: act only on the blocks where classical bit c is 1.
        c, q = op[1], op[2]
        u = embed(X if name == "if_x" else Z, q)
        new = state.copy()
        for v in range(NCL):
            if (v >> c) & 1:
                new[v] = u @ state[v] @ u.conj().T
        return new

    if name == "copy":
        # Classical copy (Qiskit `store`): bit dst := bit src. Moves each block to the
        # block whose bit dst equals bit src; the old value of dst is lost.
        src, dst = op[1], op[2]
        new = np.zeros_like(state)
        for v in range(NCL):
            w = (v & ~(1 << dst)) | (((v >> src) & 1) << dst)
            new[w] += state[v]
        return new

    raise ValueError(f"unknown op: {op!r}")


def apply(circuit, state, exact=False):
    """Run a circuit (tuple of ops, first op first) on a state."""
    for op in circuit:
        state = apply_op(op, state, exact)
    return state


# ---------- channels as 256x256 matrices ----------

@lru_cache(maxsize=None)
def op_channel(op, exact=False):
    """The 256x256 matrix of one op: column j is the op applied to basis element j."""
    m = np.zeros((SIZE, SIZE), dtype=complex)
    for j in range(SIZE):
        e = np.zeros(SIZE, dtype=complex)
        e[j] = 1
        m[:, j] = apply_op(op, e.reshape(SHAPE), exact).reshape(SIZE)
    m.setflags(write=False)
    return m


def channel(circuit, exact=False):
    """The circuit's 256x256 channel: the product of its ops, last op on the left."""
    m = np.eye(SIZE, dtype=complex)
    for op in circuit:
        m = op_channel(op, exact) @ m
    return m


def count_h(circuit):
    """Number of H gates (the power of 2 by which the exact channel is scaled)."""
    return sum(1 for op in circuit if op[0] == "h")


# ---------- states ----------

def basis_state(qubits=0, clbits=0):
    """Qubits in basis state |qubits>, classical bits reading clbits, with certainty."""
    s = np.zeros(SHAPE, dtype=complex)
    s[clbits, qubits, qubits] = 1
    return s


def random_state(rng):
    """A random mixed classical-quantum state: random block weights, random density matrices.

    Rules must hold for every input, so fingerprints and tests use states like this,
    not just |000>.
    """
    weights = rng.dirichlet(np.ones(NCL))
    s = np.zeros(SHAPE, dtype=complex)
    for v in range(NCL):
        a = rng.normal(size=(DIM, DIM)) + 1j * rng.normal(size=(DIM, DIM))
        rho = a @ a.conj().T
        s[v] = weights[v] * rho / np.trace(rho)
    return s


def discard_bit(state, c):
    """Forget classical bit c: merge each pair of blocks that differ only in bit c.

    Used for context-dependent rules, which only hold when c is never read again.
    """
    new = np.zeros_like(state)
    for v in range(NCL):
        new[v & ~(1 << c)] += state[v]
    return new


def probabilities(state):
    """Probability of each classical value v (the block traces)."""
    return np.real(np.trace(state, axis1=1, axis2=2))
