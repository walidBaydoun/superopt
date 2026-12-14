"""Exact-enough channel semantics for small dynamic circuits (Qiskit QuantumCircuit input).

State of n qubits + m classical bits: array (2**m, 2**n, 2**n); block v holds the
(unnormalised) density matrix for classical value v = c0 + 2*c1 + ...
Qubit 0 is the least significant bit, as in Qiskit.
Every entry of every channel here is a Gaussian dyadic rational, so float64 is exact
for these sizes; we still compare with a 1e-9 tolerance.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

P0 = np.array([[1, 0], [0, 0]], dtype=complex)
P1 = np.array([[0, 0], [0, 1]], dtype=complex)
K_R1 = np.array([[0, 1], [0, 0]], dtype=complex)  # |0><1|


def _embed_1q(g, q, n):
    mats = [np.eye(2, dtype=complex)] * n
    mats = list(mats)
    mats[q] = g
    out = np.array([[1]], dtype=complex)
    for k in reversed(range(n)):          # qubit n-1 is the most significant factor
        out = np.kron(out, mats[k])
    return out


_unitary_cache = {}


def unitary_on(op, qubits, n):
    """Full 2**n x 2**n matrix of gate `op` acting on global `qubits` (Qiskit ordering)."""
    key = (op.name, tuple(float(p) for p in op.params), tuple(qubits), n)
    if key not in _unitary_cache:
        qc = QuantumCircuit(n)
        qc.append(op, list(qubits))
        _unitary_cache[key] = Operator(qc).data
    return _unitary_cache[key]


def _cond_mask(v_count, bits, value):
    """Boolean mask over classical values v where the bits (list, LSB first) equal value."""
    mask = np.zeros(v_count, dtype=bool)
    for v in range(v_count):
        got = 0
        for i, b in enumerate(bits):
            got |= ((v >> b) & 1) << i
        mask[v] = got == value
    return mask


def apply_circuit(state, circ, qmap=None, cmap=None):
    """Apply QuantumCircuit `circ` to `state`. qmap/cmap map circ's bit index -> global index."""
    m_count, dim, _ = state.shape
    n = int(np.log2(dim))
    if qmap is None:
        qmap = list(range(circ.num_qubits))
    if cmap is None:
        cmap = list(range(circ.num_clbits))
    for inst in circ.data:
        op = inst.operation
        qs = [qmap[circ.find_bit(q).index] for q in inst.qubits]
        cs = [cmap[circ.find_bit(c).index] for c in inst.clbits]
        name = op.name
        if name in ("barrier", "delay"):
            continue
        if name == "measure":
            q, c = qs[0], cs[0]
            out = np.zeros_like(state)
            Pq = (_embed_1q(P0, q, n), _embed_1q(P1, q, n))
            for v in range(m_count):
                for b in (0, 1):
                    w = (v & ~(1 << c)) | (b << c)
                    out[w] += Pq[b] @ state[v] @ Pq[b]
            state = out
        elif name == "reset":
            q = qs[0]
            K0, K1 = _embed_1q(P0, q, n), _embed_1q(K_R1, q, n)
            state = np.einsum("ij,vjk,lk->vil", K0, state, K0.conj()) + \
                np.einsum("ij,vjk,lk->vil", K1, state, K1.conj())
        elif name == "if_else":
            target, value = op.condition
            if hasattr(target, "_register") or type(target).__name__ == "Clbit":
                bits = [cmap[circ.find_bit(target).index]]
            else:  # ClassicalRegister
                bits = [cmap[circ.find_bit(b).index] for b in target]
            mask = _cond_mask(m_count, bits, value)
            s_true = np.where(mask[:, None, None], state, 0)
            s_false = state - s_true
            # body bit i corresponds to the instruction's bit i
            bq = qs
            bc = cs
            true_body = op.blocks[0]
            out = apply_circuit(s_true, true_body, bq, bc)
            if len(op.blocks) > 1 and op.blocks[1] is not None:
                out = out + apply_circuit(s_false, op.blocks[1], bq, bc)
            else:
                out = out + s_false
            state = out
        else:  # any unitary gate
            U = unitary_on(op, qs, n)
            state = np.einsum("ij,vjk,lk->vil", U, state, U.conj())
    return state


def channel(circ, n, m):
    """Full channel as a (2**m*4**n) x (2**m*4**n) matrix."""
    d = 2 ** n
    size = (2 ** m) * d * d
    M = np.zeros((size, size), dtype=complex)
    for k in range(size):
        e = np.zeros(size, dtype=complex)
        e[k] = 1
        M[:, k] = apply_circuit(e.reshape(2 ** m, d, d), circ).ravel()
    return M


def _discard_bits(M, n, m, bits):
    """Sum output blocks over the values of the discarded classical bits."""
    if not bits:
        return M
    d2 = 4 ** n
    out = np.zeros_like(M)
    mask = 0
    for b in bits:
        mask |= 1 << b
    for v in range(2 ** m):
        w = v & ~mask
        out[w * d2:(w + 1) * d2, :] += M[v * d2:(v + 1) * d2, :]
    return out


def equivalent_rule(a, b, n, m, discard_bits=()):
    """Equal as channels on every classical-quantum input (rewrite-rule semantics)."""
    Ma = _discard_bits(channel(a, n, m), n, m, discard_bits)
    Mb = _discard_bits(channel(b, n, m), n, m, discard_bits)
    return np.allclose(Ma, Mb, atol=1e-9)


def output_distribution(circ, n, m):
    """Whole-program semantics: start in |0...0>, bits 0; return P(classical value)."""
    d = 2 ** n
    s = np.zeros((2 ** m, d, d), dtype=complex)
    s[0, 0, 0] = 1
    s = apply_circuit(s, circ)
    return np.real(np.einsum("vii->v", s))


def equivalent_program(a, b, n, m):
    return np.allclose(output_distribution(a, n, m), output_distribution(b, n, m), atol=1e-9)
