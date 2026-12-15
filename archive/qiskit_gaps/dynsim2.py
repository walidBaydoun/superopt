"""Exact channel semantics for small dynamic circuits, extended to the full Qiskit 2.x
control-flow surface: if/else (bit, register or classical-expression conditions),
switch/case, for loops, while loops (terminating), box, and Store into clbits.

State: array (2**m, 2**n, 2**n); block v = density matrix when the classical bits read v
(v = c0 + 2*c1 + ...). Qubit 0 / clbit 0 are least significant, as in Qiskit.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Clbit, ClassicalRegister
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import CASE_DEFAULT
from qiskit.quantum_info import Operator

P = (np.array([[1, 0], [0, 0]], complex), np.array([[0, 0], [0, 1]], complex))
K_R1 = np.array([[0, 1], [0, 0]], complex)
_cache = {}


def _embed_1q(g, q, n):
    out = np.array([[1]], complex)
    for k in reversed(range(n)):
        out = np.kron(out, g if k == q else np.eye(2))
    return out


def unitary_on(op, qubits, n):
    key = (op.name, tuple(float(p) for p in op.params), tuple(qubits), n)
    if key not in _cache:
        qc = QuantumCircuit(n)
        qc.append(op, list(qubits))
        _cache[key] = Operator(qc).data
    return _cache[key]


def apply_local(state, U, qubits, n):
    """rho -> U rho U^dagger for a k-qubit matrix U on `qubits` (Qiskit ordering: qubits[0]
    is the least significant index bit of U), applied to every classical block."""
    k = len(qubits)
    V = state.shape[0]
    T = state.reshape((V,) + (2,) * (2 * n))
    Ut = U.reshape((2,) * (2 * k))                     # (out_{k-1..0}, in_{k-1..0})
    order = list(reversed(qubits))                     # U axis i <-> qubit order[i]
    for side, mat in ((0, Ut), (1, Ut.conj())):
        axes = [1 + side * n + (n - 1 - q) for q in order]
        T = np.tensordot(mat, T, axes=(list(range(k, 2 * k)), axes))
        # tensordot puts the k new axes first; move them back into place
        T = np.moveaxis(T, list(range(k)), axes)
    return T.reshape(state.shape)


# ---------- classical values ----------
class Ctx:
    """Maps a circuit's clbits to global clbit indices."""

    def __init__(self, circ, cmap):
        self.circ, self.cmap = circ, cmap

    def gbit(self, clbit):
        return self.cmap[self.circ.find_bit(clbit).index]


def _read(v, bits):
    out = 0
    for i, b in enumerate(bits):
        out |= ((v >> b) & 1) << i
    return out


def eval_expr(e, v, ctx):
    """Evaluate a classical expression on classical value v. Returns int (bool as 0/1)."""
    if isinstance(e, expr.Var):
        if isinstance(e.var, Clbit):
            return (v >> ctx.gbit(e.var)) & 1
        if isinstance(e.var, ClassicalRegister):
            return _read(v, [ctx.gbit(b) for b in e.var])
        raise NotImplementedError("standalone Var")
    if isinstance(e, expr.Value):
        return int(e.value)
    if isinstance(e, expr.Cast):
        x = eval_expr(e.operand, v, ctx)
        return int(bool(x)) if isinstance(e.type, types.Bool) else x
    if isinstance(e, expr.Unary):
        x = eval_expr(e.operand, v, ctx)
        if e.op == expr.Unary.Op.LOGIC_NOT:
            return int(not x)
        if e.op == expr.Unary.Op.BIT_NOT:
            width = e.type.width if hasattr(e.type, "width") else 1
            return (~x) & ((1 << width) - 1)
        raise NotImplementedError(e.op)
    if isinstance(e, expr.Binary):
        a, b = eval_expr(e.left, v, ctx), eval_expr(e.right, v, ctx)
        O = expr.Binary.Op
        table = {O.BIT_AND: a & b, O.BIT_OR: a | b, O.BIT_XOR: a ^ b,
                 O.LOGIC_AND: int(bool(a) and bool(b)), O.LOGIC_OR: int(bool(a) or bool(b)),
                 O.EQUAL: int(a == b), O.NOT_EQUAL: int(a != b),
                 O.LESS: int(a < b), O.LESS_EQUAL: int(a <= b),
                 O.GREATER: int(a > b), O.GREATER_EQUAL: int(a >= b)}
        if e.op in table:
            return table[e.op]
        raise NotImplementedError(e.op)
    raise NotImplementedError(type(e))


def cond_true(cond, v, ctx):
    if isinstance(cond, expr.Expr):
        return bool(eval_expr(cond, v, ctx))
    target, value = cond
    if isinstance(target, Clbit):
        return ((v >> ctx.gbit(target)) & 1) == int(value)
    return _read(v, [ctx.gbit(b) for b in target]) == int(value)


def target_value(target, v, ctx):
    if isinstance(target, expr.Expr):
        return eval_expr(target, v, ctx)
    if isinstance(target, Clbit):
        return (v >> ctx.gbit(target)) & 1
    return _read(v, [ctx.gbit(b) for b in target])


def _mask(m_count, pred):
    return np.array([pred(v) for v in range(m_count)], dtype=bool)


# ---------- evolution ----------
def apply_circuit(state, circ, qmap=None, cmap=None, max_while=64):
    m_count, dim, _ = state.shape
    n = int(round(np.log2(dim)))
    qmap = list(range(circ.num_qubits)) if qmap is None else qmap
    cmap = list(range(circ.num_clbits)) if cmap is None else cmap
    ctx = Ctx(circ, cmap)
    for inst in circ.data:
        op = inst.operation
        name = op.name
        qs = [qmap[circ.find_bit(q).index] for q in inst.qubits]
        cs = [cmap[circ.find_bit(c).index] for c in inst.clbits]
        if name in ("barrier", "delay"):
            continue
        if name == "measure":
            q, c = qs[0], cs[0]
            out = np.zeros_like(state)
            proj = (apply_local(state, P[0], [q], n), apply_local(state, P[1], [q], n))
            for v in range(m_count):
                for b in (0, 1):
                    out[(v & ~(1 << c)) | (b << c)] += proj[b][v]
            state = out
        elif name == "reset":
            state = apply_local(state, P[0], [qs[0]], n) + apply_local(state, K_R1, [qs[0]], n)
        elif name == "store":
            lv, rv = op.lvalue, op.rvalue
            if isinstance(lv.var, Clbit):
                lbits = [ctx.gbit(lv.var)]
            else:
                lbits = [ctx.gbit(b) for b in lv.var]
            out = np.zeros_like(state)
            for v in range(m_count):
                val = eval_expr(rv, v, ctx)
                w = v
                for i, b in enumerate(lbits):
                    w = (w & ~(1 << b)) | (((val >> i) & 1) << b)
                out[w] += state[v]
            state = out
        elif name == "if_else":
            mk = _mask(m_count, lambda v: cond_true(op.condition, v, ctx))
            s_t = np.where(mk[:, None, None], state, 0)
            s_f = state - s_t
            out = apply_circuit(s_t, op.blocks[0], qs, cs)
            if len(op.blocks) > 1 and op.blocks[1] is not None:
                out = out + apply_circuit(s_f, op.blocks[1], qs, cs)
            else:
                out = out + s_f
            state = out
        elif name == "switch_case":
            out = np.zeros_like(state)
            remaining = np.ones(m_count, dtype=bool)
            vals = [target_value(op.target, v, ctx) for v in range(m_count)]
            default_body = None
            for labels, body in op.cases_specifier():
                hit = np.zeros(m_count, dtype=bool)
                for lab in labels:
                    if lab is CASE_DEFAULT:
                        default_body = body
                        continue
                    hit |= np.array([x == int(lab) for x in vals])
                hit &= remaining
                remaining &= ~hit
                if hit.any():
                    out = out + apply_circuit(np.where(hit[:, None, None], state, 0), body, qs, cs)
            rest = np.where(remaining[:, None, None], state, 0)
            out = out + (apply_circuit(rest, default_body, qs, cs) if default_body is not None else rest)
            state = out
        elif name == "for_loop":
            indexset, param, body = op.params
            for i in indexset:
                b = body.assign_parameters({param: i}) if (param is not None and param in body.parameters) else body
                state = apply_circuit(state, b, qs, cs)
        elif name == "while_loop":
            body = op.blocks[0]
            done = np.zeros_like(state)
            cur = state
            for _ in range(max_while):
                mk = _mask(m_count, lambda v: cond_true(op.condition, v, ctx))
                done = done + np.where(mk[:, None, None], 0, cur)
                cur = np.where(mk[:, None, None], cur, 0)
                if np.abs(cur).max() < 1e-13:
                    break
                cur = apply_circuit(cur, body, qs, cs)
            else:
                raise RuntimeError("while loop did not terminate within max_while")
            state = done
        elif name == "box":
            state = apply_circuit(state, op.blocks[0], qs, cs)
        elif hasattr(op, "to_matrix") or op.num_clbits == 0:
            key = (op.name, tuple(float(p) for p in op.params))
            if key not in _cache:
                _cache[key] = Operator(op).data
            state = apply_local(state, _cache[key], qs, n)
        else:
            raise NotImplementedError(name)
    return state


def ptrace(state, n, qubits):
    """Trace out `qubits` from every classical block of `state` (shape (V, 2**n, 2**n))."""
    if not qubits:
        return state
    V = state.shape[0]
    t = state.reshape((V,) + (2,) * n + (2,) * n)
    cur = list(range(n - 1, -1, -1))      # axis order: most significant qubit first
    for q in qubits:
        pos = cur.index(q)
        t = np.trace(t, axis1=1 + pos, axis2=1 + len(cur) + pos)
        cur.remove(q)
    d = 2 ** len(cur)
    return t.reshape(V, d, d)


def channel(circ, n, m, discard_qubits=()):
    d = 2 ** n
    size = (2 ** m) * d * d
    cols = []
    for k in range(size):
        e = np.zeros(size, complex)
        e[k] = 1
        out = apply_circuit(e.reshape(2 ** m, d, d), circ)
        cols.append(ptrace(out, n, tuple(discard_qubits)).ravel())
    return np.array(cols).T


def _discard(M, n, m, bits):
    if not bits:
        return M
    d2, mask = 4 ** n, sum(1 << b for b in bits)
    out = np.zeros_like(M)
    for v in range(2 ** m):
        w = v & ~mask
        out[w * d2:(w + 1) * d2] += M[v * d2:(v + 1) * d2]
    return out


def _discard_out(M, n_out, m, bits):
    """Sum output blocks over discarded classical bits; n_out = qubits left after tracing."""
    if not bits:
        return M
    d2, mask = 4 ** n_out, sum(1 << b for b in bits)
    out = np.zeros_like(M)
    for v in range(2 ** m):
        w = v & ~mask
        out[w * d2:(w + 1) * d2] += M[v * d2:(v + 1) * d2]
    return out


def equivalent_rule(a, b, n, m, discard_bits=(), discard_qubits=()):
    """Equal on every classical-quantum input. discard_bits / discard_qubits: outputs
    nobody looks at afterwards (bit never read again / qubit never used again)."""
    n_out = n - len(discard_qubits)
    Ma = _discard_out(channel(a, n, m, discard_qubits), n_out, m, discard_bits)
    Mb = _discard_out(channel(b, n, m, discard_qubits), n_out, m, discard_bits)
    return np.allclose(Ma, Mb, atol=1e-9)


def output_distribution(circ, n, m):
    d = 2 ** n
    s = np.zeros((2 ** m, d, d), complex)
    s[0, 0, 0] = 1
    return np.real(np.einsum("vii->v", apply_circuit(s, circ)))


def equivalent_program(a, b, n, m):
    return np.allclose(output_distribution(a, n, m), output_distribution(b, n, m), atol=1e-9)
