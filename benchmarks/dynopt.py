"""dynopt: a prototype optimizer for the dynamic-circuit gaps Qiskit 2.6.2 level 3 leaves.

Run AFTER Qiskit's own level-3 pipeline:   out = dyn_optimize(transpile(circ, ..., optimization_level=3))

Rules (each one is a family the exhaustive search found Qiskit missing):
  R1  reset on a qubit already in |0>                         -> delete
  R2  gate / if-block whose qubits are all reset next           -> delete
  R3  diagonal gate (or if-block of diagonal gates) on a qubit
      that is in a basis state (just measured or reset)         -> delete
  R4  if-block of diagonal gates right before measuring that qubit -> delete
  R5  measure q->c twice in a row (nothing rewrites c between)   -> delete the second
  R6  known-value propagation: qubits known |0>/|1>, bits known 0/1
      (CX with known control, diagonal gates on known qubits,
       if-blocks with a known condition, ...)
  R7  adjacent if-blocks with the same condition                -> merge, clean the body
  R8  empty if-blocks                                           -> delete
  R9  if/else with identical branches                           -> unconditional
  R10 (classical-output mode) ops that cannot affect any later
      measurement                                               -> delete
Optional (classical post-processing): defer_pauli_corrections() moves conditional
Pauli corrections out of the circuit into a classical XOR applied to the counts.

Assumptions are explicit flags:
  assume_zero_start   qubits start in |0> (Qiskit's own default: qubits_initially_zero=True)
  bits_zero_start     classical bits start at 0
  classical_output    only the classical bits are read after the circuit (Sampler)
"""
from __future__ import annotations

import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Clbit
from qiskit.circuit.classical import expr
from qiskit.circuit.library import XGate, ZGate
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import InverseCancellation, Optimize1qGatesDecomposition, CommutativeCancellation

DIAG_1Q = {"z", "s", "sdg", "t", "tdg", "rz", "p", "u1", "id"}
CLIFFORD_1Q = {"h", "s", "sdg", "x", "y", "z", "sx", "sxdg", "id"}


# ----------------------------------------------------------------- helpers
def _bits(circ, inst):
    qs = [circ.find_bit(q).index for q in inst.qubits]
    cs = [circ.find_bit(c).index for c in inst.clbits]
    return qs, cs


def _writes(circ, inst):
    """Clbit indices (of circ) that `inst` may write."""
    op = inst.operation
    _, cs = _bits(circ, inst)
    if op.name == "measure":
        return set(cs)
    if op.name == "store":
        lv = op.lvalue.var
        return {circ.find_bit(lv).index} if isinstance(lv, Clbit) else {circ.find_bit(b).index for b in lv}
    if getattr(op, "blocks", None):
        out = set()
        for blk in op.blocks:
            if blk is None:
                continue
            for bi in blk.data:
                for w in _writes(blk, bi):
                    out.add(cs[w])
        return out
    return set()


def _is_diag_body(blk):
    """True if the block only applies diagonal one-qubit gates."""
    return all(bi.operation.name in DIAG_1Q and bi.operation.num_qubits == 1 for bi in blk.data)


def _blocks(op):
    return [b for b in (getattr(op, "blocks", None) or []) if b is not None]


def _simple_cond(circ, op):
    """(clbit_index, value) for a single-bit condition, else None."""
    cond = getattr(op, "condition", None)
    if isinstance(cond, tuple) and isinstance(cond[0], Clbit):
        return circ.find_bit(cond[0]).index, int(cond[1])
    if isinstance(cond, expr.Var) and isinstance(cond.var, Clbit):
        return circ.find_bit(cond.var).index, 1
    return None


def _next_on(circ, i, q=None, c=None):
    """Index of the next instruction after i touching qubit q (or clbit c)."""
    for j in range(i + 1, len(circ.data)):
        qs, cs = _bits(circ, circ.data[j])
        if (q is not None and q in qs) or (c is not None and c in cs):
            return j
    return None


def _prev_on(circ, i, q):
    for j in range(i - 1, -1, -1):
        qs, _ = _bits(circ, circ.data[j])
        if q in qs:
            return j
    return None


def _rebuild(circ, data):
    out = circ.copy_empty_like()
    for inst in data:
        out.append(inst)
    return out


def _clean_body(body):
    """Let Qiskit cancel/merge gates inside a body (keeps the gate set closed)."""
    names = sorted({i.operation.name for i in body.data} - {"measure", "reset", "barrier"})
    pm = PassManager([InverseCancellation(), CommutativeCancellation(),
                      Optimize1qGatesDecomposition(basis=names or None)])
    try:
        return pm.run(body)
    except Exception:  # noqa: BLE001
        return body


def _const_cond(circ, op):
    """If an if-condition has the same truth value for every value of the bits it reads,
    return that value (True/False); else None. Covers literals, c and not c, c or not c..."""
    cond = getattr(op, "condition", None)
    if cond is None:
        return None
    from program_sim import Ctx, cond_true
    if isinstance(cond, tuple):
        return None
    bits = sorted({circ.find_bit(v.var).index for v in expr.iter_vars(cond) if isinstance(v.var, Clbit)})
    if any(not isinstance(v.var, Clbit) for v in expr.iter_vars(cond)) or len(bits) > 8:
        return None
    ctx = Ctx(circ, list(range(circ.num_clbits)))
    vals = set()
    for assign in range(2 ** len(bits)):
        v = 0
        for i, b in enumerate(bits):
            v |= ((assign >> i) & 1) << b
        vals.add(bool(cond_true(cond, v, ctx)))
    return vals.pop() if len(vals) == 1 else None


# ----------------------------------------------------------------- local rules
def _pass_local(circ, assume_zero_start):
    """R1-R5, R7-R9 on one level of the circuit. Returns (new_circ, changed)."""
    data = list(circ.data)
    n = len(data)
    drop = set()
    replace = {}
    for i, inst in enumerate(data):
        if i in drop:
            continue
        op = inst.operation
        qs, cs = _bits(circ, inst)
        name = op.name
        # R1: reset on |0>  (start of circuit, or right after another reset)
        if name == "reset":
            p = _prev_on(circ, i, qs[0])
            if (p is None and assume_zero_start) or (p is not None and data[p].operation.name == "reset" and p not in drop):
                drop.add(i)
                continue
        # R2: gate / if-block (writes no bits) whose every qubit is reset next
        if name not in ("measure", "reset", "store", "barrier", "delay") and not _writes(circ, inst) and qs:
            ok = True
            for q in qs:
                j = _next_on(circ, i, q=q)
                if j is None or data[j].operation.name != "reset":
                    ok = False
                    break
            if ok:
                drop.add(i)
                continue
        # R3: diagonal 1q gate / diagonal if-block on a qubit in a basis state
        diag_here = (name in DIAG_1Q and op.num_qubits == 1) or (
            name == "if_else" and len(qs) == 1 and all(_is_diag_body(b) for b in _blocks(op)))
        if diag_here:
            p = _prev_on(circ, i, qs[0])
            if p is not None and data[p].operation.name in ("measure", "reset"):
                drop.add(i)
                continue
        # R4: diagonal if-block right before measuring that qubit
        if name == "if_else" and len(qs) == 1 and all(_is_diag_body(b) for b in _blocks(op)):
            j = _next_on(circ, i, q=qs[0])
            if j is not None and data[j].operation.name == "measure":
                drop.add(i)
                continue
        # R5: measure q->c ; measure q->c (nothing rewrites c in between) -> drop the second
        if name == "measure":
            j = _next_on(circ, i, q=qs[0])
            if j is not None and data[j].operation.name == "measure":
                q2, c2 = _bits(circ, data[j])
                if c2 == cs and not any(cs[0] in _writes(circ, data[k]) for k in range(i + 1, j)):
                    drop.add(j)
        # R6b: condition with a constant truth value -> inline the taken branch / drop
        if name == "if_else":
            sc = _simple_cond(circ, op)
            k = _const_cond(circ, op)
            if k is not None:
                body = op.blocks[0] if k else (op.blocks[1] if len(op.blocks) > 1 else None)
                if body is None:
                    drop.add(i)
                else:
                    replace[i] = ("inline", body, inst)
                continue
            # D1: if (c) { if (c) {B} } -> if (c) {B}   (outer body is exactly one inner if)
            no_else = len(op.blocks) == 1 or op.blocks[1] is None
            if sc is not None and no_else and len(op.blocks[0].data) == 1 \
                    and op.blocks[0].data[0].operation.name == "if_else":
                blk = op.blocks[0]
                inner = blk.data[0]
                iop = inner.operation
                inner_no_else = len(iop.blocks) == 1 or iop.blocks[1] is None
                icond = iop.condition
                if inner_no_else and isinstance(icond, tuple) and isinstance(icond[0], Clbit):
                    inner_bit = circ.find_bit(inst.clbits[blk.find_bit(icond[0]).index]).index
                    if inner_bit == sc[0] and int(icond[1]) == sc[1]:
                        ib = iop.blocks[0]
                        nb = QuantumCircuit(list(inst.qubits), list(inst.clbits))
                        for bi in ib.data:
                            qmap = [inst.qubits[blk.find_bit(inner.qubits[ib.find_bit(q).index]).index] for q in bi.qubits]
                            cmap = [inst.clbits[blk.find_bit(inner.clbits[ib.find_bit(c).index]).index] for c in bi.clbits]
                            nb.append(bi.operation, qmap, cmap)
                        replace[i] = ("rewrap", nb, inst)
                        continue
        # R8: empty if-block
        if name == "if_else" and all(len(b.data) == 0 for b in _blocks(op)):
            drop.add(i)
            continue
        # R9: identical branches
        if name == "if_else" and len(op.blocks) == 2 and op.blocks[1] is not None and op.blocks[0] == op.blocks[1]:
            replace[i] = ("inline", op.blocks[0], inst)
            continue
        # R7: merge with the next if-block on the same single-bit condition
        if name == "if_else" and (op.blocks[1] if len(op.blocks) > 1 else None) is None:
            sc = _simple_cond(circ, op)
            if sc is None or sc[0] in _writes(circ, inst):
                continue
            wires_i = set(("q", q) for q in qs) | set(("c", c) for c in cs)
            for j in range(i + 1, n):
                if j in drop:
                    continue
                inst_j = data[j]
                qj, cj = _bits(circ, inst_j)
                wires_j = set(("q", q) for q in qj) | set(("c", c) for c in cj)
                opj = inst_j.operation
                if opj.name == "if_else" and _simple_cond(circ, opj) == sc and \
                        (opj.blocks[1] if len(opj.blocks) > 1 else None) is None:
                    # everything between must avoid both blocks' wires
                    between_ok = all(
                        not ((set(("q", q) for q in _bits(circ, data[k])[0]) | set(("c", c) for c in _bits(circ, data[k])[1]))
                             & (wires_i | wires_j)) for k in range(i + 1, j) if k not in drop)
                    if between_ok:
                        replace[i] = ("merge", j, inst, inst_j)
                        drop.add(j)
                    break
                if wires_j & wires_i:
                    break
    if not drop and not replace:
        return circ, False
    out = circ.copy_empty_like()
    for i, inst in enumerate(data):
        if i in drop:
            continue
        if i in replace:
            kind = replace[i][0]
            if kind == "rewrap":
                nb, orig = replace[i][1], replace[i][2]
                out.append(orig.operation.replace_blocks([nb]), orig.qubits, orig.clbits)
                continue
            if kind == "inline":
                body, orig = replace[i][1], replace[i][2]
                qmap = list(orig.qubits)
                cmap = list(orig.clbits)
                for bi in body.data:
                    out.append(bi.operation, [qmap[body.find_bit(q).index] for q in bi.qubits],
                               [cmap[body.find_bit(c).index] for c in bi.clbits])
                continue
            _, j, a, b = replace[i]
            qubits = list(dict.fromkeys(list(a.qubits) + list(b.qubits)))
            clbits = list(dict.fromkeys(list(a.clbits) + list(b.clbits)))
            body = QuantumCircuit(qubits, clbits)
            for src in (a, b):
                blk = src.operation.blocks[0]
                for bi in blk.data:
                    body.append(bi.operation, [src.qubits[blk.find_bit(q).index] for q in bi.qubits],
                                [src.clbits[blk.find_bit(c).index] for c in bi.clbits])
            body = _clean_body(body)
            if len(body.data) == 0:
                continue
            new_op = a.operation.replace_blocks([body])
            out.append(new_op, qubits, clbits)
            continue
        out.append(inst)
    return out, True


# ----------------------------------------------------------------- R6 known values
def _pass_known(circ, assume_zero_start, bits_zero_start):
    qv = {q: (0 if assume_zero_start else None) for q in range(circ.num_qubits)}
    cv = {c: (0 if bits_zero_start else None) for c in range(circ.num_clbits)}
    out = circ.copy_empty_like()
    changed = False

    def unknown_q(qs):
        for q in qs:
            qv[q] = None

    for inst in circ.data:
        op = inst.operation
        qs, cs = _bits(circ, inst)
        name = op.name
        if name == "reset":
            if qv[qs[0]] == 0:
                changed = True
                continue
            qv[qs[0]] = 0
        elif name in DIAG_1Q and op.num_qubits == 1 and qv[qs[0]] is not None:
            changed = True            # phase on a basis state = global phase
            continue
        elif name == "x":
            if qv[qs[0]] is not None:
                qv[qs[0]] ^= 1
        elif name in ("cx", "cz"):
            a, b = qs
            if name == "cz" and qv[b] is not None and qv[a] is None:
                a, b = b, a
            if qv[a] == 0:
                changed = True
                continue
            if qv[a] == 1:
                changed = True
                gate = XGate() if name == "cx" else ZGate()
                out.append(gate, [inst.qubits[qs.index(b)]], [])
                if name == "cx" and qv[b] is not None:
                    qv[b] ^= 1
                continue
            if name == "cz" and qv[b] is not None:
                continue_flag = qv[b] == 0
                if continue_flag:
                    changed = True
                    continue
            if name == "cx":
                qv[b] = None
        elif name == "measure":
            cv[cs[0]] = qv[qs[0]]
            out.append(inst)
            continue
        elif name == "if_else":
            sc = _simple_cond(circ, op)
            if sc is not None and cv[sc[0]] is not None:
                changed = True
                taken = (cv[sc[0]] == sc[1])
                body = op.blocks[0] if taken else (op.blocks[1] if len(op.blocks) > 1 else None)
                if body is not None:
                    for bi in body.data:
                        out.append(bi.operation, [inst.qubits[body.find_bit(q).index] for q in bi.qubits],
                                   [inst.clbits[body.find_bit(c).index] for c in bi.clbits])
                    # values after an inlined body: be conservative
                    unknown_q(qs)
                    for w in _writes(circ, inst):
                        cv[w] = None
                continue
            touched = set()
            for blk in _blocks(op):
                for bi in blk.data:
                    if not (bi.operation.name in DIAG_1Q and bi.operation.num_qubits == 1):
                        for q in bi.qubits:
                            touched.add(qs[blk.find_bit(q).index])
            unknown_q(touched)
            for w in _writes(circ, inst):
                cv[w] = None
        elif name in ("barrier", "delay"):
            pass
        else:
            unknown_q(qs)
            for w in _writes(circ, inst):
                cv[w] = None
        out.append(inst)
    return out, changed


# ----------------------------------------------------------------- R10 dead code
def _pass_dead(circ):
    """Classical-output mode: drop ops that cannot influence any later measurement/store."""
    live_q = set()
    keep = []
    changed = False
    for inst in reversed(circ.data):
        op = inst.operation
        qs, _ = _bits(circ, inst)
        writes = _writes(circ, inst)
        if op.name in ("measure", "store") or writes:
            keep.append(inst)
            live_q |= set(qs)
            continue
        if op.name in ("barrier", "delay"):
            keep.append(inst)
            continue
        if not (set(qs) & live_q):
            changed = True
            continue
        if op.name == "reset":
            keep.append(inst)
            live_q.discard(qs[0])        # the value before a reset never matters
            continue
        keep.append(inst)
        live_q |= set(qs)
    if not changed:
        return circ, False
    return _rebuild(circ, reversed(keep)), True


# ----------------------------------------------------------------- driver
def _recurse(circ, fn):
    out = circ.copy_empty_like()
    for inst in circ.data:
        op = inst.operation
        if op.name in ("if_else", "while_loop", "for_loop", "switch_case", "box") and getattr(op, "blocks", None):
            new_blocks = [fn(b) if b is not None else None for b in op.blocks]
            out.append(op.replace_blocks(new_blocks), inst.qubits, inst.clbits)
        else:
            out.append(inst)
    return out


def dyn_optimize(circ, assume_zero_start=True, bits_zero_start=True, classical_output=True, max_rounds=20):
    """Apply R1-R10 to a fixed point. Flags as documented in the module docstring."""
    def inner(c):   # inside blocks: no assumptions about values
        c = _recurse(c, inner)
        for _ in range(max_rounds):
            c, ch = _pass_local(c, False)
            if not ch:
                break
        return c

    cur = circ
    for _ in range(max_rounds):
        changed = False
        cur = _recurse(cur, inner)
        cur, ch = _pass_local(cur, assume_zero_start)
        changed |= ch
        cur, ch = _pass_known(cur, assume_zero_start, bits_zero_start)
        changed |= ch
        if classical_output:
            cur, ch = _pass_dead(cur)
            changed |= ch
        if not changed:
            break
    return cur


# ----------------------------------------------------------------- Pauli-frame deferral
_FRAME_RULES = {
    # gate: function(frame of the qubit) for 1q Cliffords; frame = [x_set, z_set]
    "h": lambda f: [f[1], f[0]],
    "s": lambda f: [f[0], f[1] ^ f[0]],
    "sdg": lambda f: [f[0], f[1] ^ f[0]],
    "sx": lambda f: [f[0] ^ f[1], f[1]],
    "sxdg": lambda f: [f[0] ^ f[1], f[1]],
    "x": lambda f: f, "y": lambda f: f, "z": lambda f: f, "id": lambda f: f,
}


def _rz_kind(theta):
    k = theta / (math.pi / 2)
    if abs(k - round(k)) > 1e-9:
        return None
    return int(round(k)) % 4


def _pauli_of(op):
    """'x', 'y', 'z' if op is that Pauli up to a global phase (incl. rz/p of +-pi), else None."""
    if op.name in ("x", "y", "z"):
        return op.name
    if op.name in ("rz", "p", "u1"):
        k = _rz_kind(float(op.params[0]))
        return "z" if k == 2 else ("id" if k == 0 else None)
    return None


def defer_pauli_corrections(circ):
    """Move classically conditioned Pauli corrections (any condition) out of the circuit.

    Each correction is pushed forward through Clifford gates as a 'Pauli frame'. When a
    frame's X part reaches a measurement, that result bit is corrected in post-processing
    (result ^= condition); its Z part vanishes. Conditions are evaluated in post-processing,
    in program order, on the already-corrected bit values - so chains (teleportation hop
    after hop) work. Bails out (returns None) if a frame reaches a non-Clifford gate or an
    if-block that is not itself deferred, or if a corrected bit is read by anything other
    than a deferred correction, or a condition bit is rewritten later.
    Returns (new_circuit, post): post(v) maps a raw classical value v to the corrected one.
    """
    from program_sim import Ctx, cond_true
    data = list(circ.data)
    nq = circ.num_qubits

    def deferrable(i):
        inst = data[i]
        op = inst.operation
        if op.name != "if_else" or (len(op.blocks) > 1 and op.blocks[1] is not None):
            return False
        body = op.blocks[0]
        if not body.data or any(_pauli_of(bi.operation) is None for bi in body.data):
            return False
        if _writes(circ, inst):
            return False
        read = set(_bits(circ, inst)[1])
        return not any(read & _writes(circ, data[k]) for k in range(i + 1, len(data)))

    is_def = [deferrable(i) for i in range(len(data))]
    frame = {q: [frozenset(), frozenset()] for q in range(nq)}
    events = []                  # ("cond", cid, condition) / ("meas", clbit, frozenset(cids))
    conds = []
    out = circ.copy_empty_like()
    for i, inst in enumerate(data):
        op = inst.operation
        qs, cs = _bits(circ, inst)
        name = op.name
        if is_def[i]:
            conds.append(op.condition)
            cid = len(conds) - 1
            events.append(("cond", cid, op.condition))
            body = op.blocks[0]
            for bi in body.data:
                q = qs[body.find_bit(bi.qubits[0]).index]
                g = _pauli_of(bi.operation)
                fx, fz = frame[q]
                if g in ("x", "y"):
                    fx = fx ^ {cid}
                if g in ("z", "y"):
                    fz = fz ^ {cid}
                frame[q] = [frozenset(fx), frozenset(fz)]
            continue
        if name == "if_else" or getattr(op, "blocks", None):
            if any(frame[q][0] or frame[q][1] for q in qs):
                return None
            out.append(inst)
            continue
        if name == "measure":
            q, c = qs[0], cs[0]
            if frame[q][0]:
                for k in range(i + 1, len(data)):
                    _, ck = _bits(circ, data[k])
                    if c in ck and not is_def[k] and data[k].operation.name != "measure":
                        return None          # read by something we cannot fix classically
                    if c in _writes(circ, data[k]):
                        return None
            events.append(("meas", c, frame[q][0]))
            frame[q] = [frame[q][0], frozenset()]
            out.append(inst)
            continue
        if name == "reset":
            frame[qs[0]] = [frozenset(), frozenset()]
            out.append(inst)
            continue
        if name in ("barrier", "delay"):
            out.append(inst)
            continue
        if name in _FRAME_RULES:
            q = qs[0]
            frame[q] = [frozenset(s) for s in _FRAME_RULES[name]([set(frame[q][0]), set(frame[q][1])])]
        elif name in ("rz", "p", "u1"):
            k = _rz_kind(float(op.params[0]))
            q = qs[0]
            if k is None:
                if frame[q][0]:
                    return None
            elif k % 2 == 1:
                frame[q] = [frame[q][0], frozenset(frame[q][1] ^ frame[q][0])]
        elif name == "cx":
            a, b = qs
            ax, az = frame[a]
            bx, bz = frame[b]
            frame[a] = [ax, frozenset(az ^ bz)]
            frame[b] = [frozenset(bx ^ ax), bz]
        elif name == "cz":
            a, b = qs
            ax, az = frame[a]
            bx, bz = frame[b]
            frame[a] = [ax, frozenset(az ^ bx)]
            frame[b] = [bx, frozenset(bz ^ ax)]
        elif name == "swap":
            a, b = qs
            frame[a], frame[b] = frame[b], frame[a]
        else:
            if any(frame[q][0] or frame[q][1] for q in qs):
                return None
        out.append(inst)
    ctx = Ctx(circ, list(range(circ.num_clbits)))

    def post(v):
        w = v                      # corrected classical value, built in program order
        val = {}
        for ev in events:
            if ev[0] == "cond":
                val[ev[1]] = int(cond_true(ev[2], w, ctx))
            else:
                _, c, ids = ev
                flip = 0
                for cid in ids:
                    flip ^= val[cid]
                w ^= flip << c
        return w

    post.n_corrections = len(conds)
    return out, post


def reset_after_measure_to_cond_x(circ):
    """Hardware trade for IBM Heron: 'measure q->c; reset q' -> 'measure q->c; if (c) x q'.
    This is Qiskit's own ResetAfterMeasureSimplification pass, which level 3 never runs.
    Worth it when a reset (~1000 ns) costs more than feed-forward + X (~600 + 32 ns); the
    conditional X sits on the just-measured qubit, which is the case IBM's fast path targets."""
    from superopt.qiskit_fixes import ResetAfterMeasureSimplificationFixed   # Qiskit 2.6.2 bug fix
    return PassManager([ResetAfterMeasureSimplificationFixed()]).run(circ)


def post_dist(p, post):
    """Apply a post-processing map to a probability vector indexed by classical value."""
    q = np.zeros_like(p)
    for v, pv in enumerate(p):
        q[post(v)] += pv
    return q


def post_counts(counts, post, num_clbits):
    fixed = {}
    for key, n in counts.items():
        v = int(key.replace(" ", ""), 2)
        w = post(v)
        k2 = format(w, f"0{num_clbits}b")
        fixed[k2] = fixed.get(k2, 0) + n
    return fixed




def repeated_measure_to_copy(circ):
    """'measure q->a; ...; measure q->b' with nothing touching q (and nothing writing a) in
    between -> 'measure q->a; ...; copy a->b'. Exact: the second measurement of an
    unchanged, already-measured qubit returns the same value and leaves it unchanged.
    (On hardware the copy repeats the first readout error instead of drawing a new one.)"""
    out = circ.copy_empty_like()
    last = {}                         # qubit -> clbit holding its latest measurement, or None
    for inst in circ.data:
        op = inst.operation
        qs = [circ.find_bit(q).index for q in inst.qubits]
        written = set()
        if op.name == "measure":
            written = {circ.find_bit(inst.clbits[0]).index}
        elif op.name == "store":
            written = {circ.find_bit(op.lvalue.var).index}
        elif getattr(op, "blocks", None):
            for b in op.blocks:
                if b is not None:
                    for bi in b.data:
                        if bi.operation.name in ("measure", "store"):
                            written |= {circ.find_bit(c).index for c in inst.clbits}
        if op.name == "measure" and last.get(qs[0]) is not None:
            a, b = last[qs[0]], circ.find_bit(inst.clbits[0]).index
            if a != b:
                out.store(out.clbits[b], out.clbits[a])
            for k, v in list(last.items()):        # b was overwritten
                if v == b and k != qs[0]:
                    last[k] = None
            continue
        for k, v in list(last.items()):
            if v in written:
                last[k] = None
        for q in qs:
            last[q] = None
        if op.name == "measure":
            last[qs[0]] = circ.find_bit(inst.clbits[0]).index
        out.append(inst)
    return out
