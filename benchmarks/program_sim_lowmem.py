
import numpy as np

from qiskit.circuit import Clbit
from qiskit.circuit.controlflow import CASE_DEFAULT
from qiskit.quantum_info import Operator

from program_sim import (
    Ctx,
    eval_expr,
    cond_true,
    target_value
)


# ==================================================
# APPLY A LOCAL GATE TO A STATE VECTOR
# ==================================================

def _apply_gate(psi, U, qs, n):

    k = len(qs)

    axes = [
        n - 1 - q
        for q in reversed(qs)
    ]

    t = np.moveaxis(
        psi.reshape((2,) * n),
        axes,
        range(k)
    )

    t = U @ t.reshape(2**k, -1)

    return np.moveaxis(
        t.reshape((2,) * n),
        range(k),
        axes
    ).reshape(-1)


# ==================================================
# COMPILE CIRCUIT INSTRUCTIONS
# ==================================================

def _compile(circ, qmap, cmap):

    ctx = Ctx(circ, cmap)

    code = []

    for inst in circ.data:

        op = inst.operation
        name = op.name

        qs = tuple(
            qmap[circ.find_bit(q).index]
            for q in inst.qubits
        )

        cs = tuple(
            cmap[circ.find_bit(c).index]
            for c in inst.clbits
        )

        if name in ("barrier", "delay"):
            continue

        elif name == "measure":

            code.append((
                "measure", qs[0], cs[0]
            ))

        elif name == "reset":

            code.append((
                "reset", qs[0]
            ))

        elif name == "store":

            lv = op.lvalue.var

            bits = (
                (ctx.gbit(lv),)
                if isinstance(lv, Clbit)
                else tuple(ctx.gbit(b) for b in lv)
            )

            code.append((
                "store",
                op.rvalue,
                ctx,
                bits
            ))

        elif name == "if_else":

            yes = _compile(
                op.blocks[0], qs, cs
            )

            no = (
                _compile(op.blocks[1], qs, cs)
                if len(op.blocks) > 1
                and op.blocks[1] is not None
                else ()
            )

            code.append((
                "if",
                op.condition,
                ctx,
                yes,
                no
            ))

        elif name == "switch_case":

            cases = {}

            default = ()

            for labels, body in op.cases_specifier():

                block = _compile(body, qs, cs)

                for label in labels:

                    if label is CASE_DEFAULT:
                        default = block

                    else:
                        cases[int(label)] = block

            code.append((
                "switch",
                op.target,
                ctx,
                cases,
                default
            ))

        elif name == "for_loop":

            indices, param, body = op.params

            for i in indices:

                block = (
                    body.assign_parameters({param: i})
                    if param is not None
                    and param in body.parameters
                    else body
                )

                code.extend(
                    _compile(block, qs, cs)
                )

        elif name == "while_loop":

            code.append((
                "while",
                op.condition,
                ctx,
                _compile(op.blocks[0], qs, cs),
                64
            ))

        elif name == "box":

            code.extend(
                _compile(op.blocks[0], qs, cs)
            )

        elif (
            hasattr(op, "to_matrix")
            or op.num_clbits == 0
        ):

            code.append((
                "gate",
                Operator(op).data,
                qs
            ))

        else:

            raise NotImplementedError(name)

    return tuple(code)


# ==================================================
# LOW-MEMORY OUTPUT DISTRIBUTION
# ==================================================

def output_distribution(circ, n, m):

    code = _compile(
        circ,
        range(circ.num_qubits),
        range(circ.num_clbits)
    )

    # Only store final classical probabilities
    dist = np.zeros(2**m, dtype=float)

    # State vector instead of density matrix
    psi = np.zeros(2**n, dtype=complex)
    psi[0] = 1

    indices = np.arange(2**n)

    masks = [
        (indices & (1 << q)) != 0
        for q in range(n)
    ]

    # Depth-first search stack
    stack = [
        (psi, 0, [(code, 0)])
    ]

    while stack:

        psi, v, frames = stack.pop()

        while frames:

            block, pc = frames[-1]

            if pc == len(block):

                frames.pop()
                continue

            inst = block[pc]

            frames[-1] = (block, pc + 1)

            kind = inst[0]

            # ----------------------------------
            # Quantum gate
            # ----------------------------------

            if kind == "gate":

                psi = _apply_gate(
                    psi, inst[1], inst[2], n
                )

            # ----------------------------------
            # Classical store
            # ----------------------------------

            elif kind == "store":

                _, expr, ctx, bits = inst

                val = eval_expr(expr, v, ctx)

                for i, bit in enumerate(bits):

                    v = (
                        (v & ~(1 << bit))
                        | (((val >> i) & 1) << bit)
                    )

            # ----------------------------------
            # Conditional execution
            # ----------------------------------

            elif kind == "if":

                _, cond, ctx, yes, no = inst

                chosen = (
                    yes
                    if cond_true(cond, v, ctx)
                    else no
                )

                frames.append((chosen, 0))

            elif kind == "switch":

                _, target, ctx, cases, default = inst

                chosen = cases.get(
                    target_value(target, v, ctx),
                    default
                )

                frames.append((chosen, 0))

            elif kind == "while":

                _, cond, ctx, body, remaining = inst

                if cond_true(cond, v, ctx):

                    if remaining == 0:

                        raise RuntimeError(
                            "While loop exceeded limit"
                        )

                    frames.append((
                        ((
                            "while",
                            cond,
                            ctx,
                            body,
                            remaining - 1
                        ),),
                        0
                    ))

                    frames.append((body, 0))

            # ----------------------------------
            # Measurement and reset branching
            # ----------------------------------

            elif kind in ("measure", "reset"):

                q = inst[1]

                mask = masks[q]

                # Unnormalized measurement branches
                p0 = psi.copy()
                p0[mask] = 0

                p1 = psi.copy()
                p1[~mask] = 0

                if kind == "measure":

                    c = inst[2]

                    v0 = v & ~(1 << c)
                    v1 = v | (1 << c)

                else:

                    # Outcome 1 is flipped back to zero
                    p1 = p1[indices ^ (1 << q)]

                    # Reset preserves classical bits
                    v0 = v1 = v

                nz0 = bool(np.any(p0))
                nz1 = bool(np.any(p1))

                if nz0 and nz1:

                    # Save branch 1 for later
                    stack.append((
                        p1,
                        v1,
                        frames.copy()
                    ))

                    # Continue branch 0 immediately
                    psi, v = p0, v0

                elif nz0:

                    psi, v = p0, v0

                elif nz1:

                    psi, v = p1, v1

                else:

                    psi = p0

                    frames.clear()

            else:

                raise NotImplementedError(kind)

        # Squared norm is the probability of this branch
        dist[v] += np.vdot(psi, psi).real

    return dist
