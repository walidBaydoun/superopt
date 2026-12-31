"""The run time of a circuit on the device, and Qiskit's four passes for dynamic circuits that level 3 leaves out.

Schedule: ASAP, like the hardware: an operation starts when its qubits are free (and, for a measure, when its classical bit is free; for an if,
T_FF after its condition bits are ready). Duration = when the last operation ends. The gate times come from the Target; T_FF and T_COPY
are IBM Kingston's (kingston.py), so on another device the time of a circuit with feed-forward is an estimate with Kingston's latency.
"""
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import OptimizeSwapBeforeMeasure, RemoveFinalReset, RemoveResetInZeroState

from .kingston import T_COPY, T_FF
from .qiskit_fixes import ResetAfterMeasureSimplificationFixed, condition_clbits


def gate_time(name, qargs, target):
    if name in ("rz", "barrier", "delay", "id"):
        return 0.0
    return target[name][tuple(qargs)].duration


def duration(circ, target, t_copy=T_COPY, t_ff=T_FF):
    """Seconds, for a circuit mapped to the device (qubit index = physical qubit)."""
    qt = [0.0] * circ.num_qubits
    bt = [0.0] * circ.num_clbits

    def sched(cc, qmap, cmap, floor):
        for inst in cc.data:
            op = inst.operation
            if op.name == "store":
                dst = cmap[cc.find_bit(op.lvalue.var).index]
                src = cmap[cc.find_bit(op.rvalue.var).index]
                bt[dst] = max(bt[dst], bt[src], floor) + t_copy
                continue
            qs = [qmap[cc.find_bit(q).index] for q in inst.qubits]
            cs = [cmap[cc.find_bit(c).index] for c in inst.clbits]
            if op.name in ("barrier", "delay"):
                continue
            if op.name == "if_else":
                # condition bits too: Qiskit 2.6.2's ResetAfterMeasureSimplification leaves them
                # out of the instruction (see qiskit_fixes.py)
                ready = max([bt[c] for c in cs] + [bt[cmap[cc.find_bit(c).index]] for c in condition_clbits(op)] or [0.0])
                start = max([qt[q] for q in qs] + [ready + t_ff, floor])
                end = start
                for b in op.blocks:
                    if b is None:
                        continue
                    saved = qt[:]
                    for q in qs:
                        qt[q] = start
                    sched(b, qs, cs, start)
                    end = max([end] + [qt[q] for q in qs])   # a block can act on no qubit
                    qt[:] = saved
                for q in qs:
                    qt[q] = end
                continue
            start = max([qt[q] for q in qs] + [floor])
            if op.name == "measure":
                start = max(start, bt[cs[0]])
                end = start + gate_time("measure", qs, target)
                bt[cs[0]] = end
            else:
                end = start + gate_time(op.name, qs, target)
            for q in qs:
                qt[q] = end

    sched(circ, list(range(circ.num_qubits)), list(range(circ.num_clbits)), 0.0)
    return max(qt + bt)


def extra_passes(mapped, target, time=None):
    """(circuit, seconds) after the 4 dynamic-circuit passes that Qiskit ships but level 3 never runs. time: the clock, default `duration`."""
    time = time or (lambda c: duration(c, target))
    a = PassManager([RemoveResetInZeroState(), RemoveFinalReset(), OptimizeSwapBeforeMeasure()]).run(mapped)
    b = PassManager([ResetAfterMeasureSimplificationFixed()]).run(a)
    da, db = time(a), time(b)
    return (b, db) if db < da else (a, da)
