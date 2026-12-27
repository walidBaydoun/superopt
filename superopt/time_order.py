"""Conditionals run in the order in which they are written: the schedule that follows from it, and a pass that writes a circuit in time order.

IBM's own schedules of our circuits on ibm_kingston (experiments/v2/README.md, Section 16.17) show that a conditional never starts before one that is
written earlier, even if it acts on other qubits and its bit was ready long ago. The usual schedule (benchmarks/hardware.duration) lets the two overlap.
A circuit has many equal written orders, and Qiskit does not choose among them by time, so the order can cost whole rounds of feed-forward.

serial_duration     length of a finished circuit when conditionals start in the written order. All else is as in hardware.duration: T_FF after
                    the bits of the condition, gate times of the target. Without conditionals the two are the same.
in_time_order       the same circuit written in the order in which the usual schedule starts its operations. Then no conditional waits for one that is
                    written earlier, and serial_duration equals the usual duration. Only operations that share no qubit and no bit change places, so
                    the circuit's dependency graph, and with it its meaning, stays exactly the same; `same_circuit` checks this.

NOT KNOWN: whether IBM's compiler keeps the order of a circuit written this way. The schedules seen so far are of circuits in Qiskit's order.
"""
from qiskit.circuit import Clbit, QuantumCircuit
from qiskit.converters import circuit_to_dag

from .kingston import T_COPY, T_FF
from .qiskit_fixes import condition_clbits


def _wires(circ, inst):
    """Every qubit and bit that an instruction touches, with those that only its condition or its classical copy reads."""
    op, wires = inst.operation, [*inst.qubits, *inst.clbits]
    if op.name == "store":
        wires += [op.lvalue.var, op.rvalue.var]
    elif op.name == "if_else":
        wires += condition_clbits(op)
    return list(dict.fromkeys(wires))


def _schedule(circ, target, serial, t_ff, t_copy):
    """([start of every instruction], end), in seconds."""
    qt, bt, starts, last, end = [0.0] * circ.num_qubits, [0.0] * circ.num_clbits, [], 0.0, 0.0

    def length(op, qs):
        if op.name in ("rz", "barrier", "delay", "id"):
            return 0.0
        return target[op.name][tuple(qs)].duration

    def block(cc, qs, start):
        """End of a conditional's block, whose qubits qs are all free at start."""
        t = [start] * len(qs)
        for i in cc.data:
            if i.operation.name not in ("rz", "sx", "x", "cz", "id", "barrier", "delay"):
                raise ValueError(f"{i.operation.name} inside a conditional")
            local = [cc.find_bit(q).index for q in i.qubits]
            if local:
                e = max(t[k] for k in local) + length(i.operation, [qs[k] for k in local])
                for k in local:
                    t[k] = e
        return max(t, default=start)

    for inst in circ.data:
        op = inst.operation
        qs, cs = [circ.find_bit(q).index for q in inst.qubits], [circ.find_bit(c).index for c in inst.clbits]
        start = max((qt[q] for q in qs), default=0.0)
        if op.name in ("barrier", "delay"):
            starts.append(start)
            continue
        if op.name == "store":
            a, b = circ.find_bit(op.lvalue.var).index, circ.find_bit(op.rvalue.var).index
            start = max(bt[a], bt[b])
            bt[a] = stop = start + t_copy
        elif op.name == "if_else":
            start = max(start, max(bt[c] for c in {*cs, *(circ.find_bit(c).index for c in condition_clbits(op))}) + t_ff)
            if serial:
                start = last = max(start, last)
            stop = max(block(b, qs, start) for b in op.blocks if b is not None)
        else:
            if op.name == "measure":
                start = max(start, bt[cs[0]])
            stop = start + length(op, qs)
            if op.name == "measure":
                bt[cs[0]] = stop
        for q in qs:
            qt[q] = stop
        starts.append(start)
        end = max(end, stop)
    return starts, end


def serial_duration(circ, target, t_ff=T_FF, t_copy=T_COPY):
    """Seconds from the first operation to the end of the last one, with conditionals started in the written order."""
    return _schedule(circ, target, True, t_ff, t_copy)[1]


def in_time_order(circ, target, t_ff=T_FF, t_copy=T_COPY):
    """The same circuit, its instructions sorted by when the usual schedule starts them."""
    starts, _ = _schedule(circ, target, False, t_ff, t_copy)
    ready, keys = {}, []
    for inst, start in zip(circ.data, starts):               # never before an instruction that shares a wire with it
        wires = _wires(circ, inst)
        keys.append(max([start] + [ready.get(w, 0.0) for w in wires]))
        ready.update(dict.fromkeys(wires, keys[-1]))
    out = circ.copy_empty_like()
    for i in sorted(range(len(keys)), key=lambda i: (keys[i], i)):
        out.append(circ.data[i])
    return out


def same_circuit(a: QuantumCircuit, b: QuantumCircuit):
    """Whether a and b are the same instructions in the same order on every qubit and bit: one circuit, written in two orders."""
    def lines(circ):
        out = {}
        for inst in circ.data:
            for w in _wires(circ, inst):
                out.setdefault((isinstance(w, Clbit), circ.find_bit(w).index), []).append(inst)
        return out
    return (a.num_qubits, a.num_clbits, len(a.data), a.global_phase) == (b.num_qubits, b.num_clbits, len(b.data), b.global_phase) \
        and lines(a) == lines(b) and circuit_to_dag(a) == circuit_to_dag(b)
