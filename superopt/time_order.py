"""A schedule in which conditionals start in the order in which they are written, and a pass that writes a circuit in time order.

NOT CONFIRMED: this rule was read off one circuit. In a later check on ibm_kingston its lengths were wrong for two of three circuits, and sorting did
not shorten those (experiments/v2/README.md, Section 16.17). Do not use written_duration as IBM's time.

What the first schedules of our circuits on ibm_kingston seemed to show, and that the usual schedule
(benchmarks/hardware.duration) leaves out:
  * A conditional does not start before one that is written earlier, even if it acts on other qubits and its bit was ready long ago. A circuit has
    many equal written orders and Qiskit does not choose among them by time, so the order can cost whole rounds of feed-forward.
  * Entering and leaving a conditional takes T_BRANCH each: never less than 28 ns pass between a conditional's gate and the next gate on that qubit,
    and never less than 56 ns between the gates of two conditionals.

written_duration    length of a finished circuit with both. All else is as in hardware.duration: T_FF after the bits of the condition, gate
                    times of the target. Without conditionals the two are the same.
in_time_order       the same circuit written in the order in which its operations start when the order costs nothing. After it no conditional waits
                    for one written earlier. Operations change places only if they share no qubit, and no bit that one of them writes;
                    `same_circuit` checks that for the result.
"""
from qiskit.circuit import QuantumCircuit

from .kingston import T_COPY, T_FF
from .qiskit_fixes import condition_clbits

T_BRANCH = 28e-9


def _touched(circ, inst):
    """(qubits, bits only read, bits written) of an instruction, as indices."""
    op, bit = inst.operation, lambda c: circ.find_bit(c).index
    qubits, clbits = [circ.find_bit(q).index for q in inst.qubits], {bit(c) for c in inst.clbits}
    if op.name == "store":
        read, written = {bit(op.rvalue.var)}, {bit(op.lvalue.var)}
    elif op.name == "if_else":
        read, written = clbits | {bit(c) for c in condition_clbits(op)}, set()          # _schedule refuses blocks that write a bit
    else:
        read, written = set(), clbits
    return qubits, read - written, written


def _schedule(circ, target, serial, t_ff, t_copy, t_branch):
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
            start = max(start + t_branch, max(bt[c] for c in _touched(circ, inst)[1]) + t_ff)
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
            qt[q] = stop + (t_branch if op.name == "if_else" else 0.0)
        starts.append(start)
        end = max(end, stop)
    return starts, end


def written_duration(circ, target, t_ff=T_FF, t_copy=T_COPY, t_branch=T_BRANCH):
    """Seconds from the first operation to the end of the last one, with conditionals started in the written order."""
    return _schedule(circ, target, True, t_ff, t_copy, t_branch)[1]


def in_time_order(circ, target, t_ff=T_FF, t_copy=T_COPY, t_branch=T_BRANCH):
    """The same circuit, its instructions sorted by when they start if conditionals need not wait for each other."""
    starts, _ = _schedule(circ, target, False, t_ff, t_copy, t_branch)
    qubit, write, read, keys = {}, {}, {}, []
    for inst, start in zip(circ.data, starts):               # never before an instruction that it depends on
        qs, reads, writes = _touched(circ, inst)
        key = max([start] + [qubit.get(q, 0.0) for q in qs] + [write.get(c, 0.0) for c in reads | writes] + [read.get(c, 0.0) for c in writes])
        keys.append(key)
        qubit.update(dict.fromkeys(qs, key))
        write.update(dict.fromkeys(writes, key))
        for c in reads:
            read[c] = max(read.get(c, 0.0), key)
    out = circ.copy_empty_like()
    for i in sorted(range(len(keys)), key=lambda i: (keys[i], i)):
        out.append(circ.data[i])
    out._layout = circ._layout
    return out


def same_circuit(a: QuantumCircuit, b: QuantumCircuit):
    """Whether a and b are one circuit written in two orders: the same instructions in the same order on every qubit, and on every bit the same
    writes in the same order with the same reads between them. Then one can be turned into the other by exchanging neighbours that commute.
    A conditional without a qubit does nothing, so its place counts only against the writes of the bits that it reads."""
    def lines(circ):
        qubits, bits, position, idle = {}, {}, {}, []
        for inst in circ.data:
            qs, reads, writes = _touched(circ, inst)
            if not qs and not writes:
                idle.append((sorted((c, len(bits.get(c, ())) // 2) for c in reads), inst))
                continue
            on = [("q", q) for q in qs] or [("c", c) for c in sorted(writes)]
            name = (on[0], position.get(on[0], 0))           # the how-manieth on its first qubit: the same instruction in both circuits
            for w in on:
                position[w] = position.get(w, 0) + 1
            for q in qs:
                qubits.setdefault(q, []).append((name, inst))
            for c in writes:
                bits.setdefault(c, [set()]).extend([(name, inst if not qs else None), set()])
            for c in reads:
                bits.setdefault(c, [set()])[-1].add(name)
        return qubits, bits, idle

    def alike(a, b):
        """Two lines(...); the conditionals without a qubit in any order."""
        left = list(b[2])
        for x in a[2]:
            if x not in left:
                return False
            left.remove(x)
        return a[:2] == b[:2] and not left
    return (a.num_qubits, a.num_clbits, len(a.data), a.global_phase) == (b.num_qubits, b.num_clbits, len(b.data), b.global_phase) and alike(lines(a), lines(b))
