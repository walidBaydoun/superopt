"""What the page draws: the circuit as written, and when each qubit of a compiled circuit is busy on the device.

The times are those of superopt's own clocks (device_time.duration, and feedforward_time.length for a program that acts on a measured bit),
so the last bar ends exactly at the run time that is shown. bars() refuses to answer if it does not.
"""
from superopt.device_time import duration, gate_time
from superopt.feedforward_time import SHORTER, length

ONE, TWO, READ = "one", "two", "read"            # a gate on one qubit, a gate on two, a measurement or reset


def _kind(name, qubits):
    return READ if name in ("measure", "reset") else TWO if qubits > 1 else ONE


def _operations(circuit, target, qubits, start):
    """[(kind, name, qubits, start, end)] of a circuit whose operations start as soon as their qubits are free."""
    free, out = dict.fromkeys(qubits, start), []
    for inst in circuit.data:
        name, qs = inst.operation.name, [qubits[circuit.find_bit(q).index] for q in inst.qubits]
        if name in ("barrier", "delay"):
            continue
        begin = max(free[q] for q in qs)
        end = begin + gate_time(name, qs, target)
        free.update(dict.fromkeys(qs, end))
        if end > begin:
            out.append((_kind(name, len(qs)), name, qs, begin, end))
    return out


def _by_schedule(circuit, target):
    """The same for IBM's schedule: measurements in groups, conditionals after them."""
    seconds, items = length(circuit, target)
    out = []
    for start, item in items:
        for n in item.index:
            inst = circuit.data[n]
            qs = [circuit.find_bit(q).index for q in inst.qubits]
            if item.kind == "if_else":
                for block in filter(None, inst.operation.blocks):
                    out += [(kind, f"{name}, only if the measured bit says so", *rest) for kind, name, *rest in _operations(block, target, qs, start)]
            elif item.kind == "store":
                continue
            else:
                end = start + gate_time(item.kind, qs, target)
                if end > start:
                    out.append((_kind(item.kind, len(qs)), item.kind, qs, start, min(end, seconds) if item.kind == "measure" else end))
    return seconds, out


def bars(circuit, target, seconds):
    """[{qubit, bars: [[kind, name, start, end]]}] in microseconds, for a circuit whose run time was given as `seconds`."""
    if abs(duration(circuit, target) - seconds) < 1e-12 and "if_else" not in circuit.count_ops():
        found = _operations(circuit, target, list(range(circuit.num_qubits)), 0.0)
    else:
        total, found = _by_schedule(circuit, target)
        if abs(total - seconds) > 1e-12:
            raise ValueError(f"no clock gives {seconds}: {total}")
    last = max((end for *_, end in found), default=0.0)
    if abs(last - seconds) > 1e-12:
        raise ValueError(f"the last bar ends at {last}, the circuit at {seconds}")
    rows = {}
    for kind, name, qs, start, end in found:
        for q in qs:
            label = name if len(qs) == 1 else f"{name} with qubit {next(p for p in qs if p != q)}"
            rows.setdefault(q, []).append([kind, label, round(start * 1e6, 4), round(end * 1e6, 4)])
    return [{"qubit": q, "bars": sorted(rows[q], key=lambda b: b[2])} for q in sorted(rows)]


NAMES = {"cx": "X", "ccx": "X", "cz": "Z", "ccz": "Z", "cp": "P", "crz": "RZ", "ch": "H", "cy": "Y", "sdg": "S†", "tdg": "T†", "sx": "√X", "sxdg": "√X†", "id": "I"}


def drawing(circuit):
    """The program as columns of gates: {qubits, columns: [[{name, on, controls, if}]]}. The bits a conditional reads are not drawn, only that it has a condition."""
    level, bit, columns = [0] * circuit.num_qubits, {}, []

    def put(op, qs, reads=(), writes=(), condition=False):
        low, high = min(qs), max(qs)
        column = max([level[q] for q in range(low, high + 1)] + [bit.get(b, 0) for b in (*reads, *writes)])
        while len(columns) <= column:
            columns.append([])
        controls = getattr(op, "num_ctrl_qubits", 0) if op.name[0] == "c" else 0
        columns[column].append({"name": NAMES.get(op.name, op.name.upper()), "on": qs[controls:], "controls": qs[:controls], "if": condition})
        for q in range(low, high + 1):
            level[q] = column + 1
        bit.update(dict.fromkeys(writes, column + 1))

    from superopt.qiskit_fixes import condition_clbits
    for inst in circuit.data:
        op, qs = inst.operation, [circuit.find_bit(q).index for q in inst.qubits]
        if op.name == "barrier":
            top = max(level[q] for q in qs)
            for q in qs:
                level[q] = top
        elif op.name == "if_else":
            for block in filter(None, op.blocks):
                for i in block.data:
                    if i.operation.name != "barrier":
                        put(i.operation, [qs[block.find_bit(q).index] for q in i.qubits], condition_clbits(op), condition=True)
        elif qs:
            put(op, qs, writes=inst.clbits)
    return {"qubits": circuit.num_qubits, "columns": columns}
