"""Length of a circuit with feed-forward on IBM's schedule: a DRAFT model with groups of readouts.

NOT CONFIRMED YET: it is being fitted to schedules that IBM returned with jobs on ibm_kingston, and has not been tested on circuits it was not fitted to.

What the schedules show:
  * Readouts are merged into groups that start together. After GROUP_BUSY from the start of a group its bits are known everywhere, and no conditional
    runs between BROADCAST and GROUP_BUSY, also not one on an older bit.
  * The first conditional of a group starts WAIT after that, or only WAIT_LAST when no two-qubit gate follows it.
  * Conditionals written next to each other start together.

groups      merges readouts as IBM's patent US12106179B2 describes it (read from a summary, not from the claims): a readout moves later past operations
            it shares nothing with and merges with a readout it meets; if it is stuck, the next readout is moved earlier in the same way.
length      list schedule of the merged circuit, in seconds, with the start of every group and conditional.
"""
from .time_order import _touched

GROUP_BUSY, BROADCAST, WAIT, WAIT_LAST = 2.624e-6, 0.484e-6, 0.328e-6, 0.060e-6
CONDITIONAL, NEXT_ON_QUBIT = 40e-9, 56e-9        # a conditional, and the step to a second one on the same qubit


class Item:
    """One instruction, or several readouts or conditionals merged."""
    __slots__ = ("index", "kind", "qubits", "read", "written")

    def __init__(self, index, kind, qubits, read, written):
        self.index, self.kind, self.qubits, self.read, self.written = index, kind, set(qubits), set(read), set(written)

    def clash(self, other):
        return bool(self.qubits & other.qubits or self.written & (other.read | other.written) or other.written & self.read)

    def merge(self, other):
        return Item(self.index + other.index, self.kind, self.qubits | other.qubits, self.read | other.read, self.written | other.written)


def items(circ):
    return [Item([n], i.operation.name, *_touched(circ, i)) for n, i in enumerate(circ.data) if i.operation.name != "barrier"]


def groups(todo):
    """The items in a new order, with readouts merged."""
    out = list(todo)

    def after(k):
        return next((i for i in range(k, len(out)) if out[i].kind == "measure"), None)

    k = after(0)
    while k is not None and k < len(out) - 1:
        a, b = out[k], out[k + 1]
        if not a.clash(b):
            if b.kind == "measure":
                out[k:k + 2] = [a.merge(b)]
            else:
                out[k], out[k + 1] = b, a
                k += 1
            continue
        if b.kind == "measure":
            k += 1
            continue
        h = after(k + 1)
        if h is None:
            break
        if a.clash(out[h]):
            k = h
            continue
        while h + 1 < len(out) and out[h + 1].kind == "measure" and not out[h].clash(out[h + 1]):
            out[h:h + 2] = [out[h].merge(out[h + 1])]
        while h - 1 > k and not out[h - 1].clash(out[h]):
            out[h - 1], out[h] = out[h], out[h - 1]
            h -= 1
        if h - 1 == k:
            out[k:k + 2] = [out[k].merge(out[h])]
        else:
            k = h
    return out


def length(circ, target, order=None):
    """(seconds, [(start, item)]) of the circuit; order: items with readouts merged, default groups(items(circ))."""
    def gate(name, qs):
        return 0.0 if name in ("rz", "barrier", "delay", "id") else target[name][tuple(qs)].duration

    def inner(n):
        inst = circ.data[n]
        qs, best = [circ.find_bit(q).index for q in inst.qubits], 0.0
        for block in filter(None, inst.operation.blocks):
            t = [0.0] * len(qs)
            for i in block.data:
                local = [block.find_bit(q).index for q in i.qubits]
                e = max((t[j] for j in local), default=0.0) + gate(i.operation.name, [qs[j] for j in local])
                for j in local:
                    t[j] = e
            best = max(best, max(t, default=0.0))
        return best

    work = []
    for x in groups(items(circ)) if order is None else order:
        if x.kind == "if_else" and work and work[-1].kind == "if_else":
            work[-1] = work[-1].merge(x)
        else:
            work.append(x)
    two_later, flag = [], False
    for x in reversed(work):
        flag = flag or x.kind == "cz"
        two_later.append(flag)
    two_later.reverse()

    free, known, conditionals, starts, end, floor, hold = {}, {}, [], [], 0.0, 0.0, 0.0
    for k, x in enumerate(work):
        t = max([free.get(q, 0.0) for q in x.qubits] + [floor])
        if x.kind == "measure":
            for a, b in conditionals:                   # in order of time: none may lie between the broadcast and the end of this group
                if a < t + GROUP_BUSY and b > t + BROADCAST:
                    t = b - BROADCAST
            stop = t + max(target["measure"][tuple(circ.find_bit(q).index for q in circ.data[n].qubits)].duration for n in x.index)
            first = next((j for j in range(k + 1, len(work)) if work[j].kind == "if_else"), None)
            if first is not None:
                hold, floor = t + GROUP_BUSY + (WAIT if two_later[first] else WAIT_LAST), t + GROUP_BUSY
                known.update(dict.fromkeys(x.written, hold))
        elif x.kind == "if_else":
            t = max([t, hold] + [known.get(b, 0.0) for b in x.read])
            used = {}
            for n in x.index:
                qs = [circ.find_bit(q).index for q in circ.data[n].qubits]
                s = max((used.get(q, 0.0) for q in qs), default=0.0)
                s += max(NEXT_ON_QUBIT if s else CONDITIONAL, inner(n) + 12e-9)
                used.update(dict.fromkeys(qs, s))
            stop = t + max(used.values(), default=CONDITIONAL)
            conditionals.append((t, stop))
            floor = max(floor, stop)
        else:
            stop = t + gate(x.kind, [circ.find_bit(q).index for q in circ.data[x.index[0]].qubits])
        free.update(dict.fromkeys(x.qubits, stop))
        starts.append((t, x))
        end = max(end, stop)
    return end, starts
