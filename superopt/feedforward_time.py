"""Length of a circuit with feed-forward on IBM's schedule: a model with groups of readouts.

NOT CONFIRMED YET: rules and constants were read from schedules that IBM returned with jobs on ibm_kingston; it has not been tested on circuits
that were not used for that.

What the schedules show (E = start of a group + GROUP_BUSY, when its bits are known everywhere):
  * Readouts are merged into groups that start together. No conditional runs between BROADCAST and E, also not one on an older bit.
  * A group is a boundary in the written order for ALL qubits: conditionals written after it start at E + WAIT or
    later, gates at E + WAIT + GAP, and CROSS later still if they are the first on their qubit after the group.
    If no two-qubit gate is written after it the wait is WAIT_LAST. Gates written before it run on during the readout.
  * Conditionals written before a group end before its broadcast. Otherwise conditionals wait only for their qubits and bits, not for each other.
  * A cz directly after a conditional starts CZ_AFTER later, other gates GAP later.
  * Everything is placed as late as possible, which moves starts but not the length.

groups      which readouts are merged (read off the schedules; IBM's patent US12106179B2 describes something similar).
ordered     the written order with every group at the place of its first readout, after all that its other readouts depend on.
length      list schedule of that order, in seconds, with the latest start of every operation.
"""
from .time_order import _touched

GROUP_BUSY, BROADCAST, WAIT, WAIT_LAST = 2.624e-6, 0.484e-6, 0.328e-6, 0.060e-6
GAP, CZ_AFTER, NEXT_ON_QUBIT = 40e-9, 444e-9, 56e-9        # around a conditional; cz directly after one; from one to the next on a qubit
CROSS, BEFORE_BROADCAST = 28e-9, 16e-9                     # on a qubit from before a group to after it; last conditional to broadcast


class Item:
    """One instruction, or several readouts merged."""
    __slots__ = ("index", "kind", "qubits", "read", "written")

    def __init__(self, index, kind, qubits, read, written):
        self.index, self.kind, self.qubits, self.read, self.written = index, kind, set(qubits), set(read), set(written)

    def clash(self, other):
        return bool(self.qubits & other.qubits or self.written & (other.read | other.written) or other.written & self.read)

    def merge(self, other):
        return Item(self.index + other.index, self.kind, self.qubits | other.qubits, self.read | other.read, self.written | other.written)


def items(circ):
    return [Item([n], i.operation.name, *_touched(circ, i)) for n, i in enumerate(circ.data) if i.operation.name != "barrier"]


def _before(todo):
    """For every item the positions of the items it directly depends on."""
    out, on, write, read = [], {}, {}, {}
    for k, x in enumerate(todo):
        p = {on[q] for q in x.qubits if q in on} | {write[b] for b in x.read | x.written if b in write}
        for b in x.written:
            p |= set(read.pop(b, ()))
            write[b] = k
        for b in x.read:
            read.setdefault(b, []).append(k)
        on.update(dict.fromkeys(x.qubits, k))
        out.append(p)
    return out


def groups(todo):
    """Lists of instruction numbers of the readouts that are merged."""
    last = {todo[k].index[0] for k in set(range(len(todo))) - set().union(*_before(todo), set())}     # nothing depends on these
    out = list(todo)

    def after(k):
        return next((i for i in range(k, len(out)) if out[i].kind == "measure"), None)

    def final(x):
        return last.issuperset(x.index)

    k = after(0)
    while k is not None and k < len(out) - 1:
        a, b = out[k], out[k + 1]
        if not a.clash(b):
            if b.kind == "measure" and not (final(a) and not final(b)):
                out[k:k + 2] = [a.merge(b)]
            else:
                out[k], out[k + 1] = b, a                   # also: a readout that ends its qubit goes past one that conditionals need
                k += 1
            continue
        if b.kind == "measure":
            k += 1
            continue
        if b.kind == "if_else" and final(b) and any(not final(x) or x.kind == "measure" for x in out[k + 2:]):
            out.append(out.pop(k + 1))                      # a conditional that ends its qubit does not stop the readout
            continue
        h = after(k + 1)
        if h is None:
            break
        if a.clash(out[h]):
            k = h
            continue
        while h + 1 < len(out) and out[h + 1].kind == "measure" and not out[h].clash(out[h + 1]) and final(out[h]) == final(out[h + 1]):
            out[h:h + 2] = [out[h].merge(out[h + 1])]
        while h - 1 > k and not out[h - 1].clash(out[h]):
            out[h - 1], out[h] = out[h], out[h - 1]
            h -= 1
        if h - 1 == k:
            out[k:k + 2] = [out[k].merge(out[h])]
        else:
            k = h
    return [sorted(x.index) for x in out if x.kind == "measure"]


def ordered(todo, merged):
    before, group = _before(todo), {n: g for g in merged for n in g}
    place, done, out = {x.index[0]: k for k, x in enumerate(todo)}, set(), []

    def put(k):
        members = [place[n] for n in group.get(todo[k].index[0], todo[k].index)]
        if k in done:
            return
        need, stack = set(), [p for m in members for p in before[m]]
        while stack:
            p = stack.pop()
            if p not in need and p not in done:
                need.add(p)
                stack.extend(before[p])
        for p in sorted(need):
            put(p)
        x = todo[members[0]]
        for m in members[1:]:
            x = x.merge(todo[m])
        out.append(x)
        done.update(members)

    for k in range(len(todo)):
        put(k)
    return out


def length(circ, target, order=None):
    """(seconds, [(latest start, item)]) of the circuit; order: items with readouts merged, default the groups above."""
    def gate(name, qs):
        return 0.0 if name in ("rz", "barrier", "delay", "id") else target[name][tuple(qs)].duration

    def span(x):
        n = x.index[0]
        inst = circ.data[n]
        qs = [circ.find_bit(q).index for q in inst.qubits]
        if x.kind == "measure":
            return max(gate("measure", [circ.find_bit(q).index for q in circ.data[m].qubits]) for m in x.index)
        if x.kind != "if_else":
            return gate(x.kind, qs)
        best = 0.0
        for block in filter(None, inst.operation.blocks):
            t = [0.0] * len(qs)
            for i in block.data:
                local = [block.find_bit(q).index for q in i.qubits]
                e = max((t[j] for j in local), default=0.0) + gate(i.operation.name, [qs[j] for j in local])
                for j in local:
                    t[j] = e
            best = max(best, max(t, default=0.0))
        return best

    if order is None:
        todo = items(circ)
        order = ordered(todo, groups(todo))
    spans, needed = [span(x) for x in order], set().union(*(x.read for x in order), set())
    two_later, flag = [False] * len(order), False
    for k in range(len(order) - 1, -1, -1):
        two_later[k], flag = flag, flag or order[k].kind == "cz"

    edges, on, conditionals, group, side = [], {}, [], None, []      # edges: (from, least step between the two starts) for every item
    for k, x in enumerate(order):
        e, cond = [], x.kind == "if_else"
        fed = x.kind == "measure" and bool(x.written & needed) and any(y.kind == "if_else" and y.read & x.written for y in order[k + 1:])
        for q in x.qubits:
            if q in on:
                p = on[q]
                was = order[p].kind == "if_else"
                gap = (max(0.0, NEXT_ON_QUBIT - spans[p]) if was and cond else CZ_AFTER if was and x.kind == "cz" else CROSS if was and x.kind == "measure"
                       else GAP if was or cond else CROSS if side[p] != group and x.kind != "measure" and order[p].kind != "measure" else 0.0)
                e.append((p, spans[p] + gap))
        if group is not None:
            wait = WAIT if two_later[group] else WAIT_LAST
            first = any(q not in on or side[on[q]] != group or order[on[q]].kind == "measure" for q in x.qubits)
            e.append((group, GROUP_BUSY + (0.0 if x.kind == "measure" and not two_later[group] else wait + (0.0 if cond else GAP + first * CROSS))))
        if fed:
            e += [(c, spans[c] + BEFORE_BROADCAST - BROADCAST) for c in conditionals]
            group = k
        if cond:
            conditionals.append(k)
        side.append(group)
        on.update(dict.fromkeys(x.qubits, k))
        edges.append(e)
    start = []
    for e in edges:
        start.append(max((start[p] + d for p, d in e), default=0.0))
    end = max((s + d for s, d in zip(start, spans)), default=0.0)
    late = [end - d for d in spans]
    for k in range(len(order) - 1, -1, -1):
        for p, d in edges[k]:
            late[p] = min(late[p], late[k] - d)
    return end, list(zip(late, order))
