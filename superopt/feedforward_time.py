"""Length of a circuit with feed-forward on IBM's schedule: groups of readouts, and one wait for two-qubit gates.

Read from schedules of ibm_kingston. A first version failed its test on 61 other circuits (experiments/v2/README.md, Section 16.19); this one was corrected with those and
passed on 114 new compiled circuits (Section 16.20). It then failed on circuits whose conditionals read several bits (Section 16.28): it merged too few readouts, and such conditionals start later
than it said. Both are corrected with those circuits (`_closer`, XOR), but this third version failed its test too (Section 16.29): 87.6% of 145 circuits within 5% in the order it picks, not 90%.
Its known weakness is still `groups`, for circuits as the compilers write them. In time order it was within 5% on 93% of them, so only circuits in time order are timed with it (`sorted_order`).

What the schedules show (E = start of a group + GROUP_BUSY, when its bits are known everywhere):
  * Readouts are merged into groups that start together, one group after the other. No conditional runs between BROADCAST and E.
  * A readout goes to the latest group it can join without waiting on a level (readouts one after the other) that the group does not have.
  * Every further readout of a group delays E by PER_BIT, and a conditional on an XOR of n bits starts XOR + n XOR_BIT later than one on a single bit.
  * A cz, alone or inside a conditional, starts TWO or later
      after E of the last group written before it, whether it depends on that group or not;
      after the conditional before it, if it follows directly on a qubit or if both its qubits come from the same conditional with a cz inside;
      and a conditional with a cz inside starts TWO after whatever came before on its qubits.
  * Everything else waits little: a conditional without a cz WAIT after E, a gate after a conditional or the other way round GAP.
  * A readout at the end of the circuit is SHORTER than the target says.
  * Everything is placed as late as possible, which moves starts but not the length.
Not from any schedule: a copy of a bit (`store`) takes kingston.T_COPY, starts when the bits of the last group are known, and what uses the copy waits for it.

groups      which readouts are merged (read off the schedules; IBM's patent US12106179B2 describes something similar).
ordered     the written order with every group at the place of its first readout, after all that its other readouts depend on.
length      list schedule of that order, in seconds, with the latest start of every operation.
sorted_order    the circuit in time order (time_order.in_time_order) and its length. The written order of independent instructions decides which readouts are merged, so it can
            cost whole rounds of feed-forward, and there this model is not reliable. Every compiler that is compared gets the time order, also where it is longer.
quickest_order  the shorter of the written and the time order by this model. Only for the tests that were judged with it (Sections 16.28 and 16.29).
fastest     Qiskit's four extra passes (device_time.extra_passes) with their choice made by this schedule, in time order.
"""
from contextlib import contextmanager

from .kingston import T_COPY
from .device_time import extra_passes
from .time_order import _touched, in_time_order, same_circuit

GROUP_BUSY, BROADCAST = 2.624e-6, 0.468e-6                 # start of a group to E; start of a group to the last end of a conditional
TWO, WAIT, GAP, SHORTER = 450e-9, 80e-9, 40e-9, 100e-9
PER_BIT, XOR, XOR_BIT = 8e-9, 28e-9, 32e-9                  # one more readout in a group; a condition on an XOR of bits, and each of its bits
CORRECTED = True                                             # False: the clock as it was up to Section 16.28 (`earlier`)


@contextmanager
def earlier():
    """The clock before its second correction, for the stored predictions of the tests that were judged with it."""
    global CORRECTED
    CORRECTED = False
    try:
        yield
    finally:
        CORRECTED = True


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

    known = {}                                              # levels and heights of all items; a new place among items that don't clash changes none

    def place():
        before, slow = _before(out), [x.kind in ("measure", "reset") for x in out]
        levels, heights = [], [0] * len(out)
        for b in before:
            levels.append(max((levels[p] + slow[p] for p in b), default=0))
        for j in reversed(range(len(out))):
            for p in before[j]:
                heights[p] = max(heights[p], heights[j] + slow[j])
        known.update((id(x), at) for x, at in zip(out, zip(levels, heights)))

    def merge(a, b):
        """Both as one item. If they have the same level and height, so has it, and no other item gets a new one."""
        both = a.merge(b)
        if known and known[id(a)] == known[id(b)]:
            known[id(both)] = known.pop(id(a))
            del known[id(b)]
        else:
            known.clear()
        return both

    def level(x):
        """How many readouts and resets, one after the other, must come before x."""
        if not known:
            place()
        return known[id(x)][0]

    def height(x):
        """How many readouts and resets, one after the other, x is followed by."""
        if not known:
            place()
        return known[id(x)][1]

    def joins(a, b):
        """Independent, and not a readout that ends its qubit and can only come on a later level than the other."""
        return not a.clash(b) and (final(a) == final(b) or (level(a) <= level(b) if final(a) else level(b) <= level(a)))

    k = after(0)
    while k is not None and k < len(out) - 1:
        a, b = out[k], out[k + 1]
        if not a.clash(b):
            if b.kind == "measure" and joins(a, b):
                out[k:k + 2] = [merge(a, b)]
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
        j = h + 1
        while j < len(out) and out[j].kind != "if_else":    # readouts with no conditional written between them
            if out[j].kind == "measure" and joins(out[h], out[j]) and not any(out[j].clash(y) for y in out[h + 1:j]):
                out[h] = merge(out[h], out.pop(j))
            elif out[j].kind == "measure":
                break
            else:
                j += 1
        if height(out[h]) < height(a):                      # it can still join a later group, and does
            k = h
            continue
        while h - 1 > k and not out[h - 1].clash(out[h]):
            out[h - 1], out[h] = out[h], out[h - 1]
            h -= 1
        if h - 1 == k:
            out[k:k + 2] = [merge(out[k], out[h])]
        else:
            k = h
    merged = [sorted(x.index) for x in out if x.kind == "measure"]
    return _closer(todo, merged) if CORRECTED else merged


def _needed(todo):
    """Instruction numbers of the readouts whose bit a conditional reads, itself or as a copy."""
    out, holds = set(), {}                                              # holds: bit -> the readouts that it comes from
    for x in todo:
        if x.kind == "if_else":
            out |= set().union(*(holds.get(b, ()) for b in x.read), set())
        elif x.kind == "store":
            holds.update(dict.fromkeys(x.written, set().union(*(holds.get(b, ()) for b in x.read), set())))
        elif x.kind == "measure":
            holds.update(dict.fromkeys(x.written, set(x.index)))
    return out


def _closer(todo, merged):
    """The groups after a second look, found with the 142 circuits of Section 16.28: conditionals written between two readouts don't keep them apart by themselves.

    From the first group to the last, the needed readouts of a group join the group of needed readouts before it, unless
      they depend on a readout in it, or on a conditional that is written after it;
      it is the last needed readout of the circuit, on its own, and the readout written just before it ends its qubit (seen in fan-out, GHZ and Ising circuits; we don't know why).
    """
    needed = _needed(todo)
    if len(needed) < 2:
        return merged
    before, at = _before(todo), {x.index[0]: k for k, x in enumerate(todo)}
    readouts = [k for k, x in enumerate(todo) if x.kind == "measure"]
    last = max(at[n] for n in needed)
    ends = readouts[0] != last and todo[readouts[readouts.index(last) - 1]].index[0] not in needed
    merged, prev = [list(g) for g in merged], None

    def behind(ks):
        seen, stack = set(), list(ks)
        while stack:
            for p in before[stack.pop()]:
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        return seen

    def runs(some):
        """Whether the groups can run one after the other."""
        of = {at[n]: -1 - k for k, g in enumerate(some) for n in g}
        need = {}
        for k, b in enumerate(before):
            need.setdefault(of.get(k, k), set()).update(of.get(p, p) for p in b)
        left, after = {x: len(v) for x, v in need.items()}, {}
        for x, v in need.items():
            for p in v:
                after.setdefault(p, []).append(x)
        free = [x for x, n in left.items() if not n]
        done = 0
        while free:
            done += 1
            for y in after.get(free.pop(), ()):
                left[y] -= 1
                if not left[y]:
                    free.append(y)
        return done == len(need)

    for k, g in enumerate(merged):
        x = [n for n in g if n in needed]
        if not x:
            continue
        if prev is not None and not (ends and [at[n] for n in x] == [last]):
            there = {at[n] for n in merged[prev] if n in needed}
            back = behind(at[n] for n in x)
            if not back & there and not any(todo[p].kind == "if_else" and p > max(there) for p in back):
                new = merged[:]
                new[k], new[prev] = [n for n in g if n not in needed], merged[prev] + x
                if runs(new):
                    merged = new
                    continue
        prev = k
    return [sorted(g) for g in merged if g]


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
        if x.kind == "delay":
            t, unit = inst.operation.duration, inst.operation.unit
            return t * (target.dt if unit == "dt" else {"s": 1, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "ps": 1e-12}[unit])
        if x.kind == "store":
            return T_COPY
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

    def busy(k):
        return GROUP_BUSY + (PER_BIT * (len(order[k].index) - 1) if CORRECTED else 0.0)

    def xor(x):
        cond = getattr(circ.data[x.index[0]].operation, "condition", None) if CORRECTED and x.kind == "if_else" and len(x.read) > 1 else None
        return 0.0 if cond is None or isinstance(cond, tuple) else XOR + XOR_BIT * len(x.read)

    if order is None:
        todo = items(circ)
        order = ordered(todo, groups(todo)) if any(x.kind == "if_else" for x in todo) else todo
    spans = [span(x) for x in order]
    two = [x.kind == "cz" or x.kind == "if_else" and any(i.operation.name == "cz" for b in circ.data[x.index[0]].operation.blocks if b for i in b.data) for x in order]
    used = set()                                                       # bits that a conditional reads, itself or as a copy
    for x in reversed(order):
        if x.kind == "if_else" or x.kind == "store" and x.written & used:
            used |= x.read
    copies = {}                                                        # bit: the copy that wrote it last
    asked = {}                                                         # bit: the last conditional that reads it, or the last copy of it that one reads
    for k, x in enumerate(order):
        if x.kind == "if_else" or x.kind == "store":
            asked.update(dict.fromkeys(x.read if x.kind == "if_else" else x.read & used, k))
    edges, on, source, conditionals, group = [], {}, {}, [], None      # edges: (from, least step between the two starts) for every item
    for k, x in enumerate(order):
        e, cond = [], x.kind == "if_else"
        fed = x.kind == "measure" and any(asked.get(b, -1) > k for b in x.written)
        prev = {on[q] for q in x.qubits if q in on}
        for p in prev:
            was, readout = order[p].kind == "if_else", order[p].kind == "measure"
            gap = 0.0 if readout else TWO if two[k] and (was or cond) else GAP if was or cond else 0.0
            e.append((p, spans[p] + gap))
        if x.kind == "cz":
            p = [source[q] for q in x.qubits if q in source]
            if len(p) == 2 and p[0] == p[1] and two[p[0]] and order[p[0]].kind == "if_else":
                e.append((p[0], spans[p[0]] + TWO))
        for b in x.read | x.written:
            if b in copies:
                e.append((copies[b], T_COPY + (TWO if two[k] else WAIT if cond else 0.0)))
        if group is not None and (cond or two[k] or x.kind in ("measure", "store")):
            e.append((group, busy(group) + xor(x) + (TWO if two[k] else WAIT if cond else 0.0)))
        if fed:
            e += [(c, spans[c] - BROADCAST) for c in conditionals]
            group = k
        if x.kind == "store":
            copies.update(dict.fromkeys(x.written, k))
        elif x.written:
            for b in x.written:
                copies.pop(b, None)
        if cond:
            conditionals.append(k)
        if len(x.qubits) > 1 or x.kind in ("if_else", "measure"):
            source.update(dict.fromkeys(x.qubits, k))
        on.update(dict.fromkeys(x.qubits, k))
        edges.append(e)
    start = []
    for e in edges:
        start.append(max((start[p] + d for p, d in e), default=0.0))
    end = max((s + d - (SHORTER if x.kind == "measure" else 0.0) for s, d, x in zip(start, spans, order)), default=0.0)
    late = [end - d + (SHORTER if x.kind == "measure" else 0.0) for d, x in zip(spans, order)]
    for k in range(len(order) - 1, -1, -1):
        for p, d in edges[k]:
            late[p] = min(late[p], late[k] - d)
    return end, list(zip(late, order))


def sorted_order(circ, target):
    """(circuit in time order, seconds on IBM's schedule). Only instructions that commute exactly change places. Without a conditional the circuit stays as it is."""
    if "if_else" not in circ.count_ops():
        return circ, length(circ, target)[0]
    try:
        moved = in_time_order(circ, target)
    except ValueError:                               # a measurement inside a conditional: not known there
        return circ, length(circ, target)[0]
    if not same_circuit(circ, moved):
        raise RuntimeError("the time order changed the circuit")
    return moved, length(moved, target)[0]


def quickest_order(circ, target):
    """(circuit, seconds): as written, or in time order if that is shorter by this model."""
    end = length(circ, target)[0]
    moved, sooner = sorted_order(circ, target)
    return (moved, sooner) if sooner < end - 1e-12 else (circ, end)


def fastest(mapped, target):
    """(circuit, seconds) of a compiled circuit after the four extra passes, in time order and all by IBM's schedule."""
    out = extra_passes(mapped, target, lambda c: sorted_order(c, target)[1])[0]
    return sorted_order(out, target)


class _Flat:
    """A device on which every gate takes the usual time, on any qubits (for circuits that are not placed yet)."""
    ns = {"cz": 68, "cx": 132, "swap": 396, "measure": 2280, "reset": 2312, "h": 32, "x": 32, "sx": 32, "y": 32, "sdg": 0, "s": 0, "t": 0, "tdg": 0, "z": 0, "p": 0}

    class _Any:
        def __init__(self, ns):
            self.duration = ns * 1e-9

        def __getitem__(self, _):
            return self
    dt = 4e-9

    def __getitem__(self, name):
        return self._Any(self.ns.get(name, 100))


def waiting(circ):
    """How many ns longer IBM's schedule of a circuit without a placement is than the one in which feed-forward only costs its delay."""
    from .kingston import T_COPY, T_FF
    if "if_else" not in circ.count_ops():
        return 0.0
    flat, ready, bit, end = _Flat(), {}, {}, 0.0
    for i in circ.data:
        name = i.operation.name
        if name == "barrier":
            continue
        qubits, read, written = _touched(circ, i)
        t = max([ready.get(q, 0.0) for q in qubits] + [bit.get(b, 0.0) + (T_FF if name == "if_else" else 0.0) for b in read], default=0.0)
        t += T_COPY if name == "store" else 0.0 if name == "if_else" else flat[name][None].duration
        ready.update(dict.fromkeys(qubits, t))
        bit.update(dict.fromkeys(written, t))
        end = max(end, t)
    return max(0.0, (length(circ, flat)[0] - end) * 1e9)
