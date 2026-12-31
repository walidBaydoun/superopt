"""Beam search over window replacements, on the modeled Kingston schedule.

The greedy graph matcher (graph_rewrite.GraphRewriter) applies, root by root, the table
rewrite that most lowers the *serial* duration (the sum of gate times). The duration that
matters is the *schedule*: gates on different qubits run at the same time. A rewrite that
lowers the sum can lengthen the schedule, for instance by replacing a reset that runs in
parallel with other work by a measurement on the critical path, and greedy choices cannot
be undone. This module searches instead.

Objective
---------
The modeled duration of the logical circuit: an ASAP schedule with the Kingston median gate
times of ecc_dual.D and the rules of hardware.duration (a measurement waits for its qubit
and bit; a conditional starts T_FF after its bit is ready and leaves the bit free; a copy
sets its target bit; a reset of a qubit nothing has touched yet is free, as the mapping
step removes it); ties are broken by serial duration, then by error weight. Opaque
control flow takes its longest branch, serially. Routing is not modeled.

Windows
-------
A pass cuts the instruction list (or a schedule-following topological order of it) into
consecutive windows of `window` instructions. When a window is processed, up to `reopen` of the last instructions on
each of its wires in the circuit built so far are reopened with it, chosen so that the
reopened instructions plus the window form a convex part of the circuit (no dependency path
leaves it and comes back), so it can be rewritten on its own; later instructions that
depend on a reopened one, and do not lead back into the part, move after it.

Search
------
A beam of `beam` circuits is carried from window to window. For each circuit and window,
a local beam search (width `local_beam`) applies table rewrites inside the local part:
every rewrite replaces a convex set of at most 5 instructions on at most 4 qubits by the
fastest equal circuit in the exact database (the complete rule tables). The local beam
keeps the best few children whether or not they are better than their parent, so a
rewrite that lengthens the schedule can be kept when a later rewrite pays it back. The
`children` best local results (by the local part's schedule from the times its wires are
ready) become successors; the global beam keeps the `beam` best distinct circuits by
(schedule length so far, sum of the wires' ready times, serial duration, weight). The
best final circuit is kept if it is shorter than the pass's input (schedule, then serial
duration, then weight). Passes are repeated on the previous one's output, cycling through
two window orders (the list's own order, and a topological order that follows the
schedule) and two offsets (0 and half a window), until four passes in a row change nothing.

Alternative equal pieces
------------------------
The table gives one replacement per piece, the member of its class with the lowest serial
duration. With `alternatives` (an Alternatives index, experiments/v2/alternatives.py), a
piece of 2 to 4 instructions can also be replaced by other members of its exact class on
its wires: those that finish earliest overall, earliest in sum, or earliest on one wire,
when the piece itself does not dominate them. Such a move needs no serial gain; it is
judged by the schedule (with `alt_strict`, it is taken only when it shortens the local
part). It is written to the certificate like any other rewrite.

Keeping the input's couplings
-----------------------------
The schedule model has no routing: on the device, a CX between qubits the hardware does
not couple costs SWAPs. With `keep_couplings`, a replacement may put a CX only on a pair
of qubits that some CX of the input already joins, so the output's interaction graph is a
subgraph of the input's (on GHZ and linear VQE circuits the alternative pieces otherwise
turn CX chains into fan-outs that Kingston's lattice cannot host). Routing also depends on
the order of the gates, so this does not guarantee a shorter mapped circuit
(experiments/v2/README.md, Section 12).

Certificate
-----------
The chosen circuit's rewrites are replayed, in order, on the input's dependency graph with
graph_rewrite's own replace (positions S and D in the current list), so the pass writes the
same record as the greedy matcher, and certify.Checker re-proves every step independently.
A discarded bit is used only if a rewritten instruction writes it, so its next use is the
same in every topological order, and liveness is checked again during the replay.
"""
from .certify import Checker
from .ecc_dual import D as DURATION_PS
from .angles import equivalent as angles_equivalent, instantiate, strip, symbolic
from .circuit import ANGLE_ARGS
from .graph_rewrite import GraphRewriter, _Graph, _item_from_op
from .native import NativeSearch, library
from .rewrite_pass import MAX_CLBITS



def _renumber(rule, at):
    """A rule whose angles are over positions 0, 1, ..., with position i now at[i]."""
    return [(*op[:-1], tuple(sorted((i if i < 0 else at[i], x) for i, x in op[-1]))) if op[0] in ANGLE_ARGS else op
            for op in rule]


class ReplayError(AssertionError):
    """The searched rewrites do not replay on the input's dependency graph."""


def _wire_orders(nodes):
    """Per wire, the order of the nodes on it: a qubit's nodes, a bit's writes, and each read of
    a bit with the number of writes before it. Two orders of the same nodes give the same value
    exactly when one is the other with neighbours that commute swapped (as certify._exchanges_commute)."""
    sig, writes = {}, {}
    for n in nodes:
        for q in n.qubits:
            sig.setdefault(("q", q), []).append(n.uid)
        for c in n.writes:
            sig.setdefault(("w", c), []).append(n.uid)
            writes[c] = writes.get(c, 0) + 1
        for c in n.reads - n.writes:
            sig.setdefault(("r", c), set()).add((n.uid, writes.get(c, 0)))
    return sig

T_FF = DURATION_PS["if_z"]          # feed-forward latency (if_x = T_FF + x, if_z = T_FF + a virtual z)
RESET_PS = DURATION_PS["reset"]
_ONE_Q = {"h", "x", "y", "sx", "sxdg"}
_VIRTUAL = {"s", "sdg", "t", "tdg", "z", "rz", "id", "barrier", "delay"}


def _gate_ps(name, n_qubits):
    if name in DURATION_PS:
        return DURATION_PS[name]
    if name in _VIRTUAL:
        return 0
    if name in _ONE_Q or n_qubits == 1:
        return DURATION_PS["h"]
    return DURATION_PS["cx"] * (3 if name == "swap" else 1)


def _body_ps(circuit):
    """Serial duration (ps) of a block (an upper bound of its schedule)."""
    total = 0
    for inst in circuit.data:
        op = inst.operation
        blocks = getattr(op, "blocks", None)
        if blocks:
            total += T_FF + max((_body_ps(b) for b in blocks if b is not None), default=0)
        else:
            total += _gate_ps(op.name, op.num_qubits)
    return total


_PLANS = {}                         # op -> its plan (a function of the op alone)
_PAIR_PS = {}                       # frozenset({a, b}) -> duration of cx a b (ps); set by SearchRewriter(pair_ps=...)


def plan(item):
    """How an instruction is scheduled, following hardware.duration: (waits, updates, ps).

    It starts at the latest (ready time of a wire + extra) over waits, lasts ps, and sets
    the ready time of the wires in updates. A conditional waits T_FF after its bit is ready
    and leaves the bit alone; a copy sets only its target. A reset of a qubit that nothing
    has touched yet takes no time (advance): the mapping step removes it (the qubit starts
    in |0>, hardware.own_passes)."""
    op = item.op
    if op is None:
        return _plan(item)
    p = _PLANS.get(op)
    if p is None:
        p = _PLANS[op] = _plan(item)
    return p


def _plan(item):
    q = tuple(("q", x) for x in sorted(item.qubits))
    op = item.op
    if op is None:
        o = item.inst.operation
        blocks = getattr(o, "blocks", None)
        bits = tuple(("c", c) for c in sorted(item.reads | item.writes))
        if blocks:
            return (tuple((w, 0) for w in q) + tuple((w, T_FF) for w in bits), q,
                    max((_body_ps(b) for b in blocks if b is not None), default=0))
        return tuple((w, 0) for w in q + bits), q + bits, _gate_ps(o.name, o.num_qubits)
    name = op[0]
    if name == "measure":
        w = (("q", op[1]), ("c", op[2]))
        return ((w[0], 0), (w[1], 0)), w, DURATION_PS[name]
    if name in ("if_x", "if_z", "if_rz"):
        return ((("q", op[2]), 0), (("c", op[1]), T_FF)), (("q", op[2]),), DURATION_PS[name] - T_FF
    if name == "copy":
        return ((("c", op[1]), 0), (("c", op[2]), 0)), (("c", op[2]),), DURATION_PS[name]
    if name == "cx" and _PAIR_PS:
        return tuple((w, 0) for w in q), q, _PAIR_PS.get(frozenset(op[1:3]), DURATION_PS[name])
    return tuple((w, 0) for w in q), q, DURATION_PS[name]


def advance(waits, upd, ps, ready):
    """Schedule one instruction (a plan) on ready, in place; returns its finish time.
    A wire missing from ready has not been touched yet."""
    if ps == RESET_PS and upd[0] not in ready and len(upd) == 1 and len(waits) == 1:
        ps = 0                                   # reset of an untouched qubit: removed
    t = max((ready.get(w, 0) + x for w, x in waits), default=0) + ps
    for w in upd:
        ready[w] = t
    return t


def schedule(items, ready=None):
    """(makespan, ready time of every wire) of an ASAP schedule of items from ready."""
    ready = dict(ready or {})
    end = max(ready.values(), default=0)
    for it in items:
        end = max(end, advance(*plan(it), ready))
    return end, ready


def item_wires(item):
    return tuple(("q", q) for q in item.qubits) + tuple(("c", c) for c in (item.reads | item.writes))


class Alternatives:
    """Alternative equal pieces (experiments/v2/alternatives.py): for a canonical circuit of 2
    to 4 operations, members of its exact class on its wires that may schedule better than
    both it and the table's fastest-by-sum member. Stored as Universe/PackedTable codes."""

    def __init__(self, path):
        import numpy as np
        from .enumerate import Alphabet
        z = np.load(path)
        self.n_qubits = int(z["n_qubits"])
        self.ops = [tuple(op) for op in Alphabet(self.n_qubits, "clifford+t").ops]
        self.index = {op: i for i, op in enumerate(self.ops)}
        self.n_ops = len(self.ops)
        self.offsets = [0]
        for L in range(12):
            self.offsets.append(self.offsets[-1] + self.n_ops ** L)
        self.start, self.values = z["start"].tolist(), z["values"].tolist()
        self._pos = {k: i for i, k in enumerate(z["keys"].tolist())}

    def _decode(self, code):
        L = 0
        while self.offsets[L + 1] <= code:
            L += 1
        i = code - self.offsets[L]
        return tuple(self.ops[(i // self.n_ops ** (L - 1 - j)) % self.n_ops] for j in range(L))

    def get(self, circuit):
        """The alternatives of a canonical circuit (op tuples), [] if it has none."""
        i = 0
        try:
            for op in circuit:
                i = i * self.n_ops + self.index[tuple(op)]
        except KeyError:
            return []
        k = self._pos.get(self.offsets[len(circuit)] + i)
        if k is None:
            return []
        return [self._decode(v) for v in self.values[self.start[k]:self.start[k + 1]]]

    def __len__(self):
        return len(self._pos)

    def without(self, name):
        """The index without the alternatives that have an operation `name`, as PackedTable.without."""
        import copy

        import numpy as np

        from .packed_table import uses
        keep = ~uses(self.values, self.offsets, [op[0] == name for op in self.ops])
        out = copy.copy(self)
        out.values = np.asarray(self.values)[keep].tolist()
        out.start = np.concatenate([[0], np.cumsum(keep)])[np.asarray(self.start)].tolist()
        return out


class _Proto:
    """What the search needs to know about an instruction: a function of the op alone, so equal
    ops share one. Wires are integers here: 2q for qubit q, 2c + 1 for bit c."""

    __slots__ = ("item", "op", "code", "wires", "qmask", "cmask", "reads", "writes", "waits", "upd", "ps",
                 "serial", "weight", "is_reset")

    def __init__(self, item, code, score):
        self.item, self.op, self.code = item, item.op, code
        self.reads = frozenset(item.reads)
        self.writes = frozenset(item.writes)
        if item.op is None:                        # opaque: every bit it touches is read and written
            self.reads = self.writes = self.reads | self.writes
        self.wires = tuple(2 * q for q in sorted(item.qubits)) + \
            tuple(2 * c + 1 for c in sorted(self.reads | self.writes))
        self.qmask = sum(1 << q for q in item.qubits)
        self.cmask = sum(1 << c for c in self.reads | self.writes)
        waits, upd, self.ps = plan(item)
        self.waits = tuple((_wire(w), x) for w, x in waits)
        self.upd = tuple(_wire(w) for w in upd)
        self.is_reset = self.ps == RESET_PS and len(upd) == 1 and len(waits) == 1
        self.serial, self.weight = score


def _wire(w):
    return 2 * w[1] + (w[0] == "c")


def _advance(p, ready):
    """`advance` for a _Proto."""
    t = 0
    for w, x in p.waits:
        v = ready.get(w, 0) + x
        if v > t:
            t = v
    if not (p.is_reset and p.upd[0] not in ready):   # a reset of an untouched qubit is removed
        t += p.ps
    for w in p.upd:
        ready[w] = t
    return t


class _Entry:
    """An instruction of a search state; ids are unique across the whole search."""

    __slots__ = ("id", "p", "fin")

    def __init__(self, id_, p, fin=0):
        self.id, self.p, self.fin = id_, p, fin


class _Move:
    """A replacement for a candidate set, ready to apply: the right side's protos and ops, the log
    entry, the discarded bit (or None), whether it is an alternative, and the change of the serial
    duration and the weight."""

    __slots__ = ("protos", "ops", "sig", "entry", "dead", "alt", "serial", "weight", "rule")

    def __init__(self, protos, ops, entry, dead, alt, serial, weight, rule):
        self.protos, self.ops, self.sig, self.entry = protos, ops, tuple(ops), entry
        self.dead, self.alt, self.serial, self.weight = dead, alt, serial, weight
        self.rule = rule                   # with rotations: ops with angles over the set's positions


class _Local:
    """A state of the local search: its key, signature and rewrites; the entries are built only
    when they are needed (most states are never expanded or kept)."""

    __slots__ = ("key", "sig", "hist", "_entries", "_make")

    def __init__(self, key, sig, hist, entries=None, make=None):
        self.key, self.sig, self.hist, self._entries, self._make = key, sig, hist, entries, make

    @property
    def entries(self):
        if self._entries is None:
            self._entries, rec = self._make()
            self.hist = self.hist + (rec,)
            self._make = None
        return self._entries


class _State:
    __slots__ = ("prefix", "ready", "serial", "weight", "hist", "key")

    def __init__(self, prefix, ready, serial, weight, hist):
        self.prefix, self.ready, self.serial, self.weight, self.hist = prefix, ready, serial, weight, hist
        self.key = (max(ready.values(), default=0), sum(ready.values()), serial, weight)


class SearchRewriter(GraphRewriter):
    """Beam search over table rewrites in sliding windows (module docstring).

    The table must be a duration table (complete ECC-K tables); its serial-duration order
    is what each window replacement lowers, the schedule is what the search minimizes.
    The defaults (window 8, reopen 5, beams 4/4/3) were chosen on random circuits with
    seeds apart from every evaluation (experiments/v2/search_mode.py --part tune).
    """

    def __init__(self, table, alpha=None, max_qubits=None, window=8, reopen=5, beam=4, local_beam=4,
                 children=3, max_depth=8, scan=512, max_passes=20, idle=4, alternatives=None, alt_strict=False,
                 keep_couplings=False, pair_ps=None, check=False):
        if isinstance(alternatives, str):
            alternatives = Alternatives(alternatives)
        super().__init__(table, alpha, max_qubits, objective="duration", check=check, alternatives=alternatives)
        if alternatives is not None:
            assert alternatives.n_qubits == self.alpha.n_qubits, "alternatives and table alphabets differ"
        self.alt_strict = alt_strict       # True: a move to an alternative must shorten the local part
        # True: CX only on pairs the input already couples; a collection of pairs: CX only on those
        # (physical_search.py passes the device's couplers, so the output needs no routing)
        self.keep_couplings = keep_couplings
        self.pair_ps = pair_ps             # {(a, b): ps} per-pair cx durations for the schedule (physical qubits)
        self._dry, self._end = False, None  # first_end
        self._pairs = None                 # those pairs, set per rewrite_items call
        self.window, self.reopen, self.beam, self.scan = window, reopen, beam, scan
        self.max_passes, self.idle = max_passes, idle
        self.local_beam, self.children, self.max_depth = local_beam, children, max_depth
        self._next_id = 0
        self._opts = {}                    # codes of a candidate set's ops -> its moves
        self._protos = {}                  # op -> _Proto
        self._quiet = set()                # local searches that changed nothing (_local_search)
        self._native = None                # the compiled pass (native/), when it can run these settings

    # ----- instructions -----
    def _proto(self, op):
        p = self._protos.get(op)
        if p is None:
            p = self._protos[op] = _Proto(_item_from_op(op), len(self._protos), self._score([op]))
        return p

    def _fresh(self, p, fin=0):
        e = _Entry(self._next_id, p, fin)
        self._next_id += 1
        return e

    def _entry(self, item):
        """The entry of an instruction of the input list."""
        return self._fresh(_Proto(item, -1, (0, 0)) if item.op is None else self._proto(item.op))

    # ----- moves in a local part -----
    def _replacements(self, ops, only=None):
        """The moves a candidate set with these ops allows wherever it stands: placed on its wires, on
        allowed couplings only, and lowering the serial duration unless they are alternatives.
        only: just the one from this position of _options."""
        local, qmap, cmap = self._localize(ops)
        local = tuple(local)
        options = self._options(local)
        if not options:
            return ()
        out = []
        serial, weight = self._score(ops)
        turns = any(op[0] in ANGLE_ARGS for op in ops)
        lhs = symbolic(local) if turns else local
        wire = {"q": list(qmap), "c": list(cmap)}  # local index -> global (both maps number in order)
        for local_rhs, dead, alt in options if only is None else [options[only]]:
            new_ops, rule = self._on(local_rhs, wire), None
            if turns:
                new_ops, rule = instantiate(ops, new_ops), new_ops
            if self._pairs is not None and any(
                    op[0] == "cx" and frozenset(op[1:3]) not in self._pairs for op in new_ops):
                continue                           # a coupling the input does not have
            s, w = self._score(new_ops)
            if alt:                                # judged by the schedule alone
                if tuple(new_ops) == ops:
                    continue
            elif (s, w) >= (serial, weight):
                continue
            out.append(_Move(tuple([self._proto(op) for op in new_ops]), new_ops, (lhs, local_rhs, dead),
                             None if dead is None else wire["c"][dead], alt, s - serial, w - weight, rule))
        return out

    def _moves(self, protos, is_fresh, dead_after, allow_discard):
        """Every table rewrite in a local list of instructions that touches a fresh position
        (is_fresh: their bit mask). Yields (positions S, positions D, move).

        The same candidates, in the same order, as GraphRewriter._sets and _Graph give on this list
        (connected, convex sets rooted at their first instruction), with positions as bits of an int."""
        n = len(protos)
        on = {}                                    # wire -> positions on it
        for i, p in enumerate(protos):
            for w in p.wires:
                on.setdefault(w, []).append(i)
        # neighbours on a wire, in the order of the instruction's wires (previous, next)
        near = []
        spot = dict.fromkeys(on, 0)
        for i, p in enumerate(protos):
            lst = []
            for w in p.wires:
                nodes, k = on[w], spot[w]
                if k > 0:
                    q = protos[nodes[k - 1]]
                    if q.op is not None:
                        lst.append((1 << nodes[k - 1], q.qmask, q.cmask))
                if k + 1 < len(nodes):
                    q = protos[nodes[k + 1]]
                    if q.op is not None:
                        lst.append((1 << nodes[k + 1], q.qmask, q.cmask))
                spot[w] = k + 1
            near.append(lst)
        # masks of everything that depends on a position, and of everything it depends on
        after, before = [0] * n, [0] * n
        write, reads = {}, {}                      # wire -> after-mask of the next write (or qubit use), of the reads before it
        for i in range(n - 1, -1, -1):
            p, m = protos[i], 0
            for w in p.wires:
                m |= write.get(w, 0)
                if not w & 1 or w >> 1 in p.writes:
                    m |= reads.get(w, 0)
            after[i] = m
            m |= 1 << i
            for w in p.wires:
                if not w & 1 or w >> 1 in p.writes:
                    write[w], reads[w] = m, 0
                else:
                    reads[w] = reads.get(w, 0) | m
        for i in range(n):
            m, b = after[i], 1 << i
            while m:
                low = m & -m
                before[low.bit_length() - 1] |= b
                m ^= low
        touch = {w: sum(1 << i for i in nodes) for w, nodes in on.items() if w & 1}
        max_ops, max_qubits, opts = self.max_ops, self.max_qubits, self._opts
        for v, pv in enumerate(protos):
            if pv.op is None:
                continue
            root = 1 << v
            seen = set()
            stack = [(root, (v,), pv.qmask, pv.cmask)]
            while stack:
                S, pos, qs, cs = stack.pop()
                k = len(pos)
                if k < max_ops:
                    for u in pos:
                        for b, q, c in near[u]:
                            if b & S or b < root:
                                continue
                            T = S | b
                            if T in seen:
                                continue
                            nq, nc = qs | q, cs | c
                            if nq.bit_count() > max_qubits or nc.bit_count() > MAX_CLBITS:
                                continue
                            seen.add(T)
                            i = b.bit_length() - 1
                            j = k
                            while pos[j - 1] > i:
                                j -= 1
                            stack.append((T, pos[:j] + (i,) + pos[j:], nq, nc))
                if k < 2 or not S & is_fresh:
                    continue
                key = tuple([protos[i].code for i in pos])
                moves = opts.get(key)
                if moves is None:
                    moves = opts[key] = self._replacements(tuple([protos[i].op for i in pos]))
                if not moves:
                    continue
                down = up = 0
                for i in pos:
                    down |= after[i]
                    up |= before[i]
                if down & up & ~S:
                    continue                       # not convex
                hi = pos[-1]
                D = down & ~S & ((1 << hi) - 1)
                dpos = None
                for mv in moves:
                    if mv.dead is not None:
                        c = mv.dead
                        if not allow_discard or not any(c in protos[i].writes for i in pos):
                            continue
                        t = touch[2 * c + 1]
                        t = t & D or t >> (hi + 1) << (hi + 1)
                        if not t:
                            ok = dead_after.get(c, False)
                        else:
                            first = protos[(t & -t).bit_length() - 1]
                            ok = (c not in first.reads and first.op is not None
                                  and first.op[0] == "measure" and first.op[2] == c)
                        if not ok:
                            continue
                    if dpos is None:
                        dpos = [i for i in range(pos[0], hi) if D >> i & 1] if D else []
                    yield pos, dpos, mv

    def _local_search(self, entries, ready0, wires, fresh, dead_after, allow_discard):
        """Local beam search; returns up to self.children _Local results."""
        def finish(ready, serial, weight):
            r = [ready.get(w, 0) for w in wires]
            return max(r, default=0), sum(r), serial, weight

        memo = None
        if self.children == 1:
            # The same part seen before, with its wires ready at the same times up to a common shift, in
            # a search that changed nothing: nothing changes now either (later passes meet many of these).
            shift = min(ready0.values()) if len(ready0) == len(wires) else 0
            opaque = {i: k for k, i in enumerate(sorted(e.id for e in entries if e.p.op is None))}
            memo = (tuple([e.p.code if e.p.op is not None else (id(e.p.item.inst), opaque[e.id]) for e in entries]),
                    tuple([e.id in fresh for e in entries]), tuple([ready0.get(w, -1) - shift for w in wires]),
                    tuple([dead_after.get(w >> 1, False) for w in wires if w & 1]))
        # ties are broken by the circuit itself, not by the order moves were generated in
        ready = dict(ready0)
        for e in entries:
            _advance(e.p, ready)
        start = _Local(finish(ready, sum(e.p.serial for e in entries), sum(e.p.weight for e in entries)),
                       tuple(e.p.op if e.p.op is not None else ("@", e.id) for e in entries), (), entries)
        if memo in self._quiet:
            return [start]
        seen = {start.sig}
        results = [start]
        frontier = [start]
        for _ in range(self.max_depth):
            kids = []
            for parent in frontier:
                es, sig, pkey = parent.entries, parent.sig, parent.key
                fr = fresh | {e.id for h in parent.hist for e in h[2]}
                protos = [e.p for e in es]
                mask = sum(1 << i for i, e in enumerate(es) if e.id in fr)
                at, ready = [], dict(ready0)       # ready times before each position
                for p in protos:
                    at.append(ready.copy())
                    _advance(p, ready)
                for S, D, mv in self._moves(protos, mask, dead_after, allow_discard):
                    lo, hi = S[0], S[-1]
                    if hi - lo + 1 == len(S):
                        A = ()
                    else:
                        A = [i for i in range(lo, hi) if i not in S and i not in D]
                    s = (sig[:lo] + tuple([sig[i] for i in A]) + mv.sig + tuple([sig[j] for j in D]) + sig[hi + 1:])
                    if s in seen:
                        continue
                    seen.add(s)
                    ready = at[lo].copy()
                    for i in A:
                        _advance(protos[i], ready)
                    for p in mv.protos:
                        _advance(p, ready)
                    for j in D:
                        _advance(protos[j], ready)
                    for p in protos[hi + 1:]:
                        _advance(p, ready)
                    key = finish(ready, pkey[2] + mv.serial, pkey[3] + mv.weight)
                    if mv.alt and self.alt_strict and not key < pkey:
                        continue

                    def make(es=es, S=S, D=D, A=A, mv=mv, lo=lo, hi=hi):
                        new = [self._fresh(p) for p in mv.protos]
                        return (es[:lo] + [es[i] for i in A] + new + [es[j] for j in D] + es[hi + 1:],
                                (tuple(es[i].id for i in S), mv.ops, tuple(new), mv.entry, mv.dead, mv.rule))
                    kids.append(_Local(key, s, parent.hist, make=make))
            if not kids:
                break
            kids.sort(key=lambda k: (k.key, k.sig))
            frontier = kids[:self.local_beam]
            results += kids
            self.stats["local_states"] = self.stats.get("local_states", 0) + len(kids)
        results.sort(key=lambda k: (k.key, k.sig))
        if memo is not None and results[0] is start:
            self._quiet.add(memo)
        return results[:self.children]

    # ----- one window for one state -----
    def _reopen(self, prefix, wwires):
        """Prefix positions reopened with a window on wires wwires (in prefix order).

        Scanning back from the end, an instruction *reaches* the local part if it shares a
        wire with it or with a later instruction that reaches it. A reaching instruction is
        reopened if it is matchable, within `reopen` per wire, and no later reaching
        instruction on its wires was left closed; otherwise its wires are closed. Then no
        dependency path leaves the local part and comes back: it is convex. Later
        instructions that do not reach it may depend on it; they are moved after it."""
        taken, blocked, depth = [], set(), {}
        reach = set(wwires)
        stop = max(0, len(prefix) - self.scan)
        for i in range(len(prefix) - 1, stop - 1, -1):
            if reach <= blocked:
                break
            e = prefix[i]
            ws = e.p.wires
            if not any(w in reach for w in ws):
                continue
            reach.update(ws)
            if (e.p.op is not None and not any(w in blocked for w in ws)
                    and all(depth.get(w, 0) < self.reopen for w in ws)):
                taken.append(i)
                for w in ws:
                    depth[w] = depth.get(w, 0) + 1
            else:
                blocked.update(ws)
        taken.reverse()
        return taken

    def _expand(self, state, window_items, dead_after, allow_discard):
        prefix = state.prefix
        wwires = set()
        for e in window_items:
            wwires.update(e.p.wires)
        taken = self._reopen(prefix, wwires)
        R = [prefix[i] for i in taken]
        local_wires = set(wwires)
        for e in R:
            local_wires.update(e.p.wires)
        # instructions after the first reopened one that depend on a reopened one: they do
        # not reach the local part, so they move after it (and are scheduled again)
        rest, desc, dwires = (prefix[:taken[0]], [], set()) if taken else (list(prefix), [], set())
        if taken:
            tset = set(taken)
            for i in range(taken[0], len(prefix)):
                e = prefix[i]
                if i in tset:
                    dwires.update(e.p.wires)
                elif any(w in dwires for w in e.p.wires):
                    desc.append(e)
                    dwires.update(e.p.wires)
                else:
                    rest.append(e)
        dead = dict(dead_after)
        for e in desc:
            for w in e.p.wires:
                if w & 1:
                    dead[w >> 1] = False          # the bit's next use may be among them
        # ready time of every wire the local part or the moved instructions touch
        need = set(local_wires)
        for e in desc:
            need.update(e.p.wires)
        ready0, left = {}, set(need)
        for e in reversed(rest):
            if not left:
                break
            for w in e.p.upd:
                if w in left:
                    ready0[w] = e.fin
                    left.discard(w)
        entries = R + list(window_items)
        fresh = {e.id for e in window_items}
        wires = sorted(local_wires)
        local_ready0 = {w: ready0[w] for w in local_wires if w in ready0}
        out = []
        for found in self._local_search(entries, local_ready0, wires, fresh, dead, allow_discard):
            es, hist = found.entries, found.hist
            ready = dict(ready0)
            placed = []
            for e in es + desc:
                placed.append(_Entry(e.id, e.p, _advance(e.p, ready)))
            new_ready = dict(state.ready)
            for w in need:
                if w in ready:
                    new_ready[w] = ready[w]
            # the prefix's totals lose the reopened tail and gain the rewritten local part
            serial = state.serial - sum(e.p.serial for e in R) + sum(e.p.serial for e in es)
            weight = state.weight - sum(e.p.weight for e in R) + sum(e.p.weight for e in es)
            out.append(_State(rest + placed, new_ready, serial, weight,
                              (state.hist, hist) if hist else state.hist))
        return out

    # ----- driver -----
    def rewrite_block(self, block, qubits):
        """The couplers and their durations are given for the circuit's qubits, so they are renumbered to the block's."""
        saved, at = (self.keep_couplings, self.pair_ps), {q: k for k, q in enumerate(qubits)}
        try:
            if not isinstance(self.keep_couplings, bool):
                self.keep_couplings = [(at[a], at[b]) for a, b in map(tuple, self.keep_couplings) if a in at and b in at]
            if self.pair_ps:
                self.pair_ps = {(at[a], at[b]): ps for (a, b), ps in self.pair_ps.items() if a in at and b in at}
            return super().rewrite_block(block, qubits)
        finally:
            self.keep_couplings, self.pair_ps = saved

    def rewrite_items(self, items, allow_discard=True):
        """Search passes until `idle` (4) in a row change nothing (or max_passes). The passes cycle
        through two window orders (the list's own order and a schedule order) and two window
        offsets (0 and half a window), so a rewrite cut by one partition is seen in another."""
        W = max(1, self.window)
        if self.keep_couplings is True:
            self._pairs = {frozenset(it.op[1:3]) for it in items if it.op is not None and it.op[0] == "cx"}
        elif self.keep_couplings is not False:         # an empty collection: no CX at all
            self._pairs = {frozenset(p) for p in self.keep_couplings}
        else:
            self._pairs = None
        saved = dict(_PAIR_PS)
        if self.pair_ps:
            _PAIR_PS.clear()
            _PAIR_PS.update({frozenset(p): ps for p, ps in self.pair_ps.items()})
            _PLANS.clear()
        self._opts, self._protos, self._quiet = {}, {}, set()          # they depend on the couplings and their durations
        self._native = self._compiled() if allow_discard else None
        try:
            self._search_passes(items, allow_discard, W)
        finally:
            if self._native is not None:
                self._native.close()
                self._native = None
            if self.pair_ps:
                _PAIR_PS.clear()
                _PAIR_PS.update(saved)
                _PLANS.clear()
        return items

    def _compiled(self):
        """The compiled pass, or None: it covers a beam, a local beam and children of one."""
        if (self.beam, self.local_beam, self.children) != (1, 1, 1):
            return None
        lib = library()
        native = lib and NativeSearch(lib, self, MAX_CLBITS)
        return native if native and native.handle else None

    def _search_passes(self, items, allow_discard, W):
        variants = [("list", 0), ("time", 0), ("list", W // 2), ("time", W // 2)]
        idle = 0
        for k in range(self.max_passes):
            self.stats["passes"] = self.stats.get("passes", 0) + 1
            order, offset = variants[k % len(variants)]
            if self._pass(items, allow_discard, offset, order):
                idle = 0
            else:
                idle += 1
                if idle >= self.idle:
                    break

    @staticmethod
    def _time_order(items):
        """A topological order that follows the ASAP schedule: Kahn's algorithm (every shared
        wire is a dependency, in list order), ready instructions taken by finish time."""
        import heapq
        last, preds = {}, []
        for i, it in enumerate(items):
            ps = set()
            for w in item_wires(it):
                if w in last:
                    ps.add(last[w])
                last[w] = i
            preds.append(ps)
        succ = [[] for _ in items]
        for i, ps in enumerate(preds):
            for j in ps:
                succ[j].append(i)
        start, ready = [0] * len(items), {}
        for i, it in enumerate(items):
            start[i] = advance(*plan(it), ready)          # finish time: a valid priority too
        indeg = [len(ps) for ps in preds]
        heap = [(start[i], i) for i in range(len(items)) if not indeg[i]]
        heapq.heapify(heap)
        out = []
        while heap:
            _, i = heapq.heappop(heap)
            out.append(i)
            for j in succ[i]:
                indeg[j] -= 1
                if not indeg[j]:
                    heapq.heappush(heap, (start[j], j))
        return out

    def _pass(self, items, allow_discard, offset, order="list"):
        base = [self._entry(it) for it in items]           # in the list's order (for the replay)
        seq = self._time_order(items) if order == "time" else range(len(items))
        ordered = [base[i] for i in seq]
        n = len(ordered)
        W = max(1, self.window)
        cuts = ([0, offset] if offset else [0]) + list(range(offset + W, n, W))
        if self._native is not None:
            return self._native_pass(items, base, list(seq), [a for a, b in zip(cuts, cuts[1:] + [n]) if b > a] + [n])
        windows = [ordered[a:b] for a, b in zip(cuts, cuts[1:] + [n]) if b > a]
        # dead_after[k][c]: the first instruction on bit c after window k is a measurement into c
        nxt, dead_after = {}, [None] * len(windows)
        for k in range(len(windows) - 1, -1, -1):
            dead_after[k] = dict(nxt)
            for e in reversed(windows[k]):
                for c in e.p.item.reads | e.p.item.writes:
                    op = e.p.op
                    nxt[c] = (op is not None and op[0] == "measure" and op[2] == c and c not in e.p.item.reads)
        beam = [_State([], {}, 0, 0, None)]
        for k, win in enumerate(windows):
            kids, seen = [], set()
            for st in beam:
                for child in self._expand(st, win, dead_after[k], allow_discard):
                    s = tuple(e.p.op if e.p.op is not None else ("@", e.id) for e in child.prefix)
                    if s in seen:
                        continue
                    seen.add(s)
                    kids.append((child.key, s, child))
            kids.sort(key=lambda k: k[:2])
            kids = [k[2] for k in kids]
            beam = kids[:self.beam]
            self._opts.clear() if len(self._opts) > 500000 else None
        best = min(beam, key=lambda s: (s.key[0], s.key[2], s.key[3]))
        if not self._shorter((best.key[0], best.key[2], best.key[3]), items, base):
            return False
        rewrites = []
        h = best.hist
        while h is not None:
            h, local = h
            rewrites.extend(reversed(local))
        rewrites.reverse()
        return self._apply_pass(items, base, rewrites, [e.p for e in best.prefix])

    def _native_pass(self, items, base, seq, cuts):
        """The rest of _pass in compiled code."""
        key, found, circuit = self._native.run(base, seq, cuts, not self._dry)
        if self._native.states:
            self.stats["local_states"] = self.stats.get("local_states", 0) + self._native.states
        if not self._shorter(key, items, base):
            return False
        entry = dict(enumerate(base))
        rewrites = []
        for old, mv, new in found:
            fresh = tuple([self._fresh(p) for p in mv.protos])
            entry.update(zip(new, fresh))
            rewrites.append((tuple([entry[i].id for i in old]), mv.ops, fresh, mv.entry, mv.dead, mv.rule))
        return self._apply_pass(items, base, rewrites, circuit)

    def first_end(self, items):
        """The modeled end (ps) after one pass over the items, which stay as they are: nothing is applied,
        so nothing is proved either. For choosing between circuits (mapping_search.py)."""
        passes, self.max_passes, self._dry = self.max_passes, 1, True
        try:
            self.rewrite_items(items)
        finally:
            self.max_passes, self._dry = passes, False
        return self._end

    def _shorter(self, key, items, base):
        """Whether (end, serial duration, weight) is below the input's."""
        start = schedule(items)[0]
        self._end = min(key[0], start)
        return not self._dry and key < (start, sum(e.p.serial for e in base), sum(e.p.weight for e in base))

    def _apply_pass(self, items, base, rewrites, final):
        """Replay a pass's rewrites on the circuit; False, and the circuit as it was, if that fails."""
        n_rec, n_log, n_app = len(self.records), len(self.log), self.applied
        try:
            self._replay(items, base, rewrites, final)
        except ReplayError:
            # the search's local view admitted a set that is not convex in the whole circuit:
            # drop this pass (its input stays) rather than emit anything unproved
            del self.records[n_rec:]
            del self.log[n_log:]
            self.applied = n_app
            self.stats["replay_rejected"] = self.stats.get("replay_rejected", 0) + 1
            return False
        return True

    def _same_window(self, nodes, order, new_ops, dead, rule=None):
        """Whether the circuit's order of a rewritten set (nodes) still equals the right side:
        yes if it is the search's order up to swaps of commuting neighbours, otherwise decided
        by the exact proof certify.Checker makes of every record. A rule with angles was only a
        candidate so far (angles.assign) and is always proved here."""
        checker = self.__dict__.setdefault("_checker", Checker())
        if rule is not None:
            return angles_equivalent(*checker._local(symbolic(strip([n.op for n in nodes])), rule, dead))
        if nodes == order or _wire_orders(nodes) == _wire_orders(order):
            return True
        self.stats["reordered_windows"] = self.stats.get("reordered_windows", 0) + 1
        key = checker._local([n.op for n in nodes], [tuple(op) for op in new_ops], dead)
        if key not in checker.proved:
            checker.proved[key] = bool(checker.prove(*key))
        return checker.proved[key]

    def _replay(self, items, base, rewrites, circuit):
        """Apply the chosen rewrites to the input's dependency graph, writing the record."""
        g = _Graph(items)
        node = {e.id: g.order[i] for i, e in enumerate(base)}
        for S_ids, new_ops, new_entries, entry, dead, rule in rewrites:
            order = [node[i] for i in S_ids]                   # the set in the search's order
            nodes = sorted(order, key=lambda x: x.key)         # and in the circuit's
            if rule is not None and nodes != order:            # its angles are over the circuit's order
                rule = _renumber(rule, [nodes.index(x) for x in order])
            if not self._same_window(nodes, order, new_ops, dead, rule):
                # the search's lists and the circuit can place a rewrite's right side differently
                # around an instruction it does not touch; a later set can then come in another
                # order here, and the rule found for the search's order need not hold in this one
                raise ReplayError("search: the rule does not hold in the circuit's order of the set")
            kmax = nodes[-1].key
            D = g.descendants_in_span(nodes, kmax, len(g.order) + 1)
            if D is None:
                raise ReplayError("search: a rewritten set is not convex in the circuit")
            if dead is not None:
                first = g.first_after(dead, D, kmax)
                if not (first is not None and dead not in first.reads and first.op is not None
                        and first.op[0] == "measure" and first.op[2] == dead):
                    raise ReplayError("search: a discarded bit is live in the circuit")
            self.records.append({"S": [g.position(x) for x in nodes],
                                 "D": sorted(g.position(d) for d in D),
                                 "rhs": [list(op) for op in new_ops], "discard": dead})
            if rule is not None:
                self.records[-1]["rule"] = [list(op) for op in rule]
            new = g.replace(nodes, D, [_item_from_op(op) for op in new_ops])
            for e, x in zip(new_entries, new):
                node[e.id] = x
            self.applied += 1
            self.log.append(entry)
        if self.check:
            g.check()
        out = [x.item() for x in g.order]
        final = sorted(map(repr, (it.op if it.op is not None else id(it.inst) for it in out)))
        want = sorted(map(repr, (p.op if p.op is not None else id(p.item.inst) for p in circuit)))
        if final != want:
            raise ReplayError("search: replay does not give the searched circuit")
        self.stats["rewrites"] = self.stats.get("rewrites", 0) + len(rewrites)
        items[:] = out
        return items
