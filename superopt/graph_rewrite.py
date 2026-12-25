"""Rule matching on the circuit's dependency graph (commutation-aware matcher).

The window matcher in rewrite_pass.py reads the instruction list from left to right
and grows a window only through instructions that share a wire with it, so it finds a
rule only if the rule's left side appears as a "forward-connected" run of the list. A
left side such as x(q0) x(q1) cx(q0, q1) x(q0) is never formed: x(q1) shares no wire
with x(q0). This module matches on the dependency graph instead, so the written order
of independent instructions no longer matters.

Dependency graph
----------------
Nodes are the circuit's instructions. Two instructions *conflict* if they share a
qubit, or a classical bit that at least one of them writes (a measurement writes its
bit; a conditional reads its bit; a copy reads its source and writes its target;
opaque instructions are taken to read and write every bit they touch). Two
instructions that do not conflict act on disjoint systems or only read a common bit,
so they commute exactly. The dependency order is the transitive closure of
"a before b and a conflicts with b". Every node carries a float key; the keys always
form a valid topological order (initially the instruction index).

Matches
-------
A candidate is a set S of 2..4 matchable nodes that is
  * connected: grown through wire neighbours (previous/next instruction on a wire),
  * within the table's limits (3 qubits and 2 bits for the published tables),
  * convex: no dependency path leaves S and comes back. Then the circuit can be
    reordered, using only exact commutations, into A . S . B, where B holds the nodes
    that depend on S. S is written in key order (a valid order of S), put in the
    canonical form of rules.py and looked up, exactly as the window matcher does.
A discard rule on bit c is used only if c is dead after S: the first instruction of B
that touches c is a measurement into c (overwrites it before anything reads it).
A bit that is never touched again is part of the output, so it is live.

Rewriting
---------
S is replaced by the rule's right side, which acts only on S's wires; the nodes of B
that had keys inside S's span move after it, keeping their order. Each rewrite must
lower the table's objective (integer error weight W, or for duration tables the
serial duration in ps; ecc_dual.W and ecc_dual.D) strictly, so rewriting terminates.
Among the candidates rooted at a node, the one with the largest gain is applied.

Worklist
--------
Every node starts on a worklist (ordered by key). A node is the root of the
candidates whose smallest key it holds, so each set is looked at once. After a
rewrite only the nodes within three wire-steps of the edit go back on the worklist.
Convexity and bit liveness can change further away, so when the worklist is empty
one full sweep checks every node; the matcher stops only when a full sweep finds
nothing, i.e. at a fixpoint: no candidate in the circuit has a rule.

Every applied rewrite is logged in the same format as the window matcher, so
reverify.check_windows re-proves each one exactly.
"""
import heapq
from bisect import bisect_left, bisect_right, insort

from .angles import equivalent as angles_equivalent, instantiate, options as angle_options, symbolic
from .circuit import ALL_ARGS, ANGLE_ARGS
from .ecc_dual import D as DURATION_PS, W as INT_WEIGHT
from .enumerate import COST_KEYS, op_cost
from .rewrite_pass import MAX_CLBITS, Rewriter, _Item, _item_from_op

DFS_CAP = 4096          # convexity search budget per candidate; above it the candidate is skipped
RENUMBER_GAP = 1e-6     # smallest key gap before all keys are renumbered
LOCAL_OPTIONS_MAX = 500_000      # localized sets whose lookups are kept


_WEIGHT = {}


def _by_key(n):
    return n.key


def _by_rank(candidate):
    return candidate[0]


def op_weight(op):
    """Integer error weight of one op (10^4 x the Kingston weight, ecc_dual.W)."""
    w = _WEIGHT.get(op[0])
    if w is None and op[0] in ANGLE_ARGS:            # like T, and like a conditional Z
        w = _WEIGHT[op[0]] = op_weight(("t", 0) if op[0] == "rz" else ("if_z", 0, 0))
    if w is None:
        w = _WEIGHT[op[0]] = sum(INT_WEIGHT[k] * v for k, v in zip(COST_KEYS, op_cost(op)))
    return w


def op_duration(op):
    """Serial duration of one op in ps (ecc_dual.D)."""
    return DURATION_PS[op[0]]


def _wires(item):
    return tuple(("q", q) for q in sorted(item.qubits)) + tuple(("c", c) for c in sorted(item.reads | item.writes))


_SHARED = {}                        # op -> qubits, reads, writes and wires of its nodes


class _Node:
    __slots__ = ("op", "inst", "qubits", "reads", "writes", "wires", "key", "alive", "queued", "uid", "idle")

    def __init__(self, item, key, uid):
        self.op, self.inst = item.op, item.inst
        if item.op is None:                       # opaque: every bit it touches is read and written
            self.qubits, self.wires = frozenset(item.qubits), _wires(item)
            self.reads = self.writes = frozenset(item.reads | item.writes)
        else:                                     # a function of the op: equal ops share it
            shared = _SHARED.get(item.op)
            if shared is None:
                if len(_SHARED) > 200_000:
                    _SHARED.clear()
                shared = _SHARED[item.op] = (frozenset(item.qubits), frozenset(item.reads), frozenset(item.writes), _wires(item))
            self.qubits, self.reads, self.writes, self.wires = shared
        self.key, self.alive, self.queued, self.uid = key, True, False, uid
        self.idle = False                         # no set rooted here has a shorter form (GraphRewriter._best)

    @property
    def clbits(self):
        return self.reads | self.writes

    def item(self):
        if self.op is None:
            return _Item(inst=self.inst, qubits=self.qubits, reads=self.reads, writes=self.writes)
        return _item_from_op(self.op)


class _Graph:
    """Instructions ordered by key, with one key-ordered list per wire."""

    def __init__(self, items):
        self.uid = 0
        self.order, self.keys = [], []
        self.wire = {}
        for i, it in enumerate(items):
            n = self._new(it, float(i))
            self.order.append(n)
            self.keys.append(n.key)
            for w in n.wires:
                lst = self.wire.setdefault(w, ([], []))
                lst[0].append(n)
                lst[1].append(n.key)

    def _new(self, item, key):
        n = _Node(item, key, self.uid)
        self.uid += 1
        return n

    # ----- local structure -----
    def _index(self, w, n):
        nodes, keys = self.wire[w]
        i = bisect_left(keys, n.key)
        assert nodes[i] is n
        return i

    def neighbors(self, n):
        """Previous and next instruction on each of n's wires."""
        for w in n.wires:
            nodes = self.wire[w][0]
            i = self._index(w, n)
            if i > 0:
                yield nodes[i - 1]
            if i + 1 < len(nodes):
                yield nodes[i + 1]

    def successors(self, n):
        """Direct dependency successors of n (their transitive closure is the dependency order)."""
        for w in n.wires:
            nodes = self.wire[w][0]
            i = self._index(w, n)
            if w[0] == "q":
                if i + 1 < len(nodes):
                    yield nodes[i + 1]
                continue
            c = w[1]
            writes = c in n.writes
            for j in range(i + 1, len(nodes)):
                y = nodes[j]
                if c in y.writes:
                    yield y
                    break
                if writes:
                    yield y            # a read of a bit n wrote

    def descendants_in_span(self, S, kmax, budget):
        """Nodes with key < kmax that depend on S, or None if S is not convex
        (or the search exceeds the budget; the caller then skips S)."""
        inside = set(S)
        found, stack = set(), []
        for s in S:
            for y in self.successors(s):
                if y not in inside and y.key < kmax and y not in found:
                    found.add(y)
                    stack.append(y)
        while stack:
            x = stack.pop()
            for y in self.successors(x):
                if y in inside:
                    return None                       # a path leaves S and comes back
                if y.key < kmax and y not in found:
                    found.add(y)
                    if len(found) > budget:
                        return None
                    stack.append(y)
        return found

    def first_after(self, c, D, kmax):
        """First instruction touching bit c in B = D (by key) followed by the nodes after kmax."""
        on_c = [d for d in D if c in d.reads or c in d.writes]
        if on_c:
            return min(on_c, key=lambda d: d.key)
        nodes, keys = self.wire.get(("c", c), ([], []))
        i = bisect_right(keys, kmax)
        return nodes[i] if i < len(nodes) else None

    def kept(self, c, S):
        """True if S (in order) writes bit c and the next other instruction on c is not a measurement into
        it. That instruction depends on S, so it is what first_after finds if S is convex: this tells most
        sets that cannot discard c without the search for their descendants."""
        for s in S:
            if c in s.writes:
                nodes, i = self.wire["c", c][0], self._index(("c", c), s) + 1
                while i < len(nodes) and nodes[i] in S:
                    i += 1
                return i == len(nodes) or nodes[i].op is None or nodes[i].op[0] != "measure"
        return False

    def position(self, n):
        """Index of n in the current instruction list."""
        i = bisect_left(self.keys, n.key)
        assert self.order[i] is n
        return i

    # ----- edits -----
    def _remove(self, n):
        i = bisect_left(self.keys, n.key)
        assert self.order[i] is n
        del self.order[i], self.keys[i]
        for w in n.wires:
            j = self._index(w, n)
            nodes, keys = self.wire[w]
            del nodes[j], keys[j]

    def _insert(self, n):
        i = bisect_left(self.keys, n.key)
        self.order.insert(i, n)
        self.keys.insert(i, n.key)
        for w in n.wires:
            nodes, keys = self.wire.setdefault(w, ([], []))
            j = bisect_left(keys, n.key)
            nodes.insert(j, n)
            keys.insert(j, n.key)

    def renumber(self):
        for i, n in enumerate(self.order):
            n.key = float(i)
        self.keys = [n.key for n in self.order]
        for nodes, keys in self.wire.values():
            keys[:] = [n.key for n in nodes]

    def replace(self, S, D, rhs_items):
        """Replace S by rhs_items; move D after S's span. Returns the new rhs nodes."""
        kmax = max(s.key for s in S)
        i = bisect_right(self.keys, kmax)
        knext = self.keys[i] if i < len(self.keys) else kmax + 1.0
        moved = sorted(D, key=lambda d: d.key)
        m = len(rhs_items) + len(moved)
        if m and (knext - kmax) / (m + 1) < RENUMBER_GAP:
            self.renumber()
            kmax = max(s.key for s in S)
            i = bisect_right(self.keys, kmax)
            knext = self.keys[i] if i < len(self.keys) else kmax + 1.0
        for n in list(S) + moved:
            self._remove(n)
        for s in S:
            s.alive = False
        step = (knext - kmax) / (m + 1)
        new = [self._new(it, 0.0) for it in rhs_items]
        for j, n in enumerate(new + moved):
            n.key = kmax + step * (j + 1)
            self._insert(n)
        return new

    def check(self):
        """Invariants (used by the tests): keys strictly increase, wire lists agree."""
        assert all(a < b for a, b in zip(self.keys, self.keys[1:]))
        assert all(n.key == k and n.alive for n, k in zip(self.order, self.keys))
        seen = {}
        for n in self.order:
            for w in n.wires:
                seen.setdefault(w, []).append(n)
        for w, (nodes, keys) in self.wire.items():
            assert nodes == seen.get(w, []), w
            assert keys == [n.key for n in nodes]


class GraphRewriter(Rewriter):
    """Commutation-aware matcher on the dependency graph; same table format as Rewriter.

    objective: "weight" (integer error weight), "duration" (serial ps, then weight) or
    "tcount" (number of T and T-dagger gates, then weight: a fault-tolerant cost);
    every rewrite must lower it strictly (lexicographically).
    """

    def __init__(self, table, alpha=None, max_qubits=None, objective="weight", check=False, alternatives=None):
        super().__init__(table, alpha, max_qubits)
        if objective not in ("weight", "duration", "tcount"):
            raise ValueError(objective)
        self.objective = objective
        self.max_ops = table.max_ops if hasattr(table, "max_ops") else max((len(lhs) for lhs, _ in table), default=0)
        self.check = check
        self._canon = {}
        self._forms = {}                    # _shorter_forms' results
        self.stats = {}
        self.alternatives = alternatives   # search_rewrite.Alternatives; None: table rewrites only
        # _options' results, kept with the table: every pass of a compilation asks the same ones
        shared = getattr(table, "local_options", None)
        self._local_options = {} if shared is None else shared.setdefault(id(alternatives), {})

    # ----- costs -----
    def _score(self, ops):
        w = sum(op_weight(op) for op in ops)
        if self.objective == "weight":
            return (w,)
        if self.objective == "tcount":
            return (sum(op[0] in ("t", "tdg") for op in ops), w)
        return (sum(op_duration(op) for op in ops), w)

    def _gain(self, lhs, rhs):
        a, b = self._score(lhs), self._score(rhs)
        return tuple(x - y for x, y in zip(a, b))

    # ----- lookup -----
    def _canonical(self, local, lc=None):
        key = (local, lc)
        hit = self._canon.get(key)
        if hit is None:
            hit = self._canon[key] = self.alpha.canonical(local, lc)
        return hit

    def _options(self, local):
        """What the table (and the alternatives, if any) give for a set on local wires (_localize):
        [(right side on local wires, discarded local bit or None, is an alternative)]. Rotations by any
        angle come without their angle, and the right side's angles are over positions (angles.py)."""
        hit = self._local_options.get(local)
        if hit is not None:
            return hit
        if len(self._local_options) >= LOCAL_OPTIONS_MAX:
            self._local_options.clear()
        if any(op[0] in ANGLE_ARGS for op in local):
            out = self._local_options[local] = angle_options(local, self._options)
            return out
        out = []

        def add(rhs, perm, dead, alt):
            q, c = {x: x for x in range(len(perm[0]))}, {x: x for x in range(len(perm[1]))}
            nq, nc = self._used(local)
            placed = self._place(rhs, *perm, {k: v for k, v in q.items() if k < nq}, {k: v for k, v in c.items() if k < nc})
            if placed is not None:
                out.append((placed[1], dead, alt))
        canon, _, perm = self._canonical(local)
        h = self.table.get((canon, None))
        if h is not None:
            add(h[0], perm, None, False)
        if self.alternatives is not None:
            for alt in self.alternatives.get(canon):
                if h is None or tuple(alt) != tuple(h[0]):          # not the table's own move
                    add(alt, perm, None, True)
        for lc in range(self._used(local)[1]):
            canon_d, d, perm_d = self._canonical(local, lc)
            h = self.table.get((canon_d, d))
            if h is not None:
                add(h[0], perm_d, lc, False)
        self._local_options[local] = out
        return out

    @staticmethod
    def _used(local):
        """Numbers of qubits and bits of a localized set (its wires are 0, 1, ... of each kind)."""
        n = {"q": 0, "c": 0}
        for op in local:
            for kind, x in zip(ALL_ARGS[op[0]], op[1:]):
                n[kind] = max(n[kind], x + 1)
        return n["q"], n["c"]

    @staticmethod
    def _on(rhs, wire):
        """A right side on local wires put on global ones; wire: {"q": [...], "c": [...]}."""
        out = []
        for op in rhs:
            kinds = ALL_ARGS[op[0]]
            out.append((op[0], *[wire[kind][x] for kind, x in zip(kinds, op[1:])], *op[1 + len(kinds):]))
        return out

    def _place(self, rhs, qp, cp, qmap, cmap):
        qinv = {qp[k]: k for k in range(len(qp))}
        cinv = {cp[k]: k for k in range(len(cp))}
        gq = {v: k for k, v in qmap.items()}
        gc = {v: k for k, v in cmap.items()}
        out, local_rhs = [], []
        for op in rhs:
            name, args = op[0], op[1:]
            kinds = (("q", "c") if name == "measure" else ("c", "q") if name in ("if_x", "if_z")
                     else ("c", "c") if name == "copy" else ("q",) * len(args))
            mapped, loc_args = [], []
            for kind, a in zip(kinds, args):
                loc = qinv[a] if kind == "q" else cinv[a]
                table = gq if kind == "q" else gc
                if loc not in table:
                    return None
                mapped.append(table[loc])
                loc_args.append(loc)
            out.append((name, *mapped))
            local_rhs.append((name, *loc_args))
        return out, tuple(local_rhs)

    # ----- candidates -----
    def _sets(self, g, v):
        """Connected sets of 2..max_ops matchable nodes whose smallest key is v's.

        The sets come in an order that depends only on the circuit: each set is grown from
        its nodes in key order. (Iterating the frozenset itself follows the nodes' hashes,
        i.e. their memory addresses, and the search mode's results depend on the order of
        its moves, so they changed from run to run.)"""
        out, seen, near, first, most, wide = [], set(), {}, v.key, self.max_ops, self.max_qubits
        stack = [(frozenset((v,)), v.qubits, v.clbits)]
        while stack:
            S, qs, cs = stack.pop()
            if len(S) >= 2:
                out.append(S)
            if len(S) >= most:
                continue
            for u in sorted(S, key=_by_key):
                around = near.get(u)
                if around is None:
                    around = near[u] = [(nb, nb.qubits, nb.clbits) for nb in g.neighbors(u) if nb.op is not None and nb.key > first]
                for nb, q, c in around:
                    if nb in S:
                        continue
                    nq, nc = qs | q, cs | c
                    if len(nq) > wide or len(nc) > MAX_CLBITS:
                        continue
                    T = S | {nb}
                    if T in seen:
                        continue
                    seen.add(T)
                    stack.append((T, nq, nc))
        return out

    def _shorter_forms(self, ops):
        """What the table offers for a set, in its order in the circuit, that lowers the objective
        lexicographically: [(gain, new ops, the rule's right side if the set has angles, discarded bit,
        log entry)]. Most sets have nothing, and the same ones come back again and again."""
        hit = self._forms.get(ops)
        if hit is not None:
            return hit
        local, qmap, cmap = self._localize(ops)
        local, out = tuple(local), []
        turns = any(op[0] in ANGLE_ARGS for op in ops)
        wire = {"q": list(qmap), "c": list(cmap)}
        for local_rhs, lc, _ in self._options(local):
            new_ops, rule = self._on(local_rhs, wire), None
            if turns:
                new_ops, rule = instantiate(ops, new_ops), new_ops
            gain = self._gain(ops, new_ops)
            if gain > (0,) * len(gain):
                out.append((gain, new_ops, rule, None if lc is None else wire["c"][lc],
                            (symbolic(local) if turns else local, local_rhs, lc)))
        if len(self._forms) >= LOCAL_OPTIONS_MAX:
            self._forms.clear()
        self._forms[ops] = out
        return out

    def _best(self, g, v, allow_discard):
        """Best rewrite (largest gain) among the candidates rooted at v, or None. They are tried from the best
        down, because whether a set may be rewritten costs more to find out than what it would gain."""
        st, found = self.stats, []
        v.idle = True
        for S in self._sets(g, v):
            st["candidates"] = st.get("candidates", 0) + 1
            nodes = sorted(S, key=_by_key)
            shorter = self._shorter_forms(tuple([n.op for n in nodes]))
            if not shorter:
                continue
            v.idle = False
            if not all(f[3] is None for f in shorter):
                shorter = [f for f in shorter if f[3] is None or (allow_discard and not g.kept(f[3], nodes))]
            found += [((f[0], len(nodes), tuple([-n.key for n in nodes])), nodes, f) for f in shorter]
        found.sort(key=_by_rank, reverse=True)                # stable: among equals the first one found stays first
        around = {}
        for rank, nodes, (gain, new_ops, rule, dead, entry) in found:
            D = around.get(rank[2], False)
            if D is False:
                D = around[rank[2]] = g.descendants_in_span(nodes, nodes[-1].key, DFS_CAP)
                if D is None:
                    st["not_convex"] = st.get("not_convex", 0) + 1
            if D is None:
                continue
            if dead is not None:
                first = g.first_after(dead, D, nodes[-1].key)
                if not (first is not None and dead not in first.reads and first.op is not None
                        and first.op[0] == "measure" and first.op[2] == dead):
                    continue
            if rule is not None and not angles_equivalent(*entry):
                st["unproved"] = st.get("unproved", 0) + 1
                continue
            return rank, nodes, D, new_ops, entry, dead, rule
        return None

    # ----- driver -----
    def _push(self, heap, n):
        if n.alive and n.op is not None:
            heapq.heappush(heap, (n.key, n.uid, n))
            n.queued, n.idle = True, False

    def _apply(self, g, heap, found):
        _, nodes, D, new_ops, entry, dead_bit, rule = found
        self.records.append({"S": [g.position(n) for n in nodes],
                             "D": sorted(g.position(d) for d in D),
                             "rhs": [list(op) for op in new_ops], "discard": dead_bit})
        if rule is not None:
            self.records[-1]["rule"] = [list(op) for op in rule]
        seeds = set(D)
        for s in nodes:
            seeds.update(g.neighbors(s))
        seeds -= set(nodes)
        new = g.replace(nodes, D, [_item_from_op(op) for op in new_ops])
        seeds.update(new)
        # every candidate that is new because of this edit has its root within 3 wire-steps
        near, frontier = set(seeds), list(seeds)
        for _ in range(3):
            nxt = []
            for x in frontier:
                for y in g.neighbors(x):
                    if y not in near:
                        near.add(y)
                        nxt.append(y)
            frontier = nxt
        for x in near:
            self._push(heap, x)
        self.applied += 1
        self.log.append(entry)
        if self.check:
            g.check()

    def rewrite_items(self, items, allow_discard=True):
        g = _Graph(items)
        heap = []
        for n in g.order:
            self._push(heap, n)
        sweeps = 0
        while True:
            while heap:
                key, _, n = heapq.heappop(heap)
                if not n.alive or not n.queued:
                    continue                       # stale entry
                if n.key != key:                   # the node moved (or keys were renumbered)
                    heapq.heappush(heap, (n.key, n.uid, n))
                    continue
                n.queued = False
                found = self._best(g, n, allow_discard)
                if found is not None:
                    self._apply(g, heap, found)
            # full sweep: stop only when no node anywhere has a rewrite. An edit queues every node whose sets it
            # can change, so a node that had no set with a shorter form (idle) still has none
            sweeps += 1
            for n in list(g.order):
                if n.alive and n.op is not None and not n.queued and not n.idle:
                    found = self._best(g, n, allow_discard)
                    if found is not None:
                        self._apply(g, heap, found)
            if not heap:
                break
        self.stats["sweeps"] = self.stats.get("sweeps", 0) + sweeps
        if self.check:
            g.check()
        items[:] = [n.item() for n in g.order]
        return items

