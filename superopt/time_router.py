"""A router that places SWAPs by device time and rewrites two-qubit gates while it routes.

SABRE (Qiskit's router) counts SWAPs. It keeps the order in which commuting gates were written and
treats every SWAP as three new CZs. This router works on the device's clock instead, and uses three
exact identities while it chooses:

1. Commuting gates have no order. On a qubit, consecutive gates that are all diagonal there (a control,
   a phase, a CZ) or all functions of X there (a target, an X) can run in any order, and
   `cx a b; phase on b; cx a b` is one gate that is diagonal on both qubits. The router picks the order.
2. A SWAP right after a two-qubit gate on the same pair is cheap. A gate of 1 or 2 CZs and the SWAP
   together need one CZ more, a gate of 3 needs none (any two-qubit gate takes at most 3 CZs). Qiskit's
   two-qubit resynthesis, which runs later in level 3, does the merging; here it is only priced.
3. Gathering. When several CX share a target t (or, mirrored, a control),
       cx x t; cx y t  =  cx x y; cx y t; cx x y,
   so x's parity can travel through a neighbour y instead of x travelling to t. Applied again and
   again, a star of CX becomes a tree on the lattice: depth grows with the lattice distance, not with
   the number of CX.

`route` is one greedy pass, fast enough (about a millisecond for hundreds of gates) that `search` can
run hundreds: from three kinds of start layout with different weights, forwards and backwards, then a
local search that moves a qubit, or keeps the first part of a routing and decides the rest anew. Its
result is the routing with the shortest scheduled time. All choices come from `seed`; no clock is read.

Proof
-----
The router's compiled code is not trusted. `Routed.check` reads the routed circuit back, gate by gate,
in three steps that hold at any width:
* SWAPs are undone by tracking where each qubit is, and every two-qubit gate must be on a coupler.
* Each gathered pair `cx x y ... cx x y` is removed, innermost first, by moving the first CX through the
  gates between them: gates that commute with it stay, `cx y t` becomes `cx x t; cx y t` and `cx c x`
  becomes `cx c x; cx c y`; anything else on the two qubits is an error.
* What is left must be the input's gates in an order that only exchanges commuting ones: on every qubit
  and bit, the runs of gates of one type (diagonal, X, other) hold the same gates in the same sequence.
"""
import math

import numpy as np
from numba import njit
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.converters import circuit_to_dag
from qiskit.transpiler import Layout

from .deferred import Unsupported, _bits_of
from .qiskit_fixes import condition_clbits
from .search_rewrite import DURATION_PS, T_FF

SX = DURATION_PS["h"] / 1000                    # ns
FEED_FORWARD = T_FF / 1000
GATHER, UNDO = 100_000_000, 200_000_000         # codes of a gathering CX in the router's steps, and of its undoing
Z, X, OTHER = 0, 1, 2                           # how a gate acts on a wire: diagonal, function of X, neither
DIAGONAL = {"rz", "t", "tdg", "s", "sdg", "z", "p", "u1", "id"}
LIKE_X = {"x", "rx", "sx", "sxdg"}
# kinds of items
ONE, TWO, BARRIER, MEASURE, CONDITIONAL, RESET, COPY, JOINT = range(8)
RESTARTS, LOCAL = 30_000, 10                    # search effort: restarts per two-qubit gate, local steps per restart


# ---------- the circuit as items ----------

class Item:
    """One thing to schedule: an instruction, or a `cx; phases; cx` block. ops: positions in the
    circuit; wires: [(wire, type)], bits after the qubits; cz: CZs it needs; ns: its other time."""
    __slots__ = ("ops", "wires", "kind", "cz", "ns")

    def __init__(self, ops, wires, kind=ONE, cz=0, ns=0.0):
        self.ops, self.wires, self.kind, self.cz, self.ns = ops, wires, kind, cz, ns


def _cz_count(op):
    from qiskit.circuit.library import CXGate
    from qiskit.synthesis import TwoQubitBasisDecomposer
    try:
        return max(1, TwoQubitBasisDecomposer(CXGate()).num_basis_gates(op.to_matrix()))
    except Exception:                           # no matrix: assume the most
        return 3


def _types(circuit, inst, qubits, bits):
    """[(wire, type)] of an instruction, or None when the router does not know it."""
    op, name, n = inst.operation, inst.operation.name, circuit.num_qubits
    if name == "cx":
        return [(qubits[0], Z), (qubits[1], X)]
    if name == "cz":
        return [(q, Z) for q in qubits]
    if name in DIAGONAL:
        return [(qubits[0], Z)]
    if name in LIKE_X:
        return [(qubits[0], X)]
    if name == "if_else":
        inner = [i for b in op.blocks if b is not None for i in b.data]
        if len(qubits) > 2 or any(i.clbits for i in inner):
            return None
        reads = sorted(set(bits) | {circuit.find_bit(b).index for b in condition_clbits(op)})
        kind = Z if all(i.operation.name in DIAGONAL for i in inner) else OTHER
        return [(q, kind) for q in qubits] + [(n + b, Z) for b in reads]
    if name == "store":
        try:
            target, source = circuit.find_bit(op.lvalue.var).index, _bits_of(circuit, op.rvalue)
        except (Unsupported, AttributeError, KeyError):
            return None
        return [(n + target, OTHER)] + [(n + b, Z) for b in source if b != target]
    if name in ("barrier", "measure", "reset") or (len(qubits) <= 2 and not bits):
        return [(q, OTHER) for q in qubits] + [(n + b, OTHER) for b in bits]
    return None


def _phase_blocks(circuit, qubits):
    """{position of the first cx: positions of a block cx a b; phases on b; cx a b}, with only gates
    that are diagonal on a between the two CX on a."""
    data = circuit.data
    on = [[] for _ in range(circuit.num_qubits)]
    for i, qs in enumerate(qubits):
        for q in qs:
            on[q].append(i)
    place = [{i: k for k, i in enumerate(w)} for w in on]
    out, used = {}, set()
    for i, inst in enumerate(data):
        if inst.operation.name != "cx" or i in used:
            continue
        a, b = qubits[i]
        k, phases = place[b][i] + 1, []
        while k < len(on[b]) and data[on[b][k]].operation.name in DIAGONAL:
            phases.append(on[b][k])
            k += 1
        if not phases or k == len(on[b]):
            continue
        j = on[b][k]
        if data[j].operation.name != "cx" or qubits[j] != [a, b]:
            continue
        between = on[a][place[a][i] + 1:place[a][j]]
        if all(data[m].operation.name in DIAGONAL or data[m].operation.name == "cz"
               or (data[m].operation.name == "cx" and qubits[m][0] == a) for m in between):
            out[i] = [i, *phases, j]
            used.update(out[i])
    return out


def items_of(circuit):
    """The circuit as a list of Item, or None when it holds an instruction the router does not know."""
    from .kingston import TARGET
    qubits = [[circuit.find_bit(q).index for q in i.qubits] for i in circuit.data]
    blocks = _phase_blocks(circuit, qubits)
    inside = {m for b in blocks.values() for m in b[1:]}
    out = []
    for i, inst in enumerate(circuit.data):
        if i in inside:
            continue
        op, name, qs = inst.operation, inst.operation.name, qubits[i]
        if i in blocks:
            out.append(Item(blocks[i], [(qs[0], Z), (qs[1], Z)], TWO, 2))
            continue
        wires = _types(circuit, inst, qs, [circuit.find_bit(b).index for b in inst.clbits])
        if wires is None:
            return None
        item = Item([i], wires)
        if name == "barrier":
            item.kind = BARRIER
        elif name in ("measure", "reset"):
            item.kind = MEASURE if name == "measure" else RESET
            item.ns = float(np.median([p.duration for p in TARGET[name].values()])) * 1e9
        elif name == "store":
            item.kind, item.ns = COPY, FEED_FORWARD
        elif name == "if_else":
            names = [x.operation.name for b in op.blocks if b is not None for x in b.data]
            if len(qs) == 2:
                item.kind, item.cz = TWO, min(3, sum(x in ("cx", "cz") for x in names))
                if not item.cz:
                    return None
            else:
                item.kind, item.ns = CONDITIONAL, SX * sum(x not in DIAGONAL for x in names)
        elif len(qs) == 2:
            item.kind, item.cz = TWO, 1 if name in ("cx", "cz") else _cz_count(op)
        elif name not in DIAGONAL:
            item.ns = SX if name in LIKE_X or name in ("h", "y", "ry", "u2") else 2 * SX
        out.append(item)
    return out


class Problem:
    """A circuit prepared for `route`, forwards (`forward`) and with its items reversed (`backward`).
    `known` is False when the router does not support the circuit."""

    def __init__(self, circuit):
        self.circuit, self.items = circuit, items_of(circuit)
        self.known = self.items is not None
        self.most = 1 << 30                                # route's `most`
        if self.known:
            self.forward, self.backward = self._arrays(self.items), self._arrays(self.items[::-1])
            self.pairs = [{} for _ in range(circuit.num_qubits)]       # interaction graph, early gates count more
            for r, t in enumerate(self.items):
                if t.kind == TWO:
                    a, b = t.wires[0][0], t.wires[1][0]
                    for x, y in ((a, b), (b, a)):
                        self.pairs[x][y] = self.pairs[x].get(y, 0) + 1 / (1 + 3 * r / len(self.items))
            self.two = max(1, sum(t.kind == TWO for t in self.items))

    def _arrays(self, items):
        n, count = self.circuit.num_qubits, len(items)
        groups = [[] for _ in range(n + self.circuit.num_clbits)]      # per wire: runs of commuting items
        for i, t in enumerate(items):
            for w, kind in t.wires:
                if groups[w] and kind != OTHER and groups[w][-1][0] == kind:
                    groups[w][-1][1].append(i)
                else:
                    groups[w].append((kind, [i]))
        edges, total = set(), count
        for runs in groups:
            for (_, a), (_, b) in zip(runs, runs[1:]):
                if len(a) * len(b) <= len(a) + len(b):
                    edges.update((x, y) for x in a for y in b)
                else:                                                  # one joint instead of all pairs
                    edges.update((x, total) for x in a)
                    edges.update((total, y) for y in b)
                    total += 1
        after = [[] for _ in range(total)]
        waits = np.zeros(total, np.int64)
        for a, b in sorted(edges):
            after[a].append(b)
            waits[b] += 1
        qubits, types = np.full((total, 2), -1, np.int64), np.full((total, 2), OTHER, np.int64)
        ns, cz, kinds = np.zeros(total), np.zeros(total, np.int64), np.full(total, JOINT, np.int64)
        bits = [[] for _ in range(total)]
        for i, t in enumerate(items):
            if t.kind != BARRIER:
                for k, (w, kind) in enumerate([x for x in t.wires if x[0] < n]):
                    qubits[i, k], types[i, k] = w, kind
            ns[i], cz[i], kinds[i] = t.ns, t.cz, t.kind
            bits[i] = [w - n for w, _ in t.wires if w >= n]
        first, flat = _rows(after)
        first_bit, flat_bits = _rows(bits)
        return qubits, types, ns, cz, kinds, self._tails(groups, after, waits, ns, cz), waits, first, flat, first_bit, flat_bits

    @staticmethod
    def _tails(groups, after, waits, ns, cz):
        """Time from the start of each item to the end of the circuit with every pair of qubits coupled:
        the longest chain, and on each wire at least the work still to be done there."""
        cost = ns + np.array([0.0, 100.0, 232.0, 332.0])[cz]
        waits, stack, order = waits.copy(), [i for i in range(len(after)) if not waits[i]], []
        while stack:
            i = stack.pop()
            order.append(i)
            for s in after[i]:
                waits[s] -= 1
                if not waits[s]:
                    stack.append(s)
        runs = [[] for _ in after]
        for w, g in enumerate(groups):
            for k, (_, members) in enumerate(g):
                for i in members:
                    runs[i].append((w, k))
        rest = [[0.0] * (len(g) + 1) for g in groups]
        left = [[len(m) for _, m in g] for g in groups]
        tail = np.zeros(len(after))
        for i in reversed(order):
            tail[i] = cost[i] + max([tail[s] for s in after[i]] + [rest[w][k + 1] for w, k in runs[i]], default=0.0)
            for w, k in runs[i]:
                left[w][k] -= 1
                if not left[w][k]:
                    members = groups[w][k][1]
                    rest[w][k] = max(max(tail[j] for j in members), sum(cost[j] for j in members) + rest[w][k + 1])
        return tail


def _rows(lists):
    first = np.zeros(len(lists) + 1, np.int64)
    first[1:] = np.cumsum([len(x) for x in lists])
    return first, np.array([y for x in lists for y in x], np.int64)


class Device:
    """Couplers of a Target: CZ time (ns) and distance per pair, and each qubit's neighbours."""

    def __init__(self, target):
        n = self.size = target.num_qubits
        near = [set() for _ in range(n)]
        self.cz = np.zeros((n, n))
        for (a, b), p in target["cz"].items():
            self.cz[a, b] = self.cz[b, a] = round(p.duration * 1e9)
            near[a].add(b)
            near[b].add(a)
        self.distance = np.full((n, n), 10**6, np.int64)
        for s in range(n):
            self.distance[s, s], ring = 0, [s]
            while ring:
                new = []
                for x in ring:
                    for y in near[x]:
                        if self.distance[s, y] == 10**6:
                            self.distance[s, y] = self.distance[s, x] + 1
                            new.append(y)
                ring = new
        self.near = np.full((n, max(map(len, near))), -1, np.int64)
        for i in range(n):
            self.near[i, :len(near[i])] = sorted(near[i])


# ---------- one routing pass (compiled) ----------
# Per physical qubit: ready (when it is free), ends_h (its last pulse is the SX that ends a CX target, which
# cancels against the next one), last and held (the qubit of its last two-qubit gate, and that block's CZs).

@njit(cache=True)
def _gate(a, b, ta, tb, k, ready, ends_h, last, held, CZ):
    """A gate of k CZs on the coupled qubits a, b, of types ta, tb."""
    old = held[a] if last[a] == b and last[b] == a else 0
    if ta == Z and tb == Z and k == 2:
        tb = X                                   # cx; phases; cx
    for p, t in ((a, ta), (b, tb)):
        if t == X:
            ready[p] += -SX if ends_h[p] else SX
    new = min(3, old + k)
    more = new - old
    end = max(ready[a], ready[b]) + more * CZ[a, b]
    if more > 0:
        if ta == OTHER:
            end += more * SX
        if k == 2:
            end += 2 * SX if more == 2 else SX
    for p, t in ((a, ta), (b, tb)):
        ready[p] = end + SX if t == X else end
        ends_h[p] = t == X
    last[a], last[b], held[a], held[b] = b, a, new, new


@njit(cache=True)
def _swap_end(a, b, ready, ends_h, last, held, CZ):
    start = max(ready[a], ready[b])
    if last[a] == b and last[b] == a and held[a] > 0:
        return start if held[a] == 3 else start + CZ[a, b] + SX
    return start + 3 * CZ[a, b] + (2 * SX if ends_h[a] or ends_h[b] else 4 * SX)


@njit(cache=True)
def _swap(a, b, ready, ends_h, last, held, touched, at, who, CZ):
    old = held[a] if last[a] == b and last[b] == a else 0
    ready[a] = ready[b] = _swap_end(a, b, ready, ends_h, last, held, CZ)
    held[a] = held[b] = 3 if old == 0 else min(3, old + 1)
    ends_h[a] = ends_h[b] = False
    touched[a] = touched[b] = True
    last[a], last[b] = b, a
    va, vb = who[a], who[b]
    who[a], who[b] = vb, va
    if va >= 0:
        at[va] = b
    if vb >= 0:
        at[vb] = a


@njit(cache=True)
def _coming(front, nf, ext, size, seen, mark, queue, first, flat, kinds):
    """The next two-qubit items after the front, nearest first."""
    ne = head = end = 0
    for x in range(nf):
        queue[end] = front[x]
        end += 1
        seen[front[x]] = mark
    while head < end and ne < size:
        i = queue[head]
        head += 1
        for j in range(first[i], first[i + 1]):
            s = flat[j]
            if seen[s] != mark:
                seen[s] = mark
                queue[end] = s
                end += 1
                if kinds[s] == TWO and ne < size:
                    ext[ne] = s
                    ne += 1
    return ne


@njit(cache=True)
def _blocked(i, q, parent, lock, user):
    """Whether item i would use a qubit that holds another item's gathered parity. The CX that undoes a
    gathering may use the qubit it gives back to, but its other qubit must be as it was."""
    a, b = q[i, 0], q[i, 1]
    if parent[i] >= 0:
        a = b = a + b - parent[i]
    return (lock[a] > 0 and user[a] != i) or (lock[b] > 0 and user[b] != i)


@njit(cache=True)
def route(arrays, layout, n_bits, CZ, D, NEAR, plan, bound=np.inf, most=1 << 30):
    """_route without its last result."""
    t, steps, at, _ = _route(arrays, layout, n_bits, CZ, D, NEAR, plan, bound, most, np.zeros((1, 4)))
    return t, steps, at


@njit(cache=True)
def _route(arrays, layout, n_bits, CZ, D, NEAR, plan, bound, most, rises):
    """One routing pass from `layout`: (time in ns, steps, final layout, end); time is inf if it gave up, which
    it also does once `end` is over `bound`: the latest end expected on the way for the gates that waited for a SWAP.

    most: at most this many waiting gates, the most urgent ones, take part in choosing a SWAP.

    plan: rows (first step, seed, weights): the weights and random numbers from that step on.
    network (eager -2): the start layout is a line. Neighbours on it change places once they have no gate left
    with each other, also if they never had one, so every pair meets once per round, as in a QFT.
    steps: an item, -1 - (1000 a + b) for a SWAP of physical a and b, or GATHER + 1000 x + y for a
    gathering `cx x y` of program qubits, which UNDO + 1000 x + y undoes later."""
    q0, ty, ns, cz, kinds, tail, waits0, first, flat, first_bit, flat_bits = arrays
    row, expected, rises[0, 0] = 0, 0.0, 0
    w_next, w_time, w_urgent, noise, size, fade, gather, eager = plan[0, 2:]
    change = plan[1, 0] if len(plan) > 1 else np.inf
    np.random.seed(int(plan[0, 1]))
    q, ty, waits, at = q0.copy(), ty.copy(), waits0.copy(), layout.copy()
    N, n, P, degree = len(waits), len(layout), D.shape[0], NEAR.shape[1]
    who = np.full(P, -1, np.int64)
    for v in range(n):
        who[at[v]] = v
    ready, ends_h, touched = np.zeros(P), np.zeros(P, np.bool_), np.zeros(P, np.bool_)
    last, held = np.full(P, -1, np.int64), np.zeros(P, np.int64)
    bit_ready = np.zeros(max(1, n_bits))
    # gathering: parent[i] is the qubit whose parity took over item i's; lock[v] counts what v has gathered and
    # not given back; user[v] is the item that uses v's parity; child/sibling list what waits for an item
    lock, user = np.zeros(n, np.int64), np.full(n, -1, np.int64)
    parent, child, sibling = np.full(N, -1, np.int64), np.full(N, -1, np.int64), np.full(N, -1, np.int64)
    held_back, n_back = np.empty(N, np.int64), 0          # one-qubit items on a locked qubit
    late, n_late, closing = np.empty(N, np.int64), 0, False         # last measurements
    steps, k_steps = np.empty(60 * N + 1000, np.int64), 0
    stack, top = np.empty(N, np.int64), 0
    front, nf = np.empty(N, np.int64), 0
    ext, ne, stale = np.empty(64, np.int64), 0, True
    seen, mark, queue = np.zeros(N, np.int64), 0, np.empty(N, np.int64)
    since, last_swap, pa, pb = 0, -1, -1, -1
    edge = np.zeros((P, degree), np.int64)                # each coupler's number, from either end
    for a in range(P):
        for z in range(degree):
            b = NEAR[a, z]
            if b >= 0:
                lo, hi = min(a, b), max(a, b)
                for y in range(degree):
                    if NEAR[lo, y] == hi:
                        break
                edge[a, z] = lo * degree + y
    in_use, stamp = np.zeros(P * degree, np.int64), 1
    d_front, d_next = np.zeros(P * degree), np.zeros(P * degree)
    cand = np.empty((P * degree, 3), np.int64)
    key, shares = np.empty(N), np.empty(32, np.int64)
    plain, more = np.full((n, n), -1, np.int32), np.empty(N, np.int32)
    for i in range(N):
        if waits[i] == 0:
            stack[top] = i
            top += 1
    # swap network: slot k of the start line is the coupler line[k], line[k + 1]; pending[u, v] counts gates left on a pair
    network, way, idle = eager <= -2, 1, 0
    pending, left = np.zeros((n, n) if network else (0, 0), np.int64), np.zeros(n, np.int64)
    line = layout.copy()
    slot = np.full(P, -5, np.int64)
    if network:
        for v in range(n):
            slot[line[v]] = v
        for i in range(N):
            if kinds[i] == TWO:
                u, v = q[i, 0], q[i, 1]
                pending[u, v] += 1
                pending[v, u] += 1
                left[u] += 1
                left[v] += 1
    while True:
        if k_steps >= change:
            row += 1
            w_next, w_time, w_urgent, noise, size, fade, gather, eager = plan[row, 2:]
            np.random.seed(int(plan[row, 1]))
            change = plan[row + 1, 0] if row + 1 < len(plan) else np.inf
            stale, network = True, network and eager <= -2

        # 1. everything that needs no SWAP
        while True:
            if top > 0:
                top -= 1
                i = stack[top]
                if kinds[i] == TWO:
                    front[nf] = i
                    nf += 1
                    continue
                if kinds[i] == MEASURE and first[i] == first[i + 1] and not closing:
                    late[n_late] = i                      # the qubit may still have to move; before it is measured is better
                    n_late += 1
                    continue
            else:
                if gather > 0 and since < 8 and not network:
                    best, bx, bj, bs, bv, bg = -np.inf, -1, -1, 0, -1, -1
                    for y in range(nf - 1, -1, -1):       # the front's plain CX by their qubits: first in `plain`, the rest in `more`
                        j = front[y]
                        if parent[j] < 0 and cz[j] == 1 and ty[j, 0] == Z and ty[j, 1] == X:
                            more[y] = plain[q[j, 0], q[j, 1]]
                            plain[q[j, 0], q[j, 1]] = y
                    for x in range(nf):
                        i = front[x]
                        if parent[i] >= 0 or cz[i] != 1 or ty[i, 0] != Z or ty[i, 1] != X:
                            continue
                        for side in range(2):             # 0: shared target, 1: shared control
                            v, t = q[i, side], q[i, 1 - side]
                            # t unlocked: then a lock only ever waits for later locks, so there is no cycle
                            if (lock[v] > 0 and user[v] != i) or lock[t] > 0:
                                continue
                            far = D[at[v], at[t]]
                            if far < 2:
                                continue
                            for z in range(degree):
                                p = NEAR[at[v], z]
                                if p < 0 or D[p, at[t]] >= far or who[p] < 0:
                                    continue
                                g = who[p]
                                y = plain[g, t] if side == 0 else plain[t, g]
                                while y >= 0:
                                    j = front[y]
                                    y = more[y]
                                    if lock[g] == 0 or user[g] == j:
                                        score = far - 2e-4 * gather * max(ready[at[v]], ready[p]) + noise * np.random.random()
                                        if score > best:
                                            best, bx, bj, bs, bv, bg = score, x, j, side, v, g
                    for x in range(nf):
                        j = front[x]
                        if parent[j] < 0:
                            plain[q[j, 0], q[j, 1]] = -1
                    if bx >= 0:
                        i = front[bx]
                        nf -= 1
                        front[bx] = front[nf]
                        q[i, bs], q[i, 1 - bs] = bv, bg   # item i is now the CX that undoes the gathering
                        parent[i] = bg
                        lock[bg] += 1
                        user[bg] = bj
                        sibling[i] = child[bj]
                        child[bj] = i
                        a, b = at[q[i, 0]], at[q[i, 1]]
                        _gate(a, b, Z, X, 1, ready, ends_h, last, held, CZ)
                        touched[a] = touched[b] = True
                        steps[k_steps] = GATHER + 1000 * q[i, 0] + q[i, 1]
                        k_steps += 1
                        stale, last_swap = True, -1
                        continue
                if k_steps > 20 * N:                      # mostly SWAPs without a gate: not a circuit for this
                    network = False
                if network:                               # SWAP two neighbours on the line that still have to pass and have no gate left
                    best, bx = np.inf, -1
                    for turn in range(2):
                        passed = True
                        for k in range(n - 1):
                            a, b = line[k], line[k + 1]
                            u, v = who[a], who[b]
                            if D[a, b] != 1 or u < 0 or v < 0 or (v - u) * way < 0:
                                continue
                            passed = False
                            if pending[u, v] == 0 and left[u] + left[v] > 0:
                                start = max(ready[a], ready[b])
                                if start < best:
                                    best, bx = start, k
                        if not passed or idle > n * n:
                            break
                        way = -way                        # all have passed: the next round goes the other way
                    pa = -1
                    first_gate = np.inf
                    for x in range(nf):
                        a, b = at[q[front[x], 0]], at[q[front[x], 1]]
                        if D[a, b] == 1:
                            first_gate = min(first_gate, max(ready[a], ready[b]))
                    if bx >= 0 and best <= first_gate and idle <= n * n:
                        a, b = line[bx], line[bx + 1]
                        _swap(a, b, ready, ends_h, last, held, touched, at, who, CZ)
                        steps[k_steps] = -1 - (1000 * a + b)
                        k_steps += 1
                        idle += 1
                        stale = True
                        continue
                if pa >= 0:                               # a SWAP right after the gate on this pair is cheap: take it if it helps
                    a, b = pa, pb
                    pa = -1
                    if nf > 0 and held[a] > 0 and last[a] == b and last[b] == a:
                        if stale:
                            mark += 1
                            ne = _coming(front, nf, ext, int(size), seen, mark, queue, first, flat, kinds)
                            stale = False
                        latest = 0.0
                        for x in range(nf):
                            i = front[x]
                            latest = max(latest, tail[i] + max(ready[at[q[i, 0]]], ready[at[q[i, 1]]]))
                        now = later = weight = 0.0
                        for x in range(nf + ne):
                            i = front[x] if x < nf else ext[x - nf]
                            u, v = at[q[i, 0]], at[q[i, 1]]
                            uu = b if u == a else a if u == b else u
                            vv = b if v == a else a if v == b else v
                            if x < nf:
                                w = math.exp(max(-20.0, w_urgent * (tail[i] + max(ready[u], ready[v]) - latest) / 400))
                                weight += w
                                now += w * (D[uu, vv] - D[u, v])
                            else:
                                later += (1 - fade * (x - nf) / ne) * (D[uu, vv] - D[u, v])
                        gain = now / weight * min(nf, 4) + w_next * later / max(1, ne) * min(ne, 20) / 4
                        cost = _swap_end(a, b, ready, ends_h, last, held, CZ) - max(ready[a], ready[b])
                        if eager < 0 or gain < -eager * cost / 300 - 1e-9:
                            _swap(a, b, ready, ends_h, last, held, touched, at, who, CZ)
                            steps[k_steps] = -1 - (1000 * a + b)
                            k_steps += 1
                            continue
                best, bx = np.inf, -1                     # the coupled gate that can start first
                for x in range(nf):
                    i = front[x]
                    a, b = at[q[i, 0]], at[q[i, 1]]
                    if D[a, b] == 1 and not _blocked(i, q, parent, lock, user):
                        start = max(ready[a], ready[b]) - 1e-3 * tail[i] * w_urgent
                        if start < best:
                            best, bx = start, x
                if bx < 0:
                    break
                i = front[bx]
                nf -= 1
                front[bx] = front[nf]
                since, last_swap, idle = 0, -1, 0
            kind, stale = kinds[i], True
            if kind in (ONE, MEASURE, CONDITIONAL, RESET) and lock[q[i, 0]] > 0:
                held_back[n_back] = i
                n_back += 1
                continue
            bits = flat_bits[first_bit[i]:first_bit[i + 1]]
            if kind == TWO:
                a, b = at[q[i, 0]], at[q[i, 1]]
                if len(bits) > 0:                         # conditional
                    for p in (a, b):
                        last[p], ends_h[p] = -1, False
                        for c in bits:
                            ready[p] = max(ready[p], bit_ready[c] + FEED_FORWARD)
                _gate(a, b, ty[i, 0], ty[i, 1], cz[i], ready, ends_h, last, held, CZ)
                touched[a] = touched[b] = True
                if network and parent[i] < 0:
                    u, v = q[i, 0], q[i, 1]
                    pending[u, v] -= 1
                    pending[v, u] -= 1
                    left[u] -= 1
                    left[v] -= 1
                if eager != 0:
                    pa, pb = a, b
            elif kind == COPY:
                start = 0.0
                for c in bits:
                    start = max(start, bit_ready[c])
                bit_ready[bits[0]] = start + ns[i]
            elif kind != BARRIER and kind != JOINT:
                p = at[q[i, 0]]
                if kind == ONE:
                    if ns[i] == 0:
                        ends_h[p] = False
                    elif ends_h[p] and ty[i, 0] == OTHER:
                        ready[p] += ns[i] - 2 * SX
                        ends_h[p] = False
                    else:
                        ready[p] += ns[i]
                        ends_h[p] = ty[i, 0] == OTHER
                else:
                    start = ready[p]
                    if kind == MEASURE:
                        ready[p] = bit_ready[bits[0]] = max(start, bit_ready[bits[0]]) + ns[i]
                    elif kind == CONDITIONAL:
                        for c in bits:
                            start = max(start, bit_ready[c] + FEED_FORWARD)
                        ready[p] = start + ns[i]
                    elif touched[p]:                      # a reset of an unused qubit is removed later
                        ready[p] = start + ns[i]
                    last[p], ends_h[p] = -1, False
                touched[p] = True
            if parent[i] >= 0:
                steps[k_steps] = UNDO + 1000 * q[i, 0] + q[i, 1]
                k_steps += 1
                v = parent[i]
                lock[v] -= 1
                if lock[v] == 0:
                    user[v] = -1
                    while n_back > 0:
                        n_back -= 1
                        stack[top] = held_back[n_back]
                        top += 1
            elif kind != JOINT:
                steps[k_steps] = i
                k_steps += 1
            j = child[i]
            while j >= 0:                                 # what item i's qubit gathered can be given back
                front[nf] = j
                nf += 1
                j = sibling[j]
            for j in range(first[i], first[i + 1]):
                s = flat[j]
                waits[s] -= 1
                if waits[s] == 0:
                    stack[top] = s
                    top += 1

        if nf == 0:
            if n_late == 0:
                break
            closing = True
            while n_late > 0:
                n_late -= 1
                stack[top] = late[n_late]
                top += 1
            continue
        if k_steps > len(steps) - 2 * P:
            return np.inf, steps[:0], at, expected

        # 2. a SWAP
        if stale:
            mark += 1
            ne = _coming(front, nf, ext, int(size), seen, mark, queue, first, flat, kinds)
            stale = False
        latest, earliest, last_gate = 0.0, np.inf, 0
        for x in range(nf):
            i = front[x]
            start = max(ready[at[q[i, 0]]], ready[at[q[i, 1]]])
            earliest = min(earliest, start)
            if tail[i] + start > latest:
                latest, last_gate = tail[i] + start, i
        if latest > expected + 1e-6:
            if expected > 0 and rises[0, 0] < len(rises) - 1:
                rises[0, 0] += 1
                e = int(rises[0, 0])
                rises[e, 0], rises[e, 1], rises[e, 2], rises[e, 3] = k_steps, latest - expected, q[last_gate, 0], q[last_gate, 1]
            expected = latest
        if latest > bound:
            return np.inf, steps[:k_steps], at, expected
        if since > 8 + nf:                                # no progress: bring the most urgent gate's qubits together
            best, i = -1.0, front[0]
            for x in range(nf):
                if tail[front[x]] > best and not _blocked(front[x], q, parent, lock, user):
                    best, i = tail[front[x]], front[x]
            a, b = at[q[i, 0]], at[q[i, 1]]
            while D[a, b] > 1:
                for z in range(degree):
                    p = NEAR[a, z]
                    if p >= 0 and D[p, b] == D[a, b] - 1:
                        break
                _swap(a, p, ready, ends_h, last, held, touched, at, who, CZ)
                steps[k_steps] = -1 - (1000 * a + p)
                k_steps += 1
                a = p
            since = 0
            continue
        network = False                                   # the line does not fit this circuit: go on without it
        hot = nf                                          # the gates that choose the SWAP: with `most`, the most urgent ones
        if nf > most:
            earliest_end = np.inf
            for x in range(nf):
                i = front[x]
                key[x] = tail[i] + max(ready[at[q[i, 0]]], ready[at[q[i, 1]]])
                earliest_end = min(earliest_end, key[x])
            shares[:] = 0
            scale = (len(shares) - 1e-6) / (latest - earliest_end + 1e-9)
            for x in range(nf):
                shares[int((latest - key[x]) * scale)] += 1
            level = total = 0
            while total + shares[level] < most:
                total += shares[level]
                level += 1
            hot = 0
            for x in range(nf):
                if hot < most and int((latest - key[x]) * scale) <= level:
                    front[x], front[hot] = front[hot], front[x]
                    key[x], key[hot] = key[hot], key[x]
                    hot += 1
        nc = 0                                            # candidates: the couplers of the front's qubits
        for x in range(hot):
            for end in range(2):
                a = at[q[front[x], end]]
                for z in range(degree):
                    b = NEAR[a, z]
                    if b < 0:
                        continue
                    e = edge[a, z]
                    if in_use[e] != stamp:
                        in_use[e] = stamp
                        d_front[e] = d_next[e] = 0.0
                        cand[nc, 0], cand[nc, 1], cand[nc, 2] = min(a, b), max(a, b), e
                        nc += 1
        weight = 0.0
        for x in range(hot + ne):                         # how each candidate changes the distances
            i = front[x] if x < hot else ext[x - hot]
            u, v = at[q[i, 0]], at[q[i, 1]]
            if x < hot:
                w = math.exp(max(-20.0, w_urgent * (tail[i] + max(ready[u], ready[v]) - latest) / 400))
                if _blocked(i, q, parent, lock, user):
                    w *= 0.2
                weight += w
            else:
                w = 1 - fade * (x - hot) / ne
            far = D[u, v]
            for a, other in ((u, v), (v, u)):
                for z in range(degree):
                    b = NEAR[a, z]
                    if b < 0 or b == other:
                        continue
                    e = edge[a, z]
                    if x < hot:
                        d_front[e] += w * (D[other, b] - far)
                    elif in_use[e] == stamp:
                        d_next[e] += w * (D[other, b] - far)
        stamp += 1
        best, a, b = np.inf, -1, -1
        for x in range(nc):
            lo, hi, e = cand[x]
            if 1000 * lo + hi == last_swap:
                continue
            end = _swap_end(lo, hi, ready, ends_h, last, held, CZ)
            score = (d_front[e] / weight * min(nf, 4) + w_next * d_next[e] / max(1, ne) * min(ne, 20) / 4
                     + w_time * (end - earliest) / 300 + noise * np.random.random())
            if d_front[e] > -1e-9:
                score += 1000                             # only if nothing brings a waiting gate closer
            if score < best:
                best, a, b = score, lo, hi
        since += 1
        if a < 0:
            last_swap = -1
            continue
        _swap(a, b, ready, ends_h, last, held, touched, at, who, CZ)
        steps[k_steps] = -1 - (1000 * a + b)
        k_steps += 1
        last_swap = 1000 * a + b
    return max(ready.max(), bit_ready.max()), steps[:k_steps], at, expected


# ---------- start layouts and search ----------

def _patch(problem, device, rng):
    """A compact patch of the lattice, in random order."""
    d = device.distance[rng.integers(device.size)] + 1.5 * rng.random(device.size)
    return rng.permutation(np.argsort(d, kind="stable")[:problem.circuit.num_qubits]).astype(np.int64)


def _grown(problem, device, rng):
    """Qubits placed one after the other, each near the partners placed before it."""
    n, pairs = problem.circuit.num_qubits, problem.pairs
    out, free, pull = np.full(n, -1, np.int64), np.ones(device.size, bool), np.zeros(n)
    centre = int(np.argmin(device.distance.sum(1) + 400 * rng.random(device.size)))
    noise = rng.choice([0.05, 0.3, 1.0])
    left = list(range(n))
    while left:
        gain = pull[left] * (1 + noise * rng.random(len(left)))
        if gain.max() <= 0:
            gain = np.array([sum(pairs[v].values()) * rng.random() + 1e-9 * rng.random() for v in left])
        v = left.pop(int(np.argmax(gain)))
        cost, total = np.zeros(device.size), 1e-9
        for u, w in pairs[v].items():
            if out[u] >= 0:
                cost, total = cost + w * device.distance[out[u]], total + w
            pull[u] += w
        cost = cost / total + 0.05 * device.distance[centre] + noise * rng.random(device.size)
        cost[~free] = np.inf
        out[v] = np.argmin(cost)
        free[out[v]] = False
    return out


@njit(cache=True)
def _path(near, n, seed, moves=300_000):
    """A long path of the lattice, n qubits if one that long is found: grow it at one end; at a dead
    end turn it around, reverse the part after a neighbour of the end, or shorten it."""
    np.random.seed(seed)
    P, L = len(near), 1
    path, at, choice = np.empty(P, np.int64), np.full(P, -1, np.int64), np.empty(P, np.int64)
    path[0] = np.random.randint(P)
    at[path[0]] = 0
    best = path[:1].copy()
    for _ in range(moves):
        if len(best) >= n:
            break
        found = 0
        for p in near[path[L - 1]]:
            if p >= 0 and at[p] < 0:
                choice[found] = p
                found += 1
        if found > 0:
            p = choice[np.random.randint(found)]
            path[L], at[p] = p, L
            L += 1
            if L > len(best):
                best = path[:L].copy()
            continue
        u, i, j = np.random.random(), 0, L - 1
        if u > 0.97:
            for _ in range(min(L - 1, np.random.randint(1, 25))):
                L -= 1
                at[path[L]] = -1
            continue
        if u > 0.45:
            for p in near[path[L - 1]]:
                if p >= 0 and (L < 2 or p != path[L - 2]):
                    choice[found] = p
                    found += 1
            if found == 0:
                continue
            i = at[choice[np.random.randint(found)]] + 1
        while i < j:
            path[i], path[j] = path[j], path[i]
            at[path[i]], at[path[j]] = i, j
            i, j = i + 1, j - 1
    return best


def _couplers(device, path):
    """Twice the number of couplers between the qubits of `path`."""
    return int((device.distance[np.ix_(path, path)] == 1).sum())


def _line(problem, device, rng, by_index=False):
    """Qubits along a path of the lattice, by index or by the interaction graph's Fiedler vector."""
    n = problem.circuit.num_qubits
    order = np.arange(n)
    if n > 2 and not by_index and rng.random() < 0.5:
        w = np.zeros((n, n))
        for a in range(n):
            for b, x in problem.pairs[a].items():
                w[a, b] = x
        vectors = np.linalg.eigh(np.diag(w.sum(1)) - w)[1]
        k = next((k for k in range(1, n) if np.ptp(vectors[:, k]) > 1e-6), 1)
        order = np.argsort(vectors[:, k].round(9), kind="stable")
    longest = [int(p) for p in _path(device.near, n, int(rng.integers(1 << 30)))]
    if by_index:                                          # rather a path that does not touch itself
        for _ in range(30 if len(longest) == n else 0):
            path = [int(p) for p in _path(device.near, n, int(rng.integers(1 << 30)))]
            if (len(path), -_couplers(device, path)) > (len(longest), -_couplers(device, longest)):
                longest = path
    while len(longest) < n:                               # no path that long: put a qubit beside the path into the order
        used = set(longest)
        spurs = [(k, int(p)) for k, v in enumerate(longest) for p in device.near[v] if p >= 0 and int(p) not in used]
        k, p = spurs[int(rng.integers(len(spurs)))]
        longest.insert(k + 1, p)
    out = np.empty(n, np.int64)
    out[order] = longest
    return out


def _weights(rng):
    """Random weights for route: look-ahead, time, urgency, noise, look-ahead size, its fading, gathering,
    eager SWAPs (how readily a gate is followed by a SWAP on its pair; -1: always;
    -2: a swap network, route's `network`)."""
    between = lambda a, b: math.exp(rng.uniform(math.log(a), math.log(b)))                      # noqa: E731
    return np.array([between(0.1, 2), between(0.3, 6), between(0.05, 2), between(0.01, 0.3), rng.choice([5, 10, 20, 40]),
                     rng.choice([0.0, 0.5, 1.0]), 0.0 if rng.random() < 0.4 else between(0.3, 3),
                     0.0 if rng.random() < 0.4 else between(0.2, 3)])


def _row(rng, weights, step=0):
    return np.concatenate([[step, int(rng.integers(1 << 30))], weights])[None]


def search(problem, device, seed, effort=1.0, keep=3, pool_size=8):
    """The `keep` fastest routings found, as [(time in ns, number of steps, layout, plan)]."""
    rng, n = np.random.default_rng(seed), problem.circuit.num_qubits
    rest = (problem.circuit.num_clbits, device.cz, device.distance, device.near)
    restarts = int(np.clip(effort * RESTARTS / problem.two, 9, 250))
    local = int(np.clip(effort * LOCAL * RESTARTS / problem.two, 60, 3000))
    found = []

    def forward(layout, plan):
        t, steps, end = route(problem.forward, layout, *rest, plan)
        if t < np.inf:
            entry = (t, len(steps), layout, plan)
            if not any(entry[:2] == f[:2] for f in found) and (len(found) < pool_size or entry[:2] < found[-1][:2]):
                found.append(entry)
                found.sort(key=lambda f: f[:2])
                del found[pool_size:]
        return t, end

    for r in range(restarts):
        weights = _weights(rng)
        if r % 3 == 1 and rng.random() < 0.4:             # along a line, a SWAP after every gate: how a QFT is best routed
            layout, weights[-1] = _line(problem, device, rng, True), -1 - (rng.random() < 0.5)
        else:
            layout = (_grown, _line, _patch)[r % 3](problem, device, rng)
        for k in range(3):
            plan = _row(rng, weights)
            t, end = forward(layout, plan)
            if t == np.inf or k == 2:
                break
            t, _, layout = route(problem.backward, end, *rest, plan)
            if t == np.inf:
                break
    for _ in range(local if found else 0):
        _, count, layout, plan = found[int(rng.integers(len(found))) if rng.random() < 0.5 else 0]
        u = rng.random()
        if u < 0.35:                                      # move one or two qubits
            layout = layout.copy()
            for _ in range(1 + (rng.random() < 0.4)):
                v = int(rng.integers(n))
                near = device.near[layout[v]]
                to = rng.choice(near[near >= 0])
                other = np.nonzero(layout == to)[0]
                layout[other] = layout[v]
                layout[v] = to
        elif u < 0.5:                                     # other weights or random numbers
            plan = _row(rng, plan[0, 2:] if rng.random() < 0.5 else _weights(rng))
        elif u < 0.6:                                     # backwards and forwards again
            t, _, end = route(problem.forward, layout, *rest, plan)
            t, _, layout = route(problem.backward, end, *rest, _row(rng, plan[0, 2:]))
            if t == np.inf:
                continue
        else:                                             # keep the first steps, decide the rest anew
            step = int(rng.integers(1, max(2, count)))
            plan = plan[plan[:, 0] < step]
            plan = np.concatenate([plan, _row(rng, plan[-1, 2:] if rng.random() < 0.5 else _weights(rng), step)])
        forward(layout, plan)
    return found[:keep]


# ---------- the routed circuit ----------

class Routed:
    """A routing as a circuit on the device's qubits (`circuit`, SWAPs as swap gates), with the
    record `check` needs: per instruction its item (or None) and, for a gathering CX, a number that
    its two occurrences share."""

    def __init__(self, problem, device, found):
        self.problem, self.device = problem, device
        self.time, _, self.layout, plan = found
        source = problem.circuit
        t, steps, _ = route(problem.forward, self.layout, source.num_clbits, device.cz, device.distance, device.near, plan, np.inf, problem.most)
        assert t == self.time
        out = QuantumCircuit(device.size, global_phase=source.global_phase)
        out.add_bits(source.clbits)
        for reg in source.cregs:
            out.add_register(reg)
        at = [int(p) for p in self.layout]
        who = {p: v for v, p in enumerate(at)}
        self.record, open_, count = [], {}, 0
        for s in map(int, steps):
            if s >= GATHER:
                pair = divmod(s % GATHER, 1000)
                if s >= UNDO:
                    number = open_[pair].pop()
                else:
                    number = count
                    open_.setdefault(pair, []).append(count)
                    count += 1
                out.cx(at[pair[0]], at[pair[1]])
                self.record.append(("gather", number))
            elif s < 0:
                a, b = divmod(-1 - s, 1000)
                out.swap(a, b)
                self.record.append(("swap", None))
                va, vb = who.pop(a, None), who.pop(b, None)
                if va is not None:
                    at[va], who[b] = b, va
                if vb is not None:
                    at[vb], who[a] = a, vb
            else:
                for i in problem.items[s].ops:
                    g = source.data[i]
                    out.append(g.operation, [at[source.find_bit(q).index] for q in g.qubits], g.clbits)
                    self.record.append(("item", s))
        self.circuit = out

    def check(self):
        """Prove that `circuit` is the input on the qubits `layout` gives (module docstring). Raises
        AssertionError if not; returns True."""
        source, out = self.problem.circuit, self.circuit
        assert len(set(map(int, self.layout))) == source.num_qubits == len(self.layout), "layout"
        assert len(self.record) == len(out.data), "record"
        who = {int(p): v for v, p in enumerate(self.layout)}
        seen, i = [], 0                                   # [(label, wires)] on program qubits
        while i < len(out.data):
            inst, (what, number) = out.data[i], self.record[i]
            ps = [out.find_bit(q).index for q in inst.qubits]
            if what == "swap":
                assert inst.operation.name == "swap" and self.device.distance[ps[0], ps[1]] == 1, "swap"
                a, b = who.pop(ps[0], None), who.pop(ps[1], None)
                who.update({p: v for p, v in ((ps[1], a), (ps[0], b)) if v is not None})
                i += 1
                continue
            if what == "gather":
                assert inst.operation.name == "cx" and self.device.distance[ps[0], ps[1]] == 1, "gathering"
                seen.append((("gather", number), [(who[ps[0]], Z), (who[ps[1]], X)]))
                i += 1
                continue
            item = self.problem.items[number]
            for k, j in enumerate(item.ops):              # an item's instructions stay together, unchanged
                g, h = source.data[j], out.data[i + k]
                assert self.record[i + k] == ("item", number) and h.operation == g.operation and h.clbits == g.clbits, "item"
                ps = [out.find_bit(q).index for q in h.qubits]
                assert [who[p] for p in ps] == [source.find_bit(q).index for q in g.qubits], "qubits"
                assert h.operation.name == "barrier" or len(ps) < 2 or (len(ps) == 2 and self.device.distance[ps[0], ps[1]] == 1), "coupler"
            seen.append(self._label(number))
            i += len(item.ops)
        self._check_items()
        want = [self._label(i) for i in range(len(self.problem.items))]
        assert _runs(_ungather(seen)) == _runs(want), "order"
        return True

    def _label(self, number):
        """(label, wires) of an item; plain CX on the same qubits are interchangeable."""
        item = self.problem.items[number]
        if len(item.ops) == 1 and self.problem.circuit.data[item.ops[0]].operation.name == "cx":
            return "cx", item.wires
        return number, item.wires

    def _check_items(self):
        """The items are the input's instructions, each once, with the wires _types gives; and a block's
        two CX and phases can be brought together (_phase_blocks' condition, tested again here)."""
        c, where = self.problem.circuit, {}
        for number, item in enumerate(self.problem.items):
            for i in item.ops:
                assert i not in where, "item twice"
                where[i] = number
            if len(item.ops) == 1:
                g = c.data[item.ops[0]]
                assert item.wires == _types(c, g, [c.find_bit(q).index for q in g.qubits], [c.find_bit(b).index for b in g.clbits]), "types"
                continue
            gates = [(c.data[i].operation.name, [c.find_bit(q).index for q in c.data[i].qubits]) for i in item.ops]
            a, b = gates[0][1]
            assert gates[0] == gates[-1] == ("cx", [a, b]) and item.wires == [(a, Z), (b, Z)], "block"
            assert all(name in DIAGONAL and qs == [b] for name, qs in gates[1:-1]), "block"
            for i in range(item.ops[0] + 1, item.ops[-1]):
                qs = [c.find_bit(q).index for q in c.data[i].qubits]
                if i not in item.ops and (a in qs or b in qs):
                    assert b not in qs and dict(_types(c, c.data[i], qs, [c.find_bit(x).index for x in c.data[i].clbits]))[a] == Z, "block"
        assert len(where) == len(c.data), "missing item"

    def mapping(self, target):
        """This routing as mapping_search.Mapping, in the form Qiskit's SabreLayout leaves."""
        from .mapping_search import Mapping
        source, size = self.problem.circuit, self.device.size
        now = list(range(size))                           # what started on physical p is now on now[...]
        for inst in self.circuit.data:
            if inst.operation.name == "swap":
                a, b = (self.circuit.find_bit(q).index for q in inst.qubits)
                now[a], now[b] = now[b], now[a]
        name = "ancilla"
        while any(r.name == name for r in source.qregs):
            name += "0"
        spare = QuantumRegister(size - source.num_qubits, name)
        virtual, used = list(source.qubits) + list(spare), set(map(int, self.layout))
        layout = Layout(dict(zip(virtual, [int(p) for p in self.layout] + [p for p in range(size) if p not in used])))
        for reg in [*source.qregs, *([spare] if len(spare) else [])]:
            layout.add_register(reg)
        dag = circuit_to_dag(self.circuit)
        final = Layout({dag.qubits[now[p]]: p for p in range(size)})
        return Mapping(self.time * 1000, sum(w == "swap" for w, _ in self.record), dag, {
            "layout": layout, "original_qubit_indices": {q: i for i, q in enumerate(virtual)},
            "num_input_qubits": source.num_qubits, "final_layout": final})


def _ungather(seen):
    """Remove every pair of gathering CX (Routed.check), each when its second CX comes."""
    out, start = [], {}                                   # start: where each open pair's first CX is in out
    for label, wires in seen:
        if not isinstance(label, tuple) or label not in start:
            if isinstance(label, tuple):
                start[label] = len(out)
            out.append((label, wires))
            continue
        i = start.pop(label)
        (x, _), (y, _) = wires
        assert out[i][1] == wires, "gathering"
        middle, out = out[i + 1:], out[:i]
        for what, on in middle:
            kinds = dict(on)
            if kinds.get(x, Z) == Z and kinds.get(y, X) == X:      # commutes with cx x y
                if isinstance(what, tuple):
                    start[what] = len(out)
                out.append((what, on))
            elif what == "cx" and on[0][0] == y and x not in kinds:
                out += [("cx", [(x, Z), on[1]]), (what, on)]
            elif what == "cx" and on[1][0] == x and y not in kinds:
                out += [(what, on), ("cx", [on[0], (y, X)])]
            else:
                raise AssertionError("gate on a gathered qubit")
    assert not start, "gathering not undone"
    return out


def _runs(seen):
    """Per wire, the runs of items of one type (a type OTHER item is a run of its own), as multisets."""
    out = {}
    for label, wires in seen:
        name = (label, tuple(w for w, _ in wires)) if label == "cx" else label
        for w, kind in wires:
            runs = out.setdefault(w, [])
            if not runs or kind == OTHER or runs[-1][0] != kind:
                runs.append((kind, {}))
            runs[-1][1][name] = runs[-1][1].get(name, 0) + 1
    return out
