"""The time router's search (time_router.py) as compiled loops with a work budget.

The method is time_router.search's: start layouts of several kinds, routed forwards and backwards with random weights, then a local
search on the best routings found. What differs is where the work goes:

* The loops are compiled and Python's lock is released, so a search runs on several cores (`together`).
* A pass stops as soon as the gates that wait for a SWAP are expected to end after the worst routing worth keeping (`_route`'s
  bound). That expectation can be too late, so it is scaled by the largest ratio to the real end seen so far (`over`).
* The first starts use settings that did well together on the design circuits (FIRST); later ones stay near what did best on this circuit.
* The local search changes a routing mostly where the expected end of the circuit rose (`_rise`), not just anywhere. It walks from
  several routings at once, accepts slightly longer ones, and gives up the worse half of the walks from time to time.
* Work is counted, not time (`_work`), and a search can be continued, so a caller can try several circuits a little and go on
  with the best ones only (smart_search.py).

A seed gives the same routing on every run, whatever the number of cores. The compiled code is not trusted: time_router.Routed.check
proves the routing that is used, as before.
"""
import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from numba import njit

from .time_router import _path, _route

POOL, ROWS, PATHS = 8, 24, 6                    # routings kept; parts of one plan; paths of the lattice per length
FOCUS, BACK, RISES = 0.8, 5.0, 200               # how often, and how closely, a change aims at a place that made the routing longer
MOST = 32                                       # waiting gates that take part in choosing a SWAP (route)
LANES, CHAINS, BEHIND = 4, 6, 0.03              # independent lanes; walks per lane; how far behind the best a lane may stay
GROWN, LINE, PATCH, EVERY, NETWORK = range(5)       # kinds of start
# the first starts: kind and weights (time_router._weights). The two swap patterns come second and fourth with random weights; the others are
# the 8 settings that together did best on the design circuits (experiments/v2/README.md, Section 16.14)
FIRST = np.array([
    [GROWN, 0.822, 1.22, 0.713, 0.131, 20, 1.0, 0.988, 0.0],
    [NETWORK, 0, 0, 0, 0, 0, 0, 0, 0],
    [LINE, 0.171, 3.938, 0.323, 0.157, 20, 0.5, 0.0, 0.364],
    [EVERY, 0, 0, 0, 0, 0, 0, 0, 0],
    [LINE, 0.987, 0.833, 0.19, 0.189, 20, 1.0, 2.101, 1.893],
    [GROWN, 0.43, 1.479, 0.057, 0.173, 10, 0.0, 1.46, 0.0],
    [GROWN, 1.129, 0.919, 0.07, 0.013, 20, 0.5, 0.0, 0.0],
    [LINE, 0.393, 3.73, 0.277, 0.049, 5, 0.0, 0.0, 1.925],
    [GROWN, 0.573, 3.711, 0.884, 0.027, 40, 1.0, 0.9, 0.0],
    [GROWN, 0.886, 0.364, 0.15, 0.044, 5, 0.5, 1.217, 0.0]])


@njit(cache=True)
def _next(state):
    """A random float in [0, 1) (splitmix64; numba's own generator is reseeded by every route)."""
    state[0] += np.uint64(0x9E3779B97F4A7C15)
    z = state[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return float((z ^ (z >> np.uint64(31))) >> np.uint64(11)) / 9007199254740992.0


@njit(cache=True)
def _work(steps):
    """What a pass is counted as: a SWAP takes about as long to choose as 30 gates take to place, and 1 million takes 0.1 to 0.3 s."""
    work = 100 + len(steps)
    for s in steps:
        if s < 0:
            work += 30
    return work


@njit(cache=True)
def _below(state, n):
    return min(n - 1, int(_next(state) * n))


@njit(cache=True)
def _between(state, a, b):
    return a * math.exp(_next(state) * math.log(b / a))


@njit(cache=True)
def _weights(state, out):
    """time_router._weights: random weights for route."""
    out[0], out[1], out[2], out[3] = _between(state, 0.1, 2.0), _between(state, 0.3, 6.0), _between(state, 0.05, 2.0), _between(state, 0.01, 0.3)
    out[4] = (5.0, 10.0, 20.0, 40.0)[_below(state, 4)]
    out[5] = 0.5 * _below(state, 3)
    out[6] = 0.0 if _next(state) < 0.15 else _between(state, 0.3, 3.0)
    out[7] = 0.0 if _next(state) < 0.4 else _between(state, 0.2, 3.0)


@njit(cache=True)
def _grown(state, pairs, D):
    """time_router._grown: qubits placed one after the other, each near the partners placed before it."""
    n, P = len(pairs), len(D)
    out, free, pull = np.full(n, -1, np.int64), np.ones(P, np.bool_), np.zeros(n)
    best, centre = np.inf, 0
    for p in range(P):
        s = D[p].sum() + 400 * _next(state)
        if s < best:
            best, centre = s, p
    noise = (0.05, 0.3, 1.0)[_below(state, 3)]
    for _ in range(n):
        most, v = 0.0, -1
        for u in range(n):
            if out[u] < 0:
                g = pull[u] * (1 + noise * _next(state))
                if g > most:
                    most, v = g, u
        if v < 0:
            most = -1.0
            for u in range(n):
                if out[u] < 0:
                    g = pairs[u].sum() * _next(state) + 1e-9 * _next(state)
                    if g > most:
                        most, v = g, u
        cost, total = np.zeros(P), 1e-9
        for u in range(n):
            w = pairs[v, u]
            if w > 0:
                if out[u] >= 0:
                    total += w
                    for p in range(P):
                        cost[p] += w * D[out[u], p]
                pull[u] += w
        best, at = np.inf, 0
        for p in range(P):
            if free[p]:
                c = cost[p] / total + 0.05 * D[centre, p] + noise * _next(state)
                if c < best:
                    best, at = c, p
        out[v] = at
        free[at] = False
    return out


@njit(cache=True)
def _patch(state, n, D):
    """time_router._patch: a compact patch of the lattice, in random order."""
    P = len(D)
    c, d = _below(state, P), np.empty(P)
    for p in range(P):
        d[p] = D[c, p] + 1.5 * _next(state)
    out = np.argsort(d)[:n].astype(np.int64)
    for i in range(n - 1, 0, -1):
        j = _below(state, i + 1)
        out[i], out[j] = out[j], out[i]
    return out


@njit(cache=True)
def _line(state, order, lines, NEAR, first):
    """Qubits along a path of the lattice, in the order `order`, from either end: a new path, or one of `lines` where
    a short search finds none that long."""
    n = len(order)
    turn, out = _next(state) < 0.5, np.empty(n, np.int64)
    path = lines[0 if first else _below(state, len(lines))]
    if not first:
        new = _path(NEAR, n, _below(state, 1 << 30), 30 * n)
        if len(new) == n:
            path = new
    for k in range(n):
        out[order[k]] = path[n - 1 - k if turn else k]
    return out


@njit(cache=True)
def _keep(pool, count, layouts, plans, rows, size, t, steps, layout, plan):
    """Put a routing into the pool, sorted by time, unless one like it is there; the pool's new size."""
    for k in range(size):
        if pool[k] == t and count[k] == steps:
            return size
    k = size if size < len(pool) else size - 1
    if size == len(pool) and (t, steps) >= (pool[k], count[k]):
        return size
    while k > 0 and (t, steps) < (pool[k - 1], count[k - 1]):
        pool[k], count[k], rows[k] = pool[k - 1], count[k - 1], rows[k - 1]
        layouts[k], plans[k] = layouts[k - 1], plans[k - 1]
        k -= 1
    pool[k], count[k], rows[k], layouts[k] = t, steps, len(plan), layout
    plans[k, :len(plan)] = plan
    return min(len(pool), size + 1)


@njit(cache=True)
def _near(state, out):
    """Weights near the given ones, in place."""
    for k in range(4):
        out[k] *= math.exp(0.8 * (_next(state) - 0.5))
    for k in (6, 7):
        if out[k] > 0:
            out[k] *= math.exp(0.8 * (_next(state) - 0.5))
    if _next(state) < 0.3:
        out[4] = (5.0, 10.0, 20.0, 40.0)[_below(state, 4)]
    if _next(state) < 0.2:
        out[6] = 0.0 if _next(state) < 0.15 else _between(state, 0.3, 3.0)


@njit(cache=True, nogil=True)
def _starts(forward, backward, n_bits, CZ, D, NEAR, pairs, orders, lines,
            state, pool, count, layouts, plans, rows, best, over, size, done, budget, learn, first):
    """Start layouts, each routed forwards, backwards and forwards again, until `budget` steps are used. First those in `first`,
    then mostly (`learn`) the kind and weights that did best so far."""
    spent, n, plan, back, rises = 0, len(pairs), np.zeros((1, 10)), np.zeros((1, 10)), np.zeros((1, 4))
    while spent < budget:
        _weights(state, plan[0, 2:])
        if done < len(first):
            kind = int(first[done, 0])
            if first[done, 1] > 0:
                plan[0, 2:] = first[done, 1:]
        else:
            kind = np.argmin(best[:, 0]) if _next(state) < learn else _below(state, 5)
            if best[kind, 0] < np.inf and _next(state) < learn:
                plan[0, 2:] = best[kind, 1:]
                _near(state, plan[0, 2:])
        done += 1
        if kind in (EVERY, NETWORK):                      # by index, a SWAP after every gate: how a QFT is best routed
            layout, plan[0, 9] = _line(state, orders[0], lines, NEAR, best[kind, 0] == np.inf), -1.0 if kind == EVERY else -2.0
        elif kind == LINE:
            layout = _line(state, orders[_below(state, len(orders))], lines, NEAR, False)
        else:
            layout = _grown(state, pairs, D) if kind == GROWN else _patch(state, n, D)
        for k in range(3):
            plan[0, 1] = _below(state, 1 << 30)
            most = (1.5 * pool[0] if k < 2 else pool[size - 1]) * over[0] if size else np.inf
            t, steps, end, expected = _route(forward, layout, n_bits, CZ, D, NEAR, plan, most, MOST, rises)
            spent += _work(steps)
            if t == np.inf:
                break
            over[0], over[2], over[3] = max(over[0], expected / t), over[2] + _work(steps), over[3] + 1
            size = _keep(pool, count, layouts, plans, rows, size, t, len(steps), layout, plan)
            if t < best[kind, 0]:
                best[kind, 0], best[kind, 1:] = t, plan[0, 2:]
            if k == 2 or (k == 1 and t > 1.3 * pool[0]):
                break
            back[0] = plan[0]
            back[0, 1] = _below(state, 1 << 30)
            t, steps, layout, expected = _route(backward, end, n_bits, CZ, D, NEAR, back, 1.5 * pool[0] * over[1], MOST, rises)
            spent += _work(steps)
            if t == np.inf:
                break
            over[1] = max(over[1], expected / t)
    return size, done, spent


@njit(cache=True)
def _rise(state, rises):
    """A random place where the expected end of a routing rose, by how much; 0 if there is none."""
    count = int(rises[0, 0])
    left = _next(state) * rises[1:count + 1, 1].sum()
    for e in range(1, count + 1):
        left -= rises[e, 1]
        if left <= 0:
            return e
    return count


@njit(cache=True)
def _change(forward, backward, n_bits, CZ, D, NEAR, state, layout, plan, r, steps_before, u, rises, scratch):
    """One random change of a routing (layout, plan[:r]), in place: (its new r, steps used); r 0 if there is none."""
    n = len(layout)
    if u < 0.35:                                          # move one or two qubits
        for _ in range(1 + (_next(state) < 0.4)):
            v, degree = _below(state, n), 0
            if _next(state) < FOCUS:
                e = _rise(state, rises)
                if e > 0:
                    v = int(rises[e, 2 + (_next(state) < 0.5)])
            while degree < NEAR.shape[1] and NEAR[layout[v], degree] >= 0:
                degree += 1
            to = NEAR[layout[v], _below(state, degree)]
            for w in range(n):
                if layout[w] == to:
                    layout[w] = layout[v]
                    break
            layout[v] = to
    elif u < 0.5:                                         # other weights or random numbers
        if _next(state) < 0.5:
            _weights(state, plan[0, 2:])
        plan[0, 1] = _below(state, 1 << 30)
        r = 1
    elif u < 0.53:                                        # backwards and forwards again
        _, steps, end, _ = _route(forward, layout, n_bits, CZ, D, NEAR, plan[:r], np.inf, MOST, scratch)
        one = plan[:1].copy()
        one[0, 1] = _below(state, 1 << 30)
        t, back, start, _ = _route(backward, end, n_bits, CZ, D, NEAR, one, np.inf, MOST, scratch)
        layout[:] = start
        return (0 if t == np.inf else r), _work(steps) + _work(back)
    else:                                                 # keep the first steps, decide the rest anew
        step = 1 + _below(state, max(1, steps_before - 1))
        if _next(state) < FOCUS:
            e = _rise(state, rises)
            if e > 0:
                step = max(1, int(rises[e, 0]) - int(-BACK * math.log(1 - _next(state))))
        while r > 1 and plan[r - 1, 0] >= step:
            r -= 1
        if r == len(plan):
            return 0, 1
        plan[r] = plan[r - 1]
        if _next(state) >= 0.5:
            _weights(state, plan[r, 2:])
        plan[r, 0], plan[r, 1] = step, _below(state, 1 << 30)
        r += 1
    return r, 0


@njit(cache=True, nogil=True)
def _improve(forward, backward, n_bits, CZ, D, NEAR, state, pool, count, layouts, plans, rows, over, size, budget, chains, warm, patience):
    """Local search for `budget` steps: `chains` walks, each from one of the best routings in the pool, that also accept a routing
    up to `warm` longer (less and less towards the end). The worse half of the walks is dropped three times on the way.
    Ends early after `patience` changes in a row without a gain."""
    chains = min(chains, size)
    t_now, c_now, r_now = pool[:chains].copy(), count[:chains].copy(), rows[:chains].copy()
    l_now, p_now = layouts[:chains].copy(), plans[:chains].copy()
    t_best, rises, scratch, dummy = t_now.copy(), np.zeros((chains, RISES, 4)), np.zeros((RISES, 4)), 0
    for k in range(chains):
        _, steps, _, _ = _route(forward, l_now[k], n_bits, CZ, D, NEAR, p_now[k, :r_now[k]], np.inf, MOST, rises[k])
        dummy += _work(steps)
    order, alive, cut, spent, turn, last = np.arange(chains), chains, 1, dummy, 0, 0
    layout, plan = np.empty(layouts.shape[1], np.int64), np.empty(plans.shape[1:])
    while spent < budget and size and turn - last < patience:
        if alive > 1 and spent > budget * cut * 0.2:
            order[:alive] = order[:alive][np.argsort(t_best[order[:alive]])]
            alive, cut = (alive + 1) // 2, cut + 1
        k = order[turn % alive]
        turn += 1
        layout[:], plan[:] = l_now[k], p_now[k]
        u = _next(state)
        r, used = _change(forward, backward, n_bits, CZ, D, NEAR, state, layout, plan, r_now[k], c_now[k], u, rises[k], scratch)
        spent += used
        if r == 0:
            continue
        bound = t_now[k] * (1 + warm * (1 - spent / budget) * _next(state)) + 1e-6
        t, steps, _, expected = _route(forward, layout, n_bits, CZ, D, NEAR, plan[:r], bound * over[0], MOST, scratch)
        spent += _work(steps)
        if t <= bound:
            over[0] = max(over[0], expected / t)
            t_now[k], c_now[k], r_now[k], l_now[k] = t, len(steps), r, layout
            p_now[k], rises[k] = plan, scratch
            if t < t_best[k]:
                t_best[k], last = t, turn
                size = _keep(pool, count, layouts, plans, rows, size, t, len(steps), layout, plan[:r])
    return size, spent, turn


CORES = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
_POOL = []


def begin(parts, cores=None):
    """Start functions without arguments, at the same time where there are cores for it (the compiled loops release Python's
    lock), and return a function that waits for them."""
    cores = cores or int(os.environ.get("SUPEROPT_THREADS", 0)) or CORES
    if cores == 1:
        for part in parts:
            part()
        return lambda: None
    if not _POOL or _POOL[0] != (cores, os.getpid()):
        _POOL[:] = [(cores, os.getpid()), ThreadPoolExecutor(cores)]
    running = [_POOL[1].submit(part) for part in parts]
    return lambda: [r.result() for r in running]


def together(parts, cores=None):
    begin(parts, cores)()


_LINES = {}


def lattice_paths(device, n):
    """PATHS paths of n qubits (a qubit beside the path joins it where no path is that long), the one that touches itself least first."""
    key = (device.near.tobytes(), n)
    if key not in _LINES:
        rng, found = np.random.default_rng(n), []
        for _ in range(PATHS):
            path = [int(p) for p in _path(device.near, n, int(rng.integers(1 << 30)))]
            while len(path) < n:
                used = set(path)
                spurs = [(k, int(p)) for k, v in enumerate(path) for p in device.near[v] if p >= 0 and int(p) not in used]
                k, p = spurs[int(rng.integers(len(spurs)))]
                path.insert(k + 1, p)
            found.append(path)
        touching = lambda path: int((device.distance[np.ix_(path, path)] == 1).sum())        # noqa: E731
        _LINES[key] = np.array(sorted(found, key=touching), np.int64)
    return _LINES[key]


class Lane:
    """One independent part of a search: its own random numbers, pool and lessons."""

    def __init__(self, n, seed, first):
        self.first, self.state = first, np.array([seed], np.uint64)
        self.pool, self.count, self.rows = np.full(POOL, np.inf), np.zeros(POOL, np.int64), np.zeros(POOL, np.int64)
        self.layouts, self.plans = np.zeros((POOL, n), np.int64), np.zeros((POOL, ROWS, 10))
        self.size = self.done = self.spent = 0
        self.kinds = np.full((5, 9), np.inf)               # per kind of start: its best time and the weights behind it
        # how far above the real end the expected one was at most, forwards and backwards; work and number of whole passes
        self.over = np.array([1.0, 1.0, 0.0, 0.0])
        self.kept = (self.state, self.pool, self.count, self.layouts, self.plans, self.rows)

    def take(self, other):
        """Go on from another lane's routings."""
        for mine, its in zip(self.kept[1:] + (self.over,), other.kept[1:] + (other.over,)):
            mine[...] = its
        self.size = other.size


class Search:
    """The search for one circuit (`problem`, time_router.Problem). `start` and `improve` each use up a budget of work and
    can be called again; `best` is the shortest time so far, `found` the routings as time_router.Routed takes them.

    The work is split over LANES independent lanes, whatever the number of cores, so the result does not depend on it."""

    def __init__(self, problem, device, seed, lanes=LANES):
        n = problem.circuit.num_qubits
        self.problem = problem
        problem.most = MOST
        pairs = np.zeros((n, n))
        for a, partners in enumerate(problem.pairs):
            for b, w in partners.items():
                pairs[a, b] = w
        orders = [np.arange(n)]
        if n > 2:                                          # by index, and by the interaction graph's Fiedler vector
            vectors = np.linalg.eigh(np.diag(pairs.sum(1)) - pairs)[1]
            k = next((k for k in range(1, n) if np.ptp(vectors[:, k]) > 1e-6), 1)
            orders.append(np.argsort(vectors[:, k].round(9), kind="stable"))
        self.graph = (pairs, np.array(orders, np.int64), lattice_paths(device, n))
        self.rest = (problem.circuit.num_clbits, device.cz, device.distance, device.near)
        self.lanes = [Lane(n, (seed * lanes + k + 1) * 0x2545F4914F6CDD1D % 2**64, FIRST[k::lanes]) for k in range(lanes)]

    @property
    def best(self):
        return min(float(lane.pool[0]) for lane in self.lanes)

    @property
    def spent(self):
        return sum(lane.spent for lane in self.lanes)

    @property
    def work(self):
        """Mean work of a pass that was not stopped early."""
        return sum(lane.over[2] for lane in self.lanes) / max(1, sum(lane.over[3] for lane in self.lanes))

    def starts(self, budget, learn=0.8):
        """The parts of `start`, one function per lane, that may run at the same time."""
        def one(lane):
            lane.size, lane.done, spent = _starts(self.problem.forward, self.problem.backward, *self.rest, *self.graph, *lane.kept, lane.kinds,
                                                  lane.over, lane.size, lane.done, budget / len(self.lanes), learn, lane.first)
            lane.spent += spent
        return [partial(one, lane) for lane in self.lanes]

    def improves(self, budget, chains=CHAINS, warm=0.02, patience=1500):
        """The parts of `improve`, likewise. First, a lane far behind goes on from the best lane's routings."""
        lanes = sorted(self.lanes, key=lambda lane: lane.pool[0])
        for lane in lanes[1:]:
            if lane.pool[0] > (1 + BEHIND) * lanes[0].pool[0]:
                lane.take(lanes[0])
        def one(lane):
            lane.size, spent, _ = _improve(self.problem.forward, self.problem.backward, *self.rest, *lane.kept, lane.over, lane.size,
                                           budget / len(self.lanes), chains, warm, patience)
            lane.spent += spent
        return [partial(one, lane) for lane in self.lanes]

    def start(self, budget, **options):
        together(self.starts(budget, **options))
        return self

    def improve(self, budget, **options):
        together(self.improves(budget, **options))
        return self

    def found(self, keep=3):
        """The `keep` fastest routings of all lanes, without repeats (same time and number of steps)."""
        every = {}
        for lane in self.lanes:
            for k in range(lane.size):
                every.setdefault((float(lane.pool[k]), int(lane.count[k])), (lane, k))
        return [(*key, lane.layouts[k].copy(), lane.plans[k, :lane.rows[k]].copy()) for key, (lane, k) in sorted(every.items(), key=lambda e: e[0])[:keep]]
