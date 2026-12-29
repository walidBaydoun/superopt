"""The slowest path of a routed circuit, shortened: groups of CZs on it are built again so that the circuit ends earlier.

A circuit takes as long as its slowest chain of gates, so a gate beside that chain costs no time. parity.py builds groups of CNOTs, CZs and
rotations again with the fewest two-qubit gates. This module does it for the clock: it takes a group of neighbouring CZs on a few wires
that holds a piece of the slowest chain, and looks for a network that moves the same parities and turns the same phases but lets the circuit
end earlier. More gates side by side are fine if that is faster. It counts the device's own times: each coupler's CZ, one pulse per SX, and
nothing for a rotation about Z. It runs last, on a circuit in the device's gates, and puts a CZ only where the device has a coupler.

The search is compiled (native/critical.cpp, where it is described). It is not trusted: it returns every step, and `check` proves in Python
that the steps join up and that every new group does what the old one did. All is up to a global phase. Everything that is neither a CZ nor
a one-qubit gate (measurement, reset, conditionals) stays where it is.

Proof, step by step (`check`):
  join     two lists are the same circuit if they have the same normal form (`_normal`). Between two gates a wire holds rz(p) rx(t) rz(q). A stretch
           of a wire goes from one rx to the next, or to something other than a CZ. All in it is diagonal: the rotations add up, and CZs commute, so a
           CZ is known by the stretches of its two wires. An X moves on through CZs, which leaves a Z on each other wire, and through words, which
           turns their rotations around, until a word with t = pi/2 takes it up. If something other than a CZ stops it, it goes back to the last word
           with t = pi/2, if there is one. The forms are compared to 1e-9 per angle.
  region   as in parity.py: both sides map |x> to a phase times |Ax + c>, with equal A, c and phase polynomial.
"""
import cmath
import ctypes
import math

from qiskit.circuit import ClassicalRegister, Gate

from .conversion_proof import NotProved
from .kingston import T_COPY, T_FF
from .native import _doubles, _ints, library
from .parity import CX, CZ, H, OTHER, RZ, TOLERANCE, X, _equal_phases, _map, _numbers, _read, _write as _write_plain

WIRES, GATES, EXTRA = 4, 10, 3                        # of a group: at most so many wires and CZs, and CZs more than it has
BUDGET, TRIES = 1000, 1000                            # states of the search per group; groups in a row without a gain before it stops
GATE, LOOSE, ROUNDS = 0.02, 0, 0                      # what a CZ costs beside its time; percent of the groups that may also change without a gain;
                                                      # how often it starts again from another order of the CZs that commute
PI = math.pi


# ---------- the device's clock ----------

def _written(inst):
    """The classical bits that an instruction writes."""
    op = inst.operation
    if op.name == "store":
        return set(op.lvalue.var) if isinstance(op.lvalue.var, ClassicalRegister) else {op.lvalue.var}
    found = set() if getattr(op, "blocks", None) else set(inst.clbits)
    for block in getattr(op, "blocks", None) or ():
        outer = dict(zip(block.clbits, inst.clbits)) if block is not None else {}
        for inner in block.data if block is not None else ():
            found |= {outer.get(b, b) for b in _written(inner)}
    return found


def _median(target, name):
    found = sorted(p.duration for p in target[name].values() if p is not None and p.duration is not None)
    return round(found[len(found) // 2] * 1e9)


def _ns(inst, qubits, target):
    """How long an instruction on these qubits of the device takes, once it runs; None if it takes no time and nothing meets there. qubits=None: before routing."""
    op = inst.operation
    if op.name in ("barrier", "delay", "id"):
        return None
    if op.name == "store":
        return T_COPY * 1e9
    if not getattr(op, "blocks", None):
        return _median(target, op.name) if qubits is None else target[op.name][tuple(qubits)].duration * 1e9
    longest = 0.0
    for block in op.blocks:
        free = {}
        for inner in block.data if block is not None else ():
            ns = _ns(inner, qubits and [qubits[block.find_bit(q).index] for q in inner.qubits], target)
            if ns is not None:
                end = max([free.get(q, 0.0) for q in inner.qubits], default=0.0) + ns + (T_FF * 1e9 if getattr(inner.operation, "blocks", None) else 0)
                free.update(dict.fromkeys(inner.qubits, end))
        longest = max([longest, *free.values()])
    return longest


def _clock(circuit, others, target, routed=True):
    """Per instruction of `others` its ns (-1 for None), and per wire of each: ns it waits after that wire is ready, and whether it keeps it busy."""
    where = {b: i for i, b in enumerate([*circuit.qubits, *circuit.clbits])}
    time, wait, holds = [], [], []
    for inst, wires, _ in others:
        ns = _ns(inst, [where[q] for q in inst.qubits] if routed else None, target)
        time.append(-1 if ns is None else round(ns))
        written, after = {where[b] for b in _written(inst) if b in where}, round(T_FF * 1e9) if getattr(inst.operation, "blocks", None) else 0
        for w in wires:
            bit = w >= circuit.num_qubits
            wait.append(after if bit else 0)
            holds.append(int(not bit or w in written))
    return time, wait, holds


# ---------- the step ----------

def _ops(circuit):
    """parity._read, with every other gate on one qubit as rz, H, rz, H, rz as well."""
    ops, others = _read(circuit)
    if not any(_loose(inst) for inst, _, _ in others):
        return ops, others
    out, kept = [], []
    for op in ops:
        if op[0] != OTHER:
            out.append(op)
        elif _loose(others[op[2]][0]):
            for i, angle in enumerate(_euler(*others[op[2]][0].operation.to_matrix().T.flat)):
                out += [(H, op[1], 0, 0.0)] * (i > 0) + [(RZ, op[1], 0, angle)]
        else:
            out.append((OTHER, op[1], len(kept), 0.0))
            kept.append(others[op[2]])
    return out, kept


def _loose(inst):
    op = inst.operation
    return isinstance(op, Gate) and op.num_qubits == 1 and op.name != "id" and not op.is_parameterized()


def _euler(a, b, d, e):
    """(p, t, q) with rz(p) rx(t) rz(q) = [[a, d], [b, e]] up to a phase."""
    t = 2 * math.atan2(abs(b), abs(a))
    if t < TOLERANCE:
        return cmath.phase(e / a), 0.0, 0.0
    if t > PI - TOLERANCE:
        return cmath.phase(d / b), PI, 0.0
    both, apart = cmath.phase(e / a), cmath.phase(d / b)                   # p + q, exact where t is small, and p - q, exact where t is close to pi
    p = (both + apart) / 2
    p += PI * round((cmath.phase(d / a) + PI / 2 - p) / PI)
    return p, t, both - p if t < PI / 2 else p - apart


def shorten(circuit, target, seed=0, routed=True, **options):
    """(circuit that ends earlier on the target's clock, proof for `check`), or None if nothing was found, without the compiled library, or if the
    target gives no time for an instruction. circuit: on the target's qubits, in its gates.
    routed=False: a circuit before routing, as if every pair of qubits had a coupler with the median time of a CZ."""
    found = _search(circuit, target, seed, routed, **options)
    if found is None or found[1] >= found[0]:
        return None
    _, _, lists, end, others = found
    out = (_write if routed else _write_plain)(circuit, end, others)
    return out, (circuit, lists, out)


def _search(circuit, target, seed=0, routed=True, wires=WIRES, gates=GATES, extra=EXTRA, budget=BUDGET, tries=TRIES, gate=GATE, loose=LOOSE, rounds=ROUNDS):
    """(ns before, ns after, the steps' lists, the ops at the end, others)."""
    lib = library()
    if lib is None or circuit.num_vars:                # a classical variable is no wire here
        return None
    ops, others = _ops(circuit)
    try:
        sx, cz = _median(target, "sx"), _median(target, "cz")
        time, wait, holds = _clock(circuit, others, target, routed)
    except (KeyError, AttributeError, IndexError, TypeError):        # no such gate, not on these qubits, or no time for it
        return None
    if routed:
        pairs = {(min(a, b), max(a, b)): round(p.duration * 1e9) for (a, b), p in target["cz"].items() if p is not None and p.duration is not None and max(a, b) < circuit.num_qubits}
    else:
        pairs = {(a, b): cz for b in range(circuit.num_qubits) for a in range(b)}
    if any(op[0] in (CX, CZ) and (min(op[1:3]), max(op[1:3])) not in pairs for op in ops):
        return None
    starts, flat = [0], []
    for _, qs, _ in others:
        flat += qs
        starts.append(len(flat))
    info = (ctypes.c_int * 8)()
    handle = lib.critical_new(circuit.num_qubits + circuit.num_clbits, len(ops), _ints([x for op in ops for x in op[:3]]), _doubles([op[3] for op in ops]),
                              len(others), _ints(starts), _ints(flat), _ints(time), _ints(wait), _ints(holds), len(pairs),
                              _ints([x for (a, b), ns in pairs.items() for x in (a, b, ns)]), sx, wires, gates, extra, budget, tries, loose, rounds, gate, seed, info)
    try:
        before, after, count, total, last = info[:5]
        sizes, ints, angles = (ctypes.c_int * (6 * count))(), (ctypes.c_int * (3 * total))(), (ctypes.c_double * total)()
        lib.critical_get(handle, sizes, ints, angles)
    finally:
        lib.critical_free(handle)
    end = _list(ints, angles, total - last, total)
    if any(op[0] == CZ and (min(op[1:3]), max(op[1:3])) not in pairs for op in end):
        raise AssertionError("critical path: a CZ off the couplers")
    return before, after, (sizes, ints, angles), end, others


def _list(ints, angles, a, b):
    return list(zip(ints[3 * a:3 * b:3], ints[3 * a + 1:3 * b:3], ints[3 * a + 2:3 * b:3], angles[a:b]))


def _write(circuit, ops, others):
    """The circuit in rz, sx, x and cz. Between two gates ops hold X (or not), then rz, H, rz, ... with at most two H's."""
    out = circuit.copy_empty_like()
    out._layout, out.global_phase = circuit._layout, 0
    word = {}                                          # per wire: [is there an X?, angles between the H's]

    def flush(q):
        x, a = word.pop(q, (0, ()))
        if len(a) == 1 and x:
            out.x(q)
        elif x:                                        # X rz(a) H = rz(-a) H Z
            a[0], a[1] = -a[0], a[1] + PI
        turns = a if len(a) < 2 else [a[0] + PI / 2, *[t + PI for t in a[1:-1]], a[-1] + PI / 2]        # H rz(t) H = rz(pi/2) sx rz(t + pi) sx rz(pi/2)
        for i, t in enumerate(turns):
            if i:
                out.sx(q)
            t = math.remainder(t, 2 * PI)
            if abs(t) > 1e-12:
                out.rz(t, q)
    for kind, a, b, angle in ops:
        if kind == CZ or kind == OTHER:
            for q in (a, b) if kind == CZ else others[b][1]:
                flush(q)
            if kind == CZ:
                out.cz(a, b)
            else:
                out.append(others[b][0])
            continue
        w = word.setdefault(a, [0, [0.0]])
        if kind == RZ:
            w[1][-1] += angle
        elif kind == H:
            w[1].append(0.0)
        elif len(w[1]) > 1 or w[1][0]:
            raise ValueError("critical path: an X inside a word")
        else:
            w[0] ^= 1
    for q in list(word):
        flush(q)
    return out


# ---------- proof ----------

def check(circuit, lists, out):
    """Raises NotProved unless `out` is proved equal to `circuit` up to a global phase. See the module docstring."""
    try:
        _check(circuit, lists, out)
    except ValueError as e:
        raise NotProved(str(e)) from e


def _check(circuit, lists, out):
    ops, others = _ops(circuit)
    ops, wires, (sizes, ints, angles), at = _plain(ops), [qs for _, qs, _ in others], lists, 0
    for i in range(0, len(sizes), 6):
        start, stop, cut, end, a, b = sizes[i:i + 6]
        old, new, at = _list(ints, angles, at, at + a), _list(ints, angles, at + a, at + a + b), at + a + b
        _joined(ops[start:stop], _plain(old), wires)
        (rows, odd, phases), (rows2, odd2, phases2) = _map(old[cut:end]), _map(new)
        if rows != rows2 or odd != odd2 or not _equal_phases(phases, phases2):
            raise ValueError("critical path: a new group does something else")
        ops[start:stop] = old[:cut] + _plain(new) + old[end:]
    found, rest = _ops(out)
    number = _numbers(others, rest)                    # the order in the list may differ, not what a wire or a bit sees
    _joined(ops, _plain([(k, a, number[b], t) if k == OTHER else (k, a, b, t) for k, a, b, t in found]), wires)


def _plain(ops):
    """Every CNOT as H CZ H, as in the search's own list."""
    out = []
    for op in ops:
        if op[0] == CX:
            out += [(H, op[2], 0, 0.0), (CZ, op[1], op[2], 0.0), (H, op[2], 0, 0.0)]
        else:
            out.append(op)
    return out


def _turned(p, t, q):
    """rz(p) rx(t) rz(q) H as (p, t, q)."""
    c, s, w = math.cos(t / 2), -1j * math.sin(t / 2), cmath.exp(1j * q)
    more, t, q = _euler(c + s * w, c - s * w, s + c * w, s - c * w)        # times sqrt(2)
    return p + more, t, q


def _normal(ops, wires):
    """(the CZs, the others, {stretch: t of the rx at its start}, {stretch: angle}, where an X stops) of a list of ops; see the module docstring.
    A stretch is (wire, number)."""
    czs, met, word, rx, rz = {}, set(), {}, {}, {}
    home, odd, stops = {}, {}, set()                   # per wire: its stretch now; is an X under way?
    back = {}                                          # per wire, since its last rx(pi/2): that stretch, the one before it, later ones, those of partners

    def close(w):
        """The word before the next gate on wire w."""
        if w not in home:
            home[w] = (w, 0)
            rz[w, 0], odd[w] = 0.0, False
        p, t, q = word.pop(w, (0.0, 0.0, 0.0))
        if odd[w]:                                     # X rz(p) rx(t) rz(q) = rz(-p) rx(t) rz(-q) X
            p, q = -p, -q
        if t == 0.0 or t == PI:                        # then q is 0
            odd[w] ^= t == PI
        elif t > PI / 2 + TOLERANCE or (odd[w] and t > PI / 2 - TOLERANCE):          # rx(t) = rz(pi) rx(pi - t) rz(pi) X
            p, t, q = p + PI, PI - t, PI - q
            odd[w] = not odd[w]
        rz[home[w]] += p
        if 0.0 < t < PI:
            old = home[w]
            new = home[w] = (w, old[1] + 1)
            rx[new], rz[new] = t, q
            if t > PI / 2 - TOLERANCE:
                back[w] = (new, old, [], [])
            elif w in back:
                back[w][2].append(new)

    def stop(w):
        """An X that no word took up goes back to the last word with t = pi/2, or stays."""
        if odd[w] and w in back:                       # rx(pi/2) rz(q) X = rz(pi) rx(pi/2) rz(pi - q)
            last, old, later, partners = back[w]
            rz[last] = PI - rz[last]
            for h in later:
                rz[h] = -rz[h]
            for h in [old, *partners]:
                rz[h] += PI
        elif odd[w]:
            stops.add(home[w])
        back.pop(w, None)

    for kind, a, b, angle in ops:
        if kind == RZ:
            p, t, q = word.get(a, (0.0, 0.0, 0.0))
            word[a] = (p + angle, t, q) if t == 0.0 else (p - angle, t, q) if t == PI else (p, t, q + angle)
        elif kind == X:
            p, t, q = word.get(a, (0.0, 0.0, 0.0))
            word[a] = (p, PI - t, q) if t == 0.0 or t == PI else (p + PI, PI - t, PI - q)
        elif kind == H:
            p, t, q = word.get(a, (0.0, 0.0, 0.0))
            word[a] = (p + PI / 2, PI / 2, PI / 2 + t) if t == 0.0 or t == PI else _turned(p, t, q)
        elif kind == CZ:
            close(a)
            close(b)
            for w, v in ((a, b), (b, a)):
                if odd[w]:                             # X CZ = CZ X Z
                    rz[home[v]] += PI
                if w in back:
                    back[w][3].append(home[v])
            pair = (home[min(a, b)], home[max(a, b)])
            czs[pair] = not czs.get(pair, False)       # two of them cancel
        else:
            for w in wires[b]:
                close(w)
                stop(w)
            met.add((b, tuple([home[w] for w in wires[b]])))
            for w in wires[b]:
                home[w] = (w, home[w][1] + 1)
                rz[home[w]], odd[w] = 0.0, False
    for w in {**word, **home}:
        close(w)
        stop(w)
    return {pair for pair, is_odd in czs.items() if is_odd}, met, rx, rz, stops


def _joined(a, b, wires):
    (czs, met, rx, rz, stops), (czs2, met2, rx2, rz2, stops2) = _normal(a, wires), _normal(b, wires)
    if czs != czs2 or met != met2 or stops != stops2 or rx.keys() != rx2.keys() or any(abs(t - rx2[k]) > TOLERANCE for k, t in rx.items()) or \
            any(abs(math.remainder(rz.get(k, 0.0) - rz2.get(k, 0.0), 2 * PI)) > TOLERANCE for k in rz.keys() | rz2.keys()):
        raise ValueError("critical path: two steps do not join up")
