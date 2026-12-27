"""Fewer CNOTs before mapping: rotations and CNOTs seen as parities.

Between Hadamards a circuit of CNOTs, CZs, X and Z rotations only moves parities (XORs of bits) between the wires and turns the
phase of some of them. Two known rewrites use that, and they reach much further than rules of a few gates:

* Folding: rotations of the same parity are merged, however far apart they are (Amy, Maslov, Mosca, arXiv 1303.2042; Nam et al.,
  arXiv 1710.07345).
* Regions: a group of CNOTs, CZs and rotations on a few wires is built again with the fewest two-qubit gates that move the same
  parities, over pairs of qubits that already interact. Doing this by a shortest-path search, with each CZ read in the direction that makes the groups
  longest, is taken from the compiler quspect (arXiv 2611.22315). The code here is our own.

The search is compiled (native/parity.cpp). It is not trusted: it returns every step as a pair of circuits, and `check` proves in
Python that each pair is equal and that the pairs join up. All is up to a global phase. Everything else in a circuit (measurement, reset, conditionals)
stays where it is. Rotations may be folded across a measurement, which leaves the value of its wire as it is, and across nothing else of that kind.

Proof, step by step (`check`):
  join     two lists are the same circuit if every wire meets the same gates in the same order and the one-qubit gates in between
           multiply to the same matrix. Exact for multiples of pi/4, to 1e-9 when other angles are in the product.
  fold     both lists have the same gates apart from rotations. Give every wire a new variable at the start and after each Hadamard. A path of
           the circuit's sum over paths fixes all variables, and a rotation multiplies the path by a phase that depends on the parity
           its wire holds. So only the sum of the angles of each parity counts.
  region   both sides map |x> to a phase times |Ax + c>. Equal A, c and phase polynomial mean equal maps.
"""
import ctypes
import math

from qiskit.circuit import ClassicalRegister
from qiskit.circuit.classical import expr

from .native import _doubles, _ints, library
from .qiskit_fixes import condition_clbits

H, RZ, X, CZ, CX, OTHER = range(6)                    # parity.cpp's Kind
TURNS = {"t": 1, "s": 2, "z": 4, "sdg": 6, "tdg": 7}
NAMES = {v: k for k, v in TURNS.items()}
WIDTHS = (4, 5, 8)                                    # wires of a region, tried in this order
BUDGET, BEAM, ROUNDS = 20_000, 48, 60
WORK, PATIENCE = 2e6, 6                                 # search steps in all; rounds without a gain before it stops
TOLERANCE = 1e-9


def _bits(inst):
    """The classical bits an instruction reads or writes. `inst.clbits` leaves out those of a `store`, and Qiskit can leave out those of a condition."""
    op, bits = inst.operation, list(inst.clbits)
    if op.name == "store":
        bits += [v.var for side in (op.lvalue, op.rvalue) for v in expr.iter_vars(side)]
    return list(dict.fromkeys(b for x in bits + condition_clbits(op) for b in (x if isinstance(x, ClassicalRegister) else [x])))


def _read(circuit):
    """(ops, others): ops are (kind, a, b, angle); an OTHER's b is its place in others, a list of (instruction, wires, keeps its wires' values).
    The classical bits an instruction reads or writes are wires as well, after the qubits, so that their order is kept."""
    where = {q: i for i, q in enumerate([*circuit.qubits, *circuit.clbits])}
    ops, others = [], []
    for inst in circuit.data:
        name, qs = inst.operation.name, [where[q] for q in inst.qubits]
        a = qs[0] if qs else 0
        turn = None
        if name in TURNS:
            turn = TURNS[name] * math.pi / 4
        elif name in ("rz", "p", "rx", "sx", "sxdg"):
            turn = {"sx": math.pi / 2, "sxdg": -math.pi / 2}.get(name) or inst.operation.params[0]
        if getattr(inst.operation, "condition", None) is not None or (turn is not None and not isinstance(turn, (int, float))):
            others.append((inst, qs + [where[c] for c in _bits(inst)], False))
            ops.append((OTHER, a, len(others) - 1, 0.0))
        elif name in ("rx", "sx", "sxdg"):
            ops += [(H, a, 0, 0.0), (RZ, a, 0, float(turn)), (H, a, 0, 0.0)]
        elif turn is not None:
            ops.append((RZ, a, 0, float(turn)))
        elif name in ("h", "x"):
            ops.append((H if name == "h" else X, a, 0, 0.0))
        elif name in ("cx", "cz"):
            ops.append((CX if name == "cx" else CZ, a, qs[1], 0.0))
        elif name == "swap":
            ops += [(CX, a, qs[1], 0.0), (CX, qs[1], a, 0.0), (CX, a, qs[1], 0.0)]
        else:
            others.append((inst, qs + [where[c] for c in _bits(inst)], name == "measure"))
            ops.append((OTHER, a, len(others) - 1, 0.0))
    return ops, others


def _write(circuit, ops, others):
    out = circuit.copy_empty_like()
    out.global_phase = 0
    for kind, a, b, angle in ops:
        if kind == OTHER:
            out.append(others[b][0])
        elif kind == RZ:
            k = round(angle / (math.pi / 4))
            if abs(angle - k * math.pi / 4) > 1e-11:
                out.rz(math.remainder(angle, 2 * math.pi), a)
            elif k % 8 in NAMES:
                getattr(out, NAMES[k % 8])(a)
            elif k % 8:                                          # 3 and 5
                out.z(a)
                getattr(out, NAMES[(k - 4) % 8])(a)
        elif kind in (CX, CZ):
            (out.cx if kind == CX else out.cz)(a, b)
        else:
            (out.h if kind == H else out.x)(a)
    return out


def rewrite(circuit, pairs=(), widths=WIDTHS, budget=BUDGET, width=BEAM, rounds=ROUNDS, folding=True, work=WORK, patience=PATIENCE, seed=0):
    """(circuit with fewer two-qubit gates and rotations, proof for `check`), or None if nothing was found or without the
    compiled library. pairs: more pairs of qubits, besides those that share a gate already, on which a gate may be put."""
    lib = library()
    if lib is None or circuit.num_vars:                # a classical variable is no wire here
        return None
    ops, others = _read(circuit)
    starts, wires = [0], []
    for _, qs, _ in others:
        wires += qs
        starts.append(len(wires))
    extra = [q for pair in pairs for q in pair]
    handle = lib.parity_new(circuit.num_qubits + circuit.num_clbits, len(ops), _ints([x for op in ops for x in op[:3]]), _doubles([op[3] for op in ops]), len(others),
                            _ints(wires), _ints(starts), _ints([int(k) for _, _, k in others]), len(extra) // 2, _ints(extra), len(widths),
                            _ints(widths), budget, width, rounds, folding, work, patience, seed)
    try:
        n, steps, size = lib.parity_steps(handle), [], (ctypes.c_int * 4)()

        def fetch(i, after, length, cuts):
            ints, angles, at = (ctypes.c_int * (3 * length))(), (ctypes.c_double * length)(), (ctypes.c_int * (2 * cuts))()
            lib.parity_ops(handle, i, after, ints, angles, at)
            flat, at = list(ints), list(at)
            return list(zip(flat[::3], flat[1::3], flat[2::3], angles)), list(zip(at[::2], at[1::2]))
        for i in range(n):
            lib.parity_size(handle, i, size)
            fold, a, b, cuts = size
            steps.append((bool(fold), *fetch(i, 0, a, cuts), *fetch(i, 1, b, cuts)))
        lib.parity_size(handle, n, size)
        end = fetch(n, 1, size[2], 0)[0]
    finally:
        lib.parity_free(handle)
    if not steps:
        return None
    out = _write(circuit, end, others)
    return out, (circuit, steps, end, out)


# ---------- proof ----------

def check(circuit, steps, end, out):
    """Raises ValueError unless `out` is proved equal to `circuit` up to a global phase. See the module docstring."""
    ops, others = _read(circuit)
    keeps, wires = [k for _, _, k in others], [qs for _, qs, _ in others]
    for fold, a, cuts_a, b, cuts_b in steps:
        _joined(ops, a, wires)
        if fold:
            _folded(a, b, wires, keeps)
        else:
            _regions(a, cuts_a, b, cuts_b)
        ops = b
    _joined(ops, end, wires)
    found, rest = _read(out)
    number = _numbers(others, rest)                    # the order in the list may differ, not what a wire or a bit sees
    found = [(k, a, number[b], t) if k == OTHER else (k, a, b, t) for k, a, b, t in found]
    _joined(end, found, wires)


def _numbers(others, rest):
    """The place in `others` of each entry of `rest`: the same instruction, the k-th one like it on its wires."""
    count, at = {}, {}
    for i, (inst, qs, _) in enumerate(others):
        k = count[tuple(qs)] = count.get(tuple(qs), -1) + 1
        at[tuple(qs), k] = i
    count, out = {}, []
    for inst, qs, _ in rest:
        k = count[tuple(qs)] = count.get(tuple(qs), -1) + 1
        i = at.get((tuple(qs), k))
        if i is None or others[i][0].operation != inst.operation or others[i][0].clbits != inst.clbits:
            raise ValueError("parity: another instruction than in the input")
        out.append(i)
    return out


# Matrices over Z[w], w = exp(i pi/4), as tuples of 4 integers per entry, without their factors 1/sqrt(2).
def _times(x, y):
    out = [0, 0, 0, 0]
    for i in range(4):
        if x[i]:
            for j in range(4):
                k = i + j
                out[k & 3] += x[i] * y[j] if k < 4 else -x[i] * y[j]
    return tuple(out)


def _plus(x, y):
    return tuple([a + b for a, b in zip(x, y)])


_ONE, _ZERO = (1, 0, 0, 0), (0, 0, 0, 0)
_POWERS = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (-1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, -1)]


def _exact(word):
    """The matrix of a word over H, X and eighths of a turn, or None if another angle is in it."""
    (a, b), (c, d) = (_ONE, _ZERO), (_ZERO, _ONE)     # rows
    for kind, angle in word:
        if kind == H:
            minus = lambda u, v: tuple([p - q for p, q in zip(u, v)])      # noqa: E731
            a, b, c, d = _plus(a, c), _plus(b, d), minus(a, c), minus(b, d)
        elif kind == X:
            a, b, c, d = c, d, a, b
        else:
            k = round(angle / (math.pi / 4))
            if abs(angle - k * math.pi / 4) > 1e-11:
                return None
            c, d = _times(_POWERS[k % 8], c), _times(_POWERS[k % 8], d)
    return a, b, c, d


def _float(word):
    a, b, c, d = 1, 0, 0, 1
    for kind, angle in word:
        if kind == H:
            r = math.sqrt(0.5)
            a, b, c, d = r * (a + c), r * (b + d), r * (a - c), r * (b - d)
        elif kind == X:
            a, b, c, d = c, d, a, b
        else:
            p = complex(math.cos(angle), math.sin(angle))
            c, d = p * c, p * d
    return a, b, c, d


_SAME = {}


def _same_word(u, v):
    """Are two words of one-qubit gates the same map up to a phase?"""
    if u == v:
        return True
    hit = _SAME.get((u, v))
    if hit is None:
        a, b = _exact(u), _exact(v)
        pairs = [(i, j) for i in range(4) for j in range(i)]
        if a is not None and b is not None:           # proportional: all 2 x 2 minors vanish
            hit = all(_times(a[i], b[j]) == _times(a[j], b[i]) for i, j in pairs)
        else:
            a, b = _float(u), _float(v)
            hit = all(abs(a[i] * b[j] - a[j] * b[i]) < TOLERANCE for i, j in pairs)
        if len(_SAME) > 100_000:
            _SAME.clear()
        _SAME[u, v] = hit
    return hit


def _threads(ops, wires):
    """What every wire meets: {(wire, k): (its k-th gate on more than one wire, as (kind, [(wire, k), ...])}, and the words in between."""
    met, count, word, words = {}, {}, {}, {}
    for kind, a, b, angle in ops:
        if kind in (H, X, RZ):
            word.setdefault(a, []).append((kind, angle))
            continue
        qs = wires[b] if kind == OTHER else (a, b)
        if kind == CX:                                 # H CZ H
            word.setdefault(b, []).append((H, 0.0))
        ends = tuple([(q, count.get(q, 0)) for q in qs])
        gate = (OTHER, b, ends) if kind == OTHER else (CZ, 0, tuple(sorted(ends)))
        for q, k in ends:
            met[q, k] = gate
            words[q, k] = tuple(word.pop(q, ()))
            count[q] = k + 1
        if kind == CX:
            word[b] = [(H, 0.0)]
    for q, w in word.items():
        words[q, count.get(q, 0)] = tuple(w)
    return met, words


def _joined(a, b, wires):
    (met_a, words_a), (met_b, words_b) = _threads(a, wires), _threads(b, wires)
    if met_a != met_b or not all(_same_word(words_a.get(k, ()), words_b.get(k, ())) for k in words_a.keys() | words_b.keys()):
        raise ValueError("parity: two steps do not join up")


def _equal_phases(p, q):
    """Are two phase polynomials {parity: angle} equal? What is left of the difference is first written on single variables where it
    is half a turn, because (-1)^(a xor b) = (-1)^a (-1)^b."""
    left = {}
    for parity in p.keys() | q.keys():
        angle = math.remainder(p.get(parity, 0.0) - q.get(parity, 0.0), 2 * math.pi)
        if abs(abs(angle) - math.pi) < TOLERANCE:
            while parity:
                low = parity & -parity
                left[low] = left.get(low, 0) ^ 1
                parity ^= low
        elif abs(angle) >= TOLERANCE:
            return False
    return not any(left.values())


def _folded(a, b, wires, keeps):
    if [op for op in a if op[0] != RZ] != [op for op in b if op[0] != RZ]:
        raise ValueError("parity: a fold changed more than rotations")

    def phases(ops):
        total, value, odd, fresh = {}, {}, {}, [0]

        def get(q):
            if q not in value:
                value[q], odd[q] = 1 << q, 0
            return value[q]
        fresh[0] = 1 + max([0] + [q for op in ops for q in (wires[op[2]] if op[0] == OTHER else op[1:3] if op[0] in (CX, CZ) else op[1:2])])
        for kind, q, r, angle in ops:
            if kind == RZ:
                p = get(q)
                total[p] = total.get(p, 0.0) + (-angle if odd[q] else angle)
            elif kind == X:
                get(q)
                odd[q] ^= 1
            elif kind == CX:
                value[r] = get(r) ^ get(q)
                odd[r] ^= odd[q]
            elif kind == H or (kind == OTHER and not keeps[r]):
                for w in ((q,) if kind == H else wires[r]):
                    value[w], odd[w] = 1 << fresh[0], 0
                    fresh[0] += 1
        return total
    if not _equal_phases(phases(a), phases(b)):
        raise ValueError("parity: a fold changed the phase of a parity")


def _map(ops):
    """(rows and constants of the wires that change, phase polynomial) of CNOTs, CZs, X and rotations."""
    rows, odd, total = {}, {}, {}

    def turn(parity, flip, angle):
        total[parity] = total.get(parity, 0.0) + (-angle if flip else angle)
    for kind, a, b, angle in ops:
        ra, oa = rows.get(a, 1 << a), odd.get(a, 0)
        if kind == RZ:
            turn(ra, oa, angle)
        elif kind == X:
            odd[a] = oa ^ 1
        elif kind in (CX, CZ):
            rb, ob = rows.get(b, 1 << b), odd.get(b, 0)
            if kind == CX:
                rows[b], odd[b] = ra ^ rb, oa ^ ob
            else:                                      # (-1)^(ab), with ab = (a + b - (a xor b)) / 2
                turn(ra, oa, math.pi / 2)
                turn(rb, ob, math.pi / 2)
                turn(ra ^ rb, oa ^ ob, -math.pi / 2)
        else:
            raise ValueError("parity: a gate that does not belong in a region")
    return {q: r for q, r in rows.items() if r != 1 << q}, {q for q, x in odd.items() if x}, total


def _regions(a, cuts_a, b, cuts_b):
    if len(cuts_a) != len(cuts_b):
        raise ValueError("parity: regions are missing")
    i = j = 0
    for (i0, i1), (j0, j1) in zip([*cuts_a, (len(a), len(a))], [*cuts_b, (len(b), len(b))]):
        if a[i:i0] != b[j:j0]:
            raise ValueError("parity: a change outside the regions")
        (rows, odd, phases), (rows2, odd2, phases2) = _map(a[i0:i1]), _map(b[j0:j1])
        if rows != rows2 or odd != odd2 or not _equal_phases(phases, phases2):
            raise ValueError("parity: a region does something else")
        i, j = i1, j1
