"""Rules for feed-forward: the shortest CX circuit for a known phase, by a search in which phases are free.

The rule tables count operations, so a phase costs as much as a CX, although it takes no time on the device. The cheapest circuit without feed-forward for

    measure q -> c ; if c: rz(a) r

has six operations and is out of reach at five, but it has only two CX. Here a circuit is a network of CX with a phase allowed on every wire at every
step, and networks are listed by their number of CX alone.

A piece is: some qubits are measured, and a diagonal gate on other qubits depends on the results. Its phase on the basis state x is f(x), and only the part of
f that is not a function of the measured qubits alone matters (a phase that depends on a measured value is a phase of a whole branch). f is written as a sum
of angle * parity, over parities of the qubits. A network gives exactly the f whose parities all appear on some wire at some step, with the phases read off
one by one. So the cheapest circuit for f is the shortest closed CX walk that visits all parities of f, and breadth-first search finds it.

What is put in is deferred measurement itself: a measured bit equals the value on its qubit's wire, so f is known before the search. The search only finds the
shortest circuit for f, a known problem (Amy, Azimzadeh and Mosca, arXiv 1712.01859).

terms          f of "if g(bits): D on targets" as {parity (a bit mask): coefficient}, exact fractions.
shortest       the shortest network for a set of parities; complete, so no network with fewer CX exists (for the same wires, without extra qubits).
prove          exact check of a rule for every angle: f of the network equals f of the piece on every basis state, as linear forms in the angles.
discover       all pieces with up to `bits` measured qubits and `targets` target qubits.
"""
import ctypes
import functools
import hashlib
import itertools
import os
import subprocess
import tempfile
from fractions import Fraction

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "walk.c")


@functools.lru_cache(maxsize=None)
def _library():
    """The compiled walk, or None without a C compiler (then the same search runs in Python, slowly on four wires)."""
    with open(SOURCE, "rb") as fh:
        name = "walk-" + hashlib.sha256(fh.read()).hexdigest()[:12]
    path = os.path.join(tempfile.gettempdir(), name + (".dll" if os.name == "nt" else ".so"))
    if not os.path.exists(path):
        for cc in (["cc"], ["gcc"], ["clang"], ["zig", "cc"]):
            part = f"{path}.{os.getpid()}"
            try:
                subprocess.run([*cc, "-O2", "-shared", "-fPIC", SOURCE, "-o", part], check=True, capture_output=True)
                os.replace(part, path)
                break
            except (OSError, subprocess.CalledProcessError):
                continue
        else:
            return None
    lib = ctypes.CDLL(path)
    lib.walk.argtypes, lib.walk.restype = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)], ctypes.c_int
    return lib


def multiply(a, b):
    """The product of two sums of parities: p_S p_R = (p_S + p_R - p_(S^R)) / 2. The key 0 is the constant 1."""
    out = {}
    for s, x in a.items():
        for r, y in b.items():
            z = Fraction(x) * Fraction(y)
            for key, w in (((s | r, z),) if not s or not r else ((s, z / 2), (r, z / 2), (s ^ r, -z / 2)) if s != r else ((s, z),)):
                out[key] = out.get(key, 0) + w
    return {k: v for k, v in out.items() if v}


@functools.lru_cache(maxsize=None)
def fourier(values):
    """A function of k bits, as its 2^k values, as a sum of parities {mask: coefficient}; mask 0 is the constant."""
    n, out = len(values), {}
    for s in range(n):
        x = Fraction(sum(v * (-1) ** (s & i).bit_count() for i, v in enumerate(values)), n)        # coefficient of (-1)^parity = 1 - 2 parity
        if s:
            out[s] = out.get(s, 0) - 2 * x
        out[0] = out.get(0, 0) + x
    return {k: v for k, v in out.items() if v}


def terms(truth, bits, diagonal, measured):
    """f of "if g: D": g by its truth table over `bits` (a mask per bit: the wire that holds it), D as {parity mask: coefficient}; without the terms on measured wires alone."""
    g = {}
    for s, x in fourier(tuple(truth)).items():
        mask = functools.reduce(lambda a, b: a ^ b, (b for i, b in enumerate(bits) if s >> i & 1), 0)
        if mask or not s:
            g[mask] = g.get(mask, 0) + x
    return {k: v for k, v in multiply({k: v for k, v in g.items() if v}, diagonal).items() if k & ~measured}


@functools.lru_cache(maxsize=None)
def shortest(n, need, most=14):
    """The shortest closed network on n wires in which every parity of `need` appears: [(control, target), ...], or None. Breadth-first over
    (what each wire holds, which parities are done)."""
    need = sorted(p for p in need if p.bit_count() > 1)
    index = {p: 1 << i for i, p in enumerate(need)}
    home, full = tuple(1 << w for w in range(n)), (1 << len(need)) - 1
    came, layer = {(home, 0): None}, [(home, 0)]
    if not need:
        return ()
    if n <= 4 and _library():
        steps = (ctypes.c_int * most)()
        k = _library().walk(n, (ctypes.c_int * len(need))(*need), len(need), most, steps)
        if k != -2:
            return None if k < 0 else tuple((m >> 2, m & 3) for m in steps[:k])
    for _ in range(most):
        new = []
        for state in layer:
            wires, done = state
            for c, t in itertools.permutations(range(n), 2):
                held = wires[c] ^ wires[t]
                nxt = (wires[:t] + (held,) + wires[t + 1:], done | index.get(held, 0))
                if nxt in came:
                    continue
                came[nxt] = (state, (c, t))
                if nxt == (home, full):
                    path = []
                    while came[nxt] is not None:
                        nxt, step = came[nxt]
                        path.append(step)
                    return tuple(reversed(path))
                new.append(nxt)
        layer = new
    return None


def network(n, f):
    """The circuit of f: [("cx", c, t) or ("phase", wire, coefficient)], phases as soon as their parity is on a wire."""
    path = shortest(n, frozenset(f))
    if path is None:
        return None
    left, wires, out = dict(f), [1 << w for w in range(n)], []

    def put(w):
        if wires[w] in left:
            out.append(("phase", w, left.pop(wires[w])))
    for w in range(n):
        put(w)
    for c, t in path:
        wires[t] ^= wires[c]
        out.append(("cx", c, t))
        put(t)
    return out


def prove(n, measured, truth, bits, diagonal, circuit):
    """Exact, for every angle: on each basis state the circuit gives the piece's phase, up to one that depends on the measured wires alone, and the state itself."""
    differ = {}
    for x in range(1 << n):
        v, got = x, Fraction(0)
        for op in circuit:
            if op[0] == "cx":
                v ^= (v >> op[1] & 1) << op[2]
            else:
                got += op[2] * (v >> op[1] & 1)
        on = truth[sum(((x & b).bit_count() & 1) << i for i, b in enumerate(bits))]
        want = sum((c * ((x & p).bit_count() & 1) for p, c in diagonal.items()), Fraction(0)) if on else Fraction(0)
        if v != x or differ.setdefault(x & measured, got - want) != got - want:
            return False
    return True


GATES = {"rz": (1, {1: Fraction(1)}), "rzz": (2, {3: Fraction(1)}), "cp": (2, {1: Fraction(1, 2), 2: Fraction(1, 2), 3: Fraction(-1, 2)})}      # angle = 1 unit


def discover(bits=2, most=14):
    """[{bits, truth, gate, cx, circuit}] for every condition that depends on all of its bits and every diagonal gate above."""
    found = []
    for k in range(1, bits + 1):
        for truth in itertools.product((0, 1), repeat=1 << k):
            if any(all(truth[i] == truth[i ^ 1 << b] for i in range(1 << k)) for b in range(k)):
                continue                                               # does not depend on bit b
            for name, (width, d) in GATES.items():
                n, measured = k + width, (1 << k) - 1
                diagonal, held = {p << k: c for p, c in d.items()}, [1 << b for b in range(k)]
                f = terms(truth, held, diagonal, measured)
                circuit = network(n, f) if shortest(n, frozenset(f), most) is not None else None
                if circuit is None:
                    continue
                if not prove(n, measured, truth, held, diagonal, circuit):
                    raise AssertionError("a rule failed its proof")
                found.append({"bits": k, "truth": truth, "gate": name, "cx": sum(op[0] == "cx" for op in circuit), "circuit": circuit})
    return found


if __name__ == "__main__":
    import time
    t = time.time()
    rules = discover()
    print(len(rules), "rules, all proved for every angle,", round(time.time() - t, 1), "s")
    for r in rules:
        print(r["bits"], "bit(s), truth", r["truth"], r["gate"], "->", r["cx"], "CX")
    print(next(r["circuit"] for r in rules if r["bits"] == 1 and r["gate"] == "rz" and r["truth"] == (0, 1)))
