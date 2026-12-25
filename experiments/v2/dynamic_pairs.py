"""Known circuits in a normal and a dynamic version: Kingston time with O3 and with the joint search.

A dynamic version uses mid-circuit measurement and feed-forward and gives the same output
distribution as the normal one. Seven tasks, each with every construction listed in TASKS:

  ghz      GHZ state. chain: MQT Bench's CX chain; middle: the same chain grown from its middle, half
           the depth; tree: grown from one qubit along a tree of Kingston's couplers. dyn_mqt: MQT Bench's constant-depth version (arXiv 2308.13065) as its code orders
           the gates; dyn_layers: the same gates written in two layers.
  qft      QFT, then measurement (MQT Bench qft). dyn: semiclassical QFT (MQT Bench dynamic_qft).
  qpe      phase estimation, exact phase (MQT Bench qpeexact). dyn: one phase qubit reused (iqpe).
  bv       Bernstein-Vazirani, hidden string 0101... (MQT Bench bv); middle: the oracle
           as a CX ladder both ways from the flag; tree: along a tree of Kingston's couplers. dyn_reuse: one input qubit
           measured, reset and reused; dyn_fanout: the oracle as one constant-depth fan-out.
  fanout   one control flips n-1 data qubits in arbitrary states. star: n-1 CX from the control; ladder:
           a CX ladder on a line; middle: the same both ways from the control;
           tree: along a tree of Kingston's couplers. dyn: constant depth with measured helper qubits.
  parity   exp(-i t Z...Z / 2) on n data qubits in arbitrary states. ladder: parity along a line and back;
           middle: from both ends to the middle and back. dyn: parity through measured helpers.
  mcx      X on one qubit controlled by n, with a tree of Toffolis on helpers. toffoli: the tree is
           uncomputed by Toffolis; dyn_toffoli: by X measurements and conditional CZ (arXiv 1709.06648).
           relative, dyn_relative: the same with relative-phase Toffolis (3 CX each instead of 6).

fanout, parity and mcx put a fixed random rotation on every data qubit first and another before the
final measurement, so that no version can use a known state or drop a correction.

Compared as in mapping_search.py (compare), whose arms, seeds and 4 extra passes are used unchanged.
Device time only.

  python experiments/v2/dynamic_pairs.py --part check               # all constructions of a task agree
  python experiments/v2/dynamic_pairs.py --part seeds --workers 4
  python experiments/v2/dynamic_pairs.py --part verify --workers 4  # exact simulation of small outputs
  python experiments/v2/dynamic_pairs.py --part summary
"""
import argparse
import gzip
import json
import math
import os
import statistics as st
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import numpy as np  # noqa: E402
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister  # noqa: E402
from qiskit.circuit.classical import expr  # noqa: E402
from qiskit.circuit.library import RCCXGate  # noqa: E402

import mapping_search as M  # noqa: E402
import physical_search as P  # noqa: E402

DIR = os.path.join(P.CKPT, "dynamic_pairs")
THETA = 0.7                                                            # parity's rotation angle


# ---------- building blocks ----------

def _xor(bits):
    e = expr.lift(bits[0])
    for b in bits[1:]:
        e = expr.bit_xor(e, b)
    return e


def _if(qc, bits, gate, q):
    """gate on q when the XOR of bits is 1."""
    if bits:
        with qc.if_test((bits[0], 1) if len(bits) == 1 else _xor(bits)):
            getattr(qc, gate)(q)


def _rotations(qc, data, rng):
    for q in data:
        qc.ry(rng.uniform(0.3, 2.8), q)
        qc.rz(rng.uniform(0.3, 2.8), q)


def _cat(qc, source, helpers, links, bits):
    """helpers[i] becomes source XOR (XOR of bits[:i+1]), in constant depth: each link qubit measures
    the parity of its two neighbours in source, helpers[0], helpers[1], ... With source None the
    chain starts at helpers[0], and helpers[i] is helpers[0] XOR (XOR of bits[:i])."""
    qc.h(helpers)
    chain = ([] if source is None else [source]) + list(helpers)
    for a, k in zip(chain, links):
        qc.cx(a, k)
    for a, k in zip(chain[1:], links):
        qc.cx(a, k)
    qc.measure(links, bits)


def _fanout(qc, control, targets, tag=""):
    """CX from control onto every target, in constant depth (2 helpers per target)."""
    n = len(targets)
    a, k = QuantumRegister(n, "a" + tag), QuantumRegister(n, "k" + tag)
    x, z = ClassicalRegister(n, "x" + tag), ClassicalRegister(n, "z" + tag)
    for r in (a, k, x, z):
        qc.add_register(r)
    _cat(qc, control, a, k, x)
    for h, t in zip(a, targets):
        qc.cx(h, t)
    qc.h(a)
    qc.measure(a, z)
    for i, t in enumerate(targets):
        _if(qc, x[:i + 1], "x", t)
    _if(qc, z[:], "z", control)


# ---------- the constructions ----------

def _suite(name):
    def load(n, rng):
        from standard_suites import SUITES, _load
        return _load(os.path.join(SUITES, f"mqt_{name}_{n}.qpy"))
    return load


def ghz_middle(n, rng):
    qc, m = QuantumCircuit(n), n // 2
    qc.h(m)
    for i in range(m, n - 1):
        qc.cx(i, i + 1)
    for i in range(m, 0, -1):
        qc.cx(i, i - 1)
    qc.measure_all()
    return qc


def _kingston_tree(n):
    """CX gates (parent, child), in time order, that copy qubit 0 onto n - 1 others along Kingston's
    couplers: a breadth-first tree of the root with the fewest CX layers. Qubits are numbered in
    breadth-first order; the compiler is not told the layout."""
    from superopt.kingston import TARGET
    near = {q: set() for q in range(TARGET.num_qubits)}
    for a, b in TARGET["cz"]:
        near[a].add(b)
        near[b].add(a)

    def tree(root):
        order, parent = [root], {root: None}
        for v in order:
            for w in sorted(near[v]):
                if w not in parent:
                    parent[w] = v
                    order.append(w)
        order = order[:n]
        children, height = {v: [] for v in order}, {}
        for v in order[1:]:
            children[parent[v]].append(v)
        for v in reversed(order):                        # the deepest subtree is served first
            children[v].sort(key=lambda w: -height[w])
            height[v] = max([i + 1 + height[w] for i, w in enumerate(children[v])], default=0)
        return height[root], root, order, children

    _, root, order, children = min((tree(r) for r in near), key=lambda t: t[:2])
    layer, cx = {root: 0}, []
    for v in order:
        for i, w in enumerate(children[v]):
            layer[w] = layer[v] + i + 1
            cx.append((layer[w], order.index(v), order.index(w)))
    return [(a, b) for _, a, b in sorted(cx)]


def ghz_tree(n, rng):
    """The GHZ state grown outwards from one qubit along Kingston's couplers."""
    qc = QuantumCircuit(n)
    qc.h(0)
    for a, b in _kingston_tree(n):
        qc.cx(a, b)
    qc.measure_all()
    return qc


def ghz_layers(n, rng):
    """MQT Bench's ghz_dynamic, gate for gate, with the first CX gates in two layers."""
    q, out, mid = QuantumRegister(n, "q"), ClassicalRegister(n, "final_measurement"), ClassicalRegister(n // 2, "mid_measurement")
    qc = QuantumCircuit(q, out, mid)
    qc.h(range(0, n, 2))
    for i in range(0, n - 2, 2):
        qc.cx(i, i + 1)
    for i in range(2, n, 2):
        qc.cx(i, i - 1)
    for c, i in enumerate(range(1, n, 2)):
        qc.measure(i, mid[c])
        _if(qc, [mid[c]], "x", i)
    for i in range(2, n, 2):
        _if(qc, mid[:i // 2], "x", i)
    for i in range(0, n - 1, 2):
        qc.cx(i, i + 1)
    qc.measure(q, out)
    return qc


def bv_reuse(n, rng):
    """MQT Bench's bv with dynamic=True."""
    qc = QuantumCircuit(2, n - 1)
    qc.x(0)
    for i in range(n - 1):
        qc.h(1)
        if i % 2:
            qc.cz(1, 0)
        qc.h(1)
        qc.measure(1, i)
        if i < n - 2:
            qc.reset(1)
    return qc


def bv_middle(n, rng):
    """The same oracle as a CX ladder both ways from the flag."""
    out = ClassicalRegister(n - 1, "c")
    qc = QuantumCircuit(QuantumRegister(n, "q"), out)
    qc.x(0)
    _from_middle(qc, 0, [i + 1 for i in range(n - 1) if i % 2])
    qc.measure(range(1, n), out)
    return qc


def bv_tree(n, rng):
    """The same oracle as a CX tree from the flag along Kingston's couplers."""
    out = ClassicalRegister(n - 1, "c")
    qc = QuantumCircuit(QuantumRegister(n, "q"), out)
    qc.x(0)
    _from_tree(qc, 0, [i + 1 for i in range(n - 1) if i % 2])
    qc.measure(range(1, n), out)
    return qc


def bv_fanout(n, rng):
    """H, CZ with the flag, H on an input qubit is a CX from the flag: the oracle is a fan-out."""
    out = ClassicalRegister(n - 1, "c")
    qc = QuantumCircuit(QuantumRegister(n, "q"), out)
    qc.x(0)
    _fanout(qc, qc.qubits[0], [qc.qubits[i + 1] for i in range(n - 1) if i % 2])
    qc.measure(range(1, n), out)
    return qc


def _data_task(core):
    """core(qc, data) between fixed random rotations and measurements of the n data qubits."""
    def build(n, rng):
        q, out = QuantumRegister(n, "d"), ClassicalRegister(n, "out")
        qc = QuantumCircuit(q, out)
        _rotations(qc, q, rng)
        core(qc, list(q))
        _rotations(qc, q, rng)
        qc.measure(q, out)
        return qc
    return build


def fan_star(qc, d):
    for t in d[1:]:
        qc.cx(d[0], t)


def fan_ladder(qc, d):
    for i in range(len(d) - 2, 0, -1):
        qc.cx(d[i], d[i + 1])
    for i in range(len(d) - 1):
        qc.cx(d[i], d[i + 1])


def _from_middle(qc, control, targets):
    """Fan-out by a CX ladder on a line with the control in its middle: half the depth."""
    m = len(targets) // 2
    for side in (targets[:m][::-1], targets[m:]):
        fan_ladder(qc, [control] + list(side))


def _from_tree(qc, control, targets):
    """Fan-out by CX along a tree of Kingston's couplers with the control at its root: inwards on the
    targets, then outwards from the control."""
    wires, cx = [control] + list(targets), _kingston_tree(len(targets) + 1)
    for a, b in reversed(cx):
        if a != 0:
            qc.cx(wires[a], wires[b])
    for a, b in cx:
        qc.cx(wires[a], wires[b])


def par_ladder(qc, d):
    n = len(d)
    for i in range(n - 1):
        qc.cx(d[i], d[i + 1])
    qc.rz(THETA, d[-1])
    for i in range(n - 2, -1, -1):
        qc.cx(d[i], d[i + 1])


def par_middle(qc, d):
    n, m = len(d), len(d) // 2
    steps = [(i, i + 1) for i in range(m)] + [(i, i - 1) for i in range(n - 1, m, -1)]
    for a, b in steps:
        qc.cx(d[a], d[b])
    qc.rz(THETA, d[m])
    for a, b in reversed(steps):
        qc.cx(d[a], d[b])


def par_dynamic(qc, d):
    """A cat state on helpers a collects the parity as a phase; all helpers but the first are measured
    in the X basis, the first turns into the parity, is rotated and measured in the X basis too."""
    n = len(d)
    a, k = QuantumRegister(n, "a"), QuantumRegister(n - 1, "k")
    x, z, m = ClassicalRegister(n - 1, "x"), ClassicalRegister(n - 1, "z"), ClassicalRegister(1, "m")
    for r in (a, k, x, z, m):
        qc.add_register(r)
    _cat(qc, None, a, k, x)
    for h, q in zip(a, d):
        qc.cz(h, q)
    qc.h(a[1:])
    qc.measure(a[1:], z)
    _if(qc, z[:], "z", a[0])
    qc.h(a[0])
    qc.rz(THETA, a[0])
    qc.h(a[0])
    qc.measure(a[0], m[0])
    for i, q in enumerate(d):
        _if(qc, [m[0]] + x[:i], "z", q)


def _mcx(dynamic, relative):
    def core(qc, d):
        layer, tree, controls, target = d[:-1], [], d[:-1], d[-1]
        h = QuantumRegister(len(controls) - 1, "h")
        qc.add_register(h)
        free = list(h)
        while len(layer) > 1:
            up = []
            for i in range(0, len(layer) - 1, 2):
                c = free.pop(0)
                if relative:                             # 3 CX instead of 6, right on a helper in |0>
                    qc.rccx(layer[i], layer[i + 1], c)
                    qc.sdg(c)
                else:
                    qc.ccx(layer[i], layer[i + 1], c)
                tree.append((layer[i], layer[i + 1], c))
                up.append(c)
            layer = up + layer[len(layer) // 2 * 2:]
        qc.cx(layer[0], target)
        if dynamic:
            bits = ClassicalRegister(len(tree), "u")
            qc.add_register(bits)
        for i, (a, b, c) in reversed(list(enumerate(tree))):
            if dynamic:
                qc.h(c)
                qc.measure(c, bits[i])
                with qc.if_test((bits[i], 1)):
                    qc.cz(a, b)
            elif relative:
                qc.s(c)
                qc.append(RCCXGate().inverse(), [a, b, c])
            else:
                qc.ccx(a, b, c)
    return core


# task: ({construction: builder}, sizes). Names starting with "dyn" are the dynamic versions.
TASKS = {
    "ghz": ({"chain": _suite("ghz"), "middle": ghz_middle, "tree": ghz_tree,
             "dyn_mqt": _suite("ghz_dynamic"), "dyn_layers": ghz_layers},
            (8, 16, 32, 64, 128)),
    "qft": ({"unitary": _suite("qft"), "dyn": _suite("dynamic_qft")}, (8, 16, 32)),
    "qpe": ({"unitary": _suite("qpeexact"), "dyn": _suite("iqpe")}, (8, 16, 32)),
    "bv": ({"star": _suite("bv"), "middle": bv_middle, "tree": bv_tree,
            "dyn_reuse": bv_reuse, "dyn_fanout": bv_fanout}, (8, 16, 32, 64, 128)),
    "fanout": ({"star": _data_task(fan_star), "ladder": _data_task(fan_ladder),
                "middle": _data_task(lambda qc, d: _from_middle(qc, d[0], d[1:])),
                "tree": _data_task(lambda qc, d: _from_tree(qc, d[0], d[1:])),
                "dyn": _data_task(lambda qc, d: _fanout(qc, d[0], d[1:]))}, (8, 16, 32, 48)),
    "parity": ({"ladder": _data_task(par_ladder), "middle": _data_task(par_middle), "dyn": _data_task(par_dynamic)},
               (8, 16, 32, 48)),
    # size: number of controls
    "mcx": ({"toffoli": lambda n, rng: _data_task(_mcx(False, False))(n + 1, rng),
             "relative": lambda n, rng: _data_task(_mcx(False, True))(n + 1, rng),
             "dyn_toffoli": lambda n, rng: _data_task(_mcx(True, False))(n + 1, rng),
             "dyn_relative": lambda n, rng: _data_task(_mcx(True, True))(n + 1, rng)}, (4, 8, 16, 32)),
}


def build(task, version, n, seed=0):
    return TASKS[task][0][version](n, np.random.default_rng([seed, n]))


def circuits(extra=()):
    """(key, path) of every construction that fits on Kingston, written as QPY on first use. extra:
    more (task, size) pairs."""
    from qiskit import qpy
    os.makedirs(DIR, exist_ok=True)
    out = []
    for task, (versions, sizes) in TASKS.items():
        for n in sizes + tuple(m for t, m in extra if t == task):
            for v in versions:
                key = f"{task}-{v}-{n}"
                path = os.path.join(DIR, key + ".qpy")
                if not os.path.exists(path):
                    qc = build(task, v, n)
                    if qc.num_qubits > 156:
                        continue
                    with open(path, "wb") as fh:
                        qpy.dump(qc, fh)
                out.append((key, path))
    return out


# ---------- exact simulation with mid-circuit operations ----------

def _value(e, bits, circ):
    """A classical expression (or a (bit or register, value) condition) on every branch."""
    find = lambda c: bits[:, circ.find_bit(c).index].astype(object)                             # noqa: E731
    reg = lambda r: sum(find(c) * (1 << i) for i, c in enumerate(r))                            # noqa: E731
    if isinstance(e, tuple):
        return (reg(e[0]) if isinstance(e[0], ClassicalRegister) else find(e[0])) == int(e[1])
    if isinstance(e, expr.Var):
        return reg(e.var) if isinstance(e.var, ClassicalRegister) else find(e.var)
    if isinstance(e, expr.Value):
        return np.full(len(bits), int(e.value), dtype=object)
    if isinstance(e, expr.Cast):
        return _value(e.operand, bits, circ)
    if isinstance(e, expr.Unary) and e.op.name == "LOGIC_NOT":
        return 1 - _value(e.operand, bits, circ).astype(bool).astype(int).astype(object)
    if isinstance(e, expr.Unary) and e.op.name == "BIT_NOT":
        ones = (1 << getattr(e.type, "width", 1)) - 1                 # a Bool has one bit
        return _value(e.operand, bits, circ).astype(int).astype(object) ^ ones
    a, b = _value(e.left, bits, circ), _value(e.right, bits, circ)
    return {"BIT_XOR": lambda: a ^ b, "BIT_AND": lambda: a & b, "BIT_OR": lambda: a | b,
            "LOGIC_AND": lambda: (a != 0) & (b != 0), "LOGIC_OR": lambda: (a != 0) | (b != 0),
            "EQUAL": lambda: a == b, "NOT_EQUAL": lambda: a != b}[e.op.name]()


class TooLarge(Exception):
    pass


def distribution(circ, outputs):
    """{values of the outputs clbits: probability}, exact, from |0...0>, on the qubits circ uses. A
    measurement whose qubit and bit are not used again is read off at the end; every other one splits
    the state into branches (psi: one row per branch, not normalized). TooLarge above 2^25 amplitudes."""
    from superopt.qiskit_fixes import condition_clbits
    used = sorted({circ.find_bit(q).index for inst in circ.data for q in inst.qubits if inst.operation.name != "barrier"})
    n = len(used)
    final, busy = {}, set()                              # instruction index -> (qubit, bit)
    for i in range(len(circ.data) - 1, -1, -1):
        inst = circ.data[i]
        op = inst.operation
        if op.name in ("barrier", "delay"):
            continue
        wires = set(inst.qubits) | set(inst.clbits)
        if op.name == "if_else":
            wires |= set(condition_clbits(op))
        elif op.name == "store":
            wires |= {op.lvalue.var} | {v.var for v in expr.iter_vars(op.rvalue)}
        if op.name == "measure" and not wires & busy:
            final[i] = (used.index(circ.find_bit(inst.qubits[0]).index), circ.find_bit(inst.clbits[0]).index)
        busy |= wires
    psi, bits = np.zeros((1, 2**n), complex), np.zeros((1, circ.num_clbits), np.uint8)
    psi[0, 0] = 1

    def fits(rows):
        if rows * 2**n > 2**25:
            raise TooLarge

    fits(1)

    def gate(rows, mat, qs):
        nonlocal psi
        k = len(qs)
        t = psi[rows].reshape([-1] + [2] * n)
        axes = [n - q for q in reversed(qs)]                        # axis 0 is the branch
        t = np.moveaxis(t, axes, range(1, k + 1))
        shape = t.shape
        t = np.einsum("ab,rbc->rac", mat, t.reshape(shape[0], 2**k, -1)).reshape(shape)
        psi[rows] = np.moveaxis(t, range(1, k + 1), axes).reshape(len(t), -1)

    def split(q, c, reset=False):
        nonlocal psi, bits
        fits(2 * len(psi))
        one = (np.arange(2**n) >> q) & 1 == 1
        p0, p1, b0, b1 = np.where(one, 0, psi), np.where(one, psi, 0), bits.copy(), bits.copy()
        if reset:
            p1 = np.roll(p1.reshape(len(p1), -1, 2, 2**q), 1, axis=2).reshape(p1.shape)
        else:
            b0[:, c], b1[:, c] = 0, 1
        psi, bits = np.concatenate([p0, p1]), np.concatenate([b0, b1])
        keep = (np.abs(psi)**2).sum(1) > 1e-13
        psi, bits = psi[keep], bits[keep]

    def run(cc, qmap, rows=None):
        for i, inst in enumerate(cc.data):
            if cc is circ and i in final:
                continue
            op, name = inst.operation, inst.operation.name
            if name in ("barrier", "delay"):
                continue
            qs = [qmap[cc.find_bit(q).index] for q in inst.qubits]
            if name == "measure":
                split(qs[0], circ.find_bit(inst.clbits[0]).index)
            elif name == "reset":
                split(qs[0], None, reset=True)
            elif name == "store":
                bits[:, circ.find_bit(op.lvalue.var).index] = _value(op.rvalue, bits, circ).astype(np.uint8)
            elif name == "if_else":
                hit = _value(op.condition, bits, circ).astype(bool)
                for block, sel in zip(op.blocks, (hit, ~hit)):
                    if block is not None and sel.any():
                        run(block, qs, np.flatnonzero(sel))          # blocks hold gates only
            else:
                gate(slice(None) if rows is None else rows, op.to_matrix(), qs)

    run(circ, {q: i for i, q in enumerate(used)})
    prob, groups, out = np.abs(psi)**2, {}, {}
    for i, row in enumerate(bits[:, outputs]):
        groups.setdefault(row.tobytes(), []).append(i)
    last = [(q, outputs.index(c)) for q, c in final.values() if c in outputs]
    code = sum((((np.arange(2**n) >> q) & 1) << j for j, (q, _) in enumerate(last)), np.zeros(2**n, int))
    for key, members in groups.items():
        total = np.bincount(code, prob[members].sum(0))
        row = np.frombuffer(key, np.uint8).copy()
        for v in np.flatnonzero(total > 1e-15):
            for j, (_, place) in enumerate(last):
                row[place] = v >> j & 1
            out[row.tobytes()] = out.get(row.tobytes(), 0.0) + float(total[v])
    return out


def distance(a, b):
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def output_bits(task, circ):
    """Indices of the bits that hold the task's result (not the mid-circuit ones)."""
    helper = {b for r in circ.cregs if r.name.rstrip("0123456789") in ("x", "z", "m", "u", "mid_measurement") for b in r}
    return [i for i, b in enumerate(circ.clbits) if b not in helper]


def check():
    """Every construction of a task gives the same distribution, on small sizes and 3 random draws of
    the rotations (for the QFT: random rotations are put before both)."""
    small = {"ghz": 8, "qft": 8, "qpe": 8, "bv": 8, "fanout": 4, "parity": 4, "mcx": 4}
    res = {}
    for task, (versions, _) in TASKS.items():
        for draw in range(3):
            ds = {}
            for v in versions:
                qc = build(task, v, small[task], draw)
                out = output_bits(task, qc)
                if task == "qft":
                    pre = qc.copy_empty_like()
                    _rotations(pre, pre.qubits, np.random.default_rng(draw))
                    qc = pre.compose(qc)
                ds[v] = distribution(qc, out)
            first = next(iter(versions))
            for v in versions:
                d = distance(ds[first], ds[v])
                res[f"{task}-{v}"] = max(res.get(f"{task}-{v}", 0), d)
    print(json.dumps(res, indent=1))
    if max(res.values()) > 1e-9:
        raise AssertionError("constructions differ")
    return res


def verify(key, path, seed, with_time=None):
    """Distance between the output distributions of the input and of the joint search's mapped output."""
    task = key.split("-")[0]
    pre = P.o3_circuit(key, path)
    if pre.num_qubits > 16:
        return {"key": key, "seed": seed, "skipped": True}
    bits = output_bits(task, pre)
    try:
        before = distribution(pre, bits)
        out, end, rep = M._joint(pre, seed)
        rules = min(rep["candidates"], key=lambda c: c["time"])
        return {"key": key, "seed": seed, "rules": rules["rules_after_routing"] or rules["version"] != "input",
                "distance": distance(before, distribution(out, bits))}
    except TooLarge:
        return {"key": key, "seed": seed, "skipped": True}


# ---------- runs ----------

def _path(part):
    return os.path.join(P.CKPT, f"dynamic_pairs_{part}.jsonl")


def _rows(part):
    if not os.path.exists(_path(part)):
        return []
    with open(_path(part)) as fh:
        return [r for r in map(json.loads, fh) if "error" not in r]


def run_part(part, seeds, workers, mem_gb, only=None):
    import multiprocessing as mp
    import hardware
    hardware.share_threads(workers)
    P._setup()
    # the dynamic fan-out and parity have 3 qubits per data qubit: a size small enough to simulate
    pick = [(k, p) for k, p in circuits((("fanout", 5), ("parity", 5)) if part == "verify" else ()) if not only or k in only]
    pick.sort(key=lambda kp: -int(kp[0].split("-")[-1]))
    done = {(r["key"], r["seed"]) for r in _rows(part)}
    func = verify if part == "verify" else M.compare
    todo = [(func, k, p, s, s < M.TIME_SEEDS and part == "seeds", mem_gb) for s in seeds for k, p in pick if (k, s) not in done]
    print(f"{part}: {len(todo)} runs", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(workers, maxtasksperchild=1) as pool, open(_path(part), "a") as fh:
        for i, r in enumerate(pool.imap_unordered(M._job, todo), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{time.time() - t0:7.0f} s  {i}/{len(todo)}  {r['key']} {r['seed']}  {r.get('error', r.get('distance', 'ok'))}", flush=True)


def summary():
    """results/dynamic_pairs.json: mean Kingston time (us) per circuit and arm, and, per task and size,
    the fastest normal and the fastest dynamic construction (by mean over seeds) under each arm.
    dynamic_cut is (normal - dynamic) / normal in %, seed by seed, with its 95% interval over seeds.
    o3_time ran on the first M.TIME_SEEDS seeds only, so its table compares on those seeds."""
    stored = os.path.join(P.RESULTS, "dynamic_pairs_rows.jsonl.gz")
    runs = _rows("seeds")
    if not runs:                                     # no checkpoint here: the published rows
        with gzip.open(stored, "rt") as fh:
            runs = [json.loads(line) for line in fh]
    rows = {}
    for r in runs:
        rows.setdefault(r["key"], {})[r["seed"]] = r
    arms, res = ("o3", "pass", "mapping", "joint", "o3_time"), {"runs": len(runs), "per_circuit": {}, "best": {}}
    times = lambda key, arm: {s: r[arm + "_ns"] / 1000 for s, r in rows[key].items() if arm + "_ns" in r}      # noqa: E731
    for key in sorted(rows):
        c = {"seeds": len(rows[key]), "o3_tries": [r["o3_time_tries"] for r in rows[key].values() if "o3_time_tries" in r]}
        for arm in arms:
            t = list(times(key, arm).values())
            c[arm + "_us"] = M._mean_ci(t) if t else None
        c["joint_cut"] = M._mean_ci([(r["o3_ns"] - r["joint_ns"]) / r["o3_ns"] * 100 for r in rows[key].values()])
        c["joint_s"] = round(st.mean(r["joint_s"] for r in rows[key].values()), 1)
        res["per_circuit"][key] = c
    for task, (versions, sizes) in TASKS.items():
        for n in sizes:
            row = {}
            for arm in arms:
                pick = {}
                for kind in ("normal", "dynamic"):
                    have = [(st.mean(t.values()), v, t) for v in versions if v.startswith("dyn") == (kind == "dynamic")
                            and f"{task}-{v}-{n}" in rows and (t := times(f"{task}-{v}-{n}", arm))]
                    if have:
                        pick[kind] = min(have, key=lambda h: h[0])
                row[arm] = {k: [round(m, 2), v] for k, (m, v, _) in pick.items()}
                if len(pick) == 2:
                    a, b = pick["normal"][2], pick["dynamic"][2]
                    row[arm]["dynamic_cut"] = M._mean_ci([(a[s] - b[s]) / a[s] * 100 for s in sorted(set(a) & set(b))])
            res["best"][f"{task}-{n}"] = row
    checked = [r for r in _rows("verify") if "distance" in r]
    out = os.path.join(P.RESULTS, "dynamic_pairs.json")
    if checked:
        res["verify"] = {"circuits": len(checked), "with_rules": sum(r["rules"] for r in checked),
                         "distance": {r["key"]: r["distance"] for r in checked}}
    elif os.path.exists(out):
        with open(out) as fh:
            res["verify"] = json.load(fh).get("verify")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    with open(stored, "wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as fh:
        for r in sorted(runs, key=lambda r: (r["key"], r["seed"])):
            fh.write((json.dumps(r) + "\n").encode())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["check", "seeds", "verify", "summary"])
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mem-gb", type=float, default=5.0)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    if args.part == "check":
        check()
    elif args.part == "summary":
        print(json.dumps(summary(), indent=1))
    else:
        run_part(args.part, [0] if args.part == "verify" else range(args.seeds), args.workers, args.mem_gb, args.only)


if __name__ == "__main__":
    main()
