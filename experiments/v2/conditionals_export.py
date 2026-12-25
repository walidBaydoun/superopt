"""Circuits for conditionals_test.py: one conditional block acts on several qubits. Written as QPY files DIR/LIBRARY/FAMILY-SIZE.qpy.

  python conditionals_export.py --library dynamarq --root CLONE --out DIR/dynamarq     # its own environment, as in dynamic_test_export.py
  python conditionals_export.py --library textbook --out DIR/textbook

dynamarq   fan-out and TFIM at sizes no earlier test had. These two families are the ones in which the gap was found.
textbook   written here from known constructions, at sizes chosen before anything ran:
           pauli_gadget    exp(-i t/2 Z...Z) on random sets of k qubits: the parity goes to a helper, which is measured in the X basis; on 1, Z on all k
           ghz_fusion      GHZ blocks prepared side by side and joined by parity measurements; on 1, X on the whole next block
           logical_teleport  a repetition-code qubit teleported with transversal gates; logical X is X on the whole block, logical Z one Z
           measured_uncompute  a sum of k qubits' parity used as the control of a rotation and removed by a measurement; on 1, Z on all k
           random_blocks   random gates, measurements and conditional blocks on 2 to 4 qubits
"""
import argparse
import hashlib
import os
import random
import sys

SIZES = {"pauli_gadget": ((4, 3, 3), (5, 3, 4), (6, 4, 3), (8, 4, 4)), "ghz_fusion": ((2, 3), (3, 2), (3, 3), (4, 4)),
         "logical_teleport": ((2,), (3,), (5,)), "measured_uncompute": ((3, 2), (4, 2), (6, 2)), "random_blocks": ((5, 1), (6, 2), (8, 3), (10, 4))}


def seed_of(name):
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)


def dynamarq(root):
    sys.path.insert(0, root)
    from dynamarq.benchmarks.algorithms.TFIM import TFIM
    from dynamarq.benchmarks.gates.Fanout import Fanout

    from dynamic_test_export import plain
    for n in (6, 7, 9, 10, 11, 12):
        yield "fanout", n, lambda n=n: plain(Fanout(n, 1).qiskit_circuits(mcm=True)[0])

    def tfim(n, steps):
        model = TFIM(3, 2)                                       # it only accepts a fixed list of sizes; nothing else depends on them
        model.n, model.steps = n, steps
        return plain(model.qiskit_circuits(mcm=True)[0])
    for n, steps in ((3, 3), (3, 4), (4, 2), (4, 3), (5, 3), (6, 2)):
        yield "tfim", f"{n}_{steps}", lambda n=n, s=steps: tfim(n, s)


def pauli_gadget(n, k, terms, rng):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n + 1, terms)
    qc.h(range(n))
    for t in range(terms):
        on = sorted(rng.sample(range(n), k))
        qc.reset(n)
        for q in on:
            qc.cx(q, n)
        qc.rz(rng.uniform(0.1, 3), n)
        qc.h(n)
        qc.measure(n, t)
        with qc.if_test((qc.clbits[t], 1)):
            qc.z(on)
        for q in range(n):
            qc.rx(rng.uniform(0.1, 3), q)
    return qc


def ghz_fusion(blocks, size, rng):
    from qiskit import QuantumCircuit
    n = blocks * size
    qc = QuantumCircuit(n + blocks - 1, blocks - 1)
    first = [b * size for b in range(blocks)]
    qc.h(first)
    for step in range(size - 1):
        for f in first:
            qc.cx(f + step, f + step + 1)
    for b in range(blocks - 1):
        qc.cx(first[b] + size - 1, n + b)
        qc.cx(first[b + 1], n + b)
        qc.measure(n + b, b)
    for b in range(blocks - 1):                                  # block by block, so each bit flips every later block
        with qc.if_test((qc.clbits[b], 1)):
            qc.x(range(first[b + 1], n))
    return qc


def logical_teleport(d, rng):
    """Blocks a (the state), b and c (a logical Bell pair), d qubits each. Logical X = X on all, logical Z = Z on one."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr
    qc = QuantumCircuit(3 * d, 2 * d)
    a, b, c = (list(range(i * d, (i + 1) * d)) for i in range(3))
    qc.ry(rng.uniform(0.1, 3), a[0])
    qc.rz(rng.uniform(0.1, 3), a[0])
    for q in range(1, d):
        qc.cx(a[q - 1], a[q])
    qc.h(b[0])
    for q in range(1, d):
        qc.cx(b[q - 1], b[q])
    for x, y in ((b, c), (a, b)):
        for q in range(d):
            qc.cx(x[q], y[q])
    qc.measure(b, range(d))
    qc.h(a)                                                      # logical X of the block is read from all its qubits
    qc.measure(a, range(d, 2 * d))
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(c)
    parity = expr.lift(qc.clbits[d])
    for q in range(1, d):
        parity = expr.bit_xor(parity, qc.clbits[d + q])
    with qc.if_test(parity):
        qc.z(c[0])
    return qc


def measured_uncompute(k, rounds, rng):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(k + 2, rounds)
    qc.h(range(k))
    for r in range(rounds):
        qc.reset(k)
        for q in range(k):
            qc.cx(q, k)
        qc.crx(rng.uniform(0.1, 3), k, k + 1)
        qc.h(k)
        qc.measure(k, r)
        with qc.if_test((qc.clbits[r], 1)):
            qc.z(range(k))
        for q in range(k):
            qc.ry(rng.uniform(0.1, 3), q)
    return qc


def random_blocks(n, rounds, rng):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n, rounds)
    for r in range(rounds):
        for _ in range(2 * n):
            if rng.random() < 0.5:
                qc.cx(*rng.sample(range(n), 2))
            else:
                getattr(qc, rng.choice(("h", "s", "t", "x")))(rng.randrange(n))
        m = rng.randrange(n)
        qc.measure(m, r)
        with qc.if_test((qc.clbits[r], 1)):
            for q in rng.sample([q for q in range(n) if q != m], rng.randint(2, 4)):
                getattr(qc, rng.choice(("x", "z", "y")))(q)
        qc.reset(m)
    return qc


def textbook(_):
    for family, sizes in SIZES.items():
        for size in sizes:
            name = "_".join(map(str, size))
            yield family, name, lambda f=family, s=size, n=name: globals()[f](*s, random.Random(seed_of(f"conditionals/{f}-{n}")))


def main():
    from qiskit import qpy
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", required=True, choices=["dynamarq", "textbook"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--root")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for family, size, make in {"dynamarq": dynamarq, "textbook": textbook}[a.library](a.root):
        circ = make()
        with open(os.path.join(a.out, f"{family}-{size}.qpy"), "wb") as fh:
            qpy.dump(circ, fh)
        print(family, size, circ.num_qubits, "qubits", circ.size(), "operations", flush=True)


if __name__ == "__main__":
    main()
