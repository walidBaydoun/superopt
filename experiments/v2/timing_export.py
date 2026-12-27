"""Input circuits for the second timing test (timing_test_2.py, README Section 16.20). None was compiled or sent before. Written as DIR/NAME.json or .qpy.

  python timing_export.py --library qualtran --out DIR      # its own environment, as in dynamic_test_export.py
  python timing_export.py --library pennylane --out DIR
  python timing_export.py --library own --out DIR

qualtran, pennylane   the arithmetic of dynamic_test_export.py at sizes that no chip test had
own         mixed       random circuits: gates, readouts of one or several qubits, conditionals of one or two qubits with and without a CX inside, on new
                        and on old bits, resets, qubits used again after their readout. Every choice is drawn from the seed in the name.
            cnot_wire   a CNOT over a chain of helpers prepared in Bell pairs, corrected by one-bit conditionals
            cluster     one qubit's state moved along a cluster state by measurements, with rotations between the corrections
            and pauli_gadget, ghz_fusion, measured_uncompute, random_blocks of conditionals_export.py at new sizes and seeds
"""
import argparse
import json
import os
import random

import conditionals_export as X
import dynamic_test_export as E

QUALTRAN = {"add": (2, 3, 5), "controlled_add": (2, 4), "subtract": (3, 5), "add_constant": (3, 5), "greater_than": (3, 4), "less_than_constant": (4, 5), "qrom": (3, 5, 8),
            "multi_and": (3, 4, 6), "out_of_place_adder": (2, 4)}
PENNYLANE = {"semi_adder": (3, 4, 5), "controlled_semi_adder": (2, 4), "select": (4, 6)}
OWN = {"pauli_gadget": ((5, 2, 3), (7, 3, 3), (6, 5, 4)), "ghz_fusion": ((3, 4), (4, 3), (5, 2)), "measured_uncompute": ((5, 3), (4, 4)),
       "random_blocks": ((6, 4), (7, 3), (9, 5), (12, 3)), "cnot_wire": ((4,), (8,)), "cluster": ((3,), (6,))}
MIXED = 24


def mixed(seed, rng):
    from qiskit import QuantumCircuit
    n, rounds = rng.randint(3, 10), rng.randint(1, 6)
    qc, bits = QuantumCircuit(n, 3 * rounds), []
    gates, inside_cx, resets = rng.uniform(0.5, 2.5), rng.choice((0, 0.3, 0.7)), rng.choice((0, 0.5))
    for _ in range(rounds):
        for _ in range(round(gates * n)):
            if rng.random() < 0.5:
                qc.cx(*rng.sample(range(n), 2))
            else:
                getattr(qc, rng.choice(("h", "s", "t", "x")))(rng.randrange(n))
        read = rng.sample(range(n), rng.randint(1, min(3, n - 1)))
        for q in read:
            qc.measure(q, len(bits))
            bits.append(len(bits))
            if rng.random() < resets:
                qc.reset(q)
        for _ in range(rng.randint(1, 4)):
            b = rng.choice(bits[-len(read):] if rng.random() < 0.7 else bits)
            with qc.if_test((qc.clbits[b], 1)):
                if rng.random() < inside_cx:
                    qc.cx(*rng.sample(range(n), 2))
                else:
                    for q in rng.sample(range(n), rng.randint(1, 2)):
                        getattr(qc, rng.choice(("x", "z", "h", "s")))(q)
            if rng.random() < 0.4:
                qc.cx(*rng.sample(range(n), 2))
    return qc


def cnot_wire(k, rng):
    """Control 0, target k + 1, k helpers between them (k even)."""
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(k + 2, k)
    qc.ry(rng.uniform(0.1, 3), 0)
    qc.ry(rng.uniform(0.1, 3), k + 1)
    for q in range(1, k, 2):
        qc.h(q)
        qc.cx(q, q + 1)
    for q in range(0, k + 1, 2):
        qc.cx(q, q + 1)
    for q in range(1, k + 1):
        if q % 2 == 0:
            qc.h(q)
        qc.measure(q, q - 1)
    for q in range(1, k + 1):
        with qc.if_test((qc.clbits[q - 1], 1)):
            if q % 2:
                qc.x(k + 1)
            else:
                qc.z(0)
    return qc


def cluster(steps, rng):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(steps + 1, steps)
    qc.ry(rng.uniform(0.1, 3), 0)
    qc.h(range(1, steps + 1))
    for q in range(steps):
        qc.cz(q, q + 1)
    for q in range(steps):
        qc.rz(rng.uniform(0.1, 3), q)
        qc.h(q)
        qc.measure(q, q)
        with qc.if_test((qc.clbits[q], 1)):
            qc.x(q + 1)
    return qc


def own():
    for k in range(MIXED):
        yield f"mixed_{k}", lambda k=k: mixed(k, random.Random(X.seed_of(f"timing2/mixed-{k}")))
    for family, sizes in OWN.items():
        for size in sizes:
            name = f"{family}_{'_'.join(map(str, size))}"
            make = globals().get(family) or getattr(X, family)
            yield name, lambda f=make, s=size, n=name: f(*s, random.Random(X.seed_of(f"timing2/{n}")))


def library(name, sizes):
    seen = set()
    for family, _, make in getattr(E, name)(None):                # every entry can build its family at any size
        short = family.removeprefix(name + "_")
        if short not in seen:
            seen.add(short)
            for n in sizes[short]:
                yield f"{family}_{n}", lambda f=make, n=n: f(n=n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", required=True, choices=["qualtran", "pennylane", "own"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, make in {"qualtran": lambda: library("qualtran", QUALTRAN), "pennylane": lambda: library("pennylane", PENNYLANE), "own": own}[a.library]():
        try:
            circ = make()
        except Exception as e:
            print(name, f"{type(e).__name__}: {e}"[:200], flush=True)
            continue
        if isinstance(circ, E.Ops):
            with open(os.path.join(a.out, name + ".json"), "w") as fh:
                json.dump(circ.json(), fh)
        else:
            from qiskit import qpy
            with open(os.path.join(a.out, name + ".qpy"), "wb") as fh:
                qpy.dump(circ, fh)
        print(name, end=" ", flush=True)
    print()


if __name__ == "__main__":
    main()
