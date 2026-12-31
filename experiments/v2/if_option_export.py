"""Dynamic circuits for if_option_test.py, as DIR/LIBRARY/FAMILY-SIZE.json, .qpy or .qasm (formats as in dynamic_test_export.py).

Every conditional comes from the code of a public library, generator or collection, not from ours. No family below was compiled by any version of ours before, except that the two generators of random circuits are
used with new seeds, and that Fourier transform and phase estimation were in the first suite, from other sources and at other sizes (qlin does well on them).

  qiskit      Qiskit's own random_circuit with conditional=True: conditions on whole registers
  bqcp        the random dynamic circuits of the authors of branch-aware constant propagation (1nnocenzo/bqcp), new sizes and seeds, with and without else parts
  dynamarq    its Fourier transform, partial Fourier transform, phase estimation and GHZ states
  veriq       the folder dynamic of Veri-Q/Benchmark
  qasmbench   the small circuits with a condition that no earlier test had
  qlin        the example programs that qlin's authors converted from jeff, if they have a condition and no loop
  graphix     graphix 0.4.1: other programs as measurement patterns
  qualtran    qualtran 0.7.0: other bloqs whose ANDs are undone by a measurement
  pennylane   pennylane 0.45.1: other templates of that kind

  python experiments/v2/if_option_export.py --library NAME --out DIR [--root CLONE]
"""
import argparse
import json
import math
import os
import re
import sys

import dynamic_test_export as E

seed_of = lambda name: E.seed_of("if_option/" + name)            # noqa: E731


def qiskit(root):
    from qiskit.circuit.random import random_circuit
    for n in (3, 4, 5, 6, 7, 8):
        for k in range(4):
            yield f"qiskit_random_{n}", k, lambda n=n, k=k: random_circuit(n, n + 2 * k, max_operands=2, measure=True, conditional=True, reset=k % 2 == 1,
                                                                             seed=seed_of(f"qiskit/{n}/{k}"))


def bqcp(root):
    sys.path.insert(0, os.path.join(root, "circuit_generator"))
    from dynamic_random_circuit import random_circuit
    for n in (3, 4, 5, 6, 7, 8):
        for k in range(4):
            yield f"bqcp_random_{n}", k, lambda n=n, k=k: random_circuit(
                n, 2 * n + 2 * k, max_operands=2, measure=True, conditional=True, reset=True, max_ops_per_branch=3, prob_conditional_layer=0.4,
                prob_else_branch=0.5 * (k % 2), seed=seed_of(f"bqcp/{n}/{k}"))


def dynamarq(root):
    sys.path.insert(0, root)
    from dynamarq.benchmarks.algorithms.IPE import IPE
    from dynamarq.benchmarks.algorithms.PartialQFT import PartialQFT
    from dynamarq.benchmarks.algorithms.QFT import QFT
    from dynamarq.benchmarks.states.GHZ import GHZ
    from dynamarq.benchmarks.states.GHZReset import GHZReset

    def first(b):
        c = b.qiskit_circuits(mcm=True)
        return E.plain(c[0] if isinstance(c, list) else c)
    for n in (4, 5, 6, 7):
        yield "phase_estimation", n, lambda n=n: first(IPE(2 * (seed_of(f"ipe/{n}") % 2 ** (n - 1)) + 1, n))
    for n in (3, 5, 6, 7):
        yield "fourier", n, lambda n=n: first(QFT(n))
    for n in (4, 6, 8, 9):
        yield "partial_fourier", n, lambda n=n: first(PartialQFT(n))
    for n in (6, 7, 9, 13):
        yield "ghz", n, lambda n=n: first(GHZ(n))
        if n % 2:
            yield "ghz_reset", n, lambda n=n: first(GHZReset(n))


def veriq(root):
    for f in ("bitflip_code", "phaseflip_code", "state_injection_S", "state_injection_T", "teleportation"):
        yield "veriq_" + f, 1, os.path.join(root, "dynamic", f"dqc_{f}.qasm")
    for f in ("pe", "qft"):
        for n in (4, 5, 6, 7, 8, 9):
            path = os.path.join(root, "dynamic", f, f"dqc_{f}_{n}.qasm")
            if os.path.exists(path):
                yield "veriq_" + f, n, path


def qasmbench(root):
    for f in ("inverseqft_n4", "ipea_n2", "qec_sm_n5"):
        yield "qasmbench_" + f.rsplit("_", 1)[0], f.rsplit("_n", 1)[1], os.path.join(root, "small", f, f + ".qasm")


def qlin(root):
    sys.path.insert(0, os.path.join(root, "bench"))
    import qlin_qiskit as Q
    folder = os.path.join(root, "benchmarks", "jeff")
    for f in sorted(os.listdir(folder)):
        if f.endswith(".qlin") and f != "teleportation.qlin":    # that one was in the blind test
            with open(os.path.join(folder, f)) as fh:
                text = fh.read()
            if re.search(r"^\s*if ", text, re.M) and not re.search(r"^\s*loop", text, re.M):
                name, n = f[:-5].rsplit("_", 1)
                yield "jeff_" + name.replace("-", "_"), n, lambda f=f: Q.to_qiskit(json.loads(Q.qlin("json", os.path.join(folder, f))), switch_as_if=True)


def graphix(root):
    import numpy as np
    from graphix import Circuit
    written = E.graphix_writer()

    def ghz(n):
        c = Circuit(n)
        c.h(0)
        for q in range(n - 1):
            c.cnot(q, q + 1)
        for q in range(n):
            c.rx(q, 0.3)
        return c

    def qaoa(n):
        c, (a, b) = Circuit(n), np.random.default_rng(seed_of(f"qaoa/{n}")).uniform(0.1, 0.9, 2)
        for q in range(n):
            c.h(q)
        for q in range(n - (n == 2)):
            c.rzz(q, (q + 1) % n, a)
        for q in range(n):
            c.rx(q, b)
        return c

    def layers(n):
        c = Circuit(n)
        for part in range(2):
            for q in range(n):
                c.h(q)
            for q in range(0, n - 1, 2):
                c.h(q + 1)
                c.cnot(q, q + 1)
                c.h(q + 1)
            for q in range(n):
                c.rz(q, 0.25)
        for q in range(n):
            c.h(q)
        return c

    def swap_test(_):
        c = Circuit(3)
        c.h(0)
        c.ry(1, 0.35)
        c.ry(2, 0.6)
        c.cnot(2, 1)
        c.ccx(0, 1, 2)
        c.cnot(2, 1)
        c.h(0)
        return c
    for name, sizes, f in (("pattern_ghz", (3, 4, 5), ghz), ("pattern_qaoa", (2, 3, 4), qaoa), ("pattern_layers", (2, 4), layers), ("pattern_swap_test", (3,), swap_test)):
        for n in sizes:
            for ahead in (False, True):
                yield name, f"{n}{'_ahead' if ahead else ''}", lambda f=f, n=n, a=ahead: written(f(n), a)


def qualtran(root):
    from qualtran import QUInt
    from qualtran.bloqs import arithmetic as A
    written = E.qualtran_writer()
    for name, sizes, make in (
            ("subtract_from", (2, 3), lambda n: written(A.SubtractFrom(QUInt(n)))), ("negate", (2, 3, 4), lambda n: written(A.Negate(QUInt(n)))),
            ("less_than_equal", (2,), lambda n: written(A.LessThanEqual(n, n))), ("greater_than_ab", (2,), lambda n: written(A.GreaterThan(n, n))),
            ("hamming_weight", (3, 4, 5), lambda n: written(A.HammingWeightCompute(n), True)),
            ("controlled_greater_than", (2,), lambda n: written(A.CLinearDepthGreaterThan(QUInt(n))))):
        for n in sizes:
            yield "qualtran_" + name, n, lambda f=make, n=n: f(n)


def pennylane(root):
    import pennylane as qml
    written = E.pennylane_writer()

    def lookup(n):
        c, data = math.ceil(math.log2(n)), [[(seed_of(f"lookup/{n}/{i}") >> b) & 1 for b in range(2)] for i in range(n)]
        qml.QROM(data, range(c), range(c, c + 2), range(c + 2, 2 * c + 1), clean=True)

    def and_ladder(n):
        """AND of n bits onto a rotation, then undone"""
        with qml.queuing.QueuingManager.stop_recording():
            ands = [qml.TemporaryAND([0, 1, n])] + [qml.TemporaryAND([n + i - 2, i, n + i - 1]) for i in range(2, n)]
        for a in ands:
            qml.apply(a)
        qml.RZ(0.7, 2 * n - 2)
        for a in reversed(ands):
            qml.adjoint(a)

    def constant_adder(n):
        """the state 5 loaded, added and unloaded"""
        for q in (0, n - 1):
            qml.X(q)
        qml.SemiAdder(range(n), range(n, 2 * n + 1), range(2 * n + 1, 3 * n + 1))
        for q in (0, n - 1):
            qml.X(q)

    def toffoli(n):
        qml.MultiControlledX(range(n + 1), work_wires=range(n + 1, 2 * n), work_wire_type="zeroed")
    for name, sizes, f in (("lookup", (3, 4, 6, 8), lookup), ("and_ladder", (2, 3, 4, 5), and_ladder), ("wide_adder", (2, 3), constant_adder),
                           ("toffoli", (3, 4, 5), toffoli)):
        for n in sizes:
            yield "pennylane_" + name, n, lambda f=f, n=n: written(lambda: f(n))


LIBRARIES = {f.__name__: f for f in (qiskit, bqcp, dynamarq, veriq, qasmbench, qlin, graphix, qualtran, pennylane)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", required=True, choices=LIBRARIES)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", help="clone of the repository, for dynamarq, bqcp, veriq, qasmbench and qlin")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for family, size, make in LIBRARIES[a.library](a.root and os.path.abspath(a.root)):
        stem = os.path.join(a.out, f"{family}-{size}")
        try:
            circ = make if isinstance(make, str) else make()
            if isinstance(circ, str):
                with open(circ) as fh, open(stem + ".qasm", "w") as out:
                    out.write(fh.read())
            elif isinstance(circ, E.Ops):
                with open(stem + ".json", "w") as fh:
                    json.dump(circ.json(), fh)
                print(family, size, circ.qubits, "qubits", len(circ.ops), "operations", sum(o[0] == "if" for o in circ.ops), "conditionals", flush=True)
            else:
                from qiskit import qpy
                with open(stem + ".qpy", "wb") as fh:
                    qpy.dump(circ, fh)
                print(family, size, circ.num_qubits, "qubits", circ.size(), "operations", circ.count_ops().get("if_else", 0), "conditionals", flush=True)
        except Exception as e:
            print("FAILED", family, size, f"{type(e).__name__}: {e}"[:160].replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()
