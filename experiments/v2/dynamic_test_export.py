"""Dynamic circuits of public libraries for dynamic_test.py, as FAMILY-SIZE.json or .qpy files.

A JSON file holds {"qubits", "bits", "ops"}; an operation is ["gate", name, parameters, qubits], ["measure", qubit, bit], ["reset", qubit] or
["if", bits, operations], done if an odd number of the bits is 1. The libraries need different environments,
so each is called on its own:

  dynamarq    the repository of the DynamarQ suite (needs qiskit-ibm-runtime, qiskit-aer, guppylang): long-range gates, spin chain
  bqcp        the random dynamic circuits of the authors of branch-aware constant propagation, a tool that qlin's authors test against
  mqt         mqt.bench 2.4.0
  cutting     qiskit-addon-cutting 0.10.1: a wire cut by a measurement and a new preparation, or a gate cut with measurements
  stim        stim 1.16.0: the memory experiment of the color code
  graphix     graphix 0.4.1: small programs as measurement patterns, each measured qubit steering later ones
  qualtran    qualtran 0.7.0: arithmetic and table lookup whose AND gates are undone by a measurement and a conditional CZ
  pennylane   pennylane 0.45.1: the same idea in its own decompositions
  openqasm    varteleport.qasm of the OpenQASM 3 repository, written out by hand below because it needs functions and a loop. Its other dynamic
              examples are not used: gateteleport.qasm never prepares its magic state, rus.qasm and msd.qasm measure inside a loop, and the
              rest are phase estimation, Fourier transform and the bit-flip code of the earlier tests

  python experiments/v2/dynamic_test_export.py --library NAME --out DIR [--root CLONE]
"""
import argparse
import json
import math
import os
import sys
import zlib


def seed_of(name):
    return zlib.crc32(name.encode())


class Ops:
    """The operations of a circuit in the format above."""

    def __init__(self, qubits=0, bits=0):
        self.qubits, self.bits, self.ops = qubits, bits, []

    def gate(self, name, *qubits, params=()):
        self.ops.append(["gate", name, [float(p) for p in params], [int(q) for q in qubits]])

    def measure(self, q):
        self.ops.append(["measure", int(q), self.bits])
        self.bits += 1
        return self.bits - 1

    def reset(self, q):
        self.ops.append(["reset", int(q)])

    def when(self, bits, *gates):
        """gates: (name, qubits...)"""
        self.ops.append(["if", bits, [["gate", g[0], [], [int(q) for q in g[1:]]] for g in gates]])

    def json(self):
        return {"qubits": self.qubits, "bits": self.bits, "ops": self.ops}


# ---------- libraries that build Qiskit circuits: written as QPY ----------

def plain(circ):
    """MidCircuitMeasure as an ordinary measurement, and no barriers."""
    from qiskit.circuit import Measure
    out = circ.copy_empty_like()
    for i in circ.data:
        if i.operation.name != "barrier":
            out.append(Measure() if i.operation.name.startswith("measure") else i.operation, i.qubits, i.clbits)
    return out


def dynamarq(root):
    sys.path.insert(0, root)
    from dynamarq.benchmarks.algorithms.TFIM import TFIM
    from dynamarq.benchmarks.gates.CNOTLadder import CNOTLadder
    from dynamarq.benchmarks.gates.Fanout import Fanout
    from dynamarq.benchmarks.gates.LongRangeCNOT import LongRangeCNOT
    from dynamarq.benchmarks.gates.LongRangeCNOTSparse import LongRangeCNOTSparse
    for name, make in (("fanout", lambda n: Fanout(n, 1)), ("cnot_ladder", lambda n: CNOTLadder(n, 1)),
                       ("long_range_cnot", lambda n: LongRangeCNOT(n, 1)), ("long_range_cnot_sparse", lambda n: LongRangeCNOTSparse(n, 1))):
        for n in (2, 3, 5, 6, 7, 8, 10, 12):
            yield name, n, lambda m=make, n=n: plain(m(n).qiskit_circuits(mcm=True)[0])
    for n, steps in ((3, 2), (3, 5), (5, 2), (5, 5), (10, 2)):
        yield "tfim", f"{n}_{steps}", lambda n=n, s=steps: plain(TFIM(n, s).qiskit_circuits(mcm=True)[0])


def bqcp(root):
    sys.path.insert(0, os.path.join(root, "circuit_generator"))
    from dynamic_random_circuit import random_circuit
    for n in (3, 4, 5, 6, 8, 10):
        yield "random_dynamic", n, lambda n=n: random_circuit(n, 2 * n, max_operands=2, measure=True, conditional=True, reset=True, max_ops_per_branch=4,
                                                             seed=seed_of(f"random_dynamic/{n}"))


def mqt(root):
    import random

    import numpy as np
    from mqt.bench import BenchmarkLevel, get_benchmark

    def make(name, n):
        random.seed(seed_of(f"{name}/{n}"))
        np.random.seed(seed_of(f"{name}/{n}"))
        return get_benchmark(name, BenchmarkLevel.ALG, n)
    for name, sizes in (("teleportation", (6, 9, 12)), ("shors_nine_qubit_code", (17,)), ("mlqae", (3, 5, 7)), ("quantum_metropolis", (5, 7))):
        for n in sizes:
            yield name, n, lambda name=name, n=n: make(name, n)


def cutting(root):
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import efficient_su2
    from qiskit_addon_cutting import cut_gates, cut_wires
    from qiskit_addon_cutting.instructions import CutWire
    from qiskit_addon_cutting.qpd import decompose_qpd_instructions

    def ansatz(n, s, wire=None):
        a = efficient_su2(n, reps=2, entanglement="linear")
        a = a.assign_parameters(np.random.default_rng(s).uniform(0, 2 * np.pi, a.num_parameters)).decompose()
        if wire is None:
            return a
        out, seen = QuantumCircuit(n), 0
        for i in a.data:                                         # cut this wire after its first gate with the qubit before it
            out.append(i.operation, [a.find_bit(q).index for q in i.qubits])
            if len(i.qubits) == 2 and a.find_bit(i.qubits[1]).index == wire:
                seen += 1
                if seen == 1:
                    out.append(CutWire(), [wire])
        return out

    def pick(circ, s):
        """One of the subexperiments that measure in the middle, chosen by the seed."""
        ids = [[k] for k, i in enumerate(circ.data) if "qpd" in i.operation.name]
        sizes = [len(circ.data[k].operation.basis.maps) for (k,) in ids]
        rng = np.random.default_rng(s)
        for _ in range(1000):
            out = decompose_qpd_instructions(circ, ids, [int(rng.integers(m)) for m in sizes])
            if any(i.operation.name.startswith(("measure", "reset")) for i in out.data):
                return out
        raise ValueError("no subexperiment with a measurement")

    def gate_cut(n, s):
        a = ansatz(n, s)
        return pick(cut_gates(a, [k for k, i in enumerate(a.data) if len(i.qubits) == 2 and a.find_bit(i.qubits[0]).index == n // 2 - 1])[0], s)

    def wire_cut(n, s):
        c = cut_wires(ansatz(n, s, n // 2))                      # a Move onto a new qubit
        return pick(cut_gates(c, [k for k, i in enumerate(c.data) if i.operation.name == "move"])[0], s)
    for n in (4, 6, 8, 10):
        yield "gate_cut", n, lambda n=n: gate_cut(n, seed_of(f"gate_cut/{n}"))
        yield "wire_cut", n, lambda n=n: wire_cut(n, seed_of(f"wire_cut/{n}"))


# ---------- the others ----------

def stim(root):
    import stim as S

    def color(distance, rounds):
        circ = S.Circuit.generated("color_code:memory_xyz", distance=distance, rounds=rounds).flattened()
        out = Ops(circ.num_qubits)
        for i in circ:
            t = [x.value for x in i.targets_copy() if x.is_qubit_target]
            if i.name == "C_XYZ":                                # X to Y to Z to X
                for q in t:
                    out.gate("sdg", q)
                    out.gate("h", q)
            elif i.name == "CX":
                for a, b in zip(t[::2], t[1::2]):
                    out.gate("cx", a, b)
            elif i.name in ("MR", "M", "MX", "MY"):
                for q in t:
                    if i.name == "MY":
                        out.gate("sdg", q)
                    if i.name in ("MX", "MY"):
                        out.gate("h", q)
                    out.measure(q)
                    if i.name == "MR":
                        out.reset(q)
            elif i.name not in ("R", "TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"):
                raise ValueError(i.name)
        return out
    for d, r in ((3, 2), (3, 3), (3, 4), (5, 2)):
        yield "color_code", f"{d}_{r}", lambda d=d, r=r: color(d, r)


def graphix_writer():
    """The function that writes a graphix circuit's pattern."""
    from graphix.command import CommandKind
    from graphix.fundamentals import Plane
    from graphix.states import BasicStates

    def written(circ, ahead):
        pattern = circ.transpile().pattern
        pattern.standardize()
        pattern.shift_signals()
        if ahead:                                                # its Pauli measurements done ahead, as graphix offers
            pattern = pattern.infer_pauli_measurements()
            pattern = pattern.remove_pauli_measurements() or pattern
        pattern.minimize_space()
        out, where, bit = Ops(), {}, {}

        def new(node, state):
            where[node] = out.qubits
            out.qubits += 1
            if state == BasicStates.PLUS:
                out.gate("h", where[node])
            elif state != BasicStates.ZERO:
                raise ValueError(f"state {state}")

        def fix(domain, name, node):
            if domain:
                out.when(sorted(bit[n] for n in domain), (name, where[node]))
        for node in pattern.input_nodes:
            new(node, BasicStates.PLUS)
        for c in pattern:                                        # as graphix's own OpenQASM 3 export writes them
            if c.kind == CommandKind.N:
                new(c.node, c.state)
            elif c.kind == CommandKind.E:
                out.gate("cz", *(where[n] for n in c.nodes))
            elif c.kind == CommandKind.M:
                fix(c.s_domain, "x", c.node)
                fix(c.t_domain, "z", c.node)
                b, q = c.measurement.to_bloch(), where[c.node]
                angle = float(b.angle) * math.pi                 # graphix counts angles in units of pi
                if b.plane == Plane.XY:
                    out.gate("h", q)
                if angle:
                    out.gate("ry" if b.plane == Plane.XZ else "rx", q, params=[angle if b.plane == Plane.YZ else -angle])
                bit[c.node] = out.measure(q)
            elif c.kind in (CommandKind.X, CommandKind.Z):
                fix(c.domain, "x" if c.kind == CommandKind.X else "z", c.node)
            elif c.kind == CommandKind.C:
                for g in c.clifford.qasm3:
                    out.gate(str(g), where[c.node])
            else:
                raise ValueError(str(c))
        return out
    return written


def graphix(root):
    import numpy as np
    from graphix import Circuit
    written = graphix_writer()

    def angles(name, k):
        return np.random.default_rng(seed_of(name)).uniform(0.1, 0.9, k)

    def rotation(n):
        c = Circuit(1)
        for k, a in enumerate(angles(f"rotation/{n}", n)):
            (c.rz if k % 2 else c.rx)(0, a)
        return c

    def ising(n, steps):
        c, a = Circuit(n), angles(f"ising/{n}/{steps}", 2)
        for _ in range(steps):
            for q in range(n - 1):
                c.rzz(q, q + 1, a[0])
            for q in range(n):
                c.rx(q, a[1])
        return c

    def ansatz(n):
        c, a = Circuit(n), angles(f"ansatz/{n}", 2 * n)
        for q in range(n):
            c.ry(q, a[q])
        for q in range(n - 1):
            c.cnot(q, q + 1)
        for q in range(n):
            c.rz(q, a[n + q])
        return c

    def fourier(n):
        c = Circuit(n)
        for q in range(n):
            c.h(q)
            for k in range(q + 1, n):
                t = 2.0 ** -(k - q)                              # a controlled phase of t pi
                c.rz(q, t / 2)
                c.rz(k, t / 2)
                c.cnot(k, q)
                c.rz(q, -t / 2)
                c.cnot(k, q)
        return c

    def toffoli(n):
        c = Circuit(3)
        for k in range(n):
            c.ccx(k % 3, (k + 1) % 3, (k + 2) % 3)
        return c
    for name, sizes, f in (("mbqc_rotation", ((3,), (5,), (7,)), rotation), ("mbqc_ising", ((2, 1), (3, 1), (4, 1), (2, 2)), ising),
                           ("mbqc_ansatz", ((2,), (3,), (4,)), ansatz), ("mbqc_fourier", ((2,), (3,)), fourier), ("mbqc_toffoli", ((1,),), toffoli)):
        for s in sizes:
            for ahead in (False, True):
                yield name, "_".join(map(str, s)) + ("_ahead" if ahead else ""), lambda f=f, s=s, a=ahead: written(f(*s), a)


def qualtran_writer():
    """The function that writes a qualtran bloq."""
    import cirq
    from qualtran._infra.gate_with_registers import get_named_qubits
    names = {cirq.X: "x", cirq.Y: "y", cirq.Z: "z", cirq.H: "h", cirq.S: "s", cirq.T: "t", cirq.S**-1: "sdg", cirq.T**-1: "tdg", cirq.CNOT: "cx", cirq.CZ: "cz",
             cirq.SWAP: "swap", cirq.TOFFOLI: "ccx", cirq.CSWAP: "cswap"}
    wrapped = {"XGate": "x", "ZGate": "z", "CNOT": "cx", "Toffoli": "ccx", "TwoBitSwap": "swap", "TwoBitCSwap": "cswap"}

    def name_of(op):
        op = op.without_classical_controls()
        return wrapped.get(type(op.gate.bloq).__name__) if type(op.gate).__name__ == "BloqAsCirqGate" else names.get(op.gate)

    def nothing(op):
        return isinstance(op.gate, (cirq.IdentityGate, cirq.GlobalPhaseGate)) or type(op.gate).__name__ in ("_Alloc", "_Free")

    def known(op):
        return name_of(op) is not None or nothing(op) or cirq.is_measurement(op) or isinstance(op.gate, cirq.ResetChannel)

    def written(bloq, again=False):
        """again: followed by its inverse, for those whose ANDs are only undone by the inverse."""
        quregs = get_named_qubits(bloq.signature)
        context = cirq.DecompositionContext(cirq.GreedyQubitManager("anc", maximize_reuse=True))
        ops = [bloq.on_registers(**quregs)] + ([bloq.adjoint().on_registers(**quregs)] if again else [])
        out, where, bit = Ops(), {}, {}
        for op in cirq.decompose(ops, keep=known, on_stuck_raise=None, context=context):
            if nothing(op):
                continue
            if not known(op):
                raise ValueError(f"cannot write {op.gate!r}"[:150])
            qs = [where.setdefault(q, len(where)) for q in op.qubits]
            if cirq.is_measurement(op):
                bit[cirq.measurement_key_name(op)] = out.measure(qs[0])
            elif isinstance(op.gate, cirq.ResetChannel):
                out.reset(qs[0])
            elif op.classical_controls:
                (key,) = cirq.control_keys(op)
                out.when([bit[str(key)]], (name_of(op), *qs))
            else:
                out.gate(name_of(op), *qs)
        out.qubits = len(where)
        return out
    return written


def qualtran(root):
    import numpy as np
    from qualtran import QUInt
    from qualtran.bloqs import arithmetic as A
    from qualtran.bloqs import data_loading as D
    from qualtran.bloqs import mcmt as T
    written = qualtran_writer()

    def odd(n, s):
        return int(np.random.default_rng(s).integers(1, 2**n - 1)) | 1
    for name, sizes, make in (("add", (2, 3, 4), lambda n, s: written(A.Add(QUInt(n)))),
                              ("controlled_add", (2, 3), lambda n, s: written(A.CAdd(QUInt(n)))),
                              ("subtract", (2, 3, 4), lambda n, s: written(A.Subtract(QUInt(n)))),
                              ("add_constant", (3, 4), lambda n, s: written(A.AddK(QUInt(n), odd(n, s)))),
                              ("greater_than", (2, 3, 4), lambda n, s: written(A.LinearDepthHalfGreaterThan(QUInt(n)))),
                              ("less_than_constant", (3, 4, 5), lambda n, s: written(A.LessThanConstant(n, odd(n, s)))),
                              ("qrom", (3, 5, 6), lambda n, s: written(D.QROM.build_from_data(np.random.default_rng(s).integers(0, 8, n), target_bitsizes=(3,)))),
                              ("multi_and", (3, 4, 5), lambda n, s: written(T.MultiAnd((1,) * n), True)),
                              ("out_of_place_adder", (2, 3), lambda n, s: written(A.OutOfPlaceAdder(n), True))):
        for n in sizes:
            yield "qualtran_" + name, n, lambda f=make, n=n, name=name: f(n, seed_of(f"{name}/{n}"))


def pennylane_writer():
    """The function that writes a PennyLane program."""
    import pennylane as qml
    qml.decomposition.enable_graph()
    names = {"PauliX": "x", "PauliY": "y", "PauliZ": "z", "Hadamard": "h", "S": "s", "T": "t", "Adjoint(S)": "sdg", "Adjoint(T)": "tdg", "CNOT": "cx", "CZ": "cz",
             "SWAP": "swap", "RX": "rx", "RY": "ry", "RZ": "rz"}

    def written(program):
        gates = {getattr(qml, g, g) for g in names} | {qml.ops.MidMeasure, qml.GlobalPhase}
        with qml.queuing.AnnotatedQueue() as q:
            program()
        (tape,), _ = qml.transforms.decompose(qml.tape.QuantumScript.from_queue(q), gate_set=gates)
        out, where, bit = Ops(), {}, {}
        for op in tape.operations:
            if op.name in ("GlobalPhase", "Identity", "Barrier", "Allocate", "Deallocate"):
                continue
            kind = type(op).__name__
            if kind in ("MidMeasure", "MidMeasureMP"):
                bit[op] = out.measure(where.setdefault(op.wires[0], len(where)))
                if op.reset:
                    out.reset(where[op.wires[0]])
            elif kind == "Conditional":
                (m,) = op.meas_val.measurements
                out.when([bit[m]], (names[op.base.name], *[where.setdefault(w, len(where)) for w in op.base.wires]))
            else:
                out.gate(names[op.name], *[where.setdefault(w, len(where)) for w in op.wires], params=op.parameters)
        out.qubits = len(where)
        return out
    return written


def pennylane(root):
    import pennylane as qml
    written = pennylane_writer()

    def adder(n):
        qml.SemiAdder(range(n), range(n, 2 * n), range(2 * n, 3 * n - 1))

    def controlled_adder(n):
        qml.ctrl(qml.SemiAdder(range(1, n + 1), range(n + 1, 2 * n + 1), range(2 * n + 1, 3 * n)), control=0)

    def select(n):
        c = math.ceil(math.log2(n))
        qml.Select([[qml.X, qml.Z, qml.Y][k % 3](c + k % 3) @ qml.X(c + (k + 1) % 3) for k in range(n)], control=range(c), work_wires=range(c + 3, 2 * c + 2))
    for name, sizes, f in (("semi_adder", (2, 3, 4), adder), ("controlled_semi_adder", (2, 3), controlled_adder), ("select", (4, 6, 8), select)):
        for n in sizes:
            yield "pennylane_" + name, n, lambda f=f, n=n: written(lambda: f(n))


def openqasm(root):
    def chain_teleport(pairs):
        """examples/varteleport.qasm: one qubit through a chain of Bell pairs."""
        c, io = Ops(2 * pairs + 1), 0
        c.gate("h", 0)
        c.gate("rz", 0, params=[math.pi / 4])
        for i in range(pairs):
            a, b = 2 * i + 1, 2 * i + 2
            c.gate("h", a)
            c.gate("cx", a, b)
            c.gate("cx", io, a)
            c.gate("h", io)
            m, k = c.measure(io), c.measure(a)
            c.when([m], ("z", b))
            c.when([k], ("x", b))
            io = b
        c.gate("h", io)
        c.measure(io)
        return c
    for pairs in (2, 3, 5):
        yield "chain_teleport", pairs, lambda p=pairs: chain_teleport(p)


LIBRARIES = {f.__name__: f for f in (dynamarq, bqcp, mqt, cutting, stim, graphix, qualtran, pennylane, openqasm)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", required=True, choices=LIBRARIES)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", help="clone of the repository, for dynamarq and bqcp")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for family, size, make in LIBRARIES[a.library](a.root):
        stem = os.path.join(a.out, f"{family}-{size}")
        try:
            circ = make()
            if isinstance(circ, Ops):
                with open(stem + ".json", "w") as fh:
                    json.dump(circ.json(), fh)
                print(family, size, circ.qubits, "qubits", len(circ.ops), "operations", flush=True)
            else:
                from qiskit import qpy
                with open(stem + ".qpy", "wb") as fh:
                    qpy.dump(circ, fh)
                print(family, size, circ.num_qubits, "qubits", circ.size(), "operations", flush=True)
        except Exception as e:
            print(family, size, f"{type(e).__name__}: {e}"[:200].replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()
