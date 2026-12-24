"""Circuits of two more public libraries for wide_test.py, as OpenQASM 2 files FAMILY_WIDTH.qasm.

Each builder is called with growing sizes until its circuit has at least WIDTH qubits. Qualtran's And and its inverse are
written as Toffoli gates, which is what they compute; its measurement-based inverse is not used, so the circuits are unitary.
A Qualtran family is in only if --check finds its circuits right at sizes 3, 4 and 5: outputs as Qualtran's own classical function gives
them, and clean ancillas. Tried and left out: Square, SumOfSquares, Product, PlusEqualProduct, ToContiguousIndex, BitonicSort,
SelectSwapQROM, Equals, ModNeg, ModAddK, ModDbl and CModAdd cannot be written out in these gates at the wanted sizes; Negate, SwapWithZero,
GF2Inverse, ModAdd and ModSub did not pass or could not be checked this way.

  python experiments/v2/wide_test_export.py --library qualtran --out DIR       # environment with qualtran==0.7.0; then --check
  python experiments/v2/wide_test_export.py --library pennylane --out DIR      # environment with pennylane==0.45.1
"""
import argparse
import os
import signal
import zlib
from concurrent.futures import ProcessPoolExecutor

WIDTHS, SECONDS = (20, 50, 100), 40


def seed_of(name):
    return zlib.crc32(name.encode())


# ---------- Qualtran: arithmetic, comparison, lookup ----------

def qualtran_builders():
    import numpy as np
    from qualtran import QUInt
    from qualtran.bloqs import arithmetic as A
    from qualtran.bloqs import data_loading as D
    from qualtran.bloqs import mcmt as T

    def odd(n, s):
        return int(np.random.default_rng(s).integers(1, 2**min(n, 60) - 1)) | 1
    return {
        "add": lambda n, s: A.Add(QUInt(n)),
        "add_constant": lambda n, s: A.AddK(QUInt(n), odd(n, s)),
        "controlled_add": lambda n, s: A.CAdd(QUInt(n)),
        "out_of_place_adder": lambda n, s: A.OutOfPlaceAdder(n),
        "subtract": lambda n, s: A.Subtract(QUInt(n)),
        "subtract_from": lambda n, s: A.SubtractFrom(QUInt(n)),
        "greater_than": lambda n, s: A.LinearDepthHalfGreaterThan(QUInt(n)),
        "controlled_greater_than": lambda n, s: A.CLinearDepthGreaterThan(QUInt(n)),
        "less_than_equal": lambda n, s: A.LessThanEqual(n, n),
        "less_than_constant": lambda n, s: A.LessThanConstant(n, odd(n, s)),
        "hamming_weight": lambda n, s: A.HammingWeightCompute(n),
        "comparator": lambda n, s: A.Comparator(n),
        "qrom": lambda n, s: D.QROM.build_from_data(np.random.default_rng(s).integers(0, 2**min(n, 60), 2 * n), target_bitsizes=(n,)),
        "multi_and": lambda n, s: T.MultiAnd((1,) * n)}


def qualtran_qasm(bloq, registers=False):
    import cirq
    from qualtran._infra.gate_with_registers import get_named_qubits
    from qualtran.bloqs.mcmt import And
    names = {cirq.X: "x", cirq.Y: "y", cirq.Z: "z", cirq.H: "h", cirq.S: "s", cirq.T: "t", cirq.S**-1: "sdg", cirq.T**-1: "tdg",
             cirq.CNOT: "cx", cirq.CZ: "cz", cirq.SWAP: "swap", cirq.TOFFOLI: "ccx", cirq.CSWAP: "cswap", cirq.CCZ: "ccz"}

    def name_of(op):
        """The QASM name of a gate, also where Qualtran wraps one of its own basic gates."""
        wrapped = {"XGate": "x", "ZGate": "z", "CNOT": "cx", "Toffoli": "ccx", "TwoBitSwap": "swap", "TwoBitCSwap": "cswap"}
        if type(op.gate).__name__ == "BloqAsCirqGate":
            return wrapped.get(type(op.gate.bloq).__name__)
        return names.get(op.gate)

    def controls_to_x(op):
        """And, its inverse and controlled Paulis as (controls, control values, target, name of the target's gate)."""
        gate = op.gate
        if isinstance(gate, And) or isinstance(getattr(gate, "subbloq", None), And):
            a = gate if isinstance(gate, And) else gate.subbloq
            return list(op.qubits[:2]), [a.cv1, a.cv2], op.qubits[2], "x"
        if isinstance(op, cirq.ControlledOperation) or isinstance(gate, cirq.ControlledGate):
            g = gate if isinstance(gate, cirq.ControlledGate) else op.gate
            n = g.num_controls()
            sub = g.sub_gate
            vals = [v[0] if isinstance(v, tuple) else v for v in g.control_values] if g.control_values else [1] * n
            if n <= 2 and sub in (cirq.X, cirq.Z):
                return list(op.qubits[:n]), vals, op.qubits[n], "x" if sub == cirq.X else "z"
        return None

    def nothing(op):
        return isinstance(op.gate, (cirq.IdentityGate, cirq.GlobalPhaseGate)) or type(op.gate).__name__ in ("_Alloc", "_Free")

    def known(op):
        return name_of(op) is not None or controls_to_x(op) is not None or nothing(op)
    quregs = get_named_qubits(bloq.signature)
    context = cirq.DecompositionContext(cirq.GreedyQubitManager("anc", maximize_reuse=True))
    circuit = cirq.Circuit(bloq.on_registers(**quregs)) if hasattr(bloq, "on_registers") else bloq.as_composite_bloq().to_cirq_circuit(cirq_quregs=quregs)
    ops = cirq.decompose(circuit, keep=known, on_stuck_raise=None, context=context)
    where, lines = {}, []
    for op in ops:
        if nothing(op):
            continue
        if not known(op):
            raise ValueError(f"cannot write {op.gate!r}"[:150])
        for q in op.qubits:
            where.setdefault(q, len(where))
        ref = lambda qs: ",".join(f"q[{where[q]}]" for q in qs)  # noqa: E731
        if name_of(op) not in (None, "ccz"):
            lines.append(f"{name_of(op)} {ref(op.qubits)};")
            continue
        cs, vals, t, base = controls_to_x(op) or (list(op.qubits[:2]), [1, 1], op.qubits[2], "z")
        flip = [f"x {ref([c])};" for c, v in zip(cs, vals) if not v]
        around = [f"h {ref([t])};"] if base == "z" else []
        lines += flip + around + [f"{'c' * len(cs)}x {ref(cs + [t])};"] + around + flip
    return where if registers else len(where), f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[{len(where)}];\n' + "\n".join(lines) + "\n"


def check():
    """Each reversible circuit on random inputs against Bloq.call_classically: outputs and clean ancillas."""
    import re

    import numpy as np
    from qualtran import Side
    rng = np.random.default_rng(0)
    for family, make in qualtran_builders().items():
        for size in (3, 4, 5):
            try:
                bloq = make(size, seed_of(family))
                where, text = qualtran_qasm(bloq, True)
                gates = [(m[1], [int(q) for q in re.findall(r"q\[(\d+)\]", m[2])]) for m in re.finditer(r"^(x|cx|ccx|swap|cswap) (.*);$", text, re.M)]
                if len(gates) != text.count(";") - 3:
                    print(family, size, "not checked: has gates that are not classical")
                    continue
                regs = [r for r in bloq.signature if r.side & Side.LEFT]
                for _ in range(20):
                    values, state = {}, {}
                    for r in regs:
                        shape = r.shape or (1,)
                        top = min(2**r.bitsize, bloq.data_shape[0]) if hasattr(bloq, "data_shape") else 2**r.bitsize
                        v = rng.integers(0, top, shape)
                        values[r.name] = v if r.shape else int(v[0])
                        for i in np.ndindex(shape):
                            for b in range(r.bitsize):
                                state[names_of(r, i if r.shape else (), b)] = int(v[i]) >> (r.bitsize - 1 - b) & 1
                    want = dict(zip([r.name for r in bloq.signature.rights()], bloq.call_classically(**values)))
                    bits = [0] * len(where)
                    for q, k in where.items():
                        bits[k] = state.get(str(q), 0)
                    for name, qs in gates:
                        if name.endswith("swap"):
                            if all(bits[q] for q in qs[:-2]):
                                bits[qs[-1]], bits[qs[-2]] = bits[qs[-2]], bits[qs[-1]]
                        elif all(bits[q] for q in qs[:-1]):
                            bits[qs[-1]] ^= 1
                    final = {str(q): bits[k] for q, k in where.items()}
                    for r in bloq.signature.rights():
                        for i in np.ndindex(r.shape or (1,)):
                            v = int(want[r.name][i] if r.shape else want[r.name])
                            for b in range(r.bitsize):
                                q = names_of(r, i if r.shape else (), b)
                                assert final.pop(q, state.get(q, 0)) == (v >> (r.bitsize - 1 - b) & 1), f"{r.name} wrong"
                    assert not any(v for q, v in final.items() if q not in state), "an ancilla is left dirty"
                print(family, size, "right")
            except Exception as e:
                print(family, size, f"{type(e).__name__}: {e}"[:160])


def names_of(register, index, bit):
    """The name get_named_qubits gives to a bit of a register."""
    name = register.name + "".join(f"[{i}]" for i in index)
    return f"{name}{bit}" if register.bitsize > 1 and not index else name if register.bitsize == 1 else f"{name}[{bit}]"


# ---------- PennyLane: ansatzes, tensor networks, fermions ----------

def pennylane_builders():
    import numpy as np
    import pennylane as qml

    def weights(shape, s):
        return np.random.default_rng(s).uniform(0, 2 * np.pi, shape)

    def layered(op, layers=2):
        return lambda n, s: op(weights(op.shape(n_layers=layers, n_wires=n), s), wires=range(n))

    def even(f):
        return lambda n, s: f(n + n % 2, s)

    def block(weights, wires):
        qml.RY(weights[0], wires=wires[0])
        qml.RY(weights[1], wires=wires[1])
        qml.CNOT(wires=wires)

    def network(op):
        def make(n, s):
            n = max(4, n + n % 2)
            if op is not qml.MPS:
                n = 2 ** int(np.ceil(np.log2(n)))
            k = op.get_n_blocks(range(n), 2)
            op(range(n), 2, block, 2, weights((k, 2), s))
        return make

    def molecule(n, s):
        """All single and double excitations of the first 4 electrons into 4 orbitals next to them, on a chain of such groups."""
        for a in range(0, n - 7, 8):
            singles, doubles = qml.qchem.excitations(4, 8)
            qml.AllSinglesDoubles(weights(len(singles) + len(doubles), s + a), wires=range(a, a + 8), hf_state=np.array([1] * 4 + [0] * 4), singles=[[a + i for i in x] for x in singles],
                                  doubles=[[a + i for i in x] for x in doubles])

    def swap_network(n, s):
        n += n % 2
        w = weights(n * (n - 1) // 2, s)
        qml.templates.TwoLocalSwapNetwork(range(n), lambda index, wires, weights=None, **_: qml.IsingZZ(weights if weights is not None else 0.3, wires=wires), w, fermionic=False)

    def basis_rotation(n, s):
        from scipy.stats import unitary_group
        m = min(n, 12)
        for a in range(0, n - m + 1, m):
            qml.BasisRotation(wires=range(a, a + m), unitary_matrix=unitary_group.rvs(m, random_state=(s + a) % 2**32))

    def qdrift(n, s):
        ham = qml.dot([1.0] * (2 * n - 1), [qml.X(i) for i in range(n)] + [qml.Z(i) @ qml.Z(i + 1) for i in range(n - 1)])
        qml.QDrift(ham, time=1.0, n=6 * n, seed=s % 2**31)

    return {
        "basic_entangler": layered(qml.BasicEntanglerLayers, 3),
        "strongly_entangling": layered(qml.StronglyEntanglingLayers, 3),
        "simplified_two_design": lambda n, s: qml.SimplifiedTwoDesign(weights(n, s), weights((3, n - 1, 2), s + 1), wires=range(n)),
        "random_layers": lambda n, s: qml.RandomLayers(weights((3, n), s), wires=range(n), seed=s % 2**31, ratio_imprim=0.4),
        "iqp_embedding": lambda n, s: qml.IQPEmbedding(weights(n, s), wires=range(n), n_repeats=1, pattern=[[i, (i + d) % n] for d in (1, 3) for i in range(n)]),
        "qaoa_embedding": lambda n, s: qml.QAOAEmbedding(weights(n, s), weights(qml.QAOAEmbedding.shape(3, n), s + 1), wires=range(n)),
        "particle_conserving_u1": lambda n, s: qml.ParticleConservingU1(weights(qml.ParticleConservingU1.shape(1, n), s), wires=range(n)),
        "particle_conserving_u2": lambda n, s: qml.ParticleConservingU2(weights(qml.ParticleConservingU2.shape(2, n), s), wires=range(n)),
        "gate_fabric": even(lambda n, s: qml.GateFabric(weights(qml.GateFabric.shape(1, n), s), wires=range(n), init_state=np.array([1, 0] * (n // 2)))),
        "mps": network(qml.MPS), "ttn": network(qml.TTN), "mera": network(qml.MERA),
        "singles_doubles": molecule,
        "fermionic_single": lambda n, s: [qml.FermionicSingleExcitation(w, wires=range(a, a + 5)) for a, w in zip(range(0, n - 4, 3), weights(n, s))],
        "fermionic_double": lambda n, s: [qml.FermionicDoubleExcitation(w, wires1=range(a, a + 2), wires2=range(a + 3, a + 5)) for a, w in zip(range(0, n - 4, 5), weights(n, s))],
        "swap_network": swap_network, "basis_rotation": basis_rotation, "qdrift": qdrift}


def pennylane_qasm(make, n, seed):
    import pennylane as qml
    with qml.queuing.AnnotatedQueue() as q:
        make(n, seed)
    tape = qml.tape.QuantumScript.from_queue(q)
    wires = sorted(tape.wires)
    tape = tape.map_to_standard_wires() if wires != list(range(len(wires))) else tape
    return len(wires), qml.to_openqasm(tape, measure_all=False)


def write(job):
    """The smallest size with at least w qubits (their number grows with the size)."""
    library, out, family, w = job
    make = (qualtran_builders if library == "qualtran" else pennylane_builders)()[family]
    seed = seed_of(f"{family}/{w}")

    def build(size):
        try:
            return qualtran_qasm(make(size, seed)) if library == "qualtran" else pennylane_qasm(make, size, seed)
        except TimeoutError:
            raise
        except Exception as e:                                   # too small for this builder, or not possible at all
            build.last = f"size {size}: {type(e).__name__}: {e}"[:200]
            return 0, ""

    def late(*_):
        raise TimeoutError(f"more than {SECONDS} s")
    signal.signal(signal.SIGALRM, late)
    signal.alarm(SECONDS)
    build.last = "too few qubits at every size"
    try:
        lo, hi = 1, 4
        while build(hi)[0] < w:
            lo, hi = hi, hi * 2
            if lo > 2 * w:
                raise ValueError(build.last)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if build(mid)[0] >= w else (mid, hi)
        n, text = build(hi)
        with open(os.path.join(out, f"{family}_{w}.qasm"), "w") as fh:
            fh.write(text)
        return f"{family} {w}: size {hi}, {n} qubits, {text.count(';') - 3} gates"
    except Exception as e:
        return f"NOT WRITTEN {family} {w}: {type(e).__name__}: {e}"
    finally:
        signal.alarm(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", required=True, choices=["qualtran", "pennylane"])
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    os.makedirs(a.out, exist_ok=True)
    families = (qualtran_builders if a.library == "qualtran" else pennylane_builders)()
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(write, [(a.library, a.out, f, w) for f in families for w in WIDTHS]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
