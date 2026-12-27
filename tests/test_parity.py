"""The rewrites by parities (superopt/parity.py): every result is equal to its input by an independent simulation, its proof passes,
and a proof with one thing changed does not."""
import math
import random
import sys
from pathlib import Path

import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from test_mapping_search import timed
from test_physical_search import small_target
from test_search_rewrite import alternatives, table  # noqa: F401 (fixtures)

from superopt import parity
from superopt.native import library
from superopt.parity import CX, CZ, RZ, H, X, check, rewrite
from superopt.time_search import search_times

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "v2"))
import dynamic_pairs as D  # noqa: E402

pytestmark = pytest.mark.skipif(library() is None, reason="needs the compiled library")


def two(circuit):
    return sum(len(i.qubits) == 2 and i.operation.name != "if_else" for i in circuit.data)


def mixed(seed, n=5, gates=60, dynamic=False):
    rng = random.Random(seed)
    qc = QuantumCircuit(n, n if dynamic else 0)
    names = ["cx"] * 6 + ["cz", "swap", "h", "h", "t", "tdg", "s", "x", "z", "rz", "sx", "rx"] + ["measure", "reset", "if"] * dynamic
    for _ in range(gates):
        g, (a, b) = rng.choice(names), rng.sample(range(n), 2)
        if g in ("cx", "cz", "swap"):
            getattr(qc, g)(a, b)
        elif g in ("rz", "rx"):
            getattr(qc, g)(rng.choice([0.3, -0.3, 1.1, math.pi / 4]), a)
        elif g == "measure":
            qc.measure(a, b)
        elif g == "if":
            with qc.if_test((qc.clbits[b], 1)):
                rng.choice([qc.x, qc.z, qc.h])(a)
        else:
            getattr(qc, g)(a)
    if dynamic:
        qc.measure(range(n), range(n))
    return qc


@pytest.mark.parametrize("seed", range(40))
def test_equal_and_proved(seed):
    qc = mixed(seed, 2 + seed % 5, 20 + 3 * seed)
    found = rewrite(qc, seed=seed)
    if found is None:
        return
    out, proof = found
    check(*proof)
    assert Operator(out).equiv(Operator(qc), atol=1e-7)
    assert two(out) <= sum(3 if i.operation.name == "swap" else len(i.qubits) == 2 for i in qc.data)


@pytest.mark.parametrize("seed", range(40))
def test_dynamic_circuits_keep_their_distribution(seed):
    qc = mixed(seed, 4, 50, True)
    found = rewrite(qc, seed=seed)
    if found is None:
        return
    check(*found[1])
    bits = range(qc.num_clbits)
    assert D.distance(D.distribution(qc, bits), D.distribution(found[0], bits)) < 1e-9


def test_known_savings():
    qc = QuantumCircuit(3)                              # the same parity twice, far apart: T T = S, and the CNOTs in between stay
    qc.cx(0, 1)
    qc.t(1)
    qc.cx(0, 1)
    qc.h(2)
    qc.cx(1, 0)
    qc.t(0)
    out, proof = rewrite(qc)
    check(*proof)
    assert out.count_ops().get("t", 0) == 0 and two(out) < 3
    swaps = QuantumCircuit(2)                           # a CNOT beside a SWAP is one CNOT less than both
    swaps.cx(0, 1)
    swaps.swap(0, 1)
    assert two(rewrite(swaps)[0]) == 2


def test_gates_stay_on_pairs_that_interact():
    rng, changed = random.Random(0), 0
    for _ in range(10):
        qc = QuantumCircuit(5)
        for _ in range(40):
            a = rng.randrange(4)
            qc.cx(*rng.sample((a, a + 1), 2))
            qc.t(rng.randrange(5))
        found = rewrite(qc)
        if found:
            changed += 1
            assert all(abs(qc.find_bit(i.qubits[0]).index - qc.find_bit(i.qubits[1]).index) == 1 for i in found[0].data if len(i.qubits) == 2)
    assert changed


def _damage(rng, ops):
    """One op of the list changed, removed or moved past one it does not commute with; None if the pick has no effect for sure."""
    ops = list(ops)
    i = rng.randrange(len(ops))
    kind, a, b, angle = ops[i]
    if kind == RZ:
        ops[i] = (RZ, a, b, angle + math.pi / 4)
    elif kind == CX:
        ops[i] = (CX, b, a, angle)
    elif kind in (CZ, X, H):
        del ops[i]
    else:
        return None
    return ops


@pytest.mark.parametrize("seed", range(30))
def test_damaged_proofs_are_refused(seed):
    rng = random.Random(seed)
    qc = mixed(100 + seed, 4, 60, seed % 2 == 1)
    circuit, steps, end, out = rewrite(qc)[1]
    for _ in range(10):
        k, side = rng.randrange(len(steps)), rng.choice((1, 3))
        worse = _damage(rng, steps[k][side])
        if worse is None:
            continue
        cuts = steps[k][side + 1]
        if len(worse) != len(steps[k][side]):
            cuts = [(min(a, len(worse)), min(b, len(worse))) for a, b in cuts]
        step = list(steps[k])
        step[side], step[side + 1] = worse, cuts
        with pytest.raises(ValueError):
            check(circuit, [*steps[:k], tuple(step), *steps[k + 1:]], end, out)
    if two(out):
        other = out.copy_empty_like()
        gone = next(i for i, inst in enumerate(out.data) if inst.operation.name in ("cx", "cz"))
        for i, inst in enumerate(out.data):
            if i != gone:
                other.append(inst)
        with pytest.raises(ValueError):
            check(circuit, steps, end, other)


def test_wrong_folds_and_regions_are_refused():
    wires, keeps = [[0]], [False]
    turned = [(RZ, 0, 0, 1.0), (H, 0, 0, 0.0), (RZ, 0, 0, 1.0)]
    with pytest.raises(ValueError):
        parity._folded(turned, [(RZ, 0, 0, 2.0), (H, 0, 0, 0.0)], wires, keeps)
    with pytest.raises(ValueError):                     # across an instruction that changes the wire
        parity._folded([(RZ, 0, 0, 1.0), (parity.OTHER, 0, 0, 0.0), (RZ, 0, 0, 1.0)], [(RZ, 0, 0, 2.0), (parity.OTHER, 0, 0, 0.0)], wires, keeps)
    parity._folded([(RZ, 0, 0, 1.0), (parity.OTHER, 0, 0, 0.0), (RZ, 0, 0, 1.0)], [(RZ, 0, 0, 2.0), (parity.OTHER, 0, 0, 0.0)], wires, [True])
    with pytest.raises(ValueError):
        parity._regions([(CX, 0, 1, 0.0)], [(0, 1)], [(CX, 1, 0, 0.0)], [(0, 1)])


@pytest.mark.parametrize("seed", range(2))
def test_in_the_joint_search(table, alternatives, seed):  # noqa: F811
    target = small_target()
    qc = QuantumCircuit(4, 4)
    qc.h(range(4))
    for a, b, c in ((0, 1, 2), (1, 2, 3), (0, 1, 2), (3, 2, 0)):
        qc.ccx(a, b, c)
        qc.t(c)
    qc = qc.decompose()
    qc.measure(range(4), range(4))
    _, plain, _ = search_times(qc, target, seed, table, alternatives, timed(target), effort=0.02, parity=0)
    out, end, report = search_times(qc, target, seed, table, alternatives, timed(target), effort=0.02)
    assert end < plain and any(c["version"].startswith("parity") for c in report["candidates"])
    assert D.distance(D.distribution(qc, range(4)), D.distribution(out, range(4))) < 1e-9


def test_threads_do_not_change_the_result(table, alternatives, monkeypatch):  # noqa: F811
    qc = mixed(3, 5, 40)
    qc.measure_all()
    ends = []
    for threads in ("1", "4"):
        monkeypatch.setenv("SUPEROPT_THREADS", threads)
        out, end, report = search_times(qc, small_target(), 1, table, alternatives, timed(small_target()), effort=0.02)
        ends.append((end, out.count_ops(), [c["version"] for c in report["candidates"]]))
    assert ends[0] == ends[1]


def test_a_copied_bit_keeps_its_place():
    """A `store` has no clbits of its own, so it once moved to before the measurement that it copies."""
    qc = QuantumCircuit(3, 2)
    qc.cx(2, 1)
    qc.measure(2, 0)
    qc.store(qc.clbits[1], qc.clbits[0])
    qc.cz(0, 1), qc.swap(0, 1)
    out, proof = rewrite(qc)
    check(*proof)
    names = [i.operation.name for i in out.data]
    assert names.index("measure") < names.index("store")
    wrong = out.copy_empty_like()
    for i in sorted(out.data, key=lambda i: i.operation.name != "store"):
        wrong.append(i)
    with pytest.raises(ValueError):
        check(*proof[:3], wrong)
