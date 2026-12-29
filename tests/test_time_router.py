"""The time router (superopt/time_router.py) and the joint search with it (superopt/time_search.py): every
routing passes its exact check and an independent simulation, the check rejects wrong circuits, and the
output is never slower than level 3 with the same seed."""
import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import Statevector
from qiskit_ibm_runtime.fake_provider import FakeKingston

from superopt.mapping_search import routed_time
from superopt.physical_search import kingston_couplings
from superopt.time_router import TWO, Device, Problem, Routed, _line, _row, items_of, route, search
from superopt.time_search import search_times
from test_mapping_search import distribution, program, timed
from test_physical_search import _compact, _distribution, small_target
from test_search_rewrite import alternatives, table  # noqa: F401 (fixtures)

EFFORT = 0.02


def routed(circuit, seed=0, keep=3):
    device, problem = Device(small_target()), Problem(circuit)
    assert problem.known
    return [Routed(problem, device, f) for f in search(problem, device, seed, EFFORT, keep)]


def star(n, shared_target=True):
    qc = QuantumCircuit(n)
    for q in range(1, n):
        qc.cx(*((q, 0) if shared_target else (0, q)))
    return qc


def commuting(seed, n=5, gates=30):
    """Phase blocks, CXs with common controls and targets, and gates that end their runs."""
    rng, qc = np.random.default_rng(seed), QuantumCircuit(n)
    for _ in range(gates):
        a, b = map(int, rng.choice(n, 2, replace=False))
        u = rng.random()
        if u < 0.35:
            qc.cx(a, b)
            qc.rz(float(rng.uniform(0, 3)), b)
            qc.cx(a, b)
        elif u < 0.75:
            qc.cx(a, b)
        elif u < 0.85:
            qc.cz(a, b)
        else:
            getattr(qc, ["h", "t", "x", "sx"][rng.integers(4)])(a)
    return qc


def hubs(seed):
    """Many CXs on three busy qubits, so that gatherings overlap: one's qubits used by the next, or the same one twice."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 8))
    qc, busy = QuantumCircuit(n), rng.permutation(n)[:3]
    for _ in range(int(rng.integers(20, 50))):
        a, b = map(int, rng.permutation(n)[:2])
        if rng.random() < 0.7:
            a = int(busy[rng.integers(3)])
        if a != b:
            qc.cx(*((a, b) if rng.random() < 0.5 else (b, a)))
    return qc


def same_unitary_action(r):
    """The routed circuit against the input, on a random product state of the input's qubits."""
    source, n, size = r.problem.circuit, r.problem.circuit.num_qubits, r.circuit.num_qubits
    angles = np.random.default_rng(1).uniform(0, 3, (n, 3))
    a, b = QuantumCircuit(size), QuantumCircuit(size)
    at = list(range(size))                                # where the content of each physical qubit ends
    for inst in r.circuit.data:
        if inst.operation.name == "swap":
            p, q = (at.index(r.circuit.find_bit(x).index) for x in inst.qubits)
            at[p], at[q] = at[q], at[p]
    for v in range(n):
        a.u(*angles[v], int(r.layout[v]))
        b.u(*angles[v], at[int(r.layout[v])])
    a.compose(r.circuit, inplace=True)
    b.compose(source, [at[int(p)] for p in r.layout], inplace=True)
    return abs(Statevector(a).inner(Statevector(b))) == pytest.approx(1, abs=1e-9)


@pytest.mark.parametrize("seed", range(12))
def test_routings_are_checked_and_simulated(seed):
    for r in routed(commuting(seed, n=4 + seed % 4), seed):
        assert r.check()
        assert same_unitary_action(r)


@pytest.mark.parametrize("seed", range(40))
def test_overlapping_gatherings(seed):
    found = routed(hubs(seed), seed, keep=8)
    assert all(r.check() for r in found)
    assert same_unitary_action(found[0])


@pytest.mark.parametrize("shared_target", [True, False])
def test_a_star_is_gathered_along_the_lattice(shared_target):
    best = routed(star(7, shared_target))[0]
    assert any(what == "gather" for what, _ in best.record)
    assert best.check() and same_unitary_action(best)


def test_a_phase_block_is_one_item_that_is_diagonal():
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.t(0)
    qc.rz(0.3, 1)
    qc.cx(0, 2)                                           # diagonal on qubit 0: may stand between the two CX
    qc.cx(0, 1)
    qc.cx(1, 2)
    items = items_of(qc)
    assert [len(t.ops) for t in items if t.kind == TWO] == [3, 1, 1]
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.rz(0.3, 1)
    qc.h(0)
    qc.cx(0, 1)
    assert [len(t.ops) for t in items_of(qc)] == [1, 1, 1, 1]


def test_the_check_rejects_wrong_circuits():
    qc = commuting(3)
    qc.h(0)
    r = routed(qc)[0]
    data = list(r.circuit.data)

    def broken(change):
        r.circuit.data = change(list(data))
        with pytest.raises((AssertionError, IndexError, KeyError)):
            r.check()
        r.circuit.data = data

    broken(lambda d: d[:-1])
    swaps = [i for i, (what, _) in enumerate(r.record) if what == "swap"]
    if swaps:
        broken(lambda d: d[:swaps[0]] + d[swaps[0] + 1:])
    first = next(i for i, x in enumerate(data) if x.operation.name == "cx")
    broken(lambda d: d[:first] + [d[first].replace(qubits=d[first].qubits[::-1])] + d[first + 1:])
    assert r.check()


def test_the_check_rejects_a_gate_on_a_gathered_qubit():
    """cx x y; cx y t; cx x y is a gathering; with an H on y inside it is not."""
    from superopt.time_router import OTHER, X, Z, _runs, _ungather
    pair, use = (("gather", 0), [(1, Z), (2, X)]), ("cx", [(2, Z), (0, X)])
    want = [("cx", [(1, Z), (0, X)]), ("cx", [(2, Z), (0, X)])]
    assert _runs(_ungather([pair, use, pair])) == _runs(want)
    with pytest.raises(AssertionError):
        _ungather([pair, use, (7, [(2, OTHER)]), pair])
    with pytest.raises(AssertionError):
        _ungather([pair, use])


def test_order_of_non_commuting_gates_is_kept():
    from superopt.time_router import OTHER, X, Z, _runs
    a, b, h = ("cx", [(0, Z), (1, X)]), ("cx", [(2, Z), (1, X)]), (5, [(1, OTHER)])
    assert _runs([a, b, h]) == _runs([b, a, h])
    assert _runs([a, h, b]) != _runs([a, b, h])
    assert _runs([a, ("cx", [(1, Z), (2, X)])]) != _runs([("cx", [(1, Z), (2, X)]), a])


def test_same_seed_same_result():
    a, b = (routed(commuting(5), 3)[0] for _ in range(2))
    assert a.time == b.time and a.circuit == b.circuit


@pytest.mark.parametrize("seed", range(3))
def test_search_times_is_exact_and_never_slower_than_level_3(table, alternatives, seed):  # noqa: F811
    target, qc = small_target(), program(seed)
    out, end, report = search_times(qc, target, seed, table, alternatives, timed(target), effort=EFFORT)
    assert end <= report["candidates"][0]["time"] == min(c["time"] for c in report["candidates"] if c["rank"] == "qiskit")
    assert end == min(c["time"] for c in report["candidates"])
    where = out.layout.initial_index_layout(filter_ancillas=True)
    start = {q: tuple(np.random.default_rng(q).uniform(0, 3, 3)) for q in range(5)}
    assert np.allclose(distribution(out, {where[q]: a for q, a in start.items()}), distribution(qc, start), atol=1e-9)


def test_dynamic_circuits(table, alternatives):  # noqa: F811
    """Measurement, feed-forward and reset keep their order, and gates can replace feed-forward."""
    qc = QuantumCircuit(5, 5)
    qc.h(range(5))
    qc.cx(0, 3)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(4)
    qc.reset(0)
    qc.cx(4, 1)
    qc.cx(2, 4)
    qc.measure(range(1, 5), range(1, 5))
    for r in routed(qc):
        assert r.check()
    target = small_target()
    _, ps = kingston_couplings(target)
    clock = lambda c: (c, routed_time(circuit_to_dag(c), ps))                                  # noqa: E731
    _, plain, _ = search_times(qc, target, 0, table, alternatives, clock, effort=EFFORT)
    _, gates, report = search_times(qc, target, 0, table, alternatives, clock, effort=EFFORT, gates=2)
    assert gates <= plain
    assert any(c["form"] for c in report["candidates"])


def test_an_unknown_instruction_is_reported():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    assert not Problem(qc).known


def test_the_swap_network_routes_a_qft_and_gives_up_on_a_sparse_circuit():
    device, rng = Device(FakeKingston().target), np.random.default_rng(0)
    qft = QuantumCircuit(24)
    for a in range(24):
        qft.h(a)
        for b in range(a + 1, min(24, a + 16)):           # the smallest rotations are missing, as after Qiskit's level 3
            qft.cp(np.pi / 2 ** (b - a), a, b)
    sparse = QuantumCircuit(128)                          # nearly every pair may pass without a gate: far too many SWAPs
    for a, b in rng.permutation(128).reshape(64, 2):
        sparse.cz(int(a), int(b))
    times = {}
    for name, circuit in (("qft", transpile(qft, basis_gates=["cx", "rz", "h"], optimization_level=0)), ("sparse", sparse)):
        problem = Problem(circuit)
        for eager in (0, -2):
            row = _row(rng, np.array([0.5, 1, 0.3, 0.05, 10, 0.5, 0, eager]))
            layout = _line(problem, device, np.random.default_rng(1), True)
            for k in range(2):
                t, steps, end = route(problem.forward, layout, 0, device.cz, device.distance, device.near, row)
                assert t < np.inf and len(steps) < 40 * len(problem.items)
                assert Routed(problem, device, (t, len(steps), layout, row)).check()
                times.setdefault((name, eager), t)
                layout = end
    assert times["qft", -2] < 0.7 * times["qft", 0]


def test_a_program_the_router_cannot_read_still_competes_with_its_converted_forms(table, alternatives, monkeypatch):  # noqa: F811
    """The router cannot take a conditional on three qubits, but conditionals=True has forms of this program that it can take; the program itself is tried as well."""
    from superopt import time_search
    qc = QuantumCircuit(4, 5)
    qc.h(range(4))
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.cz(1, 2)
        qc.cz(2, 3)
    qc.h([2, 3])
    qc.measure(range(4), range(1, 5))
    target = small_target()
    _, ps = kingston_couplings(target)
    clock, plain = lambda c: (c, routed_time(circuit_to_dag(c), ps)), []                        # noqa: E731
    original = time_search.search_mappings
    monkeypatch.setattr(time_search, "search_mappings", lambda *a, **k: plain.append(original(*a, **k)) or plain[-1])
    out, end, report = search_times(qc, target, 0, table, alternatives, clock, effort=EFFORT, gates=2, conditionals=True)
    tried = [c for c in report["candidates"] if c.get("fallback")]
    assert len(plain) == len(tried) == 1 and tried[0]["time"] == plain[0][1]
    assert any(c["form"] for c in report["candidates"])                                          # the converted forms are there too
    assert end == min(c["time"] for c in report["candidates"]) <= plain[0][1]
    want, got = _distribution(qc), _distribution(_compact(out))
    assert all(abs(want.get(k, 0) - got.get(k, 0)) < 1e-9 for k in set(want) | set(got))
    # with accept, a refused fallback is not returned
    out, _, report = search_times(qc, target, 0, table, alternatives, clock, effort=EFFORT, gates=2, conditionals=True, accept=lambda c: "if_else" not in c.count_ops())
    assert "if_else" not in out.count_ops() or all("refused" in c for c in report["candidates"])
