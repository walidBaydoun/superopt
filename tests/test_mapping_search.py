"""The joint search over circuit versions and mappings (superopt/mapping_search.py): the output is
never slower than level 3 with the same seed, every two-qubit gate is on a coupler, and the
measured distribution is the input's for random start states of the program's qubits."""
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import Statevector
from qiskit.transpiler import generate_preset_pass_manager

from superopt.mapping_search import RankMappings, UseMapping, _pass_manager, circuit_versions, routed_time, search_mappings
from superopt.physical_search import kingston_couplings
from test_physical_search import EDGES, SLOW, small_target
from test_search_rewrite import alternatives, table  # noqa: F401 (fixtures)

CZ, SX = 68_000, 32_000


def program(seed, n=5, gates=24):
    """A random measured circuit whose CXs join any two qubits, so the device needs SWAPs."""
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n, n)
    for _ in range(gates):
        if rng.random() < 0.5:
            a, b = rng.choice(n, 2, replace=False)
            qc.cx(int(a), int(b))
        else:
            getattr(qc, ["h", "s", "t", "x"][rng.integers(4)])(int(rng.integers(n)))
    qc.measure(range(n), range(n))
    return qc


def timed(target):
    def measure(c):
        return c, c.estimate_duration(target)
    return measure


def distribution(circ, start):
    """Exact probabilities of the final measurements, with a 1-qubit gate first on some qubits."""
    u, measured = QuantumCircuit(circ.num_qubits), {}
    for q, angles in start.items():
        u.u(*angles, q)
    for inst in circ.data:
        qs = [circ.find_bit(q).index for q in inst.qubits]
        if inst.operation.name == "measure":
            measured[circ.find_bit(inst.clbits[0]).index] = qs[0]
        elif inst.operation.name != "barrier":
            assert inst.operation.name not in ("reset", "if_else")
            u.append(inst.operation, qs)
    return Statevector(u).probabilities([measured[b] for b in sorted(measured)])


def test_routed_time_follows_the_schedule():
    _, ps = kingston_couplings(small_target())
    qc = QuantumCircuit(7, 1)
    qc.cx(0, 1)                                   # SX, CZ, SX on the target
    assert routed_time(circuit_to_dag(qc), ps) == CZ + 2 * SX
    qc.rz(0.3, 1)                                 # free
    qc.swap(0, 1)                                 # 3 CZ and 4 layers of SX
    assert routed_time(circuit_to_dag(qc), ps) == CZ + 2 * SX + 3 * CZ + 4 * SX
    qc.h(6)                                       # in parallel
    assert routed_time(circuit_to_dag(qc), ps) == CZ + 2 * SX + 3 * CZ + 4 * SX
    slow = QuantumCircuit(7)
    slow.swap(*SLOW)
    assert routed_time(circuit_to_dag(slow), ps) == 3 * 108_000 + 4 * SX


def test_routed_time_of_measurement_feed_forward_and_reset():
    _, ps = kingston_couplings(small_target())
    qc = QuantumCircuit(7, 1)
    qc.reset(0)                                   # first on its qubit: the clean-up removes it
    qc.measure(0, 0)
    assert routed_time(circuit_to_dag(qc), ps) == 2_280_000
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    assert routed_time(circuit_to_dag(qc), ps) == 2_280_000 + 600_000 + SX


def test_mappings_are_ranked_by_time_and_survive_reuse():
    target = small_target()
    _, ps = kingston_couplings(target)
    qc = program(3)
    rank = RankMappings(target, ps, seed=5, tries=30, keep=4)
    own = _pass_manager(target, 0, rank).run(qc)
    assert own == generate_preset_pass_manager(3, target=target, seed_transpiler=0).run(qc)   # level 3's own mapping
    assert own == _pass_manager(target, 0, UseMapping(rank.own)).run(qc)
    first = _pass_manager(target, 0, UseMapping(rank.found[0])).run(qc)
    times = [m.time for m in rank.found]
    assert 1 < len(times) <= 4 and times == sorted(times)
    assert all(m.time == routed_time(m.dag, ps) for m in rank.found)
    # Qiskit's later passes edit the dag they are given, so a mapping must give the same circuit again
    for _ in range(2):
        again = _pass_manager(target, 0, UseMapping(rank.found[0])).run(qc)
        assert again == first
    assert all(m.time == routed_time(m.dag, ps) for m in rank.found)


def test_versions_are_distinct_and_start_with_the_input(table, alternatives):  # noqa: F811
    qc = QuantumCircuit(3, 3)
    qc.cx(0, 1); qc.cx(1, 2); qc.cx(0, 1)
    qc.measure(range(3), range(3))
    names = [n for n, _ in circuit_versions(qc, table, alternatives)]
    assert names[0] == "input" and len(names) > 1
    bell = QuantumCircuit(2)
    bell.h(0); bell.cx(0, 1)
    assert [n for n, _ in circuit_versions(bell, table, alternatives)] == ["input"]


@pytest.mark.parametrize("seed", range(6))
def test_output_is_equal_on_couplers_and_never_slower(table, alternatives, seed):  # noqa: F811
    target = small_target()
    qc = program(seed)
    base = generate_preset_pass_manager(3, target=target, seed_transpiler=seed).run(qc).estimate_duration(target)
    out, end, report = search_mappings(qc, target, seed, table, alternatives, measure=timed(target), tries=20)
    assert end == out.estimate_duration(target) == min(c["time"] for c in report["candidates"]) <= base
    assert not report["candidates"][0]["rules_after_routing"] and report["candidates"][0]["time"] == base
    edges = {frozenset(e) for e in EDGES}
    assert all(frozenset(out.find_bit(q).index for q in i.qubits) in edges for i in out.data
               if len(i.qubits) == 2 and i.operation.name != "barrier")
    where = out.layout.initial_index_layout(filter_ancillas=True)
    rng = np.random.default_rng(seed)
    for start in ({}, {q: tuple(rng.uniform(0, math.pi, 3)) for q in range(qc.num_qubits)}):
        want = distribution(qc, start)
        got = distribution(out, {where[q]: a for q, a in start.items()})
        assert np.allclose(want, got, atol=1e-9)


def test_same_seed_same_output(table, alternatives):  # noqa: F811
    target = small_target()
    runs = [search_mappings(program(1), target, 4, table, alternatives, measure=timed(target), tries=10) for _ in range(2)]
    assert runs[0][0] == runs[1][0] and runs[0][1] == runs[1][1]


def test_mapping_choice_alone_uses_no_rules(table):  # noqa: F811
    target = small_target()
    _, _, report = search_mappings(program(2), target, 0, table, measure=timed(target), versions=("input",),
                                   tries=10, physical=False)
    assert not any(c["rules_after_routing"] for c in report["candidates"])
    assert {c["version"] for c in report["candidates"]} == {"input"}
