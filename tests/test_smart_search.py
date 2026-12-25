"""The smart search (superopt/smart_search.py, superopt/smart_router.py): every routing passes the exact check and an independent
simulation, the output does not depend on the number of cores, and it is never slower than level 3."""
import os
import sys

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag

from superopt import smart_router
from superopt.mapping_search import _pass_manager, routed_time
from superopt.physical_search import kingston_couplings
from superopt.smart_router import FIRST, LANES, Search, begin, lattice_paths
from superopt.smart_search import VF2_CALLS, search_smart
from superopt.time_router import Device, Problem, Routed, route
from test_mapping_search import distribution, program, timed
from test_physical_search import small_target
from test_search_rewrite import alternatives, table  # noqa: F401 (fixtures)
from test_time_router import commuting, hubs, same_unitary_action, star

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "v2"))
import dynamic_pairs as D  # noqa: E402

EFFORT = 0.05


def searched(circuit, seed=0, budget=60_000):
    device, problem = Device(small_target()), Problem(circuit)
    assert problem.known
    search = Search(problem, device, seed)
    search.start(budget).improve(budget)
    return device, problem, search


@pytest.mark.parametrize("seed", range(12))
def test_routings_are_checked_and_simulated(seed):
    device, problem, search = searched((commuting, hubs)[seed % 2](seed), seed)
    found = search.found(3)
    assert found and [f[0] for f in found] == sorted(f[0] for f in found) and found[0][0] == search.best
    for f in found:
        r = Routed(problem, device, f)
        assert r.check() and same_unitary_action(r)


def test_the_local_search_only_improves():
    _, problem, search = searched(commuting(3, 7, 60), budget=20_000)
    before = search.best
    search.improve(200_000)
    assert search.best <= before


def test_the_result_does_not_depend_on_the_number_of_cores(monkeypatch):
    results = []
    for cores in ("1", "2", "4"):
        monkeypatch.setenv("SUPEROPT_THREADS", cores)
        _, _, search = searched(hubs(4), 7)
        results.append([(t, k, layout.tolist(), plan.tolist()) for t, k, layout, plan in search.found(8)])
    assert results[0] == results[1] == results[2]


def test_an_error_in_a_part_is_raised(monkeypatch):
    def broken():
        raise ValueError("broken")
    monkeypatch.setenv("SUPEROPT_THREADS", "2")
    with pytest.raises(ValueError):
        begin([broken])()


def test_the_rises_are_where_the_expected_end_rose():
    """Each is a step of the pass, the steps go up, and with the first expectation they add up to the last one."""
    problem, device = Problem(commuting(1, 7, 80)), Device(small_target())
    f = Search(problem, device, 0).start(20_000).found(1)[0]
    rises, rest = np.zeros((200, 4)), (0, device.cz, device.distance, device.near)
    t, steps, _, expected = smart_router._route(problem.forward, f[2], *rest, f[3], np.inf, smart_router.MOST, rises)
    assert t == f[0]
    rows = rises[1:int(rises[0, 0]) + 1]
    assert (np.diff(rows[:, 0]) >= 0).all() and (rows[:, 0] <= len(steps)).all() and (rows[:, 1] > 0).all()
    assert rows[:, 1].sum() < expected and (rows[:, 2:] < 7).all()


def test_the_bound_only_stops_passes_that_would_end_later():
    """A pass within the bound gives the same routing with and without it."""
    problem, device = Problem(commuting(2, 7, 60)), Device(small_target())
    rest = (0, device.cz, device.distance, device.near)
    for f in Search(problem, device, 0).start(40_000).found(8):
        t, steps, _ = route(problem.forward, f[2], *rest, f[3], np.inf, smart_router.MOST)
        again, same, _, expected = smart_router._route(problem.forward, f[2], *rest, f[3], np.inf, smart_router.MOST, np.zeros((1, 4)))
        assert (t, list(steps)) == (again, list(same)) and t == f[0]
        assert route(problem.forward, f[2], *rest, f[3], expected + 1, smart_router.MOST)[0] == t
        assert expected <= 0 or route(problem.forward, f[2], *rest, f[3], expected - 1, smart_router.MOST)[0] == np.inf


def test_small_and_special_circuits():
    one = QuantumCircuit(1)
    one.h(0)
    two = QuantumCircuit(2)
    two.cx(0, 1)
    apart = QuantumCircuit(6)
    apart.h(range(6))
    for circuit in (one, two, apart, star(7), star(7, False)):
        device, problem, search = searched(circuit)
        assert Routed(problem, device, search.found(1)[0]).check()


def test_paths_of_the_lattice():
    device = Device(small_target())
    for n in (1, 2, 5, device.size):
        for path in lattice_paths(device, n):
            assert len(set(path.tolist())) == n


def test_every_lane_gets_first_settings():
    assert len(FIRST) >= LANES and (FIRST[:, 0] < 5).all()


def clock(circuit):
    return circuit, routed_time(circuit_to_dag(circuit), kingston_couplings(small_target())[1])


@pytest.mark.parametrize("seed", range(4))
def test_search_smart_is_exact_and_never_slower_than_level_3(table, alternatives, seed):  # noqa: F811
    target, qc = small_target(), program(seed)
    out, end, report = search_smart(qc, target, seed, table, alternatives, timed(target), effort=EFFORT, finish=1 + seed % 2, rules=seed != 3)
    level3 = timed(target)(_pass_manager(target, seed, vf2_calls=VF2_CALLS).run(qc))[1]
    assert end <= level3 and level3 == next(c["time"] for c in report["candidates"] if c["rank"] == "qiskit")
    assert end == min(c["time"] for c in report["candidates"])
    where = out.layout.initial_index_layout(filter_ancillas=True)
    start = {q: tuple(np.random.default_rng(q).uniform(0, 3, 3)) for q in range(5)}
    assert np.allclose(distribution(out, {where[q]: a for q, a in start.items()}), distribution(qc, start), atol=1e-9)


def test_dynamic_circuits(table, alternatives):  # noqa: F811
    """Measurement, feed-forward and reset stay correct, and gates can replace feed-forward."""
    qc = QuantumCircuit(5, 5)
    qc.h(range(5))
    qc.cx(0, 3)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x([4, 2])
    qc.reset(0)
    qc.cx(4, 1)
    qc.cx(2, 4)
    qc.measure(range(1, 5), range(1, 5))
    target = small_target()
    for gates in (0, 2):
        out, end, report = search_smart(qc, target, 0, table, alternatives, clock, effort=EFFORT, gates=gates)
        assert D.distance(D.distribution(out, range(5)), D.distribution(qc, range(5))) < 1e-9
        assert end <= report["candidates"][0]["time"]


def test_gates_in_place_of_feed_forward_run_in_the_race(table, alternatives):  # noqa: F811
    qc = QuantumCircuit(4, 4)
    for k in range(3):                                    # one qubit after another gets a correction from a measured one
        qc.h(k)
        qc.cx(k, k + 1)
        qc.measure(k, k)
        with qc.if_test((qc.clbits[k], 1)):
            qc.x(k + 1)
    qc.measure(3, 3)
    for gates in (0, 2):
        out, _, report = search_smart(qc, small_target(), 0, table, alternatives, clock, effort=EFFORT, gates=gates)
        assert D.distance(D.distribution(out, range(4)), D.distribution(qc, range(4))) < 1e-9
        assert any(r["form"] for r in report["race"]) == bool(gates) and any(r["kept"] for r in report["race"])


def test_an_unknown_instruction_goes_to_the_older_search(table, alternatives):  # noqa: F811
    target, qc = small_target(), QuantumCircuit(3, 3)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.cx(1, 2)
    qc.measure([1, 2], [1, 2])
    out, end, report = search_smart(qc, target, 0, table, alternatives, clock, effort=EFFORT)
    assert end == min(c["time"] for c in report["candidates"])
    assert D.distance(D.distribution(out, range(3)), D.distribution(qc, range(3))) < 1e-9
