"""Compiled code (superopt/native), the mapper built on it (superopt/mapper.py) and the quick mode of the joint
search: the search gives the Python search's circuits, every mapping undoes to its input, and a broken one is refused."""
import math
import random

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Statevector

from superopt import native
from superopt.certify import _exchanges_commute
from superopt.mapper import MapperError, mappings
from superopt.mapping_search import RankMappings, _pass_manager, routed_time, search_mappings
from superopt.physical_search import PhysicalSearchPass, _expand_swaps, check_proof, kingston_couplings
from superopt.reverify import equal_on_own_wires, _own_wires
from superopt.verifier import equivalent
from test_mapping_search import distribution, program, timed
from test_physical_search import EDGES, physical_ops, small_target
from test_search_rewrite import alternatives, circuit, ops_of, random_ops, run, table  # noqa: F401 (fixtures)

compiled = pytest.mark.skipif(native.library() is None, reason="no C++ compiler")
ONE = dict(beam=1, local_beam=1, children=1)
PAIRS = {tuple(sorted(e)) for e in EDGES}


@compiled
@pytest.mark.parametrize("seed", range(8))
def test_compiled_search_is_the_python_search(table, alternatives, seed, monkeypatch):  # noqa: F811
    qc = circuit(random_ops(random.Random(seed), 3, 2, 40), 3, 2)
    got = {}
    for on in "10":
        monkeypatch.setenv("SUPEROPT_NATIVE", on)
        getattr(table, "local_options", {}).clear()
        got[on] = [run(table, qc, "search", **ONE, alternatives=alternatives, alt_strict=s) for s in (True, False)]
    for a, b in zip(got["1"], got["0"]):
        assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]             # circuit, log, certificate


@compiled
def test_compiled_search_reports_an_error_of_the_lookup(table, monkeypatch):  # noqa: F811
    from superopt.search_rewrite import SearchRewriter

    def broken(self, local):
        raise ValueError("lookup")
    monkeypatch.setattr(SearchRewriter, "_options", broken)
    with pytest.raises(ValueError, match="lookup"):
        run(table, circuit(random_ops(random.Random(0), 3, 2, 20), 3, 2), "search", **ONE)


def _mapped(seed, n=6, gates=30):
    dag = circuit_to_dag(program(seed, n, gates))
    _, ps = kingston_couplings(small_target())
    return dag, ps, mappings(dag, 7, ps, seed, 20, 4)


def _ends(qc, first, last):
    """Probabilities of the six program qubits at the end (on qubits `last`), from a product state (on `first`)."""
    u = QuantumCircuit(7)
    for v in range(6):
        u.u(0.3 + v, 1.1, 0.2 * v, first[v])
    for inst in qc.data:
        if inst.operation.name != "measure":
            u.append(inst.operation, [qc.find_bit(q).index for q in inst.qubits])
    return Statevector(u).probabilities([last[v] for v in range(6)])


@compiled
@pytest.mark.parametrize("seed", range(10))
def test_mappings_undo_to_the_input(seed):
    dag, ps, found = _mapped(seed)
    assert 1 <= len(found) <= 4 and [r.time for r in found] == sorted(r.time for r in found)
    for r in found:
        out, properties = r.build()
        assert routed_time(out, ps) == r.time and out.count_ops().get("swap", 0) == r.swaps
        qc = dag_to_circuit(out)
        assert all(tuple(sorted(qc.find_bit(q).index for q in i.qubits)) in PAIRS
                   for i in qc.data if len(i.qubits) == 2 and i.operation.name != "barrier")
        assert np.allclose(_ends(dag_to_circuit(dag), range(6), range(6)), _ends(qc, r.initial, r.final), atol=1e-9)
        layout = properties["layout"].get_virtual_bits()
        assert [layout[q] for q in dag.qubits] == r.initial[:dag.num_qubits()]


@compiled
def test_a_broken_mapping_is_refused():
    _, ps, found = _mapped(1)
    routing = next(r for r in found if r.swaps)
    steps, final = list(routing.steps), list(routing.final)
    routing.check(ps)
    swap = next(i for i, x in enumerate(steps) if isinstance(x, tuple))
    gates = [i for i, x in enumerate(steps) if not isinstance(x, tuple)]
    last = {}
    clash = None                                    # two instructions that share a wire
    for i in gates:
        for w in routing.nodes[steps[i]].qargs:
            if w in last:
                clash = (last[w], i)
            last[w] = i
    exchanged = list(steps)
    exchanged[clash[0]], exchanged[clash[1]] = steps[clash[1]], steps[clash[0]]
    for bad in (steps[:swap] + steps[swap + 1:], [x for i, x in enumerate(steps) if i != gates[0]], steps + [steps[gates[0]]],
                exchanged, steps[:swap] + [(0, 4)] + steps[swap + 1:]):
        routing.steps = bad
        with pytest.raises(MapperError):
            routing.check(ps)
    routing.steps, routing.final = steps, final[1:] + final[:1]
    with pytest.raises(MapperError):
        routing.check(ps)


@compiled
def test_the_mapper_leaves_wide_instructions_to_qiskit():
    qc = QuantumCircuit(4)
    qc.ccx(0, 1, 3)
    _, ps = kingston_couplings(small_target())
    assert mappings(circuit_to_dag(qc), 7, ps, 0, 5, 2) is None


@compiled
def test_a_barrier_keeps_its_place():
    qc = QuantumCircuit(5, 5)
    qc.cx(0, 4); qc.barrier(); qc.cx(1, 3); qc.measure(range(5), range(5))
    _, ps = kingston_couplings(small_target())
    for r in mappings(circuit_to_dag(qc), 7, ps, 0, 10, 3):
        names = [r.nodes[x].op.name for x in r.steps if not isinstance(x, tuple)]
        assert names[:2] == ["cx", "barrier"] and len(names) == 8


@pytest.mark.parametrize("seed", range(10))
def test_estimate_is_the_end_after_one_pass(table, alternatives, seed):  # noqa: F811
    target = small_target()
    pairs, ps = kingston_couplings(target)
    ops = physical_ops(random.Random(seed), 40)
    qc = QuantumCircuit(7, 2)
    for op in ops:
        if op[0] == "swap":
            qc.swap(*op[1:])
        else:
            qc.compose(circuit([op], 7, 2), inplace=True)
    qc = dag_to_circuit(circuit_to_dag(qc))           # in the order the pass gets it
    options = dict(ONE, alternatives=alternatives, max_passes=1)
    search = PhysicalSearchPass(table, pairs, ps, options, prepend_resets=False, check=True)
    before = qc.copy()
    end = search.estimate(qc)
    assert qc == before
    from superopt.rewrite_pass import _item_from_op
    from superopt.search_rewrite import _PAIR_PS, _PLANS, schedule
    out = dag_to_circuit(search.run(circuit_to_dag(qc)))
    saved = dict(_PAIR_PS)
    try:
        _PAIR_PS.clear(); _PAIR_PS.update({frozenset(p): x for p, x in ps.items()}); _PLANS.clear()
        assert end == schedule([_item_from_op(op) for op in ops_of(out)])[0]
    finally:
        _PAIR_PS.clear(); _PAIR_PS.update(saved); _PLANS.clear()
    assert _expand_swaps(qc, ()).count_ops().get("swap", 0) == 0


@pytest.mark.parametrize("seed", range(6))
def test_quick_output_is_equal_on_couplers_and_not_slower(table, alternatives, seed):  # noqa: F811
    target, qc = small_target(), program(seed)
    out, end, report = search_mappings(qc, target, seed, table, alternatives, measure=timed(target), tries=20, quick=True, angles=True)
    assert end == out.estimate_duration(target) == min(c["time"] for c in report["candidates"]) <= report["candidates"][0]["time"]
    assert len(report["candidates"]) == 2             # level 3 and one finished pair
    assert all(tuple(sorted(out.find_bit(q).index for q in i.qubits)) in PAIRS for i in out.data
               if len(i.qubits) == 2 and i.operation.name != "barrier")
    where = out.layout.initial_index_layout(filter_ancillas=True)
    rng = np.random.default_rng(seed)
    start = {q: tuple(rng.uniform(0, math.pi, 3)) for q in range(qc.num_qubits)}
    assert np.allclose(distribution(qc, start), distribution(out, {where[q]: a for q, a in start.items()}), atol=1e-9)


def test_only_the_output_is_proved_and_a_bad_proof_stops_it(table, alternatives, monkeypatch):  # noqa: F811
    import superopt.mapping_search as MS
    calls = []

    def refuse(name, log, certificate, circuits):
        calls.append(name)
        raise AssertionError(name)
    target = small_target()
    monkeypatch.setattr(MS, "check_proof", refuse)
    with pytest.raises(AssertionError):
        for seed in range(6):
            search_mappings(program(seed), target, seed, table, alternatives, measure=timed(target), tries=5)
    assert len(calls) == 1
    monkeypatch.setattr(MS, "check_proof", check_proof)
    search_mappings(program(0), target, 0, table, alternatives, measure=timed(target), tries=5)


def test_without_the_library_qiskit_maps(table, alternatives, monkeypatch):  # noqa: F811
    monkeypatch.setenv("SUPEROPT_NATIVE", "0")
    target = small_target()
    _, ps = kingston_couplings(target)
    rank = RankMappings(target, ps, seed=5, tries=5, keep=2, mapper="own")
    _pass_manager(target, 0, rank).run(program(3))
    assert rank.found and all(m.time == routed_time(m.dag, ps) for m in rank.found)


# ---------- the faster proof checks against the ones they stand in for ----------

def test_windows_on_their_own_wires_agree_with_the_verifier():
    rng, seen = random.Random(5), [0, 0]
    ops = [("h", 0), ("s", 1), ("t", 0), ("cx", 0, 1), ("cx", 1, 0), ("measure", 0, 0), ("reset", 1), ("if_x", 0, 1), ("if_z", 0, 0), ("x", 1)]
    same = [([("h", 0), ("h", 0)], []), ([("x", 1), ("x", 1)], []), ([("measure", 0, 0), ("if_z", 0, 0)], [("measure", 0, 0)]),
            ([("reset", 1), ("reset", 1)], [("reset", 1)])]
    for _ in range(300):
        a = [rng.choice(ops) for _ in range(rng.randint(1, 3))]
        b = [rng.choice(ops) for _ in range(rng.randint(0, 3))]
        if rng.random() < 0.5:
            x, y = rng.choice(same)
            a, b = a + x, a + y
        window, nq, nc = _own_wires(tuple(a), tuple(b), None)
        want = equivalent(*window)
        assert equal_on_own_wires(*window, nq, nc) == want
        seen[want] += 1
    assert min(seen) > 30


def test_exchanges_commute_only_when_every_wire_keeps_its_order():
    opaque = {0: {"qubits": [1], "clbits": [0]}}
    assert _exchanges_commute([("h", 0), ("x", 1), ("h", 0)], [1, 0, 1], opaque)
    assert not _exchanges_commute([("h", 0), ("x", 0), ("h", 0)], [1, 0, 1], opaque)
    # two reads of a bit may change places, a read and a write may not
    assert _exchanges_commute([("if_x", 0, 0), ("if_x", 0, 1), ("if_z", 0, 0)], [1, 0, 1], opaque)
    assert not _exchanges_commute([("if_x", 0, 0), ("measure", 1, 0), ("if_z", 0, 0)], [1, 0, 1], opaque)
    assert not _exchanges_commute([("measure", 2, 0), ("@opaque", 0), ("h", 2)], [1, 0, 1], opaque)
