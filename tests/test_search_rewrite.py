"""The search mode (superopt/search_rewrite.py): its schedule model, and that every output
is proved, is the same channel as its input, and is never longer under that model."""
import gzip
import json
import os
import random

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import random_density_matrix
from qiskit.transpiler import PassManager

from superopt.certify import Checker
from superopt.circuit import OP_ARGS as OP_KINDS
from superopt.graph_rewrite import GraphRewriter
from superopt.reverify import check_windows
from superopt.rewrite_pass import DynamicRulesPass, _append, _item_from_op, _to_item, _GATES, T_GATES, load_rules
from superopt.search_rewrite import SearchRewriter, schedule
from test_deferred import channel

ROOT = os.path.join(os.path.dirname(__file__), "..")
ECC_K_T = os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_kingston_rules.json.gz")
pytestmark = pytest.mark.skipif(not os.path.exists(ECC_K_T), reason="rule table missing")


@pytest.fixture(scope="module")
def table():
    with gzip.open(ECC_K_T, "rt") as fh:
        return load_rules(json.load(fh))


def circuit(ops, n, m):
    qc = QuantumCircuit(n, m)
    for op in ops:
        _append(qc, op)
    return qc


def ops_of(qc):
    return [_to_item(i, qc, _GATES | T_GATES).op for i in qc.data]


def random_ops(rng, n, m, length):
    ops = []
    for _ in range(length):
        k, q, c = rng.random(), rng.randrange(n), rng.randrange(m)
        if k < 0.35:
            ops.append((rng.choice(["h", "s", "t", "tdg", "x"]), q))
        elif k < 0.6:
            a, b = rng.sample(range(n), 2)
            ops.append(("cx", a, b))
        elif k < 0.72:
            ops.append(("measure", q, c))
        elif k < 0.8:
            ops.append(("reset", q))
        elif k < 0.95:
            ops.append((rng.choice(["if_x", "if_z"]), c, q))
        else:
            ops.append(("copy", c, 1 - c))
    return ops


def run(table, qc, matcher, **opts):
    rp = DynamicRulesPass(table, matcher=matcher, objective="duration", search_options=opts or None)
    pm = PassManager([rp])
    out = pm.run(qc.copy())
    return out, pm.property_set["dynamic_rules_log"] or [], pm.property_set["dynamic_rules_certificate"]


# ---------- the schedule model ----------

def test_schedule_follows_the_device_rules():
    # a measurement waits for its qubit and bit; a conditional starts T_FF (600 ns) after
    # its bit is ready and leaves the bit free; a copy sets only its target
    its = [_item_from_op(op) for op in (("h", 0), ("measure", 0, 0), ("if_x", 0, 1), ("h", 0),
                                         ("copy", 0, 1), ("measure", 2, 1))]
    end, ready = schedule(its)
    assert ready[("q", 0)] == 32000 + 2280000 + 32000
    assert ready[("q", 1)] == 32000 + 2280000 + 600000 + 32000
    assert ready[("c", 1)] == 32000 + 2280000 + 600000 + 2280000      # copy, then measure into c1
    assert end == ready[("c", 1)]


def test_schedule_runs_independent_wires_in_parallel():
    its = [_item_from_op(op) for op in (("x", 0), ("x", 1), ("reset", 0), ("reset", 1), ("cx", 0, 1))]
    assert schedule(its)[0] == 32000 + 2312000 + 132000


def test_reset_of_an_untouched_qubit_is_free():
    # the mapping step removes it (hardware.own_passes: the qubit starts in |0>)
    its = [_item_from_op(op) for op in (("reset", 0), ("h", 0), ("reset", 0))]
    assert schedule(its)[0] == 32000 + 2312000


# ---------- the search ----------

@pytest.mark.parametrize("seed", range(30))
def test_search_output_is_proved_and_the_same_channel(table, seed):
    rng = random.Random(seed)
    n, m = 3, 2
    qc = circuit(random_ops(rng, n, m, 24), n, m)
    out, log, cert = run(table, qc, "search", window=4, beam=3)
    assert check_windows(log)
    assert Checker().check(cert)
    rho = random_density_matrix(2 ** n, seed=seed).data
    a, b = channel(qc, rho), channel(out, rho)
    for k in set(a) | set(b):
        assert np.allclose(a.get(k, 0), b.get(k, 0), atol=1e-9)
    s_in = schedule([_item_from_op(op) for op in ops_of(qc)])[0]
    s_out = schedule([_item_from_op(op) for op in ops_of(out)])[0]
    assert s_out <= s_in


@pytest.mark.slow
def test_search_never_lengthens_the_schedule_where_greedy_does(table):
    """On random circuits, greedy (serial objective) sometimes lengthens the modeled
    schedule; the search never does, and it is shorter than greedy on average."""
    greedy_longer, diff = 0, []
    for seed in range(60):
        rng = random.Random(1000 + seed)
        qc = circuit(random_ops(rng, 3, 2, 30), 3, 2)
        s_in = schedule([_item_from_op(op) for op in ops_of(qc)])[0]
        g, _, _ = run(table, qc, "graph")
        s, _, cert = run(table, qc, "search")
        Checker().check(cert)
        s_g = schedule([_item_from_op(op) for op in ops_of(g)])[0]
        s_s = schedule([_item_from_op(op) for op in ops_of(s)])[0]
        assert s_s <= s_in
        greedy_longer += s_g > s_in
        diff.append(s_g - s_s)
    assert greedy_longer > 0
    assert np.mean(diff) > 0


def test_search_finds_what_greedy_finds_on_a_plain_chain(table):
    # nothing schedule-related to trade: both reach the same circuit
    qc = circuit([("h", 0), ("h", 0), ("x", 1), ("x", 1), ("cx", 0, 1), ("cx", 0, 1)], 2, 1)
    g, _, _ = run(table, qc, "graph")
    s, _, _ = run(table, qc, "search")
    assert ops_of(g) == ops_of(s) == []


def test_rewriter_options_reach_the_search(table):
    rw = SearchRewriter(table, window=5, reopen=2, beam=1, local_beam=1, children=1)
    assert (rw.window, rw.reopen, rw.beam) == (5, 2, 1)
    with pytest.raises(ValueError):
        DynamicRulesPass(table, matcher="search", objective="weight")
    assert isinstance(DynamicRulesPass(table, matcher="graph", objective="duration").rewriter, GraphRewriter)


# ---------- alternative equal pieces ----------

@pytest.fixture(scope="module")
def alternatives(tmp_path_factory):
    """The alternatives index of experiments/v2/alternatives.py, at 3 qubits and 3 operations."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "experiments", "v2"))
    import alternatives as A
    from superopt.search_rewrite import Alternatives
    path = str(tmp_path_factory.mktemp("alt") / "alt3.npz")
    A.build_index(3, 3, path, log=lambda *a: None)
    return Alternatives(path)


def test_alternatives_are_equal_pieces_on_the_same_wires(alternatives):
    from superopt import kraus
    from superopt.packed_table import PackedTable
    rng = random.Random(7)
    keys = sorted(alternatives._pos)
    assert len(keys) > 1000
    n_checked = 0
    for code in rng.sample(keys, 300):
        lhs = alternatives._decode(code)
        wires = {(k, a) for op in lhs for k, a in zip(OP_KINDS[op[0]], op[1:])}
        for alt in alternatives.get(lhs):
            assert alt != lhs
            assert {(k, a) for op in alt for k, a in zip(OP_KINDS[op[0]], op[1:])} <= wires
            assert kraus.equivalent(lhs, alt)
            n_checked += 1
    assert n_checked >= 300


@pytest.mark.parametrize("seed", range(12))
def test_search_with_alternatives_is_proved_and_the_same_channel(table, alternatives, seed):
    rng = random.Random(500 + seed)
    n, m = 3, 2
    qc = circuit(random_ops(rng, n, m, 24), n, m)
    out, log, cert = run(table, qc, "search", window=4, beam=3, alternatives=alternatives)
    assert check_windows(log)
    assert Checker().check(cert)
    rho = random_density_matrix(2 ** n, seed=seed).data
    a, b = channel(qc, rho), channel(out, rho)
    for k in set(a) | set(b):
        assert np.allclose(a.get(k, 0), b.get(k, 0), atol=1e-9)
    s_in = schedule([_item_from_op(op) for op in ops_of(qc)])[0]
    s_out = schedule([_item_from_op(op) for op in ops_of(out)])[0]
    assert s_out <= s_in


def test_a_pass_whose_rewrites_do_not_replay_is_dropped(table, monkeypatch):
    """If the searched rewrites do not replay on the whole circuit, the pass keeps its input
    and leaves no record behind."""
    from superopt import search_rewrite as SR

    def fail(self, items, base, rewrites, best):
        self.records.append({"S": [0], "D": [], "rhs": [], "discard": None})   # half-written
        self.log.append(None)
        raise SR.ReplayError("forced")
    monkeypatch.setattr(SR.SearchRewriter, "_replay", fail)
    qc = circuit([("h", 0), ("h", 0), ("x", 1), ("x", 1), ("cx", 0, 1), ("cx", 0, 1)], 2, 1)
    rp = DynamicRulesPass(table, matcher="search", objective="duration")
    pm = PassManager([rp])
    out = pm.run(qc.copy())
    assert ops_of(out) == ops_of(qc)
    assert rp.rewriter.records == [] and rp.rewriter.log == []
    assert rp.rewriter.stats["replay_rejected"] >= 1
    assert Checker().check(pm.property_set["dynamic_rules_certificate"])


def _pairs(qc):
    return {frozenset(op[1:3]) for op in ops_of(qc) if op[0] == "cx"}


@pytest.mark.parametrize("seed", range(8))
def test_keep_couplings_adds_no_new_pair_and_is_proved(table, alternatives, seed):
    """With keep_couplings every CX of the output joins a pair some CX of the input joins."""
    rng = random.Random(700 + seed)
    n, m = 4, 2
    qc = circuit(random_ops(rng, n, m, 28), n, m)
    out, log, cert = run(table, qc, "search", window=4, beam=3, alternatives=alternatives, keep_couplings=True)
    assert _pairs(out) <= _pairs(qc)
    assert check_windows(log)
    assert Checker().check(cert)
    rho = random_density_matrix(2 ** n, seed=seed).data
    a, b = channel(qc, rho), channel(out, rho)
    for k in set(a) | set(b):
        assert np.allclose(a.get(k, 0), b.get(k, 0), atol=1e-9)


def test_keep_couplings_removes_new_pairs(table, alternatives):
    """Circuits on which the search with alternatives adds a CX on a new pair (found by
    trying seeds 900 + i): with keep_couplings it adds none, and the output is proved."""
    for seed in (905, 907, 929):
        qc = circuit(random_ops(random.Random(seed), 3, 2, 16), 3, 2)
        free, _, _ = run(table, qc, "search", window=4, beam=3, alternatives=alternatives)
        assert not _pairs(free) <= _pairs(qc)            # the case the option is for
        out, log, cert = run(table, qc, "search", window=4, beam=3, alternatives=alternatives,
                             keep_couplings=True)
        assert _pairs(out) <= _pairs(qc)
        assert check_windows(log)
        assert Checker().check(cert)


# ---------- the same output on every run ----------

def _salted_hashes(monkeypatch, salt):
    """Give the dependency-graph nodes hashes that change with salt, as memory addresses
    change from run to run (a node's default hash is its address)."""
    from superopt.graph_rewrite import _Node
    monkeypatch.setattr(_Node, "__hash__", lambda self: hash((salt, self.uid)))


def test_candidate_sets_come_in_the_same_order_whatever_the_hashes(table, monkeypatch):
    from superopt.graph_rewrite import _Graph
    rw = GraphRewriter(table, objective="duration")
    items = [_item_from_op(op) for op in random_ops(random.Random(3), 3, 2, 40)]
    orders = []
    for salt in range(4):
        _salted_hashes(monkeypatch, salt)
        g = _Graph(items)
        orders.append([[tuple(sorted(n.uid for n in S)) for S in rw._sets(g, v)]
                       for v in g.order if v.op is not None])
    assert sum(len(o) for o in orders[0]) > 100
    assert all(o == orders[0] for o in orders)


@pytest.mark.parametrize("seed", range(6))
def test_search_with_alternatives_gives_the_same_output_whatever_the_hashes(table, alternatives, monkeypatch, seed):
    """The search's moves come in an order fixed by the circuit, so its output and its rewrite
    record do not depend on where in memory the nodes happen to be."""
    qc = circuit(random_ops(random.Random(900 + seed), 3, 2, 40), 3, 2)
    runs = []
    for salt in range(3):
        _salted_hashes(monkeypatch, salt)
        out, log, cert = run(table, qc, "search", window=4, beam=1, local_beam=1, children=1,
                             alternatives=alternatives, alt_strict=True)
        runs.append((ops_of(out), cert["records"]))
    assert all(r == runs[0] for r in runs)


def test_replay_drops_a_set_the_circuit_orders_so_that_the_rule_fails(table):
    """The search's lists and the circuit place a right side differently around an
    instruction it does not touch (here x = if_z(c1, q0)); a later set can then come in an
    order in which its rule does not hold. The pattern of random_dynamic(156, 936, 7034) under
    search_alt, on 4 qubits: the replay must reject it, not write a record certify rejects."""
    from superopt.search_rewrite import ReplayError
    rw = SearchRewriter(table, window=8, beam=1, local_beam=1, children=1)
    # the circuit's order; the search's (time) order puts x after the two measurements into c0
    items = [_item_from_op(op) for op in (("if_z", 1, 1), ("if_z", 1, 0), ("measure", 1, 0),
                                          ("measure", 2, 0), ("measure", 3, 1))]
    base = [rw._fresh(it) for it in items]
    g1, x, m1, m2, m3 = base
    # 1. {if_z(c1,q1), m(q1->c0), m(q2->c0)} -> copy(c1->c0), m(q1->c1), copy(c0->c1), m(q2->c0)
    rhs1 = [("copy", 1, 0), ("measure", 1, 1), ("copy", 0, 1), ("measure", 2, 0)]
    new1 = [rw._fresh(_item_from_op(op)) for op in rhs1]
    # 2. in the search's list: m(q1->c1), copy(c0->c1), x, m(q3->c1) -> m(q1->c1), if_z(c0,q0), m(q3->c1);
    #    in the circuit x comes first, and there the rule does not hold
    rhs2 = [("measure", 1, 1), ("if_z", 0, 0), ("measure", 3, 1)]
    new2 = [rw._fresh(_item_from_op(op)) for op in rhs2]
    rewrites = [((g1.id, m1.id, m2.id), rhs1, tuple(new1), None, None, None),
                ((new1[1].id, new1[2].id, x.id, m3.id), rhs2, tuple(new2), None, None, None)]
    assert Checker().prove(*Checker()._local(
        [("measure", 1, 1), ("copy", 0, 1), ("if_z", 1, 0), ("measure", 3, 1)], rhs2, None))
    assert not Checker().prove(*Checker()._local(
        [("if_z", 1, 0), ("measure", 1, 1), ("copy", 0, 1), ("measure", 3, 1)], rhs2, None))
    with pytest.raises(ReplayError, match="circuit's order"):
        rw._replay(list(items), base, rewrites, circuit=None)
    assert len(rw.records) == 1                # the first rewrite holds in either order
