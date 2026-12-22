"""Tests for the dependency-graph (commutation-aware) matcher, superopt/graph_rewrite.py.

Every output is checked by exact channel equality (superopt.space, Z[w] arithmetic) on
the whole circuit, including 4-qubit / 3-bit circuits with opaque instructions, and
every logged rewrite is re-proved by the verifier (reverify.check_windows).
"""
import gzip
import json
import os
import random

import pytest
from qiskit import QuantumCircuit
from qiskit.transpiler import PassManager

from superopt.graph_rewrite import GraphRewriter, op_duration, op_weight
from superopt.reverify import check_windows, reverify
from superopt.rewrite_pass import DynamicRulesPass, Rewriter, _Item, _item_from_op, _to_item, load_rules
from superopt.space import Space
from superopt.verifier import equivalent

ROOT = os.path.join(os.path.dirname(__file__), "..")
RULES = os.path.join(ROOT, "experiments", "rules", "rules.json")
ECC_W = os.path.join(ROOT, "experiments", "rules", "copy_aware", "ecc_weight_rules.json")
ECC_K_T = os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_kingston_rules.json.gz")
pytestmark = pytest.mark.skipif(not (os.path.exists(ECC_W) and os.path.exists(RULES)),
                                reason="rule tables missing")


@pytest.fixture(scope="module")
def ecc_w():
    table = load_rules(json.load(open(ECC_W)))
    return table, Rewriter(table), GraphRewriter(table, objective="weight", check=True)


@pytest.fixture(scope="module")
def ecc_k_t():
    if not os.path.exists(ECC_K_T):
        pytest.skip("run experiments/v2/complete_coverage.py --gates clifford+t first")
    with gzip.open(ECC_K_T, "rt") as fh:
        table = load_rules(json.load(fh))
    return table, Rewriter(table), GraphRewriter(table, objective="duration", check=True)


# ---------- helpers: op tuples with opaque instructions ----------

def items(ops, opaque=("barrier",)):
    out = []
    for op in ops:
        if op[0] in opaque:
            out.append(_Item(inst=op, qubits=[a for a in op[1:]]))
        else:
            out.append(_item_from_op(op))
    return out


def ops_of(its):
    return [it.op if it.op is not None else it.inst for it in its]


def physical(ops):
    return [op for op in ops if op[0] != "barrier"]     # a barrier is the identity channel


def weight(ops):
    return sum(op_weight(op) for op in physical(ops))


def duration(ops):
    return sum(op_duration(op) for op in physical(ops))


def run(rewriter, ops, opaque=("barrier",), allow_discard=True):
    its = items(ops, opaque)
    before = len(rewriter.log)
    rewriter.rewrite_items(its, allow_discard)
    return ops_of(its), rewriter.log[before:]


def random_ops(rng, n, m, length, gates=("h", "s", "x"), opaque=True):
    ops = []
    for _ in range(length):
        k, q, c = rng.random(), rng.randrange(n), rng.randrange(m)
        if k < 0.38:
            ops.append((rng.choice(gates), q))
        elif k < 0.56:
            a, b = rng.sample(range(n), 2)
            ops.append(("cx", a, b))
        elif k < 0.66:
            ops.append(("measure", q, c))
        elif k < 0.72:
            ops.append(("reset", q))
        elif k < 0.86:
            ops.append((rng.choice(["if_x", "if_z"]), c, q))
        elif k < 0.91 and m > 1:
            a, b = rng.sample(range(m), 2)
            ops.append(("copy", a, b))
        elif opaque and k < 0.96:
            ops.append(("t", q))                      # opaque for a Clifford table
        elif opaque:
            ops.append(("barrier", *sorted(rng.sample(range(n), 2))))
        else:
            ops.append(("h", q))
    return ops


# ---------- what the window matcher cannot form ----------

@pytest.mark.parametrize("circuit, expected_len", [
    # cx(2,0) needs both h(2) (skipped: no shared wire with cx(0,1)) and cx(0,1)
    ([("cx", 0, 1), ("h", 2), ("cx", 2, 0), ("cx", 2, 1)], 3),
    # the copy into c1 is overwritten by the measurement: h(0) between them is unrelated
    ([("copy", 0, 1), ("h", 0), ("measure", 0, 1), ("x", 1)], 3),
])
def test_graph_matches_what_the_window_cannot(ecc_w, circuit, expected_len):
    _, window, graph = ecc_w
    out_w, _ = run(window, circuit)
    out_g, log = run(graph, circuit)
    assert out_w == circuit                            # the window matcher finds nothing
    assert len(out_g) == expected_len and weight(out_g) < weight(circuit)
    assert equivalent(tuple(circuit), tuple(out_g))
    assert log and check_windows(log)


def test_commuting_reads_of_one_bit_are_reordered(ecc_w):
    # if_x c0 q1 sits between the two if_x on q0; it only reads c0, so the pair cancels
    _, _, graph = ecc_w
    c = [("measure", 0, 0), ("if_x", 0, 0), ("if_x", 0, 1), ("if_x", 0, 0), ("h", 1)]
    out, log = run(graph, c)
    assert out.count(("if_x", 0, 0)) == 0
    assert equivalent(tuple(c), tuple(out)) and check_windows(log)


def test_no_reordering_across_an_opaque_instruction(ecc_w):
    _, _, graph = ecc_w
    c = [("h", 0), ("barrier", 0, 1), ("h", 0)]
    out, log = run(graph, c)
    assert out == c and not log


def test_no_reordering_across_a_write(ecc_w):
    # the measurement into c0 sits between the two conditionals on c0: they do not cancel
    _, _, graph = ecc_w
    c = [("if_x", 0, 0), ("measure", 1, 0), ("if_x", 0, 0)]
    out, _ = run(graph, c)
    assert equivalent(tuple(c), tuple(out))
    assert sum(op[0] == "if_x" for op in out) >= 1


# ---------- discarded bits ----------

@pytest.fixture(scope="module")
def pm_graph():
    return PassManager([DynamicRulesPass(RULES, matcher="graph")])


def to_qc(circuit, nq=3, nc=2):
    qc = QuantumCircuit(nq, nc)
    for op in circuit:
        name = op[0]
        if name == "measure":
            qc.measure(op[1], op[2])
        elif name in ("if_x", "if_z"):
            with qc.if_test((qc.clbits[op[1]], 1)):
                getattr(qc, name[3:])(op[2])
        elif name == "copy":
            qc.store(qc.clbits[op[2]], qc.clbits[op[1]])
        else:
            getattr(qc, name)(*op[1:])
    return qc


def from_qc(qc):
    its = [_to_item(inst, qc) for inst in qc.data]
    assert all(it.op is not None for it in its)
    return tuple(it.op for it in its)


def test_pass_reads_objective():
    assert DynamicRulesPass(ECC_W, matcher="graph").rewriter.objective == "weight"
    k = os.path.join(ROOT, "experiments", "rules", "copy_aware", "ecc_kingston_rules.json")
    assert DynamicRulesPass(k, matcher="graph").rewriter.objective == "duration"
    # a gzipped table's path gives the same pass as its parsed rules
    with gzip.open(ECC_K_T, "rt") as fh:
        parsed = json.load(fh)
    gz = DynamicRulesPass(ECC_K_T, matcher="graph")
    assert gz.rewriter.objective == "duration"
    assert gz.table == load_rules(ECC_K_T) == load_rules(parsed)


def test_discard_rule_applied_when_bit_dead(pm_graph):
    c = (("measure", 0, 0), ("if_x", 0, 0), ("h", 1), ("measure", 1, 0))
    out = from_qc(pm_graph.run(to_qc(c)))
    assert ("reset", 0) in out
    assert equivalent(c, out)


def test_discard_rule_not_applied_when_bit_read_later(pm_graph):
    c = (("measure", 0, 0), ("if_x", 0, 0), ("if_z", 0, 1))
    out = from_qc(pm_graph.run(to_qc(c)))
    assert equivalent(c, out)


def test_bit_read_by_a_reordered_node_is_live(ecc_w):
    # h(1) does not depend on the window, but if_z c0 q2 reads c0 after it: c0 is live
    _, _, graph = ecc_w
    c = [("measure", 0, 0), ("if_x", 0, 0), ("h", 1), ("if_z", 0, 2), ("measure", 1, 0)]
    out, _ = run(graph, c)
    assert equivalent(tuple(c), tuple(out))


def test_larger_circuit_through_the_pass(pm_graph):
    qc = QuantumCircuit(6, 3)
    qc.h(0)
    qc.reset(4)
    qc.cx(0, 2)
    qc.cx(4, 1)            # control is |0> after reset: removable
    qc.t(3)                # outside the rule gate set: opaque
    qc.measure(1, 2)
    out = pm_graph.run(qc)
    assert out.count_ops().get("cx", 0) == 1
    res = reverify(qc, out, pm_graph.property_set["dynamic_rules_log"])
    assert res["windows_ok"] and res["ok"], res


# ---------- random circuits: exact equivalence, monotone cost, fixpoint ----------

@pytest.mark.parametrize("seed", range(24))
def test_random_circuits_exactly_equivalent(ecc_w, seed):
    table, window, graph = ecc_w
    rng = random.Random(seed)
    n, m = (3, 2) if seed % 3 else (4, 3)
    c = random_ops(rng, n, m, rng.randrange(8, 26))
    out, log = run(graph, c, opaque=("barrier", "t"))
    space = Space(n, m, "clifford+t")
    assert space.equivalent(physical(c), physical(out)), (c, out)
    assert check_windows(log)
    assert weight(out) <= weight(c) - sum(1 for _ in log)          # every rewrite lowers the weight
    # fixpoint: neither matcher finds anything left
    again, log2 = run(graph, out, opaque=("barrier", "t"))
    assert again == out and not log2
    again_w, log3 = run(window, out, opaque=("barrier", "t"))
    assert again_w == out and not log3


@pytest.mark.parametrize("seed", range(12))
def test_random_clifford_t_circuits_duration_table(ecc_k_t, seed):
    table, window, graph = ecc_k_t
    rng = random.Random(100 + seed)
    n, m = (3, 2) if seed % 3 else (4, 2)
    c = random_ops(rng, n, m, rng.randrange(8, 22), gates=("h", "s", "x", "t", "tdg"), opaque=False)
    out, log = run(graph, c)
    assert Space(n, m, "clifford+t").equivalent(c, out), (c, out)
    assert check_windows(log)
    assert duration(out) < duration(c) or not log
    again_w, log3 = run(window, out)
    assert again_w == out and not log3


def test_graph_never_worse_in_aggregate(ecc_w):
    # not a theorem per circuit (greedy choices differ), but the graph matcher's candidates
    # contain every window, so over many circuits it must save at least as much
    _, window, graph = ecc_w
    rng = random.Random(7)
    saved_w = saved_g = 0
    for _ in range(60):
        c = random_ops(rng, 4, 2, 20, opaque=False)
        saved_w += weight(c) - weight(run(window, c)[0])
        saved_g += weight(c) - weight(run(graph, c)[0])
    assert saved_g > saved_w > 0


def test_renumbering_keeps_invariants(ecc_w, monkeypatch):
    import superopt.graph_rewrite as gr
    monkeypatch.setattr(gr, "RENUMBER_GAP", 0.4)       # force frequent renumbering
    table, _, _ = ecc_w
    graph = GraphRewriter(table, objective="weight", check=True)
    rng = random.Random(11)
    for _ in range(5):
        c = random_ops(rng, 3, 2, 24)
        out, log = run(graph, c, opaque=("barrier", "t"))
        assert Space(3, 2, "clifford+t").equivalent(physical(c), physical(out))


def _one_rule_table(lhs, rhs):
    """A table with one rule, stored under its canonical left side (as the tables are)."""
    from superopt import kraus
    from superopt.enumerate import Alphabet
    canon, _, (qp, cp) = Alphabet(3, "clifford+t").canonical(lhs)
    rhs_c = kraus.relabel(rhs, {k: qp[k] for k in range(len(qp))}, {k: cp[k] for k in range(len(cp))})
    assert kraus.equivalent(canon, rhs_c)
    return {(tuple(canon), None): (tuple(rhs_c), 0.0)}


def test_tcount_objective_refuses_more_t():
    # cx cx s -> t t lowers the error weight but raises the T-count
    lhs = (("cx", 0, 1), ("cx", 0, 1), ("s", 0))
    rhs = (("t", 0), ("t", 0))
    table = _one_rule_table(lhs, rhs)
    for objective, expect in (("weight", 1), ("tcount", 0)):
        rw = GraphRewriter(table, objective=objective)
        items = [_item_from_op(op) for op in lhs]
        rw.rewrite_items(items)
        assert rw.applied == expect, objective


def test_tcount_objective_takes_weight_only_gains():
    # cx cx -> nothing: same T-count, lower weight: applied under the T-count-first objective
    table = _one_rule_table((("cx", 0, 1), ("cx", 0, 1)), ())
    rw = GraphRewriter(table, objective="tcount")
    items = [_item_from_op(op) for op in (("cx", 0, 1), ("t", 2), ("cx", 0, 1))]
    rw.rewrite_items(items)
    assert rw.applied == 1 and [it.op for it in items] == [("t", 2)]
