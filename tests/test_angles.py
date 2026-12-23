"""Rules for rotations by any angle (superopt/angles.py): the proofs, and that the optimizers using
them give certified outputs that are the same channel as their input at the circuit's own angles."""
import copy
import json
import os
import random

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, random_density_matrix
from qiskit.transpiler import PassManager

from superopt import angles
from superopt.angles import PI4, Angles, equivalent, instantiate, options, symbolic
from superopt.certify import CertificateError, Checker
from superopt.mapping_search import search_mappings
from superopt.reverify import check_windows
from superopt.rewrite_pass import DynamicRulesPass, _append
from test_deferred import channel
from test_mapping_search import distribution, program, timed
from test_physical_search import small_target
from test_search_rewrite import ECC_K_T, alternatives, table  # noqa: F401

pytestmark = pytest.mark.skipif(not os.path.exists(ECC_K_T), reason="rule table missing")
A, B = ((0, 1.0),), ((1, 1.0),)


def optimize(table, qc, matcher, **search_options):  # noqa: F811
    p = DynamicRulesPass(table, matcher=matcher, objective="duration", angles=True,
                         search_options=search_options or None)
    pm = PassManager([p])
    return pm.run(qc), pm.property_set, p


def same_channel(a, b, seed=0):
    rho = random_density_matrix(2 ** a.num_qubits, seed=seed).data
    x, y = channel(a, rho), channel(b, rho)
    for k in set(x) | set(y):
        assert np.allclose(x.get(k, 0), y.get(k, 0), atol=1e-9), k


def random_circuit(rng, n=3, m=2, length=22):
    qc = QuantumCircuit(n, m)
    for _ in range(length):
        k, q, c = rng.random(), rng.randrange(n), rng.randrange(m)
        theta = rng.uniform(-7, 7)
        if k < 0.2:
            getattr(qc, rng.choice(["h", "s", "t", "x", "sdg", "z", "tdg"]))(q)
        elif k < 0.45:
            getattr(qc, rng.choice(["rz", "rz", "p"]))(theta, q)
        elif k < 0.68:
            qc.cx(*rng.sample(range(n), 2))
        elif k < 0.76:
            qc.measure(q, c)
        elif k < 0.8:
            qc.reset(q)
        else:
            with qc.if_test((qc.clbits[c], 1)):
                rng.choice([lambda: qc.rz(theta, q), lambda: qc.rz(theta, q), lambda: qc.p(theta, q),
                            lambda: qc.s(q), lambda: qc.sdg(q), lambda: qc.x(q)])()
    return qc


# ---------- the proof ----------

def test_equal_at_the_angles_of_t_is_not_enough():
    assert equivalent([("rz", 0, A), ("rz", 0, B)], [("rz", 0, ((0, 1.0), (1, 1.0)))])
    assert not equivalent([("rz", 0, A)], [("t", 0)])
    assert not equivalent([("rz", 0, A)], [("rz", 0, ((0, -1.0),))])
    # true at a = 0 and pi only
    assert not equivalent([("x", 0), ("rz", 0, A), ("x", 0)], [("rz", 0, A)])
    assert equivalent([("x", 0), ("rz", 0, A), ("x", 0)], [("rz", 0, ((0, -1.0),))])
    assert not equivalent([("if_rz", 0, 0, A)], [("rz", 0, A)])


def test_proof_agrees_with_numbers():
    """Random pairs: the proof says equal exactly when they are at random angles."""
    rng, seen = random.Random(5), {True: 0, False: 0}
    names = [("rz", 0), ("rz", 1), ("cx", 0, 1), ("cx", 1, 0), ("x", 0), ("x", 1), ("h", 0), ("s", 1)]
    for _ in range(400):
        a = symbolic([rng.choice(names) for _ in range(rng.randrange(1, 5))])
        b = list(a)
        rng.shuffle(b)
        if rng.random() < 0.3:
            b = [(*op[:-1], ((op[-1][0][0], -1.0),)) if op[0] == "rz" else op for op in b]
        values = Angles()
        values.values = [rng.uniform(-3, 3) for _ in range(5)]
        u, v = (QuantumCircuit(2) for _ in "uv")
        for qc, ops in ((u, a), (v, b)):
            for op in ops:
                _append(qc, op, values)
        equal = Operator(u).equiv(Operator(v))
        assert equivalent(a, b) == equal, (a, b)
        seen[equal] += 1
    assert min(seen.values()) > 30


def test_conditional_rules():
    add = options((("if_rz", 0, 0), ("if_rz", 0, 0)), lambda piece: [])
    assert add == [((("if_rz", 0, 0, ((0, 1.0), (1, 1.0))),), None, False)]
    (rhs, dead, _), = options((("measure", 0, 0), ("if_rz", 0, 1)), lambda piece: [])
    assert dead is None and [op[0] for op in rhs] == ["rz", "cx", "rz", "cx", "measure"]
    assert not options((("if_rz", 0, 0), ("if_rz", 1, 0)), lambda piece: [])        # other bit
    assert not options((("measure", 0, 0), ("if_rz", 0, 0)), lambda piece: [])      # the measured qubit


def test_constants_become_the_table_s_own_gates():
    assert instantiate([("rz", 0, ((PI4, 1.0),)), ("rz", 0, ((PI4, 1.0),))],
                       [("rz", 0, ((0, 1.0), (1, 1.0)))]) == [("s", 0)]
    assert instantiate([("rz", 0, A), ("rz", 0, ((0, -1.0),))], [("rz", 0, ((0, 1.0), (1, 1.0)))]) == []
    assert angles.make("if_rz", (0, 0), ((PI4, 4.0),)) == ("if_z", 0, 0)


# ---------- the optimizers ----------

@pytest.mark.parametrize("matcher", ["graph", "search"])
def test_angles_add_and_vanish(table, matcher):  # noqa: F811
    qc = QuantumCircuit(2, 1)
    qc.rz(0.3, 0)
    qc.cx(0, 1)
    qc.rz(0.4, 0)
    qc.cx(0, 1)
    for a in (0.5, 0.7):                          # the bit is not measured here
        with qc.if_test((qc.clbits[0], 1)):
            qc.rz(a, 1)
    out, _, _ = optimize(table, qc, matcher)
    same_channel(qc, out)
    assert out.count_ops() == {"rz": 1, "if_else": 1}
    values = {i.operation.name: i.operation for i in out.data}
    assert values["rz"].params[0] == pytest.approx(0.7)
    assert values["if_else"].blocks[0].data[0].operation.params[0] == pytest.approx(1.2)


def test_a_conditional_rotation_after_its_measurement_needs_no_feed_forward(table):  # noqa: F811
    """What the search finds here is shorter than one merged conditional rotation."""
    qc = QuantumCircuit(2, 1)
    qc.measure(0, 0)
    for a in (0.5, 0.7):
        with qc.if_test((qc.clbits[0], 1)):
            qc.rz(a, 1)
    out, _, _ = optimize(table, qc, "search")
    same_channel(qc, out)
    assert out.count_ops() == {"rz": 2, "cx": 2, "measure": 1}


@pytest.mark.parametrize("matcher", ["graph", "search", "alternatives"])
@pytest.mark.parametrize("seed", range(20))
def test_output_is_proved_and_the_same_channel(table, alternatives, matcher, seed):  # noqa: F811
    qc = random_circuit(random.Random(seed))
    options_ = {"alternatives": alternatives} if matcher == "alternatives" else {}
    out, props, p = optimize(table, qc, "graph" if matcher == "graph" else "search", **options_)
    same_channel(qc, out, seed)
    cert = props["dynamic_rules_certificate"]
    assert Checker().check(cert)
    assert Checker().check(json.loads(json.dumps(cert)))
    assert check_windows(p.rewriter.log)


def test_checker_rejects_changed_angles(table):  # noqa: F811
    found = 0
    for seed in range(12):
        _, props, _ = optimize(table, random_circuit(random.Random(seed)), "graph")
        cert = props["dynamic_rules_certificate"]
        for i, rec in enumerate(cert["records"]):
            for key in ("rule", "rhs"):
                at = [j for j, op in enumerate(rec.get(key) or []) if op[0] in ("rz", "if_rz")]
                if at:
                    bad = copy.deepcopy(cert)
                    op = bad["records"][i][key][at[0]]
                    op[-1] = [(s, -x) for s, x in op[-1]]
                    with pytest.raises(CertificateError):
                        Checker().check(bad)
                    found += 1
            if rec.get("rule") is not None:
                bad = copy.deepcopy(cert)
                del bad["records"][i]["rule"]
                with pytest.raises(CertificateError):
                    Checker().check(bad)
    assert found > 10


def test_a_parameter_without_a_value_is_left_alone(table):  # noqa: F811
    from qiskit.circuit import Parameter
    qc = QuantumCircuit(1)
    qc.rz(Parameter("a"), 0)
    qc.rz(0.2, 0)
    out, _, _ = optimize(table, qc, "search")
    assert len(out.parameters) == 1 and out.count_ops()["rz"] == 2


def test_the_window_matcher_refuses_angles(table):  # noqa: F811
    with pytest.raises(ValueError):
        DynamicRulesPass(table, angles=True)


@pytest.mark.parametrize("fast", [False, True])
def test_joint_search_with_angles(table, alternatives, fast):  # noqa: F811
    target = small_target()
    qc = program(3, gates=30)
    turned = QuantumCircuit(5, 5)
    rng = random.Random(1)
    for inst in qc.data:                          # rotations between the program's gates
        turned.append(inst)
        if inst.operation.name == "cx":
            turned.rz(rng.uniform(-3, 3), turned.find_bit(inst.qubits[1]).index)
    out, end, report = search_mappings(turned, target, 0, table, alternatives, measure=timed(target), tries=10,
                                       fast=fast, angles=True)
    assert end <= report["candidates"][0]["time"]
    where = out.layout.initial_index_layout(filter_ancillas=True)
    start = {q: (0.3 + q, 0.2 * q, 1.1) for q in range(5)}
    assert np.allclose(distribution(turned, start), distribution(out, {where[q]: a for q, a in start.items()}), atol=1e-9)
