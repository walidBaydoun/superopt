"""Tests for the Kraus-Gram verifier (kraus.py) and the rewrite-record checker (certify.py)."""
import copy
import gzip
import json
import os
import random

import pytest
from qiskit import QuantumCircuit

from superopt import kraus
from superopt.certify import CertificateError, Checker
from superopt.circuit import all_ops
from superopt.graph_rewrite import GraphRewriter
from superopt.rewrite_pass import Rewriter, load_rules
from superopt.space import Space

ROOT = os.path.join(os.path.dirname(__file__), "..")
ECC_W = os.path.join(ROOT, "experiments", "rules", "copy_aware", "ecc_weight_rules.json")
T_TABLE = os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t", "ecc_weight_rules.json.gz")
T_OPS = all_ops(3, 2, ("h", "s", "x", "t", "tdg"))


# ---------- kraus.py ----------

@pytest.mark.parametrize("seed", range(4))
def test_kraus_agrees_with_space_on_random_pairs(seed):
    rng = random.Random(seed)
    sp = Space(3, 2, "clifford+t")
    n_equal = 0
    for _ in range(250):
        a = tuple(rng.choice(T_OPS) for _ in range(rng.randrange(0, 5)))
        if rng.random() < 0.5:
            b = tuple(rng.choice(T_OPS) for _ in range(rng.randrange(0, 5)))
        else:
            q, i = rng.randrange(3), rng.randrange(len(a) + 1)
            b = a[:i] + (("t", q), ("tdg", q)) + a[i:]
        d = rng.choice([None, 0, 1])
        verdict = kraus.equivalent(a, b, d)
        assert verdict == sp.equivalent(a, b, d), (a, b, d)
        n_equal += verdict
    assert 50 < n_equal < 250


@pytest.mark.parametrize("a, b, d, expected", [
    ([("t", 0), ("t", 0)], [("s", 0)], None, True),
    ([("t", 0), ("tdg", 0)], [], None, True),
    ([("t", 0), ("measure", 0, 0)], [("measure", 0, 0)], None, True),
    ([("reset", 0), ("t", 0)], [("reset", 0)], None, True),
    ([("t", 0), ("cx", 0, 1)], [("cx", 0, 1), ("t", 0)], None, True),
    ([("t", 0), ("h", 0)], [("h", 0), ("t", 0)], None, False),
    ([("measure", 0, 0), ("if_x", 0, 0)], [("reset", 0)], None, False),   # bit c0 differs
    ([("measure", 0, 0), ("if_x", 0, 0)], [("reset", 0)], 0, True),       # equal once c0 is discarded
    ([("h", 5), ("cx", 5, 9), ("h", 5)], [("h", 5), ("cx", 5, 9), ("h", 5)], None, True),  # wires relabelled
])
def test_kraus_identities(a, b, d, expected):
    assert kraus.equivalent(a, b, d) is expected


def test_global_phase_is_not_a_difference():
    # x t x = w tdg: the same channel (a global phase), unlike the unitary
    assert kraus.equivalent([("x", 0), ("t", 0), ("x", 0)], [("tdg", 0)])


def test_kraus_reproves_complete_t_table_sample():
    if not os.path.exists(T_TABLE):
        pytest.skip("complete Clifford+T table missing")
    with gzip.open(T_TABLE, "rt") as fh:
        rules = json.load(fh)
    rng = random.Random(1)
    for r in rng.sample(rules, 1500):
        assert kraus.equivalent(r["lhs"], r["rhs"], r["discard"]), r


def test_kraus_wide_rule():
    k = 8
    base = tuple(("cx", i, i + 1) for i in range(k - 1)) + (
        ("t", 0), ("h", 1), ("measure", 2, 0), ("if_x", 0, 3), ("reset", 1), ("if_z", 0, k - 1))
    assert kraus.equivalent(base, base[:2] + (("t", 4), ("tdg", 4)) + base[2:])
    assert not kraus.equivalent(base, tuple(("tdg", 0) if op == ("t", 0) else op for op in base))


# ---------- certify.py ----------

@pytest.fixture(scope="module")
def rewriters():
    table = load_rules(json.load(open(ECC_W)))
    return Rewriter(table), GraphRewriter(table, objective="weight")


def random_qc(rng, n, m, length):
    qc = QuantumCircuit(n, m)
    for _ in range(length):
        k, q, c = rng.random(), rng.randrange(n), rng.randrange(m)
        if k < 0.35:
            getattr(qc, rng.choice(["h", "s", "x"]))(q)
        elif k < 0.55:
            a, b = rng.sample(range(n), 2)
            qc.cx(a, b)
        elif k < 0.65:
            qc.measure(q, c)
        elif k < 0.71:
            qc.reset(q)
        elif k < 0.85:
            with qc.if_test((qc.clbits[c], 1)):
                getattr(qc, rng.choice(["x", "z"]))(q)
        elif k < 0.9:
            a, b = rng.sample(range(m), 2)
            qc.store(qc.clbits[b], qc.clbits[a])
        elif k < 0.95:
            qc.t(q)                       # opaque for a Clifford table
        else:
            qc.barrier(*rng.sample(range(n), 2))
    with qc.if_test((qc.clbits[0], 1)):   # an opaque block whose body gets rewritten
        qc.h(0)
        qc.h(0)
        qc.x(1)
    return qc


@pytest.mark.parametrize("seed", range(10))
def test_certificates_check_for_both_matchers(rewriters, seed):
    rng = random.Random(seed)
    qc = random_qc(rng, rng.choice([3, 5, 8]), rng.choice([2, 3]), 40)
    for rw in rewriters:
        rw.rewrite_circuit(qc)
        cert = rw.certificate
        json.dumps(cert)                                  # serializable
        assert Checker().check(cert)
        block = next(o for o in cert["opaque"].values() if o["blocks"])
        assert block["blocks"][0]["records"]              # the h h in the block was removed


def _cert_with_records(rewriters, need):
    rng = random.Random(99)
    for _ in range(200):
        qc = random_qc(rng, 4, 2, 40)
        for rw in rewriters:
            rw.rewrite_circuit(qc)
            cert = rw.certificate
            if need(cert):
                return cert
    raise RuntimeError("no suitable certificate found")


def test_wrong_right_side_is_rejected(rewriters):
    cert = copy.deepcopy(_cert_with_records(rewriters, lambda c: any(r["rhs"] for r in c["records"])))
    r = next(r for r in cert["records"] if r["rhs"])
    op = r["rhs"][0]
    r["rhs"][0] = ["s", op[1]] if op[0] == "h" else ["h", op[1]] if op[0] in ("s", "x") else op
    if r["rhs"][0] == op:
        r["rhs"].append(["x", op[1]] if op[0] in ("h", "s", "x", "cx", "reset", "measure") else ["copy", op[1], op[2]])
    with pytest.raises(CertificateError):
        Checker().check(cert)


def test_illegal_reordering_is_rejected():
    # moving x(0) past h(0) is not a commutation
    cert = {"initial": [["x", 0], ["h", 0], ["s", 1], ["s", 1]], "opaque": {},
            "records": [{"S": [0, 2], "D": [1], "rhs": [["x", 0]], "discard": None}],
            "final": [["x", 0], ["h", 0]]}
    with pytest.raises(CertificateError):
        Checker().check(cert)


def test_legal_reordering_and_dead_bit():
    # s s on qubit 1 cancels across an unrelated h(0); measure/if_x -> reset only if c0 is dead
    ok = {"initial": [["s", 1], ["h", 0], ["s", 1], ["s", 1], ["s", 1]], "opaque": {},
          "records": [{"S": [0, 2, 3, 4], "D": [1], "rhs": [], "discard": None}],
          "final": [["h", 0]]}
    assert Checker().check(ok)
    dead = {"initial": [["measure", 0, 0], ["if_x", 0, 0], ["measure", 1, 0]], "opaque": {},
            "records": [{"S": [0, 1], "D": [], "rhs": [["reset", 0]], "discard": 0}],
            "final": [["reset", 0], ["measure", 1, 0]]}
    assert Checker().check(dead)
    live = copy.deepcopy(dead)
    live["initial"].insert(2, ["if_z", 0, 1])
    live["final"].insert(1, ["if_z", 0, 1])
    with pytest.raises(CertificateError):
        Checker().check(live)


def test_reads_of_one_bit_may_swap_but_not_cross_a_write():
    ok = {"initial": [["measure", 0, 0], ["if_x", 0, 0], ["if_x", 0, 1], ["if_x", 0, 0]], "opaque": {},
          "records": [{"S": [1, 3], "D": [2], "rhs": [], "discard": None}],
          "final": [["measure", 0, 0], ["if_x", 0, 1]]}
    assert Checker().check(ok)
    bad = {"initial": [["if_x", 0, 0], ["measure", 1, 0], ["if_x", 0, 0]], "opaque": {},
           "records": [{"S": [0, 2], "D": [1], "rhs": [], "discard": None}],
           "final": [["measure", 1, 0]]}
    with pytest.raises(CertificateError):
        Checker().check(bad)


def test_final_mismatch_is_rejected(rewriters):
    cert = copy.deepcopy(_cert_with_records(rewriters, lambda c: bool(c["records"])))
    cert["final"].append(["h", 0])
    with pytest.raises(CertificateError):
        Checker().check(cert)


def test_check_windows_handles_four_qubit_windows():
    from superopt.reverify import check_windows
    assert check_windows([([("reset", 0), ("cx", 0, 1), ("cx", 0, 2), ("cx", 0, 3)], [("reset", 0)], None)])
    assert not check_windows([([("reset", 0), ("cx", 1, 0), ("cx", 0, 2), ("cx", 0, 3)], [("reset", 0)], None)])
    assert check_windows([([("h", 0), ("h", 0)], [], None)])
