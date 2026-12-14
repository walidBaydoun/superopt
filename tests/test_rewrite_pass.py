import os

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.transpiler import PassManager

from superopt.circuit import all_ops
from superopt.enumerate import COST_KEYS, circuit_cost
from superopt.rules import WEIGHTS
from superopt.reverify import reverify
from superopt.rewrite_pass import DynamicRulesPass, _to_item
from superopt.verifier import equivalent

RULES = os.path.join(os.path.dirname(__file__), "..", "experiments", "rules", "rules.json")
pytestmark = pytest.mark.skipif(not os.path.exists(RULES), reason="run `python -m superopt.rules` first")


@pytest.fixture(scope="module")
def pm():
    return PassManager([DynamicRulesPass(RULES)])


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
    items = [_to_item(inst, qc) for inst in qc.data]
    assert all(it.op is not None for it in items)
    return tuple(it.op for it in items)


def test_proposal_rule3_applied_when_bit_dead(pm):
    # measure q0->c0; if(c0) x q0; then c0 is overwritten  =>  reset q0
    c = (("measure", 0, 0), ("if_x", 0, 0), ("h", 1), ("measure", 1, 0))
    out = from_qc(pm.run(to_qc(c)))
    assert ("reset", 0) in out
    assert equivalent(c, out)


def test_proposal_rule3_not_applied_when_bit_read_later(pm):
    c = (("measure", 0, 0), ("if_x", 0, 0), ("if_z", 0, 1))
    out = from_qc(pm.run(to_qc(c)))
    assert equivalent(c, out)
    assert all(op[0] != "reset" for op in out) or circuit_cost(out) <= circuit_cost(c)


def test_single_qubit_simplification(pm):
    c = (("h", 0), ("h", 0), ("s", 1), ("s", 1), ("s", 1), ("s", 1), ("cx", 0, 1))
    out = from_qc(pm.run(to_qc(c)))
    assert circuit_cost(out)[3] == 0            # all single-qubit gates gone
    assert equivalent(c, out)


def test_cx_after_reset_removed(pm):
    c = (("reset", 0), ("cx", 0, 1), ("h", 2))
    out = from_qc(pm.run(to_qc(c)))
    assert circuit_cost(out)[0] == 0
    assert equivalent(c, out)


@pytest.mark.parametrize("seed", range(40))
def test_random_circuits_stay_equivalent(pm, seed):
    rng = np.random.default_rng(seed)
    ops = all_ops()
    c = tuple(ops[i] for i in rng.integers(len(ops), size=int(rng.integers(6, 14))))
    out = from_qc(pm.run(to_qc(c)))
    assert equivalent(c, out), (c, out)
    weights = [WEIGHTS[k] for k in COST_KEYS]
    w = lambda x: sum(a * b for a, b in zip(x, weights))
    assert w(circuit_cost(out)) <= w(circuit_cost(c)) + 1e-9


def test_larger_circuit_with_unrelated_gates(pm):
    # a rule pattern on qubits 1, 4 with unrelated gates in between, in a 6-qubit circuit
    qc = QuantumCircuit(6, 3)
    qc.h(0)
    qc.reset(4)
    qc.cx(0, 2)            # unrelated (skipped over)
    qc.cx(4, 1)            # control is |0> after reset: removable
    qc.t(3)                # gate outside our set: opaque, on an unrelated qubit
    qc.measure(1, 2)
    out = pm.run(qc)
    assert out.count_ops().get("cx", 0) == 1
    res = reverify(qc, out, pm.property_set["dynamic_rules_log"])
    assert res["windows_ok"] and res["ok"], res


def test_reverify_catches_a_wrong_rewrite():
    a = QuantumCircuit(2, 1)
    a.h(0)
    a.cx(0, 1)
    a.measure(1, 0)
    b = QuantumCircuit(2, 1)
    b.h(0)
    b.measure(1, 0)              # dropped the CX: wrong
    res = reverify(a, b)
    assert not res["ok"]


def test_log_records_verified_windows(pm):
    c = (("measure", 0, 0), ("if_x", 0, 0), ("h", 1), ("measure", 1, 0))
    pm.run(to_qc(c))
    log = pm.property_set["dynamic_rules_log"]
    assert log and all(equivalent(l, r, d) for l, r, d in log)
