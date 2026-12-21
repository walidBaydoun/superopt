"""Benchmarks: ideal outputs, the device model, and exactness of every pipeline (fast cases)."""
import os
import sys

import numpy as np
import pytest
from qiskit import QuantumCircuit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "benchmarks"))

import hardware as hw  # noqa: E402
import run_benchmarks as rb  # noqa: E402
from benchmarks import (dynamic_ghz, iterative_phase_estimation, long_range_cnot,  # noqa: E402
                        repetition_memory, teleport_chain)
from dynopt import repeated_measure_to_copy  # noqa: E402
from program_sim import output_distribution  # noqa: E402


def dist(qc):
    return output_distribution(qc, qc.num_qubits, qc.num_clbits)


def test_ideal_outputs():
    p = dist(teleport_chain(2))
    assert all((v >> 4) & 1 == 0 for v in np.nonzero(p > 1e-9)[0])
    assert dist(iterative_phase_estimation(3))[0b111] == pytest.approx(1)
    p = dist(repetition_memory(1))
    assert sum(p[v] for v in range(len(p)) if v >> 2 == 0) == pytest.approx(1)
    assert dist(dynamic_ghz(3)).sum() == pytest.approx(1)


def _plain_cnot(inputs, basis):
    qc = QuantumCircuit(2, 2)
    for q, s in ((0, inputs[0]), (1, inputs[1])):
        if s in "1-":
            qc.x(q)
        if s in "+-":
            qc.h(q)
    qc.cx(0, 1)
    for q in (0, 1):
        if basis == "y":
            qc.sdg(q)
        if basis in "xy":
            qc.h(q)
        qc.measure(q, q)
    return dist(qc)


@pytest.mark.parametrize("n", [3, 5, pytest.param(7, marks=pytest.mark.slow)])
def test_long_range_cnot_equals_a_plain_cnot(n):
    """For every input in {0,1,+,-}^2 and readout basis z/x/y, the control/target bits of the
    measurement-based gadget have exactly the distribution of a plain CNOT."""
    k = n - 2
    for a in "01+-":
        for b in "01+-":
            for basis in "zxy":
                p = dist(long_range_cnot(n, a + b, basis))
                marg = np.zeros(4)
                for v in np.nonzero(p > 1e-15)[0]:
                    marg[(v >> k) & 3] += p[v]
                assert np.allclose(marg, _plain_cnot(a + b, basis), atol=1e-9), (a + b, basis)


def test_long_range_cnot_benchmark_output():
    """Bell pair read out in the Y basis: control and target bits always differ."""
    p = dist(long_range_cnot(5))
    assert sum(p[v] for v in range(len(p)) if ((v >> 3) & 1) != ((v >> 4) & 1)) == pytest.approx(1)


def test_duration_of_conditional_block_without_qubits():
    """Qiskit can leave an if-block whose gates were all removed: it acts on no qubit."""
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        pass
    assert hw.duration(qc) == pytest.approx(hw._dur("measure", [0]))


def test_device_numbers_come_from_one_snapshot():
    assert hw.BACKEND.name == "fake_kingston" and hw.SNAPSHOT.startswith("2026-04-15")
    assert hw._dur("measure", [0]) == pytest.approx(hw.TARGET["measure"][(0,)].duration)


def test_copy_rule_is_exact():
    qc = QuantumCircuit(2, 3)
    qc.h(0); qc.measure(0, 0); qc.h(1); qc.measure(0, 1); qc.cx(0, 1); qc.measure(1, 2)
    new = repeated_measure_to_copy(qc)
    assert sum(i.operation.name == "store" for i in new.data) == 1
    assert np.allclose(dist(new), dist(qc), atol=1e-12)


@pytest.mark.parametrize("make", [lambda: teleport_chain(1), lambda: dynamic_ghz(3)])
def test_pipelines_exact_on_device(make):
    circ = make()
    ideal = dist(circ)
    rule_pass = rb.DynamicRulesPass(rb.RULES)
    lb4 = rb.logical_o3_4(circ)
    lr, _ = rb.apply_rules(lb4, rule_pass)
    assert rb.exact_ok(hw.to_device(circ), None, ideal)
    assert rb.exact_ok(hw.to_device(lr), None, ideal)
    for _, c, post in rb.logical_candidates({"o3_4_rules": lr}, {"all": rule_pass}):
        assert rb.exact_ok(hw.to_device(c), post, ideal)


def test_fresh_bits_keeps_last_write_and_copies():
    qc = QuantumCircuit(2, 2)
    qc.x(0); qc.measure(0, 0); qc.measure(1, 0); qc.store(qc.clbits[1], qc.clbits[0])
    new, last = hw.fresh_bits(qc)
    assert last == [1, 1]
