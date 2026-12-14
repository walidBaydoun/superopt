"""Benchmarks: ideal outputs are what the docstrings say, and every pipeline in
benchmarks/run_benchmarks.py keeps the program's output exactly (fast circuits only)."""
import os
import sys

import numpy as np
import pytest
from qiskit import QuantumCircuit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "benchmarks"))

from benchmarks import (dynamic_ghz, iterative_phase_estimation, repetition_memory,  # noqa: E402
                        teleport_chain)
from metrics import back_to_original_bits, fresh_bits  # noqa: E402
from program_sim import output_distribution  # noqa: E402
import run_benchmarks as rb  # noqa: E402


def dist(qc):
    return output_distribution(qc, qc.num_qubits, qc.num_clbits)


def test_ideal_outputs():
    p = dist(teleport_chain(2))
    assert p[p > 1e-9].size and all((v >> 4) & 1 == 0 for v in np.nonzero(p > 1e-9)[0])
    assert dist(iterative_phase_estimation(3))[0b111] == pytest.approx(1)
    p = dist(repetition_memory(1))
    assert sum(p[v] for v in range(len(p)) if v >> 2 == 0) == pytest.approx(1)
    assert dist(dynamic_ghz(3)).sum() == pytest.approx(1)


@pytest.mark.parametrize("make", [lambda: teleport_chain(1), lambda: dynamic_ghz(3)])
def test_pipelines_keep_output(make):
    circ = make()
    ideal = dist(circ)
    rule_pass = rb.DynamicRulesPass(rb.RULES)
    r, _ = rb.rules(circ, rule_pass)
    for c in (rb.o3_dyn(circ), r):
        assert np.allclose(dist(c), ideal, atol=1e-9)
    f, post = rb.full(r)
    out = dist(f)
    if post is not None:
        out = rb.post_dist(out, post)
    assert np.allclose(out, ideal, atol=1e-9)


def test_fresh_bits_keeps_last_write():
    qc = QuantumCircuit(2, 1)
    qc.x(0)
    qc.measure(0, 0)
    qc.measure(1, 0)          # overwrites with 0
    new, last = fresh_bits(qc)
    assert new.num_clbits == 2 and last == [1]
    assert back_to_original_bits({"01": 10}, last, 1) == {"0": 10}
