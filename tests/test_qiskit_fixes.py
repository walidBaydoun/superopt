"""Qiskit 2.6.2 bug: ResetAfterMeasureSimplification adds its conditional X without the
measured bit among the instruction's classical arguments (superopt/qiskit_fixes.py)."""
import os
import sys

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import ResetAfterMeasureSimplification

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(0, ROOT)

import hardware as hw  # noqa: E402
import program_sim  # noqa: E402
from superopt.qiskit_fixes import ResetAfterMeasureSimplificationFixed, condition_clbits  # noqa: E402


def _meas_reset():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    qc.reset(0)
    qc.h(0)
    qc.measure(0, 1)
    return qc


def test_qiskit_pass_leaves_condition_bit_out():
    out = PassManager([ResetAfterMeasureSimplification()]).run(_meas_reset())
    ifs = [i for i in out.data if i.operation.name == "if_else"]
    assert len(ifs) == 1 and len(ifs[0].clbits) == 0          # the bug
    assert condition_clbits(ifs[0].operation) == [out.clbits[0]]


def test_fixed_pass_attaches_condition_bit_and_keeps_output():
    qc = _meas_reset()
    out = PassManager([ResetAfterMeasureSimplificationFixed()]).run(qc)
    ifs = [i for i in out.data if i.operation.name == "if_else"]
    assert len(ifs) == 1 and list(ifs[0].clbits) == [out.clbits[0]]
    a = program_sim.output_distribution(out, out.num_qubits, out.num_clbits)
    b = program_sim.output_distribution(qc, qc.num_qubits, qc.num_clbits)
    assert np.allclose(a, b, atol=1e-12)


def test_duration_waits_for_feed_forward_even_without_listed_bit():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    qc.reset(0)
    buggy = PassManager([ResetAfterMeasureSimplification()]).run(
        transpile(qc, target=hw.TARGET, initial_layout=[0], optimization_level=0))
    t_meas = hw.TARGET["measure"][(0,)].duration
    assert hw.duration(buggy) >= t_meas + hw.T_FF - 1e-12


def test_a_conditional_that_does_nothing_is_dropped():
    from qiskit import QuantumCircuit

    from superopt.qiskit_fixes import attach_condition_bits
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):                          # a block with nothing in it, as Qiskit's random_circuit writes them
        pass
    with qc.if_test((qc.clbits[0], 1)) as other:
        pass
    with other:
        qc.x(1)
    with qc.if_test((qc.cregs[0], 2)):
        qc.store(qc.clbits[1], True)                             # no qubit, but it writes a bit
    assert [i.operation.name for i in attach_condition_bits(qc).data] == ["h", "measure", "if_else", "if_else"]
