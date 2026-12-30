"""search_times(feedforward=True) on a program without a conditional: an output has none either, because the usual clock cannot time it."""
import os
import sys

from qiskit import QuantumCircuit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import hardware as hw  # noqa: E402

from superopt.feedforward_time import length  # noqa: E402
from superopt.time_search import search_times, without_conditionals  # noqa: E402
from test_search_rewrite import alternatives, table  # noqa: E402, F401 (fixtures)


def measured_early():
    """A CNOT in front of the measurement of its control, whose qubit is the busiest: measuring first saves the CNOT's time by the usual clock."""
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    qc.reset(0)
    for _ in range(6):
        qc.h(0)
        qc.t(0)
    qc.cx(0, 2)
    qc.measure(0, 1)
    qc.measure(1, 2)
    return qc


def searched(circuit, table, alternatives, **options):  # noqa: F811
    return search_times(circuit, hw.TARGET, 0, table, alternatives, effort=0.02, measure=lambda x: (x, hw.duration(x)), **options)


def test_no_new_conditional(table, alternatives):  # noqa: F811
    usual, end, _ = searched(measured_early(), table, alternatives)
    assert "if_else" in usual.count_ops()                         # the case that this is about
    out, later, report = searched(measured_early(), table, alternatives, feedforward=True)
    assert "if_else" not in out.count_ops() and later == hw.duration(out)
    assert report["with_conditionals"]["time"] == end and report["with_conditionals"]["schedule"] > end
    assert searched(measured_early(), without_conditionals(table), without_conditionals(alternatives))[0] == out


def test_the_same_where_there_is_none(table, alternatives):  # noqa: F811
    qc = QuantumCircuit(3, 3)
    qc.h(0), qc.cx(0, 1), qc.cx(1, 2), qc.t(2), qc.cx(1, 2)
    qc.measure(range(3), range(3))
    out, end, report = searched(qc, table, alternatives, feedforward=True)
    assert (out, end) == searched(qc, table, alternatives)[:2] and "with_conditionals" not in report


def test_the_rules_that_are_left(table, alternatives):  # noqa: F811
    left = without_conditionals(table)
    assert 0 < len(left) < len(table) and without_conditionals(table) is left and without_conditionals(None) is None
    index = without_conditionals(alternatives)
    assert not any(op[0].startswith("if_") for v in index.values for op in index._decode(v))


def test_a_conditional_of_the_devices_own_passes(table, alternatives):  # noqa: F811
    """A reset after a measurement becomes X if the bit is 1 in level 3's own circuit too, so everything is timed by IBM's schedule."""
    qc = QuantumCircuit(3, 3)
    qc.h(0), qc.cx(0, 1), qc.measure(0, 0), qc.reset(0), qc.h(0), qc.cx(0, 2), qc.measure(0, 1), qc.measure(2, 2)
    measure = lambda c: hw._own_passes(c)                         # noqa: E731
    out, end, report = search_times(qc, hw.TARGET, 0, table, alternatives, effort=0.02, measure=measure, feedforward=True)
    level_3 = next(c["time"] for c in report["candidates"] if c["rank"] == "qiskit")
    assert "with_conditionals" not in report and end == length(out, hw.TARGET)[0] <= level_3
    assert level_3 != search_times(qc, hw.TARGET, 0, table, alternatives, effort=0.02, measure=measure)[2]["candidates"][0]["time"]
