"""superopt/feedforward_time.py, and the script that tests it on the chip (experiments/v2/timing_test_2.py), without the chip."""
import gzip
import json
import os
import sys

import pytest
from qiskit import QuantumCircuit

import benchmarks.hardware  # noqa: F401  before the paths below, which have a benchmarks.py

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import hardware as hw  # noqa: E402
import kingston_run as K  # noqa: E402
import timing_test as T  # noqa: E402
import timing_test_2 as T2  # noqa: E402

from superopt.feedforward_time import _before, groups, items, length, ordered  # noqa: E402
from test_search_rewrite import alternatives, table  # noqa: E402, F401 (fixtures)

DATA, CIRCS = T2.stored()
INFO = DATA["circuits"]


def test_fits_the_schedules_it_was_built_from():
    circs = K.stored()[0]
    with gzip.open(os.path.join(K.RESULTS, "kingston_run_results.json.gz"), "rt") as fh:
        rows = {(r["key"], r["arm"], r["seed"]): r for r in json.load(fh)["rows"]}
    found = [k for k, c in circs.items() if "if_else" in c.count_ops()]
    assert len(found) == 15
    for k in found:
        order = ordered(items(circs[k]), groups(items(circs[k])))
        assert sorted((len(x.index) for x in order if x.kind == "measure"), reverse=True) == T.ibm_groups(rows[k]["timing"])
        assert length(circs[k], hw.TARGET)[0] * 1e6 == pytest.approx(rows[k]["ibm_us"], rel=0.02)


@pytest.mark.parametrize("n", range(len(INFO)))
def test_new_order_keeps_every_dependence_and_the_prediction_is_the_stored_one(n):
    info, circ = INFO[n], CIRCS[n]
    todo = items(circ)
    order = ordered(todo, groups(todo))
    where = {i: k for k, x in enumerate(order) for i in x.index}
    assert sorted(where) == [x.index[0] for x in todo]
    for x, before in zip(todo, _before(todo)):
        assert all(where[todo[p].index[0]] < where[x.index[0]] for p in before)
    assert T2.predicted(circ, hw.TARGET) == (info["predicted_us"], info["groups"])


def test_no_circuit_was_in_an_earlier_test():
    seen = {i["key"].removeprefix("dynamic_").removeprefix("qualtran_").removeprefix("pennylane_").removeprefix("textbook_") for i in T.stored()[0]} | set(T.USED)
    assert not {i["key"] for i in INFO} & seen


@pytest.mark.parametrize("name, verdict", [("predicted_us", "holds"), ("usual_us", "fails")])
def test_verdict(name, verdict):
    rows = [{"key": i["key"], "arm": i["arm"], "ibm_us": i[name], "timing": ""} for i in INFO]
    assert T2.summary(rows)["verdict"] == verdict
    assert T2.summary(rows[1:])["verdict"] == "invalid"


def test_plan_has_every_circuit():
    from superopt.kingston import BACKEND
    (_, shots, runs), = T2.plan(BACKEND)[0]
    assert shots == 10 and [r[:2] for r in runs] == [(i["key"], i["arm"]) for i in INFO]


def test_groups_of_a_schedule():
    line = "main,measure_{q},AWGR0_{q},{t},64,play"
    text = "\n".join(line.format(q=q, t=t) for q, t in ((7, 500), (3, 100), (5, 500)))
    assert T2.ibm_groups(text) == [[3], [5, 7]]


def small(conditionals):
    c = QuantumCircuit(4, 4)
    for q in range(3):
        c.h(q), c.cx(q, q + 1), c.t(q + 1), c.measure(q, q)
        if conditionals:
            with c.if_test((c.clbits[q], 1)):
                c.x(q + 1)
    c.measure(3, 3)
    return c


@pytest.mark.parametrize("conditionals", [False, True])
def test_the_optimizer_chooses_by_this_time(table, alternatives, conditionals):  # noqa: F811
    from superopt.time_search import search_times
    (old, before, _), (new, after, report) = (search_times(small(conditionals), hw.TARGET, 0, table, alternatives, effort=0.02, measure=lambda x: (x, hw.duration(x)), feedforward=on)
                                              for on in (False, True))
    if conditionals:
        assert after == length(new, hw.TARGET)[0] == min(c["time"] for c in report["candidates"]) <= length(old, hw.TARGET)[0]
    else:
        assert old == new and before == after == hw.duration(new)


def test_a_copied_bit_waits_for_its_readout():
    c = QuantumCircuit(2, 2)
    c.measure(0, 0)
    direct = c.copy()
    c.store(c.clbits[1], c.clbits[0])
    for circ, bit in ((direct, 0), (c, 1)):
        with circ.if_test((circ.clbits[bit], 1)):
            circ.x(1)
    from superopt.kingston import T_COPY
    assert length(c, hw.TARGET)[0] == pytest.approx(length(direct, hw.TARGET)[0] + T_COPY, abs=1e-12)
