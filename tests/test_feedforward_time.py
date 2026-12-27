"""superopt/feedforward_time.py, and the script that tests it on the chip (experiments/v2/timing_test.py), without the chip."""
import gzip
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import hardware as hw  # noqa: E402
import kingston_run as K  # noqa: E402
import timing_test as T  # noqa: E402

from superopt.feedforward_time import _before, groups, items, length, ordered  # noqa: E402

INFO, CIRCS = T.stored()
SMALL = [(i, c) for i, c in zip(INFO, CIRCS) if i["conditionals"] <= T.MANY]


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


@pytest.mark.parametrize("n", range(len(SMALL)))
def test_new_order_keeps_every_dependence_and_the_prediction_is_the_stored_one(n):
    info, circ = SMALL[n]
    todo = items(circ)
    order = ordered(todo, groups(todo))
    where = {i: k for k, x in enumerate(order) for i in x.index}
    assert sorted(where) == [x.index[0] for x in todo]
    for x, before in zip(todo, _before(todo)):
        assert all(where[todo[p].index[0]] < where[x.index[0]] for p in before)
    assert T.predicted(circ, hw.TARGET) == (info["predicted_us"], info["groups"])


def test_a_known_circuit_is_not_in_the_test():
    assert not {i["key"] for i in INFO} & set(T.USED)


@pytest.mark.parametrize("name, verdict", [("predicted_us", "holds"), ("usual_us", "fails")])
def test_verdict(name, verdict):
    rows = [{"key": i["key"], "arm": i["arm"], "ibm_us": i[name], "timing": ""} for i in INFO]
    assert T.summary(rows)["verdict"] == verdict
    assert T.summary(rows[1:])["verdict"] == "invalid"
