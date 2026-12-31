"""experiments/v2/clock_test.py, without the chip."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import clock_test as X  # noqa: E402
import hardware as hw  # noqa: E402
import kingston_run as K  # noqa: E402

from superopt.feedforward_time import earlier, length  # noqa: E402
from superopt.time_order import same_circuit  # noqa: E402

INFO, PAIRS = X.stored()


def rows(of):
    return [{"key": i["key"], "arm": f"{i['arm']} {o}", "ibm_us": of(i, o)} for i in INFO for o in X.ORDERS if o == "written" or not i["same"]]


def test_the_predictions_are_the_stored_ones():
    for i, pair in zip(INFO, PAIRS):
        assert len(pair) == 2 - i["same"] and (i["same"] or same_circuit(pair["written"], pair["sorted"]))
        us = {o: round(length(c, hw.TARGET)[0] * 1e6, 3) for o, c in pair.items()}
        assert us == {o: i["predicted_us"][o] for o in pair}
        with earlier():
            assert {o: round(length(c, hw.TARGET)[0] * 1e6, 3) for o, c in pair.items()} == {o: i["earlier_us"][o] for o in pair}


def test_no_program_was_in_an_earlier_job():
    with open(X.SENT) as fh:
        sent = set(json.load(fh))
    assert "tfim_3_5" in sent and not {X.base(i["key"]) for i in INFO} & sent


def test_verdicts():
    right = X.summary(rows(lambda i, o: i["predicted_us"][o]))
    assert right["claim_1"] == right["claim_2"] == "holds" and not right["refused"]
    assert X.summary(rows(lambda i, o: 1.08 * i["predicted_us"][o]))["claim_1"] == "fails"
    assert X.summary(rows(lambda i, o: 1 / i["predicted_us"][o]))["claim_2"] == "fails"           # the order that the model calls longer is the shorter one
    assert X.summary(rows(lambda i, o: i["predicted_us"][o])[:20])["claim_1"] == "invalid"


def test_the_plan_has_every_circuit():
    from superopt.kingston import BACKEND as fake
    jobs = X.plan(fake)[0]
    assert sum(len(runs) for _, _, runs in jobs) == sum(map(len, PAIRS)) + len(X.REPEAT)
    est = K.seconds(fake, jobs)
    assert sum(est) < 20 and sum(1.5 * s + 10 for s in est) < X.T.MOST_SECONDS
