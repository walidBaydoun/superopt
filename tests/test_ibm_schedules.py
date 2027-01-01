"""The verdicts on the chip, computed again from IBM's published schedules and counts."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT]
import ibm_schedules as I  # noqa: E402


def stored(name):
    with open(os.path.join(I.K.RESULTS, name + ".json")) as fh:
        return json.load(fh)


def test_the_published_results_give_the_stored_verdicts():
    new = json.loads(json.dumps(I.summaries()))
    assert new == stored("ibm_schedules")
    for kind in ("random", "known"):
        old = stored(f"kingston_{kind}_summary")
        assert {k: v for k, v in old.items() if k != "note"}["claim_1"] == new[kind]["claim_1"] and old["claim_2"] == new[kind]["claim_2"] and old["verdict"] == new[kind]["verdict"]
    assert [new[k]["verdict"] for k in ("timing_test", "timing_test_2", "wait")] == ["fails", "holds", "holds"]
    assert new["choice"]["v21"]["verdict"] == "holds"
    assert new["order_check"]["claim_1"] == new["order_check"]["claim_2"] == "fails"
    assert new["clock_test"]["claim_1"] == new["clock_test"]["claim_2"] == "fails"


def test_nothing_private_is_in_the_files():
    for kind in ("choice", "known", "random", "timing", "timing2", "wait", "sorted", "clock"):
        for day in I.rows(kind).values():
            assert {k for r in day for k in r} <= {"key", "arm", "seed", "pass", "counts", "ibm_us", "ibm_duration_dt", "timing", "job", "model_us", "chance"}
