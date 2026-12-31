"""experiments/v2/order_check.py and the quicker of two orders (feedforward_time.quickest_order), without the chip."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import hardware as hw  # noqa: E402
import kingston_run as K  # noqa: E402
import order_check as O  # noqa: E402

from superopt.feedforward_time import earlier, fastest, length, quickest_order, sorted_order  # noqa: E402
from superopt.time_order import same_circuit  # noqa: E402

INFO, PAIRS = O.stored()


def rows(of):
    return [{"key": i["key"], "arm": f"{i['arm']} {o}", "ibm_us": of(i, o)} for i in INFO for o in O.ORDERS]


def test_the_predictions_are_the_stored_ones_and_the_pairs_are_one_circuit():
    for i, pair in zip(INFO, PAIRS):
        assert same_circuit(pair["written"], pair["sorted"])
        with earlier():
            us = {o: round(length(c, hw.TARGET)[0] * 1e6, 3) for o, c in pair.items()}
        assert us == i["predicted_us"]
        assert (i["group"] == "changed") == (us["sorted"] <= 0.95 * us["written"])
        assert O.job(pair["written"]) == O.job(pair["sorted"]) == i["job"]


def test_the_quickest_order_is_never_longer():
    for i, pair in zip(INFO, PAIRS):
        out, end = quickest_order(pair["written"], hw.TARGET)
        assert end == min(length(c, hw.TARGET)[0] for c in pair.values())
        assert same_circuit(out, pair["written"]) and length(out, hw.TARGET)[0] == end


def test_the_time_order_is_used_also_where_it_is_longer():
    longer = 0
    for i, pair in zip(INFO, PAIRS):
        out, end = sorted_order(pair["written"], hw.TARGET)
        assert same_circuit(out, pair["written"]) and end == length(out, hw.TARGET)[0] == length(pair["sorted"], hw.TARGET)[0]
        again = sorted_order(out, hw.TARGET)[0]
        assert [i.operation.name for i in again.data] == [i.operation.name for i in out.data] and again == out
        longer += end > length(pair["written"], hw.TARGET)[0] + 1e-9
    assert longer                                       # so the test would notice the quicker order


def test_the_four_passes_choose_by_the_schedule():
    for i, pair in list(zip(INFO, PAIRS))[:10]:
        assert fastest(pair["written"], hw.TARGET)[1] <= length(pair["sorted"], hw.TARGET)[0] + 1e-9


def test_verdicts():
    right = O.summary(rows(lambda i, o: i["predicted_us"][o]))
    assert right["claim_1"] == right["claim_2"] == "holds"
    same = O.summary(rows(lambda i, o: i["predicted_us"]["written"]))
    assert same["claim_1"] == "fails"
    assert O.summary(rows(lambda i, o: 1.2 * i["predicted_us"][o]))["claim_2"] == "fails"
    have = rows(lambda i, o: i["predicted_us"][o])
    kinds = [i["job"] for i in INFO for _ in O.ORDERS]
    refused = O.summary([r for r, k in zip(have, kinds) if k == "bits"])           # IBM refuses the second job: judged on the first
    assert refused["claim_1"] == "holds" and len(refused["refused"]) == sum(i["job"] == "expressions" for i in INFO)
    assert O.summary([r for r, k in zip(have, kinds) if k == "expressions"])["claim_1"] == "invalid"


def test_the_plan_has_every_circuit_twice():
    from superopt.kingston import BACKEND as fake
    jobs = O.plan(fake)[0]
    assert [name for name, _, _ in jobs] == ["bits", "expressions"] and all(shots == 10 for _, shots, _ in jobs)
    assert sum(len(runs) for _, _, runs in jobs) == 2 * len(INFO)
    assert sum(K.seconds(fake, jobs)) < 10                               # the estimate that is shown before the question
    chip = K.Chip(fake)
    for _, _, runs in jobs:
        circ = runs[-1][4]
        assert 0 < chip.expected(circ) < 1 and O.job(K.place(circ, chip)) == O.job(circ)


def test_what_ibm_does_not_document_is_refused():
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    qc = QuantumCircuit(QuantumRegister(2), ClassicalRegister(33))
    with qc.if_test((qc.cregs[0], 1)):
        qc.x(0)
    assert O.job(qc) == ["more than 32 bits"]
    qc = QuantumCircuit(2, 1)
    with qc.if_test((qc.clbits[0], 1)):
        qc.measure(1, 0)
    assert O.job(qc) == ["measure inside an if"]
