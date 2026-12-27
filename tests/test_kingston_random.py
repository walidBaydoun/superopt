"""experiments/v2/kingston_random.py and what it needs from the optimizer (accept=..., without("copy")), without the chip."""
import os
import sys
from types import SimpleNamespace

import pytest
from qiskit import QuantumCircuit

import benchmarks.hardware  # noqa: F401  before the paths below, which have a benchmarks.py

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import hardware as hw  # noqa: E402
import kingston_random as R  # noqa: E402
import kingston_run as K  # noqa: E402

from superopt.time_search import search_times  # noqa: E402
from test_search_rewrite import alternatives, table  # noqa: E402, F401 (fixtures)


def read_twice():
    """Two readouts of the same qubit in a row: the rules write the second as a copy of the first."""
    qc = QuantumCircuit(3, 4)
    qc.h(0)
    qc.measure(0, 0)
    qc.measure(0, 1)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    qc.cx(1, 2)
    qc.measure(1, 2)
    qc.measure(2, 3)
    return qc


def searched(table, alternatives, **options):  # noqa: F811
    return search_times(read_twice(), hw.TARGET, 0, table, alternatives, effort=0.02, measure=lambda x: (x, hw.duration(x)), feedforward=True, **options)


def test_accept(table, alternatives):  # noqa: F811
    free = searched(table, alternatives)[0]
    assert "a copy of a bit" in K.not_allowed(free)
    out, end, report = searched(table, alternatives, accept=R.accept)
    assert R.accept(out) and any("refused" in c for c in report["candidates"])
    assert end == min(c["time"] for c in report["candidates"] if "refused" not in c)
    assert searched(table, alternatives, accept=lambda c: True)[0] == free
    nothing, _, report = searched(table, alternatives, accept=lambda c: False)
    assert nothing == free and all("refused" in c for c in report["candidates"])


def test_rules_without_copies(table, alternatives):  # noqa: F811
    rules = table.without("copy") if hasattr(table, "without") else {k: v for k, v in table.items() if not any(op[0] == "copy" for op in v[0])}
    assert 0 < len(rules) < len(table)
    index = alternatives.without("copy")
    copies = lambda c: any(op[0] == "copy" for op in c)          # noqa: E731
    left = 0
    for pos in range(len(alternatives)):
        old, new = ([a._decode(v) for v in a.values[a.start[pos]:a.start[pos + 1]]] for a in (alternatives, index))
        assert new == [c for c in old if not copies(c)]
        left += len(old) - len(new)
    assert left > 0
    out, _, report = searched(rules, index, accept=R.accept)
    assert R.accept(out) and not any("refused" in c for c in report["candidates"])


def test_packed_table_without():
    from superopt.packed_table import uses
    offsets = [0, 1, 4, 13]                                       # three operations: codes 1 to 3 have one, 4 to 12 two
    assert uses(range(13), offsets, [False, True, False]).tolist() == [False, False, True, False, False, True, False, True, True, True, False, True, False]


INFO = {f"{kind}_{k}": {"key": f"{kind}_{k}", "kind": kind, "answer": {"000": 0.5, "111": 0.5}, "answer_bits": 3, "same": k == 0, "cz": {"o3": 5, "ours": 3}} for kind in R.KINDS for k in range(20)}


def rows(o3, ours, decoupled=0.0, skip=None):
    out = []
    for key, c in INFO.items():
        for job in (c["kind"], "decoupled") if c["kind"] == "plain" else (c["kind"],):
            for arm in K.ARMS:
                if c["same"]:
                    continue
                q = (o3 if arm == "o3" else ours) + (decoupled if job == "decoupled" and arm == "ours" else 0) + 0.01 * (len(key) + int(key[-1]) % 3) * (arm == "ours")
                counts = {format(x, "03b"): (1 - q) * 1000 / 8 for x in range(8)}
                counts["000"] += 500 * q
                counts["111"] += 500 * q
                out += [{"key": key, "arm": arm, "job": job, "pass": p, "counts": counts} for p in (0, 1) if (key, arm, p) != skip]
    return out


def test_verdicts(monkeypatch):
    monkeypatch.setattr(R, "stored", lambda: ({}, INFO))
    good, bad = rows(0.4, 0.6), rows(0.7, 0.3)
    res = R.summary({"1": good, "2": good})
    assert res["verdict"] == {"1": "holds", "2": "holds"} and res["days"] == ["1", "2"]
    assert (res["claim_1"]["circuits"], res["claim_2"]["circuits"], res["claim_1"]["better"]) == (40, 20, 38)          # the two that are the same count as no gain
    assert R.summary({"1": good, "2": bad})["verdict"] == {"1": "fails", "2": "not judged"}                              # both days count
    assert R.summary({"1": rows(0.4, 0.6, decoupled=-0.5)})["verdict"] == {"1": "holds", "2": "fails"}
    res = R.summary({"1": rows(0.4, 0.6, skip=("plain_3", "ours", 1)), "2": good, "3": bad})
    assert res["days"] == ["2", "3"] and list(res["invalid_days"]) == ["1"]


def test_only_one_job_has_decoupling_and_nothing_is_sent_without_run(monkeypatch, tmp_path, capsys):
    import qiskit_ibm_runtime

    from superopt.kingston import BACKEND as fake
    qc = QuantumCircuit(3, 1)
    qc.x(0)
    qc.measure(0, 0)
    jobs, sent = [(name, 10, [("k", a, 0, 0, qc) for a in K.ARMS]) for name in ("plain", "feedback", "decoupled")], []

    class Sampler:
        def __init__(self, mode):
            self.options = SimpleNamespace(dynamical_decoupling=SimpleNamespace(), twirling=SimpleNamespace(), environment=SimpleNamespace())

        def run(self, pubs, shots):
            sent.append((self.options.dynamical_decoupling.enable, self.options.twirling.enable_gates, self.options.twirling.enable_measure))
            return SimpleNamespace(job_id=lambda: "none")
    monkeypatch.setattr(qiskit_ibm_runtime, "SamplerV2", Sampler)
    monkeypatch.setattr(K, "files", lambda name: os.path.join(tmp_path, name))
    backend = SimpleNamespace(target=fake.target, properties=lambda: None, status=lambda: SimpleNamespace(pending_jobs=0))
    service, chip = SimpleNamespace(usage=lambda: {"usage_remaining_seconds": 360}), K.Chip(fake)
    monkeypatch.setattr(K, "connect", lambda: (service, backend))
    monkeypatch.setattr(R, "plan", lambda b: (jobs, chip))
    monkeypatch.setattr("builtins.input", lambda text: "no")
    R.check_or_submit(True)
    assert not sent and "Nothing was sent" in capsys.readouterr().out and R.sent_days() == []
    monkeypatch.setattr("builtins.input", lambda text: "RUN")
    R.check_or_submit(True)
    assert sent == [(False, False, False), (False, False, False), (True, False, False)] and len(R.sent_days()) == 1
    with pytest.raises(SystemExit):                                  # one set of jobs a day
        R.check_or_submit(True)
    assert len(sent) == 3
