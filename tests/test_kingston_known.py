"""experiments/v2/kingston_known.py, without the chip."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import kingston_known as Q  # noqa: E402
import kingston_run as K  # noqa: E402

INFO = {f"{kind}_{k}": {"key": f"{kind}_{k}", "kind": kind, "answer": {"000": 0.5, "111": 0.5}, "answer_bits": 3, "cz": {"o3": 5, "old": 4, "final": 3 + 4 * (k == 1)},
                        "same_as": {"o3": "o3", "old": "o3" if k == 0 else "old", "final": "o3" if k == 0 else "old" if k == 2 else "final"}} for kind in Q.KINDS for k in range(20)}


def rows(quality, us=None, skip=None, feedback=0.0):
    """quality, us: {arm: number}; feedback: what is added to the final version's quality on the circuits with feed-forward."""
    out = []
    for key, c in INFO.items():
        for arm in Q.ARMS:
            if c["same_as"][arm] != arm:
                continue
            q = quality[arm] + 0.01 * (int(key[-1]) % 3) * (arm == "final") + feedback * (arm == "final" and c["kind"] == "feedback")
            counts = {format(x, "03b"): (1 - q) * 1000 / 8 for x in range(8)}
            counts["000"] += 500 * q
            counts["111"] += 500 * q
            out += [{"key": key, "arm": arm, "pass": p, "counts": counts, "ibm_us": us and us[arm]} for p in (0, 1) if (key, arm, p) != skip]
    return out


def test_verdicts(monkeypatch):
    monkeypatch.setattr(Q, "stored", lambda: ({}, INFO))
    good, bad = rows({"o3": 0.4, "old": 0.5, "final": 0.6}, {"o3": 10, "old": 8, "final": 6}), rows({"o3": 0.8, "old": 0.5, "final": 0.3})
    res = Q.summary({"1": good, "2": good})
    assert res["verdict"] == {"1": "holds", "2": "holds"} and res["days"] == ["1", "2"]
    assert (res["claim_1"]["circuits"], res["claim_1"]["better"], res["claim_2"]["circuits"]) == (40, 38, 20)          # the two that are the same count as no gain
    assert res["step"]["answers"]["circuits"] == 36 and res["step"]["ibm_schedule"]["ratio"] == 0.75                     # only where the step changed the circuit
    assert res["ibm_schedule"]["final"] == {**res["ibm_schedule"]["final"], "shorter": 38, "longer": 0, "circuits": 40}
    assert res["more_cz"]["circuits"] == 2
    assert Q.summary({"1": good, "2": bad})["verdict"] == {"1": "fails", "2": "not judged"}                              # both days count
    assert Q.summary({"1": rows({"o3": 0.4, "old": 0.5, "final": 0.7}, feedback=-0.35)})["verdict"] == {"1": "holds", "2": "fails"}
    res = Q.summary({"1": rows({"o3": 0.4, "old": 0.5, "final": 0.6}, skip=("plain_3", "final", 1)), "2": good, "3": bad})
    assert res["days"] == ["2", "3"] and list(res["invalid_days"]) == ["1"]


def test_choice():
    rows = [{"key": f"a{n}", "kind": "plain", "algorithm": f"x{n // 2}", "library": "one" if n < 40 else "two"} for n in range(80)]
    rows[0]["out"] = "too many answers"
    keys = Q.chosen(rows)
    assert keys[:3] == ["a1", "a2", "a4"] and len(keys) == Q.PER_LIBRARY * 2


def test_the_chosen_circuits():
    circs, info = Q.stored()
    assert sorted(c["kind"] for c in info.values()) == ["feedback"] * Q.N + ["plain"] * Q.N and list(info) == Q.chosen(sorted(info.values(), key=lambda c: (Q.digest(c["key"]))))
    for key, c in info.items():
        assert max(c["distance"].values()) < 1e-9 and c["us"]["final"] <= c["us"]["old"] + 1e-9 <= c["us"]["o3"] + 2e-9
        assert all((circs[key, a] == circs[key, b]) for a, b in c["same_as"].items()) and not any(K.not_allowed(circs[key, a]) for a in Q.ARMS)


def test_second_pass_is_on_other_qubits():
    from superopt.kingston import BACKEND as fake
    chip, circs = K.Chip(fake), Q.stored()[0]
    before = chip.two.copy()
    for key in list(circs)[:: 3 * 13]:
        first, second = ({q for _, qs in K.walk(c) for q in qs} for c in Q.twice(circs[key], chip))
        assert first and len(first) == len(second) and not first & second
    assert np.array_equal(before, chip.two)                          # the chip's own numbers stay


def test_nothing_is_sent_without_run(monkeypatch, tmp_path, capsys):
    import qiskit_ibm_runtime
    from qiskit import QuantumCircuit

    from superopt.kingston import BACKEND as fake
    qc = QuantumCircuit(3, 1)
    qc.x(0)
    qc.measure(0, 0)
    jobs, sent = [(name, 10, [("k", a, 0, 0, qc) for a in Q.ARMS]) for name in Q.KINDS], []

    class Sampler:
        def __init__(self, mode):
            self.options = SimpleNamespace(dynamical_decoupling=SimpleNamespace(), twirling=SimpleNamespace(), environment=SimpleNamespace())

        def run(self, pubs, shots):
            sent.append((self.options.dynamical_decoupling.enable, self.options.twirling.enable_gates, self.options.twirling.enable_measure))
            return SimpleNamespace(job_id=lambda: "none")
    monkeypatch.setattr(qiskit_ibm_runtime, "SamplerV2", Sampler)
    monkeypatch.setattr(K, "files", lambda name: os.path.join(tmp_path, name))
    backend = SimpleNamespace(target=fake.target, properties=lambda: None, status=lambda: SimpleNamespace(pending_jobs=0))
    service = SimpleNamespace(usage=lambda: {"usage_remaining_seconds": 100})
    monkeypatch.setattr(K, "connect", lambda: (service, backend))
    monkeypatch.setattr(Q, "plan", lambda b: (jobs, K.Chip(fake)))
    monkeypatch.setattr("builtins.input", lambda text: "no")
    Q.check_or_submit(True)
    Q.check_or_submit(False)
    assert not sent and "Nothing was sent" in capsys.readouterr().out and Q.sent_days() == []
    monkeypatch.setattr("builtins.input", lambda text: "RUN")
    monkeypatch.setattr(service, "usage", lambda: {})
    with pytest.raises(SystemExit):                                  # the time left is unknown
        Q.check_or_submit(True)
    assert not sent
    monkeypatch.setattr(service, "usage", lambda: {"usage_remaining_seconds": 100})
    Q.check_or_submit(True)
    assert sent == [(False, False, False)] * 2 and len(Q.sent_days()) == 1
    with pytest.raises(SystemExit):                                  # one set of jobs a day
        Q.check_or_submit(True)
    assert len(sent) == 2
