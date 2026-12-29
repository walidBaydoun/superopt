"""The scripts of the chip test on waiting (experiments/v2/kingston_wait.py), without the chip."""
import json
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import hardware as hw  # noqa: E402
import kingston_run as K  # noqa: E402
import kingston_wait as W  # noqa: E402

CIRCS = K.stored()[0]
EXTRA = W.extra_time()


def gates(circ):
    return [(i.operation.name, tuple(i.operation.params), tuple(K._index(circ, i.qubits)), tuple(K._index(circ, i.clbits)))
            for i in circ.data if i.operation.name != "delay"]


@pytest.mark.parametrize("key, seed", sorted(EXTRA))
def test_only_the_waiting_differs(key, seed):
    ours, extra = CIRCS[key, "ours", seed], EXTRA[key, seed]
    fast, slow = (W.with_waits(ours, hw.TARGET, e) for e in (0.0, extra))
    assert extra > 0
    assert gates(fast) == gates(slow) == gates(ours)
    length = [K.timeline(c, hw.TARGET)[0] for c in (ours, fast, slow)]
    assert length[1] == pytest.approx(length[0], abs=1e-9)
    assert length[2] == pytest.approx(length[0] + extra, abs=hw.TARGET.dt)


def test_the_waiting_is_spread_evenly():
    ours = CIRCS["parity_cnot_pmh_10", "ours", 0]
    logs = []
    for extra in (0.0, 5e-6):
        circ, log = W.with_waits(ours, hw.TARGET, extra), []
        K.timeline(circ, hw.TARGET, log=log)
        logs.append([s for i, (s, _) in zip(circ.data, log) if i.operation.name in ("sx", "x", "cz", "measure")])
    factor = logs[1][-1] / logs[0][-1]
    assert factor > 2
    assert all(b == pytest.approx(factor * a, abs=2 * hw.TARGET.dt) for a, b in zip(*logs))


def test_a_conditional_is_refused():
    with pytest.raises(ValueError):
        W.with_waits(CIRCS["parity_random_blocks_10_2", "ours", 0], hw.TARGET, 1e-6)


def rows(quality, slow_us=8.0):
    """Made-up results: `quality[arm]` of the shots give the exact answer's distribution, the others are uniform."""
    info = {c["key"]: c for c in json.load(open(K.INFO))["circuits"]}
    out = []
    before = {(k, s): 4.0 for k, s in EXTRA}
    for k, s in EXTRA:
        n = info[k]["answer_bits"]
        for a in W.ARMS:
            counts = {format(x, f"0{n}b"): (1 - quality[a]) * 1e6 / 2 ** n for x in range(2 ** n)}
            for b, p in info[k]["answer"].items():
                counts[b] += quality[a] * 1e6 * p
            out += [{"key": k, "arm": a, "seed": s, "pass": p, "counts": counts, "ibm_us": {"o3": 8.0, "fast": before[k, s], "slow": slow_us}[a]} for p in (0, 1)]
    return out


def test_verdicts(monkeypatch):
    import gzip
    real = gzip.open
    old = {"rows": [{"key": k, "arm": a, "seed": s, "ibm_us": us} for k, s in EXTRA for a, us in (("o3", 8.0), ("ours", 4.0))]}

    def fake(path, *mode):
        if path == W.BEFORE:
            import io
            return io.StringIO(json.dumps(old))
        return real(path, *mode)
    monkeypatch.setattr(W.gzip, "open", fake)
    good = W.summary(rows({"o3": 0.5, "fast": 0.8, "slow": 0.6}))
    assert good["verdict"] == "holds" and good["time_alone"]["fast_better"] == 11 and 0 < good["share_of_time"] < 1
    assert W.summary(rows({"o3": 0.5, "fast": 0.6, "slow": 0.8}))["verdict"] == "fails"
    assert W.summary(rows({"o3": 0.5, "fast": 0.7, "slow": 0.7}))["verdict"] == "not shown"
    assert W.summary(rows({"o3": 0.5, "fast": 0.8, "slow": 0.6}, slow_us=7.0))["verdict"] == "invalid"


def test_order_verdict():
    with open(W.ORDER_INFO) as fh:
        info = json.load(fh)
    made = lambda which: [{"key": c["key"], "arm": a, "ibm_us": c["predicted_us"][w] + 0.3} for c, w in zip(info, which) for a in ("written", "sorted")]          # noqa: E731
    assert [W.order_summary(made(w))["ibm_keeps_the_order"] for w in (["sorted"] * 3, ["written"] * 3, ["sorted", "written", "sorted"])] == ["yes", "no", "mixed"]


def test_nothing_is_sent_without_run(monkeypatch, capsys):
    """The whole path of --part wait --submit with a stand-in for IBM, up to the question."""
    from superopt.kingston import BACKEND as fake
    jobs, chip = W.plan(fake)
    assert [len(j[2]) for j in jobs] == [144, 54, 6]
    backend = SimpleNamespace(target=fake.target, properties=lambda: None, status=lambda: SimpleNamespace(pending_jobs=0))
    service = SimpleNamespace(usage=lambda: {"usage_remaining_seconds": 433})
    monkeypatch.setattr("builtins.input", lambda text: "no")
    K.send(service, backend, chip, "wait", jobs, True, W.MOST_SECONDS)
    assert "Nothing was sent" in capsys.readouterr().out
    service = SimpleNamespace(usage=lambda: {"usage_remaining_seconds": 50})
    with pytest.raises(SystemExit):
        K.send(service, backend, chip, "wait", jobs, True, W.MOST_SECONDS)
