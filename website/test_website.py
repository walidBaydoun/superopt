"""The demo website: what it draws, what it refuses, and that a bad program cannot stop it.

    python -m pytest -q website            (needs website/requirements.txt, pytest and httpx)
"""
import json
import os
import random
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi.testclient import TestClient  # noqa: E402
from qiskit import QuantumCircuit, qasm3  # noqa: E402

import record  # noqa: E402
import server  # noqa: E402
import superopt  # noqa: E402
import work  # noqa: E402
from schedule import bars, drawing  # noqa: E402
from superopt.kingston import TARGET  # noqa: E402

HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
BELL = HEAD + "qubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc = measure q;\n"
OLD = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[1];\nh q[0];\nmeasure q[0] -> c[0];\nif (c == 1) x q[1];\n'
RECORDED = json.loads((record.HERE / "static" / "examples.json").read_text(encoding="utf-8"))


def fits(version):
    """The bars end at the time that is shown, and no qubit does two things at once."""
    assert max(b[3] for row in version["rows"] for b in row["bars"]) == pytest.approx(version["time"], abs=1e-3)
    for row in version["rows"]:
        for a, b in zip(row["bars"], row["bars"][1:]):
            assert a[3] <= b[2] + 1e-3


@pytest.mark.parametrize("seed", range(4))
def test_bars_of_random_programs(seed):
    """With measurements in the middle and conditionals, and with gates kept or replaced: every clock is met exactly (bars raises otherwise)."""
    rng, qc = random.Random(seed), QuantumCircuit(4, 4)
    for _ in range(18):
        a, b = rng.sample(range(4), 2)
        kind = rng.choice(["h", "t", "cx", "cx", "ccx", "measure", "reset", "if", "if"])
        if kind == "if":
            with qc.if_test((rng.randrange(4), 1)):
                qc.x(a) if rng.random() < 0.6 else qc.cx(a, b)
        elif kind == "ccx":
            qc.ccx(a, b, next(q for q in range(4) if q not in (a, b)))
        else:
            {"cx": lambda: qc.cx(a, b), "measure": lambda: qc.measure(a, b)}.get(kind, lambda: getattr(qc, kind)(a))()
    qc.measure(range(4), range(4))
    drawing(qc)
    for replace in (True, False):
        found = superopt.optimize(qc, effort=0.1, seed=seed, replace_feedforward=replace)
        for circuit, seconds in ((found.circuit, found.time), (found.qiskit_circuit, found.qiskit_time)):
            fits({"time": seconds * 1e6, "rows": bars(circuit, TARGET, seconds)})


def test_bars_refuse_another_time():
    found = superopt.optimize(work.read(BELL), effort=0.1)
    with pytest.raises(ValueError):
        bars(found.circuit, TARGET, found.time * 1.1)


def test_drawing():
    program = drawing(work.read(OLD))
    names = [[(g["name"], g["on"], g["if"]) for g in column] for column in program["columns"]]
    assert names == [[("H", [0], False)], [("MEASURE", [0], False)], [("X", [1], True)]]         # the X waits for the bit
    assert drawing(work.read(BELL))["columns"][1] == [{"name": "X", "on": [1], "controls": [0], "if": False}]


def test_the_saved_examples_are_the_files():
    assert [e["id"] for e in RECORDED] == list(record.EXAMPLES)
    for e in RECORDED:
        assert e["qasm"] == (record.HERE / "examples" / f"{e['id']}.qasm").read_text(encoding="utf-8")
        assert (e["title"], e["about"]) == record.EXAMPLES[e["id"]]
        assert e["result"]["checked"] is True and e["result"]["version"] == superopt.__version__
        fits(e["result"]["before"])
        fits(e["result"]["after"])


@pytest.mark.parametrize("name", ["grover", "teleportation"])
def test_a_saved_example_again(name):
    """The published numbers are what the optimizer gives now, up to the machine: Qiskit's own result differs between systems on some circuits."""
    saved = next(e for e in RECORDED if e["id"] == name)
    now = work.answer(saved["qasm"])
    assert now["checked"] is True
    assert now["after"]["time"] == pytest.approx(saved["result"]["after"]["time"], rel=0.1)


def test_a_program_without_measurements():
    found = work.answer(HEAD + "qubit[2] q;\nh q[0];\ncx q[0], q[1];\n")
    assert found["measured"] and found["checked"] is True
    assert qasm3.loads(found["qasm"]).count_ops()["measure"] == 2


def test_a_circuit_that_fails_the_check_is_not_handed_out(monkeypatch):
    monkeypatch.setattr(superopt.api.Result, "check", lambda self: False)
    found = work.answer(BELL)
    assert found["checked"] is False and "qasm" not in found


@pytest.mark.parametrize("text, reason", [
    ("hello", "must start with"),
    ('OPENQASM 2.0;\ninclude "/etc/passwd";\n', "unable to find"),
    ('OPENQASM 3.0;\ninclude "/etc/passwd";\nqubit q;\n', "imports not"),
    (BELL.replace("h q[0];", "h q[0]"), "cannot|can read"),
    (HEAD + "qubit[11] q;\nh q;\n", "11 qubits"),
    ("OPENQASM 2.0;\nqreg q[999999999];\n", "at most 10 qubits"),
    (HEAD + "qubit[2] q;\n" + "h q;\n" * 80, "160 operations"),
    (HEAD + "qubit[2] q;\n", "empty"),
    (HEAD + "input angle a;\nqubit q;\nrx(a) q;\n", "value"),
    (HEAD + "qubit q;\nbit c;\nwhile (c) { x q; }\n", "while_loop"),
    (HEAD + "qubit q;\nbit c;\nc = measure q;\nif (c) { reset q; }\n", "gates only"),
    ("OPENQASM 3.0;" + " " * 20_000, "too long"),
])
def test_refused(text, reason):
    with pytest.raises(work.Refused, match=reason):
        work.read(text)


@pytest.fixture(scope="module")
def client():
    with TestClient(server.app) as c:
        end = time.time() + 120
        while not c.get("/api/health").json()["ready"]:
            assert time.time() < end
            time.sleep(0.5)
        yield c


def test_the_server(client):
    page = client.get("/")
    assert page.status_code == 200 and "script-src" not in page.text and "default-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/examples.json").json() == RECORDED
    first = client.post("/api/optimize", json={"qasm": BELL})
    assert first.status_code == 200 and first.json()["checked"] is True
    assert client.post("/api/optimize", json={"qasm": BELL}).content == first.content            # remembered
    refused = client.post("/api/optimize", json={"qasm": "hello"})
    assert refused.status_code == 400 and "must start with" in refused.json()["error"]
    for body in (b"", b"[]", b'{"qasm": 3}', b"\xff"):
        assert client.post("/api/optimize", content=body).status_code == 400
    assert client.post("/api/optimize", content=b"x" * 100_000).status_code == 413


def test_the_server_survives(client, monkeypatch):
    """A program that takes too long, one that would blow up the memory, and a worker that dies: an answer each time, and the next visitor is served."""
    monkeypatch.setattr(server, "TIME_LIMIT", 0.01)
    assert client.post("/api/optimize", json={"qasm": BELL + "// slow\n"}).status_code == 504
    monkeypatch.setattr(server, "TIME_LIMIT", 8)
    bomb = "".join(f"gate g{i} a {{ g{i - 1} a; g{i - 1} a; }}\n" for i in range(1, 60))
    answer = client.post("/api/optimize", json={"qasm": HEAD + "gate g0 a { h a; }\n" + bomb + "qubit q;\ng59 q;\n"})
    assert answer.status_code in (400, 500, 504) and "error" in answer.json()
    server.worker.process.kill()
    client.post("/api/optimize", json={"qasm": BELL + "// killed\n"})
    monkeypatch.setattr(server, "TIME_LIMIT", 60)
    assert client.post("/api/optimize", json={"qasm": BELL + "// again\n"}).status_code == 200


def test_too_many_at_once(client, monkeypatch):
    monkeypatch.setattr(server, "WAITING", 0)
    answer = client.post("/api/optimize", json={"qasm": BELL + "// busy\n"})
    assert answer.status_code == 503 and "Try again" in answer.json()["error"]


def test_the_daily_limit(client, monkeypatch):
    monkeypatch.setattr(server, "A_DAY", server.worker.used)
    answer = client.post("/api/optimize", json={"qasm": BELL + "// spent\n"})
    assert answer.status_code == 503 and "today" in answer.json()["error"]
    server.worker.day = -1                                       # the next day
    monkeypatch.setattr(server, "A_DAY", 1)
    assert client.post("/api/optimize", json={"qasm": BELL + "// spent\n"}).status_code == 200 and server.worker.used > 0
