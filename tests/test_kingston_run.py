"""The scripts of the test on the real chip (experiments/v2/kingston_run.py), without the chip."""
import os
import sys
from types import SimpleNamespace

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.classical import expr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import hardware as hw  # noqa: E402
import kingston_run as K  # noqa: E402
import kingston_test as T  # noqa: E402


def teleport():
    """Its registers are listed in another order than its bits, which once mixed up the answer when the circuit was moved."""
    q, mid, out = QuantumRegister(3, "q"), ClassicalRegister(2, "mid"), ClassicalRegister(3, "out")
    qc = QuantumCircuit(q)
    qc.add_bits(list(out))
    qc.add_register(mid)
    qc.add_register(out)
    qc.ry(0.7, 0)
    qc.h(1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.h(0)
    qc.measure([0, 1], mid)
    with qc.if_test((mid[1], 1)):
        qc.x(2)
    with qc.if_test((mid[0], 1)):
        qc.z(2)
    qc.measure(2, out[2])
    qc.x(0)
    qc.measure([0, 1], [out[0], out[1]])
    return qc


def same(a, b):
    return all(abs(a.get(k, 0) - b.get(k, 0)) < 1e-9 for k in set(a) | set(b))


def test_placement_keeps_the_answer_and_the_time():
    qc, chip = teleport(), K.Chip(hw.BACKEND)
    out = transpile(qc, target=hw.TARGET, optimization_level=3, seed_transpiler=1)
    placed = K.place(out, chip)
    assert same(T.answer(qc), T.answer(out)) and same(T.answer(qc), T.answer(placed))
    assert not K.not_allowed(placed)
    assert chip.expected(placed) >= chip.expected(out) - 1e-12
    assert K.timeline(placed, hw.TARGET)[0] == pytest.approx(hw.duration(placed))


def test_rules_of_ibm():
    c = ClassicalRegister(2, "c")
    qc = QuantumCircuit(QuantumRegister(2), c)
    qc.measure(0, 0)
    with qc.if_test(expr.bit_xor(c[0], c[1])):
        qc.x(1)
    with qc.if_test((c[0], 1)):
        qc.reset(1)
    qc.store(c[1], c[0])
    assert K.not_allowed(qc) == ["a condition that is not one bit", "a copy of a bit", "reset inside an if"]
    assert K.not_allowed(QuantumCircuit(1, 1)) == []


def test_fidelity_and_schedule():
    assert K.fidelity({"01": 10}, {"01": 1.0}, 2) == pytest.approx(1)
    assert K.fidelity({"00": 5, "01": 5, "10": 5, "11": 5}, {"01": 1.0}, 2) == pytest.approx(0)
    text = ("main,barrier,Qubit 0,33,0,barrier\nmain,INIT_0,Qubit 0,33,64,play\nmain,INIT_0,AWGR0_0,900,200,capture\nmain,sx_0,Qubit 0,1100,8,play\n"
            "main,measure_0,AWGR0_0,1108,325,capture\nmain,FINI_0,Qubit 0,1678,64,play\nmain,barrier,Qubit 0,2800,0,barrier")
    assert K.schedule_us(text, 4e-9) == pytest.approx(578 * 4e-3)
    assert K.schedule_us("main,sx_0,Qubit 0,0,8,play", 4e-9) is None


@pytest.mark.parametrize("submit, answer", [(False, "RUN"), (True, "yes"), (True, "")])
def test_nothing_is_sent_without_the_word(monkeypatch, submit, answer):
    import qiskit_ibm_runtime

    class Never:
        def __init__(self, *a, **k):
            raise AssertionError("a job was about to be sent")
    chip = K.Chip(hw.BACKEND)
    out = transpile(teleport(), target=hw.TARGET, optimization_level=1, seed_transpiler=0)
    backend = SimpleNamespace(target=hw.TARGET, properties=hw.BACKEND.properties, status=lambda: SimpleNamespace(pending_jobs=0))
    monkeypatch.setattr(qiskit_ibm_runtime, "SamplerV2", Never)
    monkeypatch.setattr(K, "connect", lambda: (SimpleNamespace(usage=lambda: {"usage_remaining_seconds": 600}), backend))
    monkeypatch.setattr(K, "stored", lambda: ({}, {"x": {"qubits": 3}}))
    monkeypatch.setattr(K, "plan", lambda *a: ([("dynamic", 100, [("x", "o3", 0, 0, out), ("x", "ours", 0, 0, out)])], chip))
    monkeypatch.setattr("builtins.input", lambda _: answer)
    K.check_or_submit("run", submit)
