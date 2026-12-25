"""Gates in place of feed-forward (superopt/feedforward.py): the new circuit is the same channel as
the old one, on every bit and on the program's qubits, and the known cases come out as expected."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.classical import expr
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import DensityMatrix, partial_trace, random_statevector

from superopt.feedforward import gate_versions, one_qubit_conditionals, parity, replace_feedforward
from superopt.mapping_search import RankMappings, _up_to_layout, routed_time, search_mappings
from superopt.physical_search import kingston_couplings
from test_deferred import channel, random_circuit
from test_physical_search import small_target
from test_search_rewrite import alternatives, table  # noqa: F401 (fixtures)


def program(rng, n=2, m=3, depth=14):
    """A random dynamic circuit rich in what the replacement looks at: conditionals on fresh results,
    on parities and on 0, conditional resets, bits written twice, and gates on measured qubits."""
    qc = QuantumCircuit(n, m)
    c = qc.clbits
    last = {}
    for _ in range(depth):
        k, q, b = rng.random(), int(rng.integers(n)), int(rng.integers(m))
        if k < 0.2:
            getattr(qc, str(rng.choice(["h", "s", "t", "x"])))(q)
        elif k < 0.3:
            qc.cx(q, (q + 1) % n)
        elif k < 0.52:
            qc.measure(q, b)
            last[b] = q
        elif k < 0.58:
            qc.reset(q)
        elif k < 0.7 and last:
            b = int(rng.choice(list(last)))
            with qc.if_test((c[b], 1)):
                qc.x(last[b])
        elif k < 0.73:
            qc.store(c[b], expr.logic_not(expr.lift(c[(b + 1) % m])))
        else:
            x, y = expr.lift(c[b]), expr.lift(c[(b + 1) % m])
            cond = [(c[b], 1), (c[b], 0), expr.bit_xor(x, y), expr.logic_not(x), expr.equal(expr.bit_xor(x, y), False),
                    expr.not_equal(x, y), expr.bit_and(x, y)][int(rng.integers(7))]
            with qc.if_test(cond):
                gate = str(rng.choice(["x", "y", "z", "s", "tdg", "rz", "h"], p=[.25, .15, .15, .1, .1, .2, .05]))
                qc.rz(0.3, q) if gate == "rz" else getattr(qc, gate)(q)
    return qc


def assert_same_channel(old, new, where, rng):
    n, extra = old.num_qubits, new.num_qubits - old.num_qubits
    for _ in range(2):
        psi = DensityMatrix(random_statevector(2 ** n, seed=int(rng.integers(2**31)))).data
        zero = np.zeros((2 ** extra,) * 2)
        zero[0, 0] = 1
        a, b = channel(old, psi), channel(new, np.kron(zero, psi))
        for bits in set(a) | set(b):
            out = np.zeros_like(psi)
            if bits in b:
                rest = [q for q in range(new.num_qubits) if q not in where]
                kept = sorted(where)
                rho = partial_trace(DensityMatrix(b[bits]), rest) if rest else DensityMatrix(b[bits])
                out = _permute(rho.data, [kept.index(w) for w in where])
            assert np.allclose(a.get(bits, 0 * psi), out, atol=1e-9), bits


def _permute(rho, at):
    """Density matrix with qubit at[i] of rho as qubit i."""
    n = len(at)
    idx = [sum(((v >> i) & 1) << at[i] for i in range(n)) for v in range(2 ** n)]
    return rho[np.ix_(idx, idx)]


@pytest.mark.parametrize("seed", range(150))
def test_same_channel(seed):
    rng = np.random.default_rng(seed)
    qc = program(rng) if seed % 3 else random_circuit(rng, depth=14)
    for window in (None, 1, 2, 3):
        for reuse in (False, True):
            new, where, _ = replace_feedforward(qc, window, reuse)
            if new.num_qubits <= 6:
                assert_same_channel(qc, new, where, rng)


def several(rng, n=3, m=3, depth=12):
    """A random dynamic circuit whose conditionals act on one to n qubits, some with an else part or a CX inside."""
    qc = QuantumCircuit(n, m)
    c, last = qc.clbits, {}
    for _ in range(depth):
        k, q, b = rng.random(), int(rng.integers(n)), int(rng.integers(m))
        if k < 0.25:
            qc.u(*rng.uniform(0, 3, 3), q)
        elif k < 0.4:
            qc.cx(q, (q + 1) % n)
        elif k < 0.65 or not last:
            qc.measure(q, b)
            last[b] = q
        else:
            b = int(rng.choice(list(last)))
            cond = [(c[b], 1), (c[b], 0), expr.bit_xor(c[b], c[(b + 1) % m])][int(rng.integers(3))]
            body = QuantumCircuit(n)
            for t in rng.permutation(n)[:int(rng.integers(1, n + 1))]:
                for g in rng.choice(["x", "y", "z", "s", "h"], size=int(rng.integers(1, 3)), p=[.3, .2, .3, .15, .05]):
                    getattr(body, str(g))(int(t))
            other = None
            if rng.random() < 0.1:
                body.cx(0, 1)
            elif rng.random() < 0.1:
                other = True
            with qc.if_test(cond) as otherwise:
                for inst in body.data:
                    qc.append(inst.operation, [body.find_bit(x).index for x in inst.qubits])
            if other is not None:
                with otherwise:
                    qc.x(0)
    return qc


@pytest.mark.parametrize("seed", range(80))
def test_conditionals_on_several_qubits(seed):
    rng = np.random.default_rng(seed)
    qc = several(rng)
    assert_same_channel(qc, one_qubit_conditionals(qc), [0, 1, 2], rng)
    for window, reuse in ((None, False), (None, True), (2, False)):
        new, where, _ = replace_feedforward(qc, window, reuse)
        if new.num_qubits <= 6:
            assert_same_channel(qc, new, where, rng)


def test_a_conditional_on_two_qubits_becomes_gates():
    qc = QuantumCircuit(3, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.z(1)
        qc.x(2)
    new, where, replaced = replace_feedforward(qc)
    assert replaced == 2 and where == [0, 1, 2] and "if_else" not in new.count_ops()
    for inst in one_qubit_conditionals(qc).data[-2:]:                 # each still spans the bit it reads
        assert list(inst.clbits) == [qc.clbits[0]] and len(inst.qubits) == 1
    other = QuantumCircuit(3, 1)                                      # a CX inside, or an else part: left alone
    other.measure(0, 0)
    with other.if_test((other.clbits[0], 1)):
        other.cx(1, 2)
    with other.if_test((other.clbits[0], 1)) as otherwise:
        other.x([1, 2])
    with otherwise:
        other.z(1)
    assert one_qubit_conditionals(other) == other and replace_feedforward(other)[2] == 0


def test_the_random_programs_exercise_the_replacement():
    assert sum(replace_feedforward(several(np.random.default_rng(s)))[2] > 0 for s in range(80)) > 30
    counts = [replace_feedforward(program(np.random.default_rng(s)))[2] for s in range(150) if s % 3]
    assert sum(c > 0 for c in counts) > 50


def test_the_check_notices_a_wrong_replacement():
    qc = QuantumCircuit(2, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    wrong = QuantumCircuit(2, 1)
    wrong.cx(1, 0)
    wrong.measure(0, 0)
    with pytest.raises(AssertionError):
        assert_same_channel(qc, wrong, [0, 1], np.random.default_rng(0))


def measured_qft(n):
    qc = QuantumCircuit(n, n)
    for q in reversed(range(n)):
        qc.h(q)
        qc.measure(q, q)
        for t in range(q):
            with qc.if_test((qc.clbits[q], 1)):
                qc.rz(np.pi / 2 ** (q - t), t)
    return qc


def test_measured_qft():
    qc = measured_qft(4)
    new, where, replaced = replace_feedforward(qc)
    assert replaced == 6 and where == [0, 1, 2, 3] and new.num_qubits == 4
    assert "if_else" not in new.count_ops() and new.count_ops()["cx"] == 12
    assert replace_feedforward(qc, 2)[0].count_ops()["if_else"] == 4       # two groups of two
    assert [n for n, _ in gate_versions(qc, 4)] == ["gates all", "gates 2"]


def test_a_reset_qubit_goes_on_elsewhere_and_width_is_limited():
    qc = QuantumCircuit(1, 2)
    qc.h(0)
    qc.measure(0, 0)
    qc.reset(0)
    qc.h(0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.z(0)
    qc.h(0)
    qc.measure(0, 1)
    new, where, _ = replace_feedforward(qc)
    assert new.num_qubits == 2 and where == [1] and "if_else" not in new.count_ops()
    assert gate_versions(qc, 1) == []


def test_parity():
    qc = QuantumCircuit(1, 3)
    a, b, c = map(expr.lift, qc.clbits)
    for cond in (a, expr.logic_not(a), expr.bit_xor(a, expr.bit_xor(b, c)), expr.equal(expr.bit_xor(a, b), True),
                 expr.not_equal(a, expr.equal(b, c)), expr.equal(a, b), (qc.clbits[1], 0)):
        from superopt.deferred import _value
        bits, value = parity(qc, cond)
        for v in range(8):
            val = {i: v >> i & 1 for i in range(3)}
            assert bool(_value(qc, cond, val)) == (sum(val[i] for i in bits) % 2 == value)
    assert parity(qc, expr.bit_and(a, b)) is None


def reused_qubit(rounds):
    """Iterative phase estimation: one qubit measured `rounds` times, with a rotation on every earlier bit."""
    qc = QuantumCircuit(2, rounds)
    qc.h(1)
    qc.t(1)
    for k in range(rounds):
        qc.h(0)
        qc.cx(1, 0)
        qc.rz(0.4 * (k + 1), 0)
        qc.cx(1, 0)
        for b in range(k):
            with qc.if_test((qc.clbits[b], 1)):
                qc.rz(-np.pi / 2 ** (k - b), 0)
        qc.h(0)
        qc.measure(0, k)
        with qc.if_test((qc.clbits[k], 1)):
            qc.x(0)
    return qc


@pytest.mark.parametrize("case", ["qft", "reused"])
def test_joint_search_with_gates(table, alternatives, case):  # noqa: F811
    target = small_target()
    _, ps = kingston_couplings(target)
    qc = QuantumCircuit(4, 4)
    if case == "qft":
        for q in range(4):
            qc.h(q)
            qc.t(q)
        qc.cx(0, 1)
        qc.h(1)
        qc.compose(measured_qft(4), inplace=True)
    else:
        qc = reused_qubit(3)
    measure = lambda c: (c, routed_time(circuit_to_dag(c), ps))      # noqa: E731
    kw = dict(measure=measure, tries=10)
    _, without, plain = search_mappings(qc, target, 0, table, alternatives, **kw)
    out, end, report = search_mappings(qc, target, 0, table, alternatives, gates=4, **kw)
    assert end < without
    n = len(plain["candidates"])                                     # the other candidates are unchanged
    old = [c for c in report["candidates"] if not c["version"].startswith("gates")]
    assert [(c["version"], c["mapping"], c["time"]) for c in old] == [(c["version"], c["mapping"], c["time"]) for c in plain["candidates"]] and n
    probabilities = []
    for c in (qc, out):
        zero = np.zeros((2 ** c.num_qubits,) * 2)
        zero[0, 0] = 1
        probabilities.append({b: np.trace(x).real for b, x in channel(c, zero).items()})
    a, b = probabilities
    assert all(abs(a.get(k, 0) - b.get(k, 0)) < 1e-9 for k in set(a) | set(b))


def test_closed_conditionals_give_a_legal_mapping_with_the_same_operations():
    target = small_target()
    _, ps = kingston_couplings(target)
    qc = reused_qubit(4)
    form = dict(gate_versions(qc, 7))["gates 2"]
    rank = RankMappings(target, ps, 0, 5, 2, close=True)
    _up_to_layout(target, 0, rank, form)
    for m in rank.found:
        ops = m.dag.count_ops(recurse=False)
        assert "conditional" not in ops and ops["if_else"] == form.count_ops()["if_else"]
        assert m.time == routed_time(m.dag, ps)
