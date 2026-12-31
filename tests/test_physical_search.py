"""The search after routing (superopt/physical_search.py): every output is proved, is the same
channel as its input, keeps every two-qubit gate on a coupler, and the whole level-3 pipeline
with it gives the same output distribution as without it."""
import random

import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import IfElseOp, Measure, Parameter, Reset
from qiskit.circuit.library import CZGate, IGate, RZGate, SXGate, XGate
from qiskit.quantum_info import Operator, random_density_matrix
from qiskit.transpiler import InstructionProperties, Layout, PassManager, Target
from qiskit.transpiler.basepasses import AnalysisPass

from superopt.certify import Checker
from superopt.physical_search import PhysicalSearchPass, drop_initial_resets, kingston_couplings, with_physical_search
from superopt.reverify import check_windows
from superopt.search_rewrite import _PAIR_PS, SearchRewriter, plan
from superopt.rewrite_pass import _item_from_op
from test_deferred import channel
from test_search_rewrite import alternatives, circuit, ops_of, random_ops, table  # noqa: F401 (fixtures)

# a small heavy-hex-like device: a path 0-1-2-3-4 with a branch 2-5-6; one slow coupler
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)]
SLOW = (3, 4)


def small_target():
    n = 7
    t = Target(num_qubits=n)
    one = lambda d: {(q,): InstructionProperties(duration=d, error=1e-4) for q in range(n)}  # noqa: E731
    t.add_instruction(SXGate(), one(32e-9))
    t.add_instruction(XGate(), one(32e-9))
    t.add_instruction(IGate(), one(32e-9))
    t.add_instruction(RZGate(Parameter("t")), one(0.0))
    t.add_instruction(Measure(), one(2280e-9))
    t.add_instruction(Reset(), one(2312e-9))
    cz = {}
    for a, b in EDGES:
        d = 108e-9 if (a, b) == SLOW else 68e-9
        cz[(a, b)] = cz[(b, a)] = InstructionProperties(duration=d, error=1e-3)
    t.add_instruction(CZGate(), cz)
    t.add_instruction(IfElseOp, name="if_else")
    return t


def physical_ops(rng, length, n=5, m=2):
    """Random operations on the path 0-1-2-3-4: two-qubit gates only on its couplers, some swaps."""
    ops = []
    for op in random_ops(rng, n, m, length):
        if op[0] == "cx":
            a = rng.randrange(n - 1)
            op = ("cx", a, a + 1) if rng.random() < 0.5 else ("cx", a + 1, a)
        ops.append(op)
        if rng.random() < 0.12:
            a = rng.randrange(n - 1)
            ops.append(("swap", a, a + 1))
    return ops


def physical_circuit(ops, n=5, m=2):
    qc = QuantumCircuit(n, m)
    for op in ops:
        if op[0] == "swap":
            qc.swap(op[1], op[2])
        else:
            from superopt.rewrite_pass import _append
            _append(qc, op)
    return qc


def same(a_circ, b_circ, rho):
    a, b = channel(a_circ, rho), channel(b_circ, rho)
    return all(np.allclose(a.get(k, 0), b.get(k, 0), atol=1e-9) for k in set(a) | set(b))


def run_pass(qc, table, **kw):
    couplings = [e for e in EDGES if max(e) < qc.num_qubits]
    sp = PhysicalSearchPass(table, couplings, **kw)
    out = PassManager([sp]).run(qc.copy())
    return out, sp


@pytest.mark.parametrize("seed", range(8))
def test_output_is_proved_the_same_channel_and_on_the_couplers(table, alternatives, seed):
    rng = random.Random(1300 + seed)
    qc = physical_circuit(physical_ops(rng, 26))
    opts = {"window": 4, "beam": 2, "alternatives": alternatives}
    out, sp = run_pass(qc, table, search_options=opts, prepend_resets=False)
    for inst in out.data:
        if len(inst.qubits) == 2:
            pair = tuple(sorted(out.find_bit(q).index for q in inst.qubits))
            assert pair in EDGES
    assert check_windows(sp.property_set["physical_search_log"])
    assert Checker().check(sp.property_set["physical_search_certificate"])
    assert same(qc, out, random_density_matrix(2 ** 5, seed=seed).data)


def test_swap_with_an_ancilla_in_zero_needs_two_cx(table):
    """Qubit 1 holds no qubit of the input circuit (an ancilla, |0> on the device): the routing
    swap that moves qubit 0's state there is 2 CX, not 3. The output equals the input whenever
    the ancilla starts in |0>, for every state of the other qubits."""
    qc = QuantumCircuit(3, 1)
    qc.h(0)
    qc.t(0)
    qc.swap(0, 1)
    qc.cx(1, 2)
    qc.measure(1, 0)

    class SetLayout(AnalysisPass):
        def run(self, dag):
            v = QuantumRegister(2, "q")
            a = QuantumRegister(1, "ancilla")
            lay = Layout({v[0]: 0, a[0]: 1, v[1]: 2})
            lay.add_register(v)
            lay.add_register(a)
            self.property_set["layout"] = lay

    sp = PhysicalSearchPass(table, [(0, 1), (1, 2)], prepend_resets="ancillas")
    out = PassManager([SetLayout(), sp]).run(qc.copy())
    n_cx = sum(1 for i in out.data if i.operation.name == "cx")
    assert n_cx == 3                                   # 2 for the move, 1 for cx 1 2
    assert not any(i.operation.name == "reset" for i in out.data)   # the explicit reset is gone again
    assert Checker().check(sp.property_set["physical_search_certificate"])
    rng = np.random.default_rng(3)
    for _ in range(3):
        data = random_density_matrix(2, seed=int(rng.integers(1 << 30))).data      # qubit 0
        other = random_density_matrix(2, seed=int(rng.integers(1 << 30))).data     # qubit 2
        zero = np.array([[1, 0], [0, 0]], dtype=complex)                           # qubit 1 (ancilla)
        rho = np.kron(other, np.kron(zero, data))
        assert same(qc, out, rho)


def test_without_ancilla_resets_the_swap_stays_three_cx(table):
    qc = QuantumCircuit(3, 1)
    qc.h(0)
    qc.t(0)
    qc.swap(0, 1)
    qc.cx(1, 2)
    qc.measure(1, 0)
    out, sp = run_pass(qc, table, prepend_resets=False)
    assert sum(1 for i in out.data if i.operation.name == "cx") == 4
    assert same(qc, out, random_density_matrix(8, seed=5).data)


def test_drop_initial_resets_keeps_later_ones():
    qc = QuantumCircuit(2, 1)
    qc.reset(0)
    qc.h(1)
    qc.reset(1)
    qc.measure(1, 0)
    qc.reset(0)
    out = drop_initial_resets(qc)
    names = [(i.operation.name, out.find_bit(i.qubits[0]).index) for i in out.data]
    assert names == [("h", 1), ("reset", 1), ("measure", 1)]


def test_couplers_and_their_durations_come_from_the_target():
    pairs, ps = kingston_couplings(small_target())
    assert pairs == sorted(EDGES)
    assert ps[SLOW] == 108000 + 2 * 32000
    assert ps[(0, 1)] == 68000 + 2 * 32000


def test_pair_durations_reach_the_schedule_and_are_restored(table):
    """Inside the search a cx on the slow coupler is scheduled with its own duration; afterwards
    the module's plans are the median ones again."""
    seen = {}

    class Spy(SearchRewriter):
        def _search_passes(self, items, allow_discard, W):
            seen["slow"] = plan(_item_from_op(("cx", 3, 4)))[2]
            seen["fast"] = plan(_item_from_op(("cx", 0, 1)))[2]

    rw = Spy(table, pair_ps={(3, 4): 172000, (0, 1): 132000})
    rw.rewrite_items([_item_from_op(("h", 0))])
    assert seen == {"slow": 172000, "fast": 132000}
    assert not _PAIR_PS
    assert plan(_item_from_op(("cx", 3, 4)))[2] == plan(_item_from_op(("cx", 0, 1)))[2]


def _distribution(c):
    n = c.num_qubits
    rho = np.zeros((2 ** n, 2 ** n), dtype=complex)
    rho[0, 0] = 1
    return {k: float(np.real(np.trace(v))) for k, v in channel(c, rho).items()}


def _compact(c):
    used = sorted({c.find_bit(q).index for i in c.data for q in i.qubits})
    pos = {p: k for k, p in enumerate(used)}
    out = QuantumCircuit(len(used), c.num_clbits)
    for inst in c.data:
        out.append(inst.operation, [out.qubits[pos[c.find_bit(q).index]] for q in inst.qubits],
                   [out.clbits[c.find_bit(x).index] for x in inst.clbits])
    return out


@pytest.mark.parametrize("seed", range(5))
def test_level3_pipeline_with_the_pass_keeps_the_output_distribution(table, alternatives, seed):
    """Logical circuit -> Qiskit level 3 onto the small device, with and without the pass: the
    same distribution of the classical bits (all qubits start in |0>), and with the pass every
    two-qubit gate is on a coupler."""
    from qiskit import transpile
    rng = random.Random(1700 + seed)
    n, m = 4, 2
    qc = circuit(random_ops(rng, n, m, 22), n, m)
    for q in range(n):                     # end on measurements so the bits carry the state
        qc.measure(q, q % m)
    target = small_target()
    plain = transpile(qc, target=target, optimization_level=3, seed_transpiler=seed)
    pm, sp = with_physical_search(target, seed, table, {"window": 4, "alternatives": alternatives},
                                  prepend_resets="ancillas")
    out = pm.run(qc)
    for inst in out.data:
        if len(inst.qubits) == 2:
            assert tuple(sorted(out.find_bit(q).index for q in inst.qubits)) in EDGES
    a, b = _distribution(_compact(plain)), _distribution(_compact(out))
    for k in set(a) | set(b):
        assert abs(a.get(k, 0) - b.get(k, 0)) < 1e-9


def test_pairs_inside_a_conditional_block():
    """A conditional block over two distant qubits is no two-qubit gate; a gate inside it counts, by its outer qubits."""
    from superopt.physical_search import gate_pairs
    apart, together = QuantumCircuit(2), QuantumCircuit(2)
    apart.x([0, 1])
    together.cz(0, 1)
    qc = QuantumCircuit(7, 1)
    qc.cz(0, 1)
    qc.measure(6, 0)
    qc.if_test((qc.clbits[0], 1), apart, [0, 4], [])
    assert set(gate_pairs(qc)) == {frozenset((0, 1))}
    qc.if_test((qc.clbits[0], 1), together, [5, 2], [])
    assert set(gate_pairs(qc)) == {frozenset((0, 1)), frozenset((2, 5))}


@pytest.mark.parametrize("seed", range(30))
def test_a_conditional_block_is_rewritten_on_its_own_couplers(table, alternatives, seed):
    """The block's qubits 0, 1, 2 are the device's 2, 5, 3: in the block 0-1 and 0-2 are couplers and 1-2 is not, but the device's own qubits 1 and 2 are coupled."""
    rng, wires = random.Random(seed), [2, 5, 3]
    body = QuantumCircuit(3)
    for _ in range(14):
        a, b = rng.choice([(0, 1), (1, 0), (0, 2), (2, 0)])
        body.cx(a, b) if rng.random() < 0.7 else body.h(a)
    qc = QuantumCircuit(7, 1)
    qc.h(6)
    qc.measure(6, 0)
    qc.if_test((qc.clbits[0], 1), body, wires, [])
    pairs, ps = kingston_couplings(small_target())
    sp = PhysicalSearchPass(table, pairs, ps, dict(alternatives=alternatives, alt_strict=False), False)
    out = PassManager([sp]).run(qc)                  # it raises if a gate is off the couplers
    new = next(i for i in out.data if i.operation.name == "if_else")
    assert [out.find_bit(q).index for q in new.qubits] == wires
    assert Operator(body).equiv(Operator(new.operation.blocks[0]))
    assert new.operation.blocks[0].count_ops().get("cx", 0) <= body.count_ops().get("cx", 0)


def test_the_block_sees_its_couplers_and_their_durations(table):
    seen = []

    class Look(SearchRewriter):
        def rewrite_items(self, items, allow_discard=True):
            seen.append((sorted(tuple(sorted(p)) for p in self.keep_couplings), dict(self.pair_ps)))
            return items
    body = QuantumCircuit(3)
    body.cx(0, 1)
    apart = QuantumCircuit(2)
    apart.x([0, 1])
    qc = QuantumCircuit(7, 1)
    qc.if_test((qc.clbits[0], 1), body, [4, 3, 2], [])
    qc.if_test((qc.clbits[0], 1), apart, [0, 4], [])
    pairs, ps = kingston_couplings(small_target())
    look = Look(table, keep_couplings=pairs, pair_ps=ps)
    look.rewrite_circuit(qc)
    inside, none, whole = seen
    assert inside[0] == [(0, 1), (1, 2)] and {tuple(sorted(k)): v for k, v in inside[1].items()} == {(0, 1): ps[(3, 4)], (1, 2): ps[(2, 3)]}
    assert none == ([], {}) and whole == (sorted(pairs), ps)
