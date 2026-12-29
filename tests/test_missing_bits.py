"""Instructions that do not list the bits they use: a `store` never does, a conditional or switch need not (Qiskit issue #17820). The rule pass, the
mappers and the certificate checker have to find the bits in the instruction itself."""
import os
import random

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import IfElseOp, SwitchCaseOp
from qiskit.circuit.classical import expr
from qiskit.circuit.library import XGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator, Statevector

from superopt import native, rewrite_pass
from superopt.certify import CertificateError, Checker, check_circuits
from superopt.mapper import MapperError, mappings
from superopt.mapping_search import circuit_versions, routed_time, search_mappings
from superopt.packed_table import PackedTable
from superopt.physical_search import check_proof, kingston_couplings
from superopt.qiskit_fixes import attach_condition_bits, instruction_bits
from test_physical_search import small_target

TABLE = os.path.join(os.path.dirname(__file__), "..", "experiments", "v2", "rules", "clifford_t_4q", "ecc_kingston5_rules.json.gz")
KINDS = ("listed", "if", "if expression", "register", "in a block", "switch", "not", "xor", "copy")


@pytest.fixture(scope="module")
def table():
    return PackedTable.from_file(TABLE, 4)


def program(kind):
    """Bit 0 is measured, used and then measured again; without the use, the first measurement and the reset are one reset."""
    qc = QuantumCircuit(4, 3)
    body = QuantumCircuit(2)
    body.cz(0, 1)
    c, reg = qc.clbits, qc.cregs[0]
    if kind == "in a block":
        inner = QuantumCircuit(qc.qubits, qc.clbits)
        inner.measure(2, 0)
        inner.reset(2)
        inner.append(IfElseOp((c[0], 1), body), [0, 1])
        inner.measure(3, 0)
        qc.h(range(4))
        qc.append(IfElseOp((c[2], 0), inner), range(4), range(3))
        qc.h(1)
        qc.measure(1, 1)
        return qc
    qc.h(range(4))
    qc.measure(2, 0)
    qc.reset(2)
    if kind == "listed":
        with qc.if_test((c[0], 1)):
            qc.cz(0, 1)
    elif kind == "if":
        qc.append(IfElseOp((c[0], 1), body), [0, 1])
    elif kind == "if expression":
        qc.append(IfElseOp(expr.logic_not(c[0]), body), [0, 1])
    elif kind == "register":
        qc.append(IfElseOp((reg, 1), body), [0, 1])
    elif kind == "switch":
        qc.append(SwitchCaseOp(c[0], [(1, body)]), [0, 1])
    else:
        qc.store(c[2], {"not": expr.logic_not(c[0]), "xor": expr.bit_xor(c[0], c[1]), "copy": c[0]}[kind])
    qc.measure(3, 0)
    qc.h(1)
    qc.measure(1, 1)
    return qc


def _gates(block):
    """The block without the bits that it carries along"""
    out = QuantumCircuit(block.num_qubits)
    for inst in block.data:
        out.append(inst.operation, [block.find_bit(q).index for q in inst.qubits])
    return out


def outcomes(circuit):
    """{values of the bits: probability} from |0...0>, with measurements, resets and conditionals on one bit in the middle"""
    done, branches = {}, [(1.0, (0,) * circuit.num_clbits, Statevector.from_int(0, 2 ** circuit.num_qubits))]
    for inst in circuit.data:
        op, qs, new = inst.operation, [circuit.find_bit(q).index for q in inst.qubits], []
        for p, bits, state in branches:
            if op.name in ("measure", "reset"):
                for v, weight in enumerate(state.probabilities([qs[0]])):
                    if weight > 1e-12:
                        kept = np.where((np.arange(len(state.data)) >> qs[0] & 1) == v, state.data, 0) / weight ** 0.5
                        if op.name == "reset" and v:
                            kept = Statevector(kept).evolve(XGate(), [qs[0]]).data
                        at = circuit.find_bit(inst.clbits[0]).index if op.name == "measure" else None
                        new.append((p * weight, tuple(v if k == at else b for k, b in enumerate(bits)), Statevector(kept)))
            elif op.name == "if_else":
                on = bits[circuit.find_bit(op.condition[0]).index] == op.condition[1]
                new.append((p, bits, state.evolve(Operator(_gates(op.blocks[0])), qs) if on else state))
            else:
                new.append((p, bits, state if op.name in ("barrier", "delay") else state.evolve(op, qs)))
        branches = new
    for p, bits, _ in branches:
        done[bits] = done.get(bits, 0) + p
    return done


def first_measured(circuit):
    """Whether bit 0 is measured before it is used, in the circuit or in the block that does it."""
    for inst in circuit.data:
        if inst.operation.name == "measure" and circuit.find_bit(inst.clbits[0]).index == 0:
            return True
        blocks = [b for b in getattr(inst.operation, "blocks", ()) if any(i.operation.name == "measure" for i in b.data)]
        if blocks:
            return first_measured(blocks[0])
        if circuit.clbits[0] in instruction_bits(inst.operation, inst.clbits):
            return False
    return False


@pytest.mark.parametrize("kind", KINDS)
def test_the_measurement_stays_before_what_reads_it(table, kind):
    for name, out in circuit_versions(program(kind), table):             # each is proved, the circuits included
        assert first_measured(out), name


@pytest.mark.parametrize("kind", [k for k in KINDS if k not in ("listed", "copy")])
def test_the_checker_does_not_take_the_rewriters_word(table, kind, monkeypatch):
    """With the old way to find the bits the record replays, and only the comparison with the circuits refuses it."""
    monkeypatch.setattr(rewrite_pass, "instruction_bits", lambda op, clbits: list(clbits))
    proofs = {}
    circuit_versions(program(kind), table, proofs=proofs)
    name, log, cert, circuits = proofs["greedy"]
    assert Checker().check(cert)
    with pytest.raises(CertificateError):
        check_proof(name, log, cert, circuits)


def test_the_checker_compares_the_circuits(table):
    proofs = {}
    circuit_versions(program("xor"), table, angles=True, proofs=proofs)
    _, _, cert, (source, output, values) = proofs["greedy"]
    assert check_circuits(cert, source, output, values)
    changed = output.copy_empty_like()                                   # another classical function in the output
    for inst in output.data:
        if inst.operation.name == "store":
            changed.store(changed.clbits[2], expr.bit_and(changed.clbits[0], changed.clbits[1]))
        else:
            changed.append(inst)
    shorter = output.copy_empty_like()
    for inst in output.data[:-1]:
        shorter.append(inst)
    for bad in (changed, shorter, source):
        with pytest.raises(CertificateError):
            check_circuits(cert, source, bad, values)


@pytest.mark.skipif(native.library() is None, reason="no C++ compiler")
@pytest.mark.parametrize("kind", ("copy", "not", "if", "switch"))
def test_our_mapper_keeps_the_order_of_the_bits(kind):
    pairs, ps = kingston_couplings(small_target())
    qc = QuantumCircuit(4, 3)
    qc.h(0)
    for a, b in ((0, 1), (1, 2), (0, 2), (2, 3), (0, 3)):
        qc.cx(a, b)
    qc.compose(program(kind), inplace=True)
    dag = circuit_to_dag(qc)
    couplers = {tuple(sorted(p)) for p in pairs}
    for routing in mappings(dag, 7, ps, 1, 10, 4):
        routing.check(couplers)
        assert first_measured(dag_to_circuit(routing.build()[0]))
        at = next(i for i, x in enumerate(routing.steps) if not isinstance(x, tuple) and routing.nodes[x].op.name in ("store", "if_else", "switch_case"))
        routing.steps.insert(0, routing.steps.pop(at))                   # the use before the measurement
        with pytest.raises(MapperError):
            routing.check(couplers)


@pytest.mark.parametrize("seed", range(6))
def test_whole_compiler_with_unlisted_bits(table, seed):
    rng, qc = random.Random(seed), QuantumCircuit(4, 3)
    for _ in range(14):
        k, (a, b) = rng.random(), rng.sample(range(4), 2)
        if k < 0.35:
            getattr(qc, rng.choice("hstx"))(a)
        elif k < 0.6:
            qc.cx(a, b)
        elif k < 0.75:
            qc.measure(a, rng.randrange(3))
        else:
            body = QuantumCircuit(2)
            getattr(body, rng.choice(("cz", "cx")))(0, 1)
            qc.append(IfElseOp((qc.clbits[rng.randrange(3)], 1), body), [a, b])
    qc.measure(0, 0)
    want, ps = outcomes(qc), kingston_couplings(small_target())[1]
    for mapper in ("own", "qiskit"):
        out = search_mappings(qc, small_target(), seed, table, tries=5, finish=1, mapper=mapper, fast=True, measure=lambda c: (c, routed_time(circuit_to_dag(c), ps)))[0]
        got = outcomes(out)
        assert all(abs(want.get(k, 0) - got.get(k, 0)) < 1e-9 for k in {*want, *got})


@pytest.mark.parametrize("kind", ("if", "register", "if expression"))
@pytest.mark.parametrize("mapper", ("own", "qiskit"))
def test_mapping_search_keeps_the_order_of_unlisted_bits(table, kind, mapper):
    ps, qc = kingston_couplings(small_target())[1], QuantumCircuit(4, 3)
    qc.h(0)
    for a, b in ((0, 1), (1, 2), (0, 2), (2, 3), (0, 3)):
        qc.cx(a, b)
    qc.compose(program(kind), inplace=True)
    for seed in range(3):
        seen = []

        def measure(c):
            seen.append(c)
            return c, routed_time(circuit_to_dag(c), ps)

        search_mappings(qc, small_target(), seed, table, tries=5, finish=2, mapper=mapper, fast=True, measure=measure)
        assert len(seen) > 1 and all(first_measured(c) for c in seen)


@pytest.mark.parametrize("kind", ("if", "register", "if expression", "switch"))
def test_attached_bits(kind):
    before = program(kind)
    after = attach_condition_bits(before)
    a, b = (next(i for i in c.data if i.operation.name in ("if_else", "switch_case")) for c in (before, after))
    assert not a.clbits and set(b.clbits) == set(instruction_bits(a.operation, ()))
    assert getattr(a.operation, "condition", None) == getattr(b.operation, "condition", None) and getattr(a.operation, "target", None) == getattr(b.operation, "target", None)
    assert attach_condition_bits(after) == after
