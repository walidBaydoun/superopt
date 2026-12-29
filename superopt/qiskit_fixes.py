"""Work-around for a Qiskit 2.6.2 bug in ResetAfterMeasureSimplification.

The pass turns `measure q -> c; reset q` into `measure q -> c; if (c == 1) x q`, but it adds the
new if-instruction to the DAG without its classical argument (`apply_operation_back(new_x,
node.qargs)`, no `node.cargs`). The condition still reads c and Qiskit's DAG still adds the
condition's wire, so the program is right, but the instruction does not list c among its bits
(its clbits are empty). Anything that takes classical dependencies from the instruction's bits,
such as our duration model, does not wait for the result plus the feed-forward latency.

Reported upstream as Qiskit issue #17820.

`ResetAfterMeasureSimplificationFixed` runs Qiskit's pass and then attaches every bit an
if-condition reads to the if-instruction. `condition_clbits` lists those bits for any if.

Other instructions leave out bits too: a `store` never lists the bits that it reads and writes, and a switch or
if appended by hand need not list them. `instruction_bits` finds them all from the instruction itself; every
module that orders instructions by their bits has to use it, not `inst.clbits`.
"""
from qiskit.circuit import Clbit, ClassicalRegister, IfElseOp, QuantumCircuit, SwitchCaseOp
from qiskit.circuit.classical import expr
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler import PassManager
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.passes import ResetAfterMeasureSimplification


def condition_clbits(op):
    """Clbits an if_else condition reads (tuple or classical expression)."""
    cond = getattr(op, "condition", None)
    if cond is None:
        return []
    if isinstance(cond, tuple):
        target = cond[0]
        return list(target) if isinstance(target, ClassicalRegister) else [target]
    bits = []
    for v in expr.iter_vars(cond):
        if isinstance(v.var, Clbit):
            bits.append(v.var)
        elif isinstance(v.var, ClassicalRegister):
            bits.extend(v.var)
    return bits


def instruction_bits(op, clbits):
    """All classical bits (and run-time variables) that an operation on `clbits` reads or writes, in its condition, its
    switch target, a store's two sides and its blocks, whether it lists them or not."""
    found = list(clbits)
    for part in (getattr(op, "condition", None), getattr(op, "target", None), getattr(op, "lvalue", None), getattr(op, "rvalue", None)):
        if isinstance(part, tuple):                                  # (bit or register, value)
            part = part[0]
        if isinstance(part, expr.Expr):
            for v in expr.iter_vars(part):
                found += list(v.var) if isinstance(v.var, ClassicalRegister) else [v if v.standalone else v.var]
        elif isinstance(part, ClassicalRegister):
            found += list(part)
        elif isinstance(part, Clbit):
            found.append(part)
    for block in getattr(op, "blocks", None) or ():
        if block is not None:
            outer = dict(zip(block.clbits, clbits))
            for inst in block.data:
                found += [outer.get(b, b) for b in instruction_bits(inst.operation, inst.clbits)]
            own = set(block.iter_declared_vars())
            found = [b for b in found if b not in own]
    return list(dict.fromkeys(found))


def bit_index(circuit, bit):
    """The place of a bit; run-time variables come after the bits."""
    if isinstance(bit, Clbit):
        return circuit.find_bit(bit).index
    return circuit.num_clbits + list(circuit.iter_vars()).index(bit)


def _widen(block, k):
    nb = block.copy_empty_like()
    nb.add_bits([Clbit() for _ in range(k)])
    for inst in block.data:
        nb.append(inst)
    return nb


def _does_nothing(inst):
    """A conditional on no qubit that writes no bit. Its blocks are empty or hold a global phase, which nothing can show, because the condition is a classical value."""
    return inst.operation.name in ("if_else", "switch_case") and not inst.qubits and all(
        i.operation.name in ("barrier", "global_phase") for b in inst.operation.blocks if b is not None for i in b.data)


def attach_condition_bits(circ):
    """Copy of circ in which every top-level if_else and switch lists the bits it uses, without those that do nothing."""
    out = circ.copy_empty_like()
    for inst in circ.data:
        op = inst.operation
        if _does_nothing(inst):
            continue
        if op.name in ("if_else", "switch_case"):
            missing = [b for b in instruction_bits(op, inst.clbits) if isinstance(b, Clbit) and b not in set(inst.clbits)]
            if missing:
                blocks = [None if b is None else _widen(b, len(missing)) for b in op.blocks]
                if op.name == "if_else":
                    new = IfElseOp(op.condition, blocks[0], blocks[1] if len(blocks) > 1 else None, op.label)
                else:
                    new = SwitchCaseOp(op.target, [(values, b) for (values, _), b in zip(op.cases_specifier(), blocks)], label=op.label)
                out.append(new, inst.qubits, list(inst.clbits) + missing)
                continue
        out.append(inst)
    return out


class AttachConditionBits(TransformationPass):
    def run(self, dag):
        if not dag.op_nodes(IfElseOp):
            return dag                                   # nothing to attach
        return circuit_to_dag(attach_condition_bits(dag_to_circuit(dag)))


class ResetAfterMeasureSimplificationFixed(TransformationPass):
    """Qiskit's ResetAfterMeasureSimplification with the missing classical argument attached."""

    def run(self, dag):
        dag = ResetAfterMeasureSimplification().run(dag)
        if not dag.op_nodes(IfElseOp):
            return dag
        return circuit_to_dag(attach_condition_bits(dag_to_circuit(dag)))


def reset_after_measure_simplification(circ):
    return PassManager([ResetAfterMeasureSimplificationFixed()]).run(circ)
