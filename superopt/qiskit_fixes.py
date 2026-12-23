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
"""
from qiskit.circuit import Clbit, ClassicalRegister, IfElseOp, QuantumCircuit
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


def _widen(block, k):
    nb = block.copy_empty_like()
    nb.add_bits([Clbit() for _ in range(k)])
    for inst in block.data:
        nb.append(inst)
    return nb


def attach_condition_bits(circ):
    """Copy of circ in which every top-level if_else lists the bits its condition reads."""
    out = circ.copy_empty_like()
    for inst in circ.data:
        op = inst.operation
        if op.name == "if_else":
            missing = [b for b in dict.fromkeys(condition_clbits(op)) if b not in set(inst.clbits)]
            if missing:
                blocks = [None if b is None else _widen(b, len(missing)) for b in op.blocks]
                new = IfElseOp(op.condition, blocks[0], blocks[1] if len(blocks) > 1 else None, op.label)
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
