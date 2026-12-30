"""Reading a visitor's circuit, compiling it, and the answer the page shows. Runs in the worker process (server.py), which can be stopped at any time."""
import re

from qiskit import QuantumCircuit, qasm2, qasm3
from qiskit.circuit import Gate

import superopt
from superopt.kingston import TARGET

from schedule import bars, drawing

MAX_TEXT, MAX_QUBITS, MAX_OPERATIONS = 20_000, 10, 150
KNOWN = {"measure", "reset", "barrier"}


class Refused(Exception):
    """The visitor can do something about it; the message is shown as it is."""


def read(text):
    """The QuantumCircuit of an OpenQASM 2 or 3 program that is small enough for the demo."""
    if len(text) > MAX_TEXT:
        raise Refused(f"The program is too long for this demo ({MAX_TEXT:,} characters at most).")
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S).strip()
    version = re.match(r"OPENQASM\s+(\d)(\.\d+)?\s*;", code)
    if not version or version[1] not in "23":
        raise Refused("The program must start with OPENQASM 2.0; or OPENQASM 3.0;")
    if any(int(n) > 1000 for n in re.findall(r"\[\s*(\d+)\s*\]", code)):
        raise Refused(f"This demo takes at most {MAX_QUBITS} qubits.")
    try:
        # include_path=(): a visitor's program must not read files of the server
        circuit = (qasm2.loads(text, include_path=(), custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS) if version[1] == "2" else qasm3.loads(text))
    except Exception as error:                       # the two parsers raise many kinds, also for plain typing mistakes
        reason = str(getattr(error, "message", "") or error).strip().strip("'\"").splitlines()
        raise Refused(f"This is not a program that Qiskit can read: {reason[0][:300] if reason else type(error).__name__}") from error
    return small(circuit)


def small(circuit):
    if circuit.num_qubits > MAX_QUBITS:
        raise Refused(f"This circuit has {circuit.num_qubits} qubits. This demo takes at most {MAX_QUBITS}; the Python package takes more.")
    if circuit.parameters:
        raise Refused("Give every parameter of the circuit a value first.")
    count = 0
    for inst in circuit.data:
        inner = [inst.operation]
        if inst.operation.name == "if_else":
            inner = [i.operation for block in inst.operation.blocks if block for i in block.data]
            if not all(isinstance(op, Gate) or op.name == "barrier" for op in inner):
                raise Refused("Inside an if, this demo takes gates only: no measurement, reset or second if.")
        elif not isinstance(inst.operation, Gate) and inst.operation.name not in KNOWN:
            raise Refused(f"This demo does not take the instruction “{inst.operation.name}”.")
        count += len(inner)
    if count > MAX_OPERATIONS:
        raise Refused(f"This circuit has {count} operations. This demo takes at most {MAX_OPERATIONS}; the Python package takes more.")
    if not count:
        raise Refused("The circuit is empty.")
    return circuit


def answer(text):
    """Everything the page shows for a program, as plain numbers, lists and strings."""
    circuit = read(text)
    if "measure" in circuit.count_ops() or "if_else" in circuit.count_ops():
        program = circuit
    else:
        program = circuit.copy()                     # without one there is no answer, and nothing ends the run
        program.measure_all()
    result = superopt.optimize(program)
    checked = result.check()
    ours, qiskit = result.two_qubit_gates
    out = {
        "program": drawing(program),
        "measured": program is not circuit,          # the measurements at the end were added
        "checked": checked,
        "seconds": round(result.report["seconds"], 2),
        "before": {"time": result.qiskit_time * 1e6, "two": qiskit, "rows": bars(result.qiskit_circuit, TARGET, result.qiskit_time)},
        "after": {"time": result.time * 1e6, "two": ours, "rows": bars(result.circuit, TARGET, result.time)},
        "conditional": "if_else" in program.count_ops(),
        "kept": "if_else" in result.circuit.count_ops(),
        "version": superopt.__version__,
    }
    if checked is not False:                         # a circuit that failed the check is not handed out
        out["qasm"] = qasm3.dumps(result.circuit)
    return out


def warm():
    """The rules in memory and the router compiled, so that the first visitor does not wait for it."""
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    superopt.optimize(circuit, effort=0.1)
