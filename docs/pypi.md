# superopt

Compiles Qiskit circuits so that they finish sooner on the quantum chip, including circuits that measure a qubit midway and act on the result.
It uses rewrite rules that were found by listing all 15 million circuits of up to four operations on four qubits, and each rule is proved exactly.

On 615 benchmark circuits its results are **42.8% shorter on average** than those of Qiskit's highest optimization level. These are run times by a model of
IBM's 156-qubit Kingston chip, not measurements, and parts of the compiler were tuned on some of these circuits
([all numbers and their limits](https://github.com/walidBaydoun/superopt/blob/superopt2.1/experiments/v2/README.md)).

## Install

```bash
pip install superopt-quantum
```

You need Python 3.12 or newer, on Windows, Linux or a Mac with Apple silicon. The first call after installing takes about half a minute, because part of
the code is compiled for your machine then; after that a small circuit takes a few seconds.

## Use

```python
from qiskit import QuantumCircuit
from superopt import optimize

circuit = QuantumCircuit(5, 5)
circuit.h(0)
for q in range(1, 5):
    circuit.cx(0, q)
circuit.measure(0, 0)
with circuit.if_test((circuit.clbits[0], 1)):
    circuit.x(3)
circuit.measure(range(1, 5), range(1, 5))

result = optimize(circuit)
print(result)              # 2.45 us instead of 5.52 us with Qiskit level 3 (56% shorter)
result.circuit             # the compiled circuit, ready for the device
result.check()             # True: an exact simulation gives the same answers (small circuits only)
result.two_qubit_gates     # (3, 7): ours, Qiskit's
```

Where a program already uses one of Qiskit's pass managers, this one takes its place:

```python
from superopt import pass_manager

compiled = pass_manager(backend).run(circuits)
```

Without a `backend` it compiles for IBM Kingston. Other chips with the same gates (IBM's Heron chips) work too, but the gain on them was not measured.

**Look at the two-qubit gates too.** Circuits that act on a measured bit may be compiled with quantum gates in its place. That saves most of their time, but often takes many
more two-qubit gates, which add errors. `optimize(circuit, replace_feedforward=False)` leaves this out.

## Authors

Al Waleed Baydoun and Rayen Tabet, American University of Beirut. [Code, tests and results](https://github.com/walidBaydoun/superopt). MIT license.
