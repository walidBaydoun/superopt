# Exact dynamic-circuit superoptimization

**[Try it in your browser](https://superopt-demo.graybay-7a0d4fbf.germanywestcentral.azurecontainerapps.io)**: pick a circuit, press Optimize, and watch both versions run side by side.

A compiler that makes quantum circuits finish sooner, including circuits that measure a qubit midway and act on the result.
It finds its own rewrite rules by checking all 15 million circuits of up to four operations on four qubits (from a universal gate set), and proves each rule exactly.

**Result: 33.5% less run time on average than Qiskit's highest optimization level, on 180 benchmark circuits.**
On 97 further circuits, never used while building it, the cut is 27.7%. Times are computed on a model of the 156-qubit IBM Kingston chip.

![Schedules of one five-qubit circuit. Compiled by Qiskit it takes 5.76 microseconds, because one qubit waits for another's measurement. Compiled by this compiler it takes 2.55 microseconds, with no waiting.](docs/figures/example_schedule.svg)

*One five-qubit circuit, compiled both ways. Qubit 3 must be flipped if qubit 0 is measured as 1, so in Qiskit's version it waits for that result.
Our compiler finds an equal circuit in which nothing waits. This is one small example; the average is the 33.5% above.*

**On the real chip:** we ran 12 circuits on `ibm_kingston`. On IBM's own schedule ours were shorter on all 12, and the answers were closer to the
exact ones on average, on 8 of 12 circuits on the first day and 10 of 12 on a second. The circuits were picked because the model already showed a clear gain
([details](experiments/v2/README.md#1616-a-test-on-the-real-chip-kingston_testpy-kingston_runpy)).

[**Read the report (PDF)**](report/final/report.pdf) · [All results, including where other compilers do better](docs/results.md) · [Every experiment](experiments/v2/README.md)

## Try it

You need Python 3.12 or newer. No IBM account is needed.

```bash
git clone -b superopt2.0 https://github.com/walidBaydoun/superopt.git
cd superopt
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python examples/compile_circuit.py
```

This compiles the circuit in the picture and takes under a minute after the installation:

```
Qiskit level 3   5.76 us  {'rz': 14, 'sx': 14, 'cz': 7, 'measure': 5, 'if_else': 1}
This compiler    2.55 us  {'rz': 11, 'sx': 7, 'measure': 5, 'cz': 3}
56% less time on the chip model
```

To compile your own circuit, change `build()` in [`examples/compile_circuit.py`](examples/compile_circuit.py). Part of the search is C++, compiled on first
use with your C++ compiler, or with `pip install ziglang`. Without either it runs in Python, slower. To run the tests: `python -m pytest -q -n 4` (about 6 minutes).

## Use it in your own code

```bash
pip install "git+https://github.com/walidBaydoun/superopt.git@claude/project-thread-9dflss"
```

You need Python 3.12 or newer, on Windows, Linux or a Mac with Apple silicon. No C++ compiler is needed. The first call after installing takes
half a minute, because part of the code is compiled for your machine then; after that a small circuit takes a few seconds.

```python
from superopt import optimize

result = optimize(circuit)       # your QuantumCircuit
result.circuit                   # the compiled circuit, ready for the device
print(result)                    # 2.45 us instead of 5.52 us with Qiskit level 3 (56% shorter)
```

Where a program already uses one of Qiskit's pass managers, this one takes its place:

```python
from superopt import pass_manager

compiled = pass_manager(backend).run(circuits)
```

The times are estimates from a model of the chip's schedule, for IBM Kingston unless you pass another `backend` with the same gates (IBM's Heron chips).
Circuits that act on a measured bit are timed by a model of IBM's own schedule, so the example's times differ a little from those above. `result.check()` simulates small circuits
to confirm that the compiled one gives the same answers. `result.two_qubit_gates` compares the two-qubit gates: a shorter circuit can have more of them, and they add errors.

## How it works

1. **Find the rules, once.** List every short circuit, group the ones that do exactly the same thing, and keep the fastest of each group.
2. **Prove them.** Each rule is checked in exact integer arithmetic, with no rounding.
3. **Compile.** Apply the rules, place the circuit on the chip, and apply them again. Every choice is made by the scheduled time on the chip.

The current code also includes two steps adapted from [quspect](docs/results.md), another compiler. The averages above were measured before they were added.

## Repository structure

| Path | Contents |
|---|---|
| `superopt/` | The compiler: exact channels and proofs, enumeration, rule tables, matchers, search, router. Main entry: `time_search.py` |
| `examples/` | The example above, and the script that draws its picture |
| `superopt/native/` | The C++ part of the search |
| `experiments/v2/` | Scripts, rule tables and results behind the report, with [one README section each](experiments/v2/README.md) |
| `report/final/` | Report source and PDF; `build_results.py` fills its tables and checks its numbers against `experiments/v2/results/` |
| `tests/` | Correctness and integration tests |
| `benchmarks/` | Kingston model and simulators (used by both versions), and the first version's benchmark runner |
| `benchmarks/dynopt.py` | Whole-program methods: an **optional extra**, not part of the results ([why](docs/first-version.md#optional-extra-whole-program-methods)) |
| `experiments/rules/`, `experiments/final_100/`, `experiments/census/`, `experiments/*.py` | First version: rule database, 100-benchmark evaluation, census, and their scripts |
| `docs/first-version.md` | Method, results and commands of the first version |

## Authors

Al Waleed Baydoun and Rayen Tabet, American University of Beirut. The project began in the course EECE 435.
The first version is described in [`docs/first-version.md`](docs/first-version.md) (tag `v1.0`).

## License

The code, rule tables and our result data are under the [MIT license](LICENSE). It does not cover the report (`report/final/report.tex`,
`report.pdf` and its figures). Many of the benchmark circuits stored in `experiments/v2/results/*_inputs.tgz` come from other projects and
stay under those projects' own terms; the [experiments README](experiments/v2/README.md) names the sources of each test.
