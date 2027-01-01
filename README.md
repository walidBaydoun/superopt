# superopt

A compiler that makes quantum circuits finish sooner on the chip, including circuits that measure a qubit midway and act on the result.
It finds its own rewrite rules by checking all 15 million circuits of up to four operations on four qubits (from a universal gate set), and proves each rule exactly.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/run_time_saved_dark.svg">
  <img src="docs/figures/run_time_saved.svg" alt="Run time saved against Qiskit's highest optimization level on 615 benchmark circuits, sorted: 575 finish sooner, 40 take the same time, none takes longer. The average saving is 41.2%.">
</picture>

**On the real chip:** we ran 40 known algorithms on `ibm_kingston`, chosen by a rule fixed beforehand. Our circuits gave better answers than Qiskit's on 35 of them, and on IBM's own
schedule all 40 were shorter, by 43% on average ([details](experiments/v2/README.md#1627-the-final-version-on-known-algorithms-on-the-real-chip-kingston_knownpy)).

[**Try it in your browser**](https://walidbaydoun.github.io/superopt) · [**Paper (PDF)**](report/final/report.pdf) · [Results in detail](docs/results.md) · [Every experiment](experiments/v2/README.md)

## Use it

```bash
pip install superopt-quantum
```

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

You need Python 3.12 or newer, on Windows, Linux or a Mac with Apple silicon. No C++ compiler and no IBM account are needed. The first call after installing takes
about half a minute, because part of the code is compiled for your machine then; after that a small circuit takes a few seconds.

* `result.check()` simulates small circuits to confirm that the compiled one gives the same answers.
* `result.two_qubit_gates` compares the two-qubit gates: a shorter circuit can have more of them, and they add errors.
* Without a `backend` it compiles for IBM Kingston. IBM's other Heron chips have the same gates and work too, but the gain on them was not measured.

## Where the time goes

![Schedules of one five-qubit circuit. Compiled by Qiskit it takes 5.52 microseconds, because four qubits wait for the measurement of the fifth. Compiled by this compiler it takes 2.45 microseconds, with almost no waiting.](docs/figures/example_schedule.svg)

*The circuit of the example above ([`examples/compile_circuit.py`](examples/compile_circuit.py)). Qubit 3 must be flipped if qubit 0 is measured as 1, so in Qiskit's version
the other qubits wait for that result. Our compiler finds an equal circuit that does not need it, with 3 two-qubit gates instead of 7.*

## How far to trust the numbers

* **They are modeled.** All run times come from a model of the 156-qubit IBM Kingston chip and its schedule, not from a stopwatch.
* **Parts of the compiler were tuned on some of the 615 circuits.** In a blind test on 97 circuits never used before, an earlier version saved 27.7%.
* **Against other research compilers**, our circuits take 24% less time than quspect's (370 circuits) and 31% less than qlin's (159). They have more two-qubit gates than quspect's, 654 against 472 on average.
* **The chip test is small**: one chip, two days in a row, at most 12 qubits. On 20 random circuits that act on measured bits, an earlier version showed no clear gain
  ([details](experiments/v2/README.md#1622-better-answers-on-circuits-that-nobody-picked-kingston_randompy)).

## How it works

1. **Find the rules, once.** List every short circuit, group the ones that do exactly the same thing, and keep the fastest of each group.
2. **Prove them.** Each rule is checked in exact integer arithmetic, with no rounding.
3. **Compile.** Apply the rules, place the circuit on the chip, apply them again, and rebuild the slowest path. Every choice is made by the scheduled time on the chip.

It also uses methods of two other compilers: rewrites by parities (quspect) and gates in place of acting on a measured bit (qlin).
Without them the average saving is 34.9%.

## Work on the code

```bash
git clone -b superopt2.0 https://github.com/walidBaydoun/superopt.git
cd superopt
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python examples/compile_circuit.py   # the circuit in the picture
python -m pytest -q -n 4             # all tests, about 6 minutes
```

Part of the search is C++, compiled on first use with your C++ compiler, or with `pip install ziglang`. Without either it runs in Python, slower.
The tests run on GitHub on every change, and the package is built and tested on Windows, Linux and macOS.

## Repository structure

| Path | Contents |
|---|---|
| `superopt/` | The compiler: exact channels and proofs, enumeration, rule tables, matchers, search, router. Main entry: `time_search.py` |
| `examples/` | The example above, and the scripts that draw the two pictures |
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
