# Exact dynamic-circuit superoptimization

Al Waleed Baydoun and Rayen Tabet, EECE 435, American University of Beirut.

A compiler that shortens quantum circuits with mid-circuit measurement, reset and feed-forward. It finds rewrite rules by
enumerating every short circuit, proves each rule exactly, and applies the rules before and after placing the circuit on the
chip, always choosing by scheduled device time. The device is a model of IBM Kingston; one small test of 12 circuits ran on the real chip (`experiments/v2/README.md`, Section 16.16).

* **Report:** [`report/final/report.pdf`](report/final/report.pdf)
* **Every experiment, with its script, numbers and limits:** [`experiments/v2/README.md`](experiments/v2/README.md)
* **First version** (tag `v1.0`): [`docs/first-version.md`](docs/first-version.md)

## Results

Mean cut in modeled Kingston time against Qiskit's level 3 (O3), 10 seeds, ± the 95% interval over circuits. A higher cut is better.

| Circuits | Count | Our cut |
|---|---:|---:|
| Suite (MQT Bench and QASMBench) | 180 | 33.5% ± 3.8 |
| … not used to design the search | 120 | 26.0% ± 4.5 |
| Blind test, circuits never used before | 97 | 27.7% ± 3.5 |

Against other compilers, on the circuits that each one handles:

| Compiler | Test | Count | Its cut | Our cut | We win / tie / lose |
|---|---|---:|---:|---:|---:|
| O3, given our compile time | suite | 180 | 6.8% | 33.5% | 156 / 24 / 0 |
| quspect | suite | 105 | 15.5% | 24.0% | 73 / 11 / 21 |
| quspect | blind test | 72 | **32.8%** | 30.1% | 20 / 4 / 48 |
| MIRAGE (6 seeds) | suite | 103 | -5.9% | 23.1% | 82 / 20 / 1 |
| qlin | suite | 9 | 14.6% | 30.2% | 8 / 0 / 1 |
| qlin | blind test | 25 | 10.8% | 20.8% | 18 / 2 / 5 |

**Merged with quspect's method.** These tables are for the version before quspect's two main steps were built into our search, each with a proof. On 93 new
circuits (3 seeds) the merged version takes 13% less time than quspect (82 / 1 / 10), 12% less than ours before (73 / 17 / 3) and 5% less than the shorter of
their two circuits. It needs about twice the compile time. See Section 16.14 of the experiments README.

On the circuits of the tables above, run again with both versions on one machine (3 seeds), the merged version's cut against O3 is 36.4% on the suite (33.8% before) and 35.3% in the blind test (28.2% before).
Against quspect it is 88 / 11 / 6 on the suite and 53 / 4 / 15 in the blind test. It was tuned on circuits of these two tests, so this is no new evidence; the 93 new circuits are. See Section 16.15.

**Before that, quspect was ahead in the blind test.** It wins on small reversible circuits (all 25 from RevLib), Toffoli chains and most
ripple-carry adders. We win on 62 of the 76 circuits with 17 or more qubits, a split made after seeing the results. Sections 16.6
to 16.8 of the experiments README have the details.

## Installation

Use Python **3.12 or newer** (the experiments used 3.12 and 3.13). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q -n 4             # about 6 minutes on 4 cores
```

`requirements.txt` pins every version. No IBM account or hardware access is needed. The search has a C++ part that is compiled
on first use with the machine's C++ compiler, or with `pip install ziglang`; without either it runs in Python, slower. Building
the report needs a TeX distribution with IEEEtran and BibTeX.

## Compile a circuit

Run from the repository root:

```python
import sys
sys.path[:0] = [".", "benchmarks"]

from qiskit import QuantumCircuit
import hardware as hw                              # the Kingston model
from superopt.packed_table import PackedTable
from superopt.time_search import search_times

def measure(circuit):                              # Qiskit's dynamic-circuit passes, then the scheduled time
    out, seconds = hw._own_passes(circuit)
    out._layout = circuit._layout
    return out, seconds

table = PackedTable.from_file("experiments/v2/rules/clifford_t_4q/ecc_kingston5_rules.json.gz", 4)

qc = QuantumCircuit(5, 5)
qc.h(0)
for q in range(1, 5):
    qc.cx(0, q)
qc.measure(0, 0)
with qc.if_test((qc.clbits[0], 1)):
    qc.x(3)
qc.measure(range(1, 5), range(1, 5))

out, seconds, report = search_times(qc, hw.TARGET, 0, table, measure=measure)
print(f"{seconds * 1e6:.2f} us", dict(out.count_ops()))        # 2.55 us; O3 with the same passes and seed: 5.76 us
```

Loading the table takes about 17 seconds. The published results also use the alternative pieces: build their index once with
`python experiments/v2/alternatives.py` (about 20 minutes) and pass it as `alternatives=`.

## Repository structure

| Path | Contents |
|---|---|
| `superopt/` | The compiler: exact channels and proofs, enumeration, rule tables, matchers, search, router. Main entry: `time_search.py` |
| `superopt/native/` | The C++ part of the search |
| `experiments/v2/` | Scripts, rule tables and results behind the report, with [one README section each](experiments/v2/README.md) |
| `report/final/` | Report source and PDF; `build_results.py` fills its tables and checks its numbers against `experiments/v2/results/` |
| `tests/` | Correctness and integration tests |
| `benchmarks/` | Kingston model and simulators (used by both versions), and the first version's benchmark runner |
| `benchmarks/dynopt.py` | Whole-program methods: an **optional extra**, not part of the results ([why](docs/first-version.md#optional-extra-whole-program-methods)) |
| `experiments/rules/`, `experiments/final_100/`, `experiments/census/`, `experiments/*.py` | First version: rule database, 100-benchmark evaluation, census, and their scripts |
| `docs/first-version.md` | Method, results and commands of the first version |

## Reproduce the report

```bash
python report/final/build_results.py --check       # the report's numbers against the published result files
python report/final/build_results.py               # also redraws the figures and refills the tables
```

Neither command measures anything. Section 18 of the [experiments README](experiments/v2/README.md) lists the command, run time and output
file of every experiment.

## License

The code, rule tables and our result data are under the [MIT license](LICENSE). It does not cover the report (`report/final/report.tex`,
`report.pdf` and its figures). Many of the benchmark circuits stored in `experiments/v2/results/*_inputs.tgz` come from other projects and
stay under those projects' own terms; the [experiments README](experiments/v2/README.md) names the sources of each test.
