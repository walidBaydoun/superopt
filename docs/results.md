# Results in detail

The short version is in the [README](../README.md). Every experiment, with its script, numbers and limits, is in
[`experiments/v2/README.md`](../experiments/v2/README.md); the section numbers below refer to it.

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

## Reproduce the report

```bash
python report/final/build_results.py --check       # the report's numbers against the published result files
python report/final/build_results.py               # also redraws the figures and refills the tables
```

Neither command measures anything. Section 18 of the [experiments README](../experiments/v2/README.md) lists the command, run time and output
file of every experiment.

## The published settings

[`examples/compile_circuit.py`](../examples/compile_circuit.py) shows how to call the compiler. Loading the table takes about 17 seconds. The published results also use the alternative pieces: build their index once with
`python experiments/v2/alternatives.py` (about 20 minutes) and pass it as `alternatives=`.
