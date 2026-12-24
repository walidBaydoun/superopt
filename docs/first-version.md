# The first version

The first version of this project (tag [`v1.0`](https://github.com/walidBaydoun/superopt/tree/v1.0)) enumerated Clifford circuits
on three qubits and applied the rules with a simple window matcher. Its code still runs, its data is in
[`experiments/final_100/`](../experiments/final_100/README.md), [`experiments/rules/`](../experiments/rules/README.md) and
[`experiments/census/`](../experiments/census/README.md), and the second version is tested against it. The current method and
results are in the [main README](../README.md); the report no longer repeats the numbers below. Run all commands from the
repository root.

## Methodology

The alphabet has 38 operation instances on three qubits and two classical bits. Bounded
search through four operations enumerates 2,141,491 circuits. Fingerprints shortlist candidates;
only exact Gaussian-integer channel comparisons establish equivalence. The database contains
149,254 rules, including 38,864 syntactically non-redundant rules. Rules with a discarded bit
require that bit to be overwritten before any read in the surrounding program.

Union–find builds connected components separately by discard context: 14,192 copy-aware ECC
groups represent 14,313,310 implicit directed pairs. These are connected known equivalences,
not complete equivalence classes over the search universe. Runtime tables select strictly
improving representatives using existing wires: **ECC-W** ranks error-weighted cost before
serial duration, and **ECC-K** ranks serial duration before weighted cost. Every generated
rule is verified. The rewrite pass uses canonical windows of at most four operations; applied
windows are rechecked exactly.

The evaluation compares seven pipelines: direct `o3`, enhanced `o3_dyn`, logical Clifford+T
preprocessing plus enhanced mapping (`matched_o3_dyn`), `ecc_weight`, `ecc_kingston`,
`whole_only`, and `ecc_kingston_whole`. MATCHED controls ECC's preprocessing overhead; WHOLE
controls the incremental value of ECC before whole-program reasoning. Whole-program methods
assume zero initialization and classical output and include value propagation, dead-code removal,
Pauli-frame post-processing and repeated-measurement-to-copy conversion.

All hardware numbers use `superopt/kingston.py`: FakeKingston, Heron r2, snapshot **15 April
2026**, shipped in qiskit-ibm-runtime 0.52.1. Feed-forward is modeled as 600 ns and the
unpublished classical-copy latency is assumed to be 600 ns. End-to-end duration is the modeled
native ASAP makespan. Full-program checks compare output distributions numerically at absolute
tolerance 1e-9. Noise simulation uses 20,000 shots and seed 11. These are simulations, not chip runs.

Qiskit 2.6.2's `ResetAfterMeasureSimplification` adds its conditional X without the measured
bit among the instruction's classical arguments, so tools that take classical dependencies
from an instruction's bits miss the measurement and feed-forward wait. `superopt/qiskit_fixes.py` attaches the bit, and all pipelines use the fixed pass. Reported as Qiskit issue #17820.

## Optional extra: whole-program methods

`benchmarks/dynopt.py` holds four further methods of the first version: known-value propagation,
dead-code removal, Pauli-correction deferral into classical post-processing, and copying the result of a
repeated measurement. **They are an optional extra and not part of the main results.** The report leaves
them out, and superopt 2.0 does not use them, because they need assumptions that a rewrite rule does not:
the program starts in |0…0⟩ with all bits zero, and only its classical output matters. In the tables below
they are the rows WHOLE and ECC+WHOLE (`whole_only`, `ecc_kingston_whole` in the code).

## Reproduce the evaluation

Rebuild the analysis tables from the published raw results (no recompilation or simulation):

```bash
python experiments/analyze_final_100.py --out experiments/final_100/analysis --no-plots
```

This validates 700 compiled variants, 700 fidelity observations, 3,500 copy-sensitivity rows
and all 591 applied rewrite windows against their rule tables. The script that drew the first version's figures
(`experiments/plot_final_100.py`) and the figures are in the tag `v1.0`.

Rerun one benchmark (index 0–99) into a fresh checkpoint directory:

```bash
python benchmarks/run_extended_100.py --stage compile --index 0
python benchmarks/run_extended_100.py --stage noise --index 0
python benchmarks/run_extended_100.py --stage copy --index 0
```

For all 100, repeat the three stages for indices 0–99, then:

```bash
python experiments/analyze_final_100.py --raw experiments/checkpoints/final_100 --out experiments/final_100/regenerated
```

The default checkpoint path is `experiments/checkpoints/final_100`; use `--out PATH` on each
stage to change it. The full evaluation is computationally expensive.

Rule database (use a separate output path for new enumerations):

```bash
mkdir -p experiments/checkpoints
python -m superopt.rules --max-len 4 --out experiments/checkpoints/rules_regenerated.json --stats experiments/checkpoints/rules_stats.json
python -m superopt.prepare_copy_aware
python -m superopt.ecc_dual
```

Census and verification:

```bash
python experiments/qiskit_misses.py      # 538 non-redundant, context-independent size-2/3 rules
python experiments/recheck_rules.py      # independent recheck: all size-2/3 rules + 5,000 size-4 rules
python benchmarks/aer_readout_bug.py     # Aer repeated-classical-write readout issue
```

## Principal findings

| Pipeline | Total modeled duration (µs) | Reduction vs MATCHED | Mean fidelity with idle decay |
|---|---:|---:|---:|
| MATCHED | 1268.972 | — | 0.8798 |
| ECC-W | 1157.164 | 8.81% | 0.8865 |
| ECC-K | 1155.252 | 8.96% | 0.8859 |
| WHOLE (optional extra) | 787.456 | 37.95% | 0.9473 |
| ECC+WHOLE (optional extra) | 775.852 | 38.86% | 0.9479 |

With the optional extra, whole-program reasoning accounts for most of the gain; ECC+WHOLE improves aggregate duration
by 1.47% relative to WHOLE. ECC-W improves/ties/regresses on 71/22/7 circuits and ECC-K on
72/22/6. Retrospectively keeping the shorter of baseline and candidate gives 9.25% / 9.32%
with no regressions, and 39.61% versus MATCHED for the whole-program arms. Seventy of the 100
circuits are random; results vary by family.

Qiskit misses **479/538 (89.0%)** of the tested non-redundant, context-independent
size-two/three rules. This is a scoped census, not a miss rate for the full database.
