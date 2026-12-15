# Exact dynamic-circuit superoptimization

Al Waleed Baydoun and Rayen Tabet — EECE 435, American University of Beirut.

This repository discovers exact channel-equivalent rewrites for circuits with measurement,
reset, feed-forward and classical copy, then evaluates them on the IBM Kingston device model.
The **final 100-benchmark experiment** is the primary evaluation. The original rule census
and earlier 15-benchmark experiment are separate studies with different scopes.

The [submitted report](report/final/report.pdf), [final evaluation](experiments/final_100/README.md),
[database inventory](experiments/rules/README.md) and [reorganization audit](docs/AUDIT.md)
describe the evidence and its provenance. Final LaTeX source is pending receipt from the authors;
the earlier report source is preserved under `archive/report_15/`.

## Installation

Use Python **3.12 or newer**; the paper's experiment used 3.13. The NumPy pin does not support
3.11. This reorganization's test environment uses 3.14; see the audit for validation results.
From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Pinned core packages: Qiskit 2.6.2, Aer 0.18.4, qiskit-ibm-runtime 0.52.1,
NumPy 2.5.5, MQT QCEC 3.12.0, Matplotlib 3.11.2 pandas 3.1.2 and dill 0.4.1.
No IBM account, credentials or hardware access is needed. Install a TeX distribution with
IEEEtran and BibTeX separately to build report sources.

## Repository structure

| Path | Purpose |
|---|---|
| `superopt/` | Circuit representation, semantics, exact verifier, enumeration, rule extraction, ECC construction/labels/selection, rewrite pass, baselines, census |
| `benchmarks/` | Circuit builders, Kingston compilation/scheduling/noise model, dense and low-memory simulators, whole-program optimizer and experiment runners |
| `experiments/final_100/` | Primary evaluation: all 100 raw records, original analysis tables and original PDF/PNG figures |
| `experiments/analyze_final_100.py` | Validate raw observations; reproduce summaries, paired comparisons, fallback, family analysis and plots |
| `experiments/rules/` | Complete/minimal source databases, separate historical ECC tables and final copy-aware ECC tables; checksums in `manifest.json` |
| `experiments/census/` | Original isolated-rule census data and figures, plus the separate logical miss-rate study |
| `experiments/legacy_15/` | Earlier 15-benchmark Kingston results, fidelity sweep and original plots |
| `tests/` | Correctness and integration tests |
| `report/final/` | Uploaded final report; author-provided source to be integrated when received |
| `archive/` | Superseded runs, preliminary generic-timing study, earlier report/drafts and explicitly transcribed aggregates |
| `tools/` | Qiskit pass-inspection utility |
| `docs/` | Audit decisions and complete file-level change inventory |

## Methodology

The alphabet has 38 operation instances on three qubits and two classical bits. Bounded
search through four operations enumerates 2,141,491 circuits. Fingerprints shortlist candidates;
only exact Gaussian-integer channel comparisons establish equivalence. The complete database
contains 149,254 rules, including 38,864 syntactically non-redundant rules. Rules with a discarded
bit require that bit to be overwritten before any read in the surrounding program.

Union–find builds connected components separately by discard context: 14,192 copy-aware ECC
groups represent 14,313,310 implicit directed pairs. These are connected known equivalences,
not a claim of complete equivalence classes over the search universe. Runtime tables select
strictly improving representatives using existing wires: **ECC-W** ranks error-weighted cost
before serial duration, and **ECC-K** ranks serial duration before weighted cost. Every generated
rule is verified. The rewrite pass uses canonical windows of at most four operations; applied
windows are rechecked exactly.

The primary experiment compares seven pipelines: direct `o3`, enhanced `o3_dyn`, logical
Clifford+T preprocessing plus enhanced mapping (`matched_o3_dyn`), `ecc_weight`, `ecc_kingston`,
`whole_only`, and `ecc_kingston_whole`. MATCHED controls ECC's preprocessing overhead; WHOLE
controls the incremental value of ECC before whole-program reasoning. Whole-program methods
assume zero initialization and classical output and include value propagation, dead-code removal,
Pauli-frame post-processing and repeated-measurement-to-copy conversion. Both whole-program
arms use the same candidate policy.

All hardware numbers use `superopt/kingston.py`: FakeKingston, Heron r2, snapshot **15 April
2026**, shipped in runtime 0.52.1. Feed-forward is modeled as 600 ns and unpublished classical
copy latency is assumed 600 ns. End-to-end duration is the modeled native ASAP makespan;
the offline serial proxy is a different quantity. Full-program checks compare output distributions
numerically at absolute tolerance 1e-9, relative tolerance zero. This is distinct from exact local
channel proofs. Noise simulation uses 20,000 shots and seed 11. These are simulations, not chip runs.

## Reproduce the primary evaluation

Rebuild analysis from all published observations without rerunning compilation or simulation:

```bash
python experiments/analyze_final_100.py
```

This validates 700 compiled variants, 700 fidelity observations, 3,500 copy-sensitivity rows
and all 591 applied rewrite windows against their selected rule tables. Regenerated outputs go
to ignored `experiments/final_100/regenerated/`; original submitted figures and tables remain intact.

Rerun one benchmark (index 0–99) into a fresh checkpoint directory:

```bash
python benchmarks/run_extended_100.py --stage compile --index 0
python benchmarks/run_extended_100.py --stage noise --index 0
python benchmarks/run_extended_100.py --stage copy --index 0
```

For all 100, repeat all three stages for indices 0–99. On a POSIX shell:

```bash
for i in $(seq 0 99); do
  python benchmarks/run_extended_100.py --stage compile --index "$i"
  python benchmarks/run_extended_100.py --stage noise --index "$i"
  python benchmarks/run_extended_100.py --stage copy --index "$i"
done
python experiments/analyze_final_100.py --raw experiments/checkpoints/final_100 --out experiments/final_100/regenerated
```

The default checkpoint path is `experiments/checkpoints/final_100`; use `--out PATH` on each
runner stage to override it. Published raw results omit binary simulation checkpoints, so new
noise/copy runs require compilation first. This full evaluation is computationally expensive;
wall-clock compilation times depend on the host. The optional `--stage sweep` is available but
**no 100-benchmark readout-error sweep was submitted or claimed**.

Offline database reproduction (use a separate output path for new enumerations):

```bash
mkdir -p experiments/checkpoints
python -m superopt.rules --max-len 4 --out experiments/checkpoints/rules_regenerated.json --stats experiments/checkpoints/rules_stats.json
python -m superopt.prepare_copy_aware
python -m superopt.ecc_dual
```

The last two commands use the preserved complete database and copy-aware group IDs.
`ecc_dual` leaves existing selected tables unchanged; to test a fresh derivation, use a separate
checkout or call `compile_ecc` and `verify_rules` with an independent output file. See the
[database notes](experiments/rules/README.md) before regenerating or relabeling historical tables.

## Separate original experiments

```bash
# Logical miss-rate census: 538 non-redundant, context-independent size-2/3 rules
python experiments/qiskit_misses.py
# Reanalyze the preserved original matched-control census
python experiments/analyze_census.py
# New native-Kingston census on the historical minimal database (different timing model)
python -m superopt.census --rules experiments/rules/rules_minimal.json --max-size 2 --out experiments/census/results/census_size2_kingston.csv
# Earlier 15-benchmark study and its own readout-error sweep
python benchmarks/run_benchmarks.py --quick
python benchmarks/run_benchmarks.py --sweep
python experiments/plot_fig2.py
python experiments/plot_fig3.py
# Independent channel recheck: all size-2/3 rules + 5,000 sampled size-4 rules
python experiments/recheck_rules.py
```

See [census scope](experiments/census/README.md) for the 29 / 1,741 / 17,417-observation
historical census. Its CSVs record an earlier generic timing model; their durations are not
native Kingston makespans. Its results must not be interpreted as the 538-rule logical miss-rate study.
The old 15-benchmark plot scripts write only under `experiments/legacy_15/`.
Aer must use `enable_truncation=False`; the noise path also handles repeated writes to classical
bits with fresh measurement records. The reproducer is `benchmarks/aer_readout_bug.py`.

## Principal findings

| Pipeline | Total modeled duration (µs) | Reduction vs MATCHED | Mean fidelity with idle decay |
|---|---:|---:|---:|
| MATCHED | 1248.136 | — | 0.8822 |
| ECC-W | 1157.432 | 7.27% | 0.8889 |
| ECC-K | 1155.584 | 7.42% | 0.8880 |
| WHOLE | 780.128 | 37.50% | 0.9481 |
| ECC+WHOLE | 775.884 | 37.84% | 0.9481 |

Whole-program reasoning accounts for most of the gain. ECC+WHOLE improves aggregate duration
by only 0.54% relative to WHOLE; its tiny mean fidelity difference is not statistically established.
ECC-W improves/ties/regresses on 54/22/24 circuits; ECC-K on 55/22/23. Retrospectively selecting
the shorter mapped candidate yields 8.79% / 8.85% reduction with no regressions by construction;
selecting between the whole-program arms yields 39.01% versus MATCHED. Fallback compilation
cost was not measured. Seventy of 100 circuits are random; family outcomes vary substantially.

Separately, Qiskit misses **479/538 (89.0%)** of the tested non-redundant, context-independent
size-two/three rules. This is a scoped census, not a measured miss rate for the full database.
