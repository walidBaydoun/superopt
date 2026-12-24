# Evaluation: 100 dynamic circuits

This folder holds the data behind the results in `../../report/final/report.pdf`, produced by
`benchmarks/run_extended_100.py` with the `ResetAfterMeasureSimplification` fix in
`superopt/qiskit_fixes.py` (tested in `tests/test_qiskit_fixes.py`).

- `raw_results/benchmark_000` through `benchmark_099`: each contains `compile.csv` (seven
  pipelines), `fidelity.csv` (seven), `copy_sensitivity.csv` (35), `metadata.json`, and the two
  accepted-rewrite-window logs (`log_ecc_weight.json`, `log_ecc_kingston.json`).
- `analysis/`: summary CSVs from
  `python experiments/analyze_final_100.py --out experiments/final_100/analysis --no-plots`,
  except `duration_fidelity_tradeoff.csv` and `per_benchmark_fidelity_gain.csv`, which came from the
  plotting script `experiments/plot_final_100.py`. That script and its figures are in the tag `v1.0`.

Seven pipelines: O3, enhanced O3, matched enhanced O3, error-weighted ECC, duration-selected ECC,
whole-program only, and duration-selected ECC plus whole-program. There are 8 teleportation,
12 iterative QPE, 4 GHZ, 6 repetition-code and 70 random circuits, with 2–11 logical qubits.
MATCHED is the control for ECC; WHOLE is the control for ECC's incremental value in the
combined pipeline.

For a fresh run, execute the `compile`, `noise` and `copy` stages of
`benchmarks/run_extended_100.py` for every index. The binary checkpoints (`mapped.qpy`,
`posts.pkl`, `ideal.npy`) are not published; the `compile` stage regenerates them. The default
output is `experiments/checkpoints/final_100`, so a rerun never overwrites the published data.
Only load dill/pickle checkpoints you created yourself with the runner.

Compilation time excludes database loading and the outer output-distribution check, and was
measured on one laptop. Fidelity uses one simulator seed (11), 20,000 shots, a single
Kingston snapshot and modeled idle decay. Copy sensitivity reschedules the fixed mapped circuits
at 0/300/600/1200/2280 ns; it does not rerun mapping or candidate selection. Retrospective
fallback is a minimum over already recorded schedules, not a new timed experiment.

Totals: MATCHED 1268.972 µs; ECC-W 1157.164; ECC-K 1155.252; WHOLE 787.456;
ECC+WHOLE 775.852. ECC-W and ECC-K regress on 7 and 6 circuits; retrospective fallback removes
these regressions by selection. Most of the combined benefit comes from the whole-program methods.
