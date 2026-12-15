# Primary evaluation: 100 dynamic circuits

The report is `../../report/final/report.pdf`. The published data here is a rerun of
`benchmarks/run_extended_100.py` on a laptop after fixing a Qiskit scheduling bug:
`ResetAfterMeasureSimplification` adds its conditional X without the measured bit among the
instruction's classical arguments, so schedulers skipped the measurement/feed-forward wait.
`superopt/qiskit_fixes.py` attaches the bit and the duration models read condition bits
(`tests/test_qiskit_fixes.py`). Rayen's original Colab run, made before the fix, is in git history.

- `raw_results/benchmark_000` through `benchmark_099`: each contains `compile.csv` (seven
  pipelines), `fidelity.csv` (seven), `copy_sensitivity.csv` (35), `metadata.json`, and two
  raw accepted-window logs. These are original observations, not transcribed aggregates.
- `analysis/`: the CSVs are produced by `python experiments/analyze_final_100.py` (which writes
  to `regenerated/`, then copied here). Figures 01, 08, 10, 11, 14 and 16 (the ones in the report)
  are produced by `python experiments/plot_final_100.py`, which also copies them to
  `report/final/figures/`. The other images (02-07, 09, 12, 13, 15) are from the pre-fix run
  and are not used by the report.

Seven arms: O3, enhanced O3, matched enhanced O3, error-weighted ECC, duration-selected ECC,
whole-program only and duration-selected ECC plus whole-program. There are 8 teleportation,
12 iterative QPE, 4 GHZ, 6 repetition-code and 70 random circuits, using 2–11 logical qubits.
MATCHED is the ECC control; WHOLE is the combined arm's incremental-value control.

For a fresh experiment, run `benchmarks/run_extended_100.py` stages `compile`, `noise` and
`copy` for every index. Binary `mapped.qpy`, `posts.pkl` and `ideal.npy` checkpoints were
not included in the downloaded archive; they must be regenerated before noise/copy stages.
The default fresh output is `experiments/checkpoints/final_100`. Published data is deliberately
separate so reproduction cannot overwrite it by default. Only load dill/pickle checkpoints you
created locally with the runner.

Compilation time excludes database loading and the outer output-distribution check. It reflects
one laptop run, not the original Colab environment. Fidelity uses one simulator seed (11), 20,000 shots, a single
Kingston snapshot and modeled idle decay. Copy sensitivity reschedules fixed mapped circuits
at 0/300/600/1200/2280 ns; it does not rerun mapping or candidate selection. No 100-circuit
readout-error sweep was provided. Retrospective fallback is a minimum over already recorded
schedules, not a new timed experiment and not an independent fidelity experiment.

Principal totals: MATCHED 1268.972 µs; ECC-W 1157.164; ECC-K 1155.252; WHOLE 787.456;
ECC+WHOLE 775.852. Direct ECC has 7/6 regressions; retrospective fallback eliminates
regressions by selection. Most combined benefit comes from the whole-program methods.
