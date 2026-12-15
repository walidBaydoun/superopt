# Primary evaluation: 100 dynamic circuits

The final uploaded report is `../../report/final/report.pdf`. Original artifacts were imported
byte-for-byte from the author's `Downloads/final_experiment_analysis/` folder. The runner was
recovered from `Downloads/run_extended_100.py`, with its missing `check_windows` import fixed, closure-compatible dill checkpoints,
repository-relative imports and a local checkpoint default. No experimental observations were edited.

- `raw_results/benchmark_000` through `benchmark_099`: each contains `compile.csv` (seven
  pipelines), `fidelity.csv` (seven), `copy_sensitivity.csv` (35), `metadata.json`, and two
  raw accepted-window logs. These are original observations, not transcribed aggregates.
- `analysis/`: original submitted analysis CSVs and original vector PDF/raster PNG plots.
- `regenerated/`: ignored output of `python experiments/analyze_final_100.py`. This script
  independently rebuilds principal tables and plots from raw data. Its plot layouts are newly
  generated; the original figure artwork is retained in `analysis/`. It also checks logs
  against the selected table and recomputes rule-family savings.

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
the original Colab environment. Fidelity uses one simulator seed (11), 20,000 shots, a single
Kingston snapshot and modeled idle decay. Copy sensitivity reschedules fixed mapped circuits
at 0/300/600/1200/2280 ns; it does not rerun mapping or candidate selection. No 100-circuit
readout-error sweep was provided. Retrospective fallback is a minimum over already recorded
schedules, not a new timed experiment and not an independent fidelity experiment.

Principal totals: MATCHED 1248.136 µs; ECC-W 1157.432; ECC-K 1155.584; WHOLE 780.128;
ECC+WHOLE 775.884. Direct ECC has 24/23 regressions; retrospective fallback eliminates
regressions by selection. Most combined benefit comes from the whole-program methods.
