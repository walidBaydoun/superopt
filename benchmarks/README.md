# Benchmark implementation

The primary entry point is `run_extended_100.py`, with stages `compile`, `noise`, and `copy`
and indices 0–99. See the root README for complete commands. All primary arms use the same
Kingston target, logical preprocessing where matched, and enhanced final device mapping.
The runner imports the suite and shared costs from `run_ecc_kingston.py`; keep that module.

| Module | Purpose |
|---|---|
| `benchmarks.py` | Circuit families and original 15-circuit suite |
| `run_ecc_kingston.py` | Shared 100-circuit suite, physical weighted cost, earlier five-arm runner |
| `run_extended_100.py` | Final seven-arm runner, numerical output checks, checkpointed noise and sensitivity |
| `hardware.py` | Native mapping, scheduling, physical counts, noise and idle decay |
| `dynopt.py` | Whole-program reasoning and Pauli-frame post-processing |
| `program_sim.py` | Independent dense dynamic-circuit simulator and channel comparisons |
| `program_sim_lowmem.py` | Branching statevector output simulator used for the larger final suite |
| `run_benchmarks.py` | Shared methods/noise helpers plus the separate earlier 15-circuit runner |
| `metrics.py` | Logical-stage cost/transpile helpers used by whole-program methods; not final native timing |
| `recover_rule_logs.py`, `analyze_kingston_logs.py` | Earlier five-arm log recovery/analysis; retained for provenance |
| `aer_readout_bug.py` | Reproduction of Aer repeated-classical-write readout issue |

Do not replace `program_sim.py` with the low-memory simulator: the former supports independent
channel checks, while the latter computes whole-program distributions under initialization
assumptions. Keep `run_benchmarks.py` and `metrics.py`: the final runner imports their helpers.
The old Colab workers in `experiments/colab/` are historical; the final runner is portable.
