# Benchmarks

Every reported number comes from ONE device model: **IBM Kingston (Heron r2), calibration
snapshot 2026-04-15** (`FakeKingston` in qiskit-ibm-runtime 0.52.1): gate, measurement and
reset durations, gate and readout errors, T1/T2 - all per qubit, from that snapshot.
Two numbers are not in the snapshot and are stated once in `hardware.py`:
feed-forward latency 600 ns (IBM, Nov 2025) and classical copy 600 ns (assumption; change
with `--copy-ns`).

Run from the repo root (inside the venv; needs `pip install qiskit-ibm-runtime==0.52.1`):

    python benchmarks/run_benchmarks.py --quick          # durations + exact checks, ~3 min
    python benchmarks/run_benchmarks.py                  # + noisy fidelity, ~15 min
    python benchmarks/run_benchmarks.py --copy-ns 300    # other copy latency
    pytest tests/test_benchmarks.py

Results: `experiments/benchmarks.csv` (or `benchmarks_quick.csv`).

| File | Contents |
|---|---|
| `benchmarks.py` | 15 circuits: teleportation chains (1-3 hops), iterative phase estimation (3-5 bits), dynamic GHZ (3-4), repetition-code memory (1-2 rounds), 5 random dynamic circuits |
| `hardware.py` | The device model: durations, ASAP schedule, final compile onto Kingston, noise models, idle decay |
| `run_benchmarks.py` | Pipelines, each building on the previous: `o3`, `o3_4` (baseline: level 3 + RemoveResetInZeroState, RemoveFinalReset, OptimizeSwapBeforeMeasure, ResetAfterMeasureSimplification), `o3_4_rules` (+ our DynamicRulesPass), `full` (+ whole-program methods, rules retried, repeated measurement -> copy; best order in `winning_order`). Every row ends with the same compile onto Kingston. Exact output check of every final circuit; rule windows re-verified |
| `dynopt.py` | Whole-program methods: known values, dead code, if-cleanup, reset trade, Pauli corrections deferred to post-processing, repeated measurement -> copy |
| `program_sim.py` | Exact simulator for small dynamic programs (expr conditions, store, switch, loops, box) |
| `metrics.py` | Logical-stage helpers only (not used for reported numbers) |
| `aer_readout_bug.py` | Reproduces a Qiskit Aer 0.18.4 bug: readout errors pile up when several measurements write one bit |

Columns: `cz`, `sx/x` (physical 1-qubit gates; rz is virtual), `meas`, `reset`, `copy`,
`if_blocks`, `duration_ns` (ASAP schedule on Kingston), `F` (Aer with Kingston gate and
readout errors), `F_idle` (also per-qubit T1/T2 decay while qubits wait),
`post_processing` (recorded bits corrected after the run).

Assumptions: `full` treats each benchmark as a whole program (starts in |0...0>, bits 0,
only the classical result matters). The rules pass uses only rules that hold for any input.
Durations are a schedule on the device's reported numbers, not a run on the chip.
