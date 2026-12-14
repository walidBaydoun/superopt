# Benchmarks

Run from the repo root (inside the venv):

    python benchmarks/run_benchmarks.py --quick   # counts + durations + exact checks, ~1 min
    python benchmarks/run_benchmarks.py           # + noisy Aer fidelity, ~5-10 min
    pytest tests/test_benchmarks.py

Results go to `experiments/benchmarks.csv` (or `benchmarks_quick.csv`).

| File | Contents |
|---|---|
| `benchmarks.py` | 15 circuits: teleportation chains (1-3 hops), iterative phase estimation (3-5 bits), dynamic GHZ (3-4), repetition-code memory (1-2 rounds), 5 random dynamic circuits |
| `run_benchmarks.py` | Pipelines `o3`, `o3_dyn` (superopt.baseline.baseline_dynamic), `rules` (our DynamicRulesPass), `full` (rules or o3_dyn, then the whole-program prototype). Exact output check for every circuit, rule windows re-verified |
| `dynopt.py` | Whole-program prototype: known values, dead code, if-cleanup, reset trade, Pauli corrections deferred to classical post-processing |
| `program_sim.py` | Exact simulator for small dynamic programs (expr conditions, store, switch, loops, box) |
| `metrics.py` | Gate counts, modeled duration (ASAP), noise models, idle decay, Aer readout-bug work-around |
| `aer_readout_bug.py` | Reproduces a Qiskit Aer 0.18.4 bug: readout errors pile up when several measurements write one bit |

Columns: `cx`, `sx/x` (physical 1-qubit gates; rz is free), `meas`, `reset`, `if_blocks`,
`duration_ns` (modeled: sx/x 32, cx 68, measure 800, reset 1000, feed-forward 600),
`F` (Aer, depolarizing 0.1%/1% + 1% readout), `F_idle` (also T1 = T2 = 200 us decay while
qubits wait), `post_processing` (True when recorded bits are corrected after the run).

Assumptions: `full` treats each benchmark as a whole program (starts in |0...0>, bits 0,
only the classical result matters). The `rules` pipeline uses only rules that hold for any
input. Durations are a model, not hardware runs.
