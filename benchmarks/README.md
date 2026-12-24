# Benchmark implementation

The entry point is `run_extended_100.py`, with stages `compile`, `noise` and `copy` and
indices 0–99; see `docs/first-version.md` for commands. All pipelines use the same Kingston target,
the same logical preprocessing where matched, and the same enhanced final device mapping.

| Module | Purpose |
|---|---|
| `benchmarks.py` | Circuit families (teleportation, iterative QPE, dynamic GHZ, repetition code, random dynamic circuits) |
| `run_ecc_kingston.py` | The 100-circuit suite, physical weighted cost and shared helpers used by the runner |
| `run_extended_100.py` | Seven-pipeline runner with numerical output checks, checkpointed noise and copy-latency sensitivity |
| `hardware.py` | Native mapping, scheduling, physical counts, noise and idle decay |
| `dynopt.py` | Whole-program methods and Pauli-frame post-processing (optional extra, not part of the main results; see `docs/first-version.md`) |
| `program_sim.py` | Dense dynamic-circuit simulator used for independent channel checks |
| `program_sim_lowmem.py` | Branching statevector simulator for output distributions of the larger circuits |
| `run_benchmarks.py` | Shared pipeline, noise and transpile helpers (its own CLI runs a smaller 15-circuit suite) |
| `metrics.py` | Logical-stage cost and transpile helpers used by the whole-program methods; not the final device timing |
| `aer_readout_bug.py` | Reproduction of the Aer repeated-classical-write readout issue |

`program_sim.py` and `program_sim_lowmem.py` are not interchangeable: the first supports
independent channel checks, while the second computes whole-program output distributions under
the zero-initialization assumption.
