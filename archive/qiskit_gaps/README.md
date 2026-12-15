> **Superseded (Dec 14, 2026).** This folder is the first exploratory study. Its durations use a
> generic timing model (measure 800 ns, reset 1000 ns), not IBM Kingston, and its exhaustive search
> has no classical copy. The numbers in the report come from `benchmarks/run_benchmarks.py`,
> `experiments/` and `superopt/` (IBM Kingston snapshot 2026-04-15). Kept for reference only.

# What Qiskit 2.6.2 does not optimize in dynamic circuits — and what that costs

Everything here runs in your project venv (qiskit==2.6.2, qiskit-aer==0.18.4, numpy).
Each script checks its own claims; nothing is copied from a paper without being re-run.

## Headline results (already in the .txt/.csv files)

- 15 dynamic circuits (teleportation chains, iterative phase estimation, dynamic GHZ,
  repetition-code memory, random): total modeled duration 75.5 us -> 40.2 us (47% shorter)
  with outputs exactly equal to the original's. Qiskit's own unused passes alone: 16%.
- Exhaustive search: Qiskit level 3 misses 760 of 864 distinct dynamic simplifications
  (2 qubits, 2 bits, up to 4 operations) and every one of 183 dynamic trade-offs.
- Qiskit Aer bug: readout errors pile up when several measurements write the same bit
  (aer_readout_bug.py). bench_run.py works around it.

## Quick start (most interesting first)

    python bench_run.py         # real improvements on 15 dynamic circuits (~5-10 min)
    python qiskit_own_passes.py # how much Qiskit's own (unused) passes would recover
    python aer_readout_bug.py   # 20-second demo of the Aer readout-error bug
    python enumerate_all.py 2 2 4   # exhaustive search, 2 qubits / 2 bits / up to 4 ops (~40 s)
    python enumerate_all.py 3 2 3   # same, 3 qubits / 2 bits / up to 3 ops (~1 min)
    python aer_check_enum.py    # re-checks a sample of the found rules with Aer only (~10 min)
    python run_beyond.py        # 30 hand-made cases for switch/loops/box/expr/store
    python routing_layout.py    # layout/routing ignores gates inside if-blocks
    python run_gaps.py          # first round: 26 hand-picked rules (results.csv)
    python aer_check.py         # Aer-only check of the first-round rules

## Files

Checkers
- dynsim.py      exact semantics for small dynamic circuits (measure, reset, if/else)
- dynsim2.py     extended: classical expressions, store, switch, for/while loops, box,
                 discarding qubits/bits, whole-program output distributions
- aer_check.py, aer_check_enum.py   independent checks with Qiskit Aer only (random input
                 states, random classical inputs, random measurement bases). Deliberately
                 wrong rules are included and must be caught.

Finding what Qiskit misses
- battery.py + run_gaps.py + robustness.py   first round (26 rules, all missed at level 3)
- battery2.py + run_beyond.py                 switch/loops/box/expr/store cases
- enumerate_all.py   exhaustive RepGen-style search (Quartz's idea, extended with measure,
                     reset and classically conditioned x/z). Writes enum_n{N}_m{M}_k{K}.csv
                     with every minimal rewrite and whether Qiskit level 3 finds it.
- routing_layout.py  layout chosen with vs without the gates hidden inside if-blocks

Improving it
- dynopt.py        prototype optimizer: rules R1-R10 (see docstrings),
                   defer_pauli_corrections() (moves conditional Pauli corrections into
                   classical post-processing, including chained ones as in teleportation),
                   reset_after_measure_to_cond_x() (Qiskit's own unused pass)
- benchmarks.py    teleportation chains, iterative phase estimation, dynamic GHZ (IBM guide
                   pattern), repetition-code memory, random dynamic circuits
- bench_run.py     Qiskit level 3 vs Qiskit + dynopt, exact equivalence check of every
                   output, modeled duration, Aer noisy fidelity (F = gate + readout noise,
                   F_idle = also T1/T2 decay while qubits wait)

- qiskit_own_passes.py   level 3 + RemoveResetInZeroState, RemoveFinalReset,
                   OptimizeSwapBeforeMeasure, ResetAfterMeasureSimplification (all shipped
                   with Qiskit, none run by level 3)
- aer_readout_bug.py     minimal reproduction of the Aer readout-error bug

Results (already computed, so you can read them without running anything)
- results.csv, results_beyond.csv, enum_*.csv, enum_*.log, bench_results.csv,
  bench_run.txt, qiskit_own_passes.txt, aer_readout_bug.txt, aer_check_enum.log

## Assumptions to state in the report
- Durations are a model (IBM-Heron-like: sx/x 32 ns, cx 68 ns, measure 800 ns,
  reset 1000 ns, feed-forward 600 ns), not hardware runs.
- dynopt's whole-program rules assume the circuit starts in |0...0> with bits 0 and that
  only the classical result matters. Rules found by the exhaustive search hold for any
  input state (they are exact channel equalities).
- Prototype, not production: it bails out (returns the circuit unchanged) on anything it
  does not understand.
