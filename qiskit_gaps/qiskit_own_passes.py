"""How much of the gain would Qiskit get just by running passes it already ships but never runs
at level 3? (RemoveResetInZeroState, RemoveFinalReset, OptimizeSwapBeforeMeasure, and
ResetAfterMeasureSimplification when it makes the schedule shorter.)

Compares modeled duration: Qiskit level 3 / level 3 + its own unused passes / our pipeline
(numbers for the last column come from bench_results.csv, so run bench_run.py first).
"""
import csv
import warnings

import numpy as np
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import (OptimizeSwapBeforeMeasure, RemoveFinalReset, RemoveResetInZeroState,
                                      ResetAfterMeasureSimplification)

from bench_run import best_transpile, duration, counts_of
from benchmarks import suite
from dynsim2 import output_distribution

warnings.filterwarnings("ignore")

ours = {}
for r in csv.DictReader(open("bench_results.csv")):
    ours[r["benchmark"]] = int(r["duration_ns"])          # last row per benchmark = best pipeline

print(f"{'benchmark':20} {'level 3':>8} {'+own passes':>12} {'ours':>6}   resets  (level 3 -> +own -> ours)")
tot = np.zeros(3)
for name, circ in suite():
    n, m = circ.num_qubits, circ.num_clbits
    ideal = output_distribution(circ, n, m)
    base = best_transpile(circ)
    own = best_transpile(PassManager([RemoveResetInZeroState(), RemoveFinalReset(), OptimizeSwapBeforeMeasure()]).run(base))
    alt = best_transpile(PassManager([ResetAfterMeasureSimplification()]).run(own))
    if duration(alt) < duration(own):
        own = alt
    assert np.allclose(output_distribution(own, n, m), ideal, atol=1e-9), name
    d = [duration(base), duration(own), ours[name]]
    tot += d
    print(f"{name:20} {d[0]:8.0f} {d[1]:12.0f} {d[2]:6.0f}   {counts_of(base)['reset']} -> {counts_of(own)['reset']}")
print(f"{'total':20} {tot[0]:8.0f} {tot[1]:12.0f} {tot[2]:6.0f}")
print(f"Qiskit's own unused passes: {100 * (tot[0] - tot[1]) / tot[0]:.0f}% shorter; "
      f"our pipeline: {100 * (tot[0] - tot[2]) / tot[0]:.0f}% shorter")
