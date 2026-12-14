"""Qiskit baselines, compiled for IBM Kingston (superopt/kingston.py).

baseline_o3       Qiskit level 3 onto Kingston (layout, routing, cz gate set).
baseline_dynamic  baseline_o3 + Qiskit's dynamic-circuit passes that level 3 never runs.
                  whole_program=False (default): only channel-preserving ones,
                  ResetAfterMeasureSimplification and RemoveResetInZeroState (if qubits
                  start in |0>) - right for rules that keep the final quantum state.
                  whole_program=True: also RemoveFinalReset and OptimizeSwapBeforeMeasure,
                  which only preserve the classical output - the 4-pass `o3_4` baseline of
                  benchmarks/run_benchmarks.py.

Pass basis_gates=... to compile for a plain gate set instead of the device. Note: RULE_BASIS
(Clifford only) makes level 2/3 fail ("Unable to translate") on many circuits; use
Clifford+T (add "t", "tdg") when compiling logically for the rules pass.
"""
from qiskit.transpiler import PassManager, generate_preset_pass_manager
from qiskit.transpiler.passes import (OptimizeSwapBeforeMeasure, RemoveFinalReset, RemoveResetInZeroState,
                                      ResetAfterMeasureSimplification)

from .kingston import TARGET

RULE_BASIS = [
    "h", "s", "sdg", "x", "z",
    "cx", "measure", "reset", "if_else"
]


def baseline_o3(qc, seed=42, initially_zero=False, basis_gates=None):
    kw = {"basis_gates": basis_gates} if basis_gates is not None else {"target": TARGET}
    pm = generate_preset_pass_manager(
        optimization_level=3,
        seed_transpiler=seed,
        approximation_degree=1.0,
        qubits_initially_zero=initially_zero,
        **kw,
    )
    return pm.run(qc)


def baseline_dynamic(qc, seed=42, initially_zero=False, basis_gates=None, whole_program=False):
    optimized = baseline_o3(qc, seed, initially_zero, basis_gates)
    passes = [RemoveResetInZeroState()] if initially_zero else []
    if whole_program:
        passes += [RemoveFinalReset(), OptimizeSwapBeforeMeasure()]
    passes.append(ResetAfterMeasureSimplification())
    return PassManager(passes).run(optimized)
