
from qiskit.transpiler import (
    PassManager,
    generate_preset_pass_manager
)

from qiskit.transpiler.passes import (
    RemoveResetInZeroState,
    ResetAfterMeasureSimplification
)


RULE_BASIS = [
    "h", "s", "sdg", "x", "z",
    "cx", "measure", "reset", "if_else"
]


def baseline_o3(qc, seed=42, initially_zero=False,
                basis_gates=None):

    if basis_gates is None:
        basis_gates = RULE_BASIS

    pm = generate_preset_pass_manager(
        optimization_level=3,
        basis_gates=basis_gates,
        seed_transpiler=seed,
        approximation_degree=1.0,
        qubits_initially_zero=initially_zero
    )

    return pm.run(qc)


def baseline_dynamic(qc, seed=42, initially_zero=False,
                     basis_gates=None):

    optimized = baseline_o3(
        qc, seed, initially_zero, basis_gates
    )

    passes = []

    if initially_zero:
        passes.append(RemoveResetInZeroState())

    passes.append(ResetAfterMeasureSimplification())

    return PassManager(passes).run(optimized)
