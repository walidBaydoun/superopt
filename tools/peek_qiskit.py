"""Peek at Qiskit's own code: where it is installed, the source of one pass,
and which passes optimization level 3 runs for our gate set."""
import inspect

import qiskit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit.transpiler.passes import RemoveResetInZeroState

# 1. Where Qiskit is installed on this computer
print("Qiskit", qiskit.__version__, "is installed at:", qiskit.__file__)

# 2. The Python source of one transpiler pass
print("\n--- source of RemoveResetInZeroState ---")
print(inspect.getsource(RemoveResetInZeroState))
print("file:", inspect.getsourcefile(RemoveResetInZeroState))

# 3. Every pass that level 3 runs, stage by stage, for our basis (no coupling map)
pm = generate_preset_pass_manager(
    optimization_level=3,
    basis_gates=["h", "s", "sdg", "x", "z", "cx", "measure", "reset", "if_else"],
)


def pass_names(task, out):
    if hasattr(task, "tasks"):        # a group of passes (a loop or a condition)
        for t in task.tasks:
            pass_names(t, out)
    elif hasattr(task, "passes"):
        for t in task.passes:
            pass_names(t, out)
    else:                             # a single pass
        out.append(type(task).__name__)
    return out


print("\n--- passes run by optimization_level=3 ---")
for stage in pm.stages:
    stage_pm = getattr(pm, stage)
    if stage_pm is None:
        continue
    names = []
    for task in stage_pm.to_flow_controller().tasks:
        pass_names(task, names)
    print(f"{stage:13} {names}")
