"""Robustness check: repeat the test on an IBM-like target (GenericBackendV2 with
control flow: native gates cz/ecr-style + rz, sx, x, plus measure, reset, if_else)
and with Qiskit's default (no basis restriction). Because native gates differ, we
compare Qiskit(lhs) against Qiskit(rhs) on the dynamic-circuit costs only."""
import warnings

from qiskit import transpile
from qiskit.providers.fake_provider import GenericBackendV2

from battery import RULES
from run_gaps import cost

warnings.filterwarnings("ignore")
backend = GenericBackendV2(num_qubits=5, control_flow=True, seed=1)
DYN = ("meas", "reset", "cond", "ifblocks", "2q")


def best(circ, **kw):
    outs = [transpile(circ, optimization_level=3, seed_transpiler=s, **kw) for s in range(5)]
    cs = [cost(o) for o in outs]
    return min(cs, key=lambda c: tuple(c[k] for k in DYN) + (c["1q"],))


for label, kw in (("IBM-like target", dict(backend=backend)), ("no basis given", {})):
    print(f"\n== {label}")
    missed = 0
    for rid, cat, n, m, lhs, rhs, mode, disc, note in RULES:
        a, b = best(lhs, **kw), best(rhs, **kw)
        worse = [k for k in DYN if a[k] > b[k]]
        better = [k for k in DYN if a[k] < b[k]]
        status = "found/equal" if not worse else ("MISSED" if not better else "trade")
        if cat != "control" and status != "found/equal":
            missed += 1
        if cat == "control" or status != "MISSED":
            print(f"{rid:3} {status:12} qiskit(lhs) {[f'{k}={a[k]}' for k in DYN if a[k]]} vs qiskit(rhs) {[f'{k}={b[k]}' for k in DYN if b[k]]}")
    print(f"non-control rules where Qiskit(lhs) is worse than Qiskit(rhs) on a dynamic cost: {missed}")
