# Dynamic-circuit superoptimizer

EECE 435 course project (AUB): automatically discovering exactly verified rewrite rules for dynamic circuits (mid-circuit measurement, reset, feed-forward) and measuring which ones Qiskit's level-3 transpiler misses.

Al Waleed Baydoun, Rayen Tabet

## Device

Every number in this project refers to one device: **IBM Kingston (Heron r2), calibration
snapshot 2026-04-15** (`FakeKingston` in qiskit-ibm-runtime 0.52.1), defined once in
`superopt/kingston.py`. That covers the rule-ranking weights, the baselines, durations,
noise and fidelity. Two numbers are not in the snapshot: feed-forward latency 600 ns (IBM,
Nov 2025) and classical copy 600 ns (assumption, varied in `benchmarks/run_benchmarks.py`).

## Setup

Python 3.11–3.13.

```
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
pytest
```

## Layout

| Path | Contents | Owner |
|---|---|---|
| `superopt/circuit.py` | shared circuit format | both |
| `superopt/semantics.py` | superoperators for the 38 ops (incl. classical copy) | Walid |
| `superopt/kingston.py` | the device: Kingston snapshot, feed-forward and copy latency, rule weights | Walid |
| `superopt/verifier.py` | numeric + exact equivalence | Walid |
| `superopt/enumerate.py` | enumeration, relabeling, grouping | Walid |
| `superopt/rules.py` | extraction, directing, pruning | Walid |
| `superopt/rewrite_pass.py` | Qiskit TransformationPass | Walid |
| `superopt/qiskit_io.py` | `to_qiskit()`, `cost()` | Rayen |
| `superopt/census.py` | Qiskit O3 comparison, Table I | Rayen |
| `superopt/baseline.py` | Qiskit O3 and O3 + 4 dynamic passes, compiled for Kingston | Rayen |
| `benchmarks/` | 15 circuits, device model, pipelines (see `benchmarks/README.md`) | Rayen |
| `experiments/` | rules, results CSVs, measurement-error sweep, Fig. 2/3 plot scripts | Rayen |
| `tests/` | pytest, including the 3 test rules | both |
| `report/` | LaTeX, IEEE template | both |

## Working rules

- One branch per component; the other person skims each pull request before merging.
- The circuit format and `rules.json` schema are frozen after the Nov 22 call; change them only after telling the other person.
- Nothing unverified gets in: every rule and pass output goes through the verifier.
- Code freeze Thu Dec 10.

## Reproducing results

| Result | Command |
|---|---|
| All tests | `pytest` |
| Rules (sizes 2–4, ~10 min) | `python -m superopt.rules --max-len 4 --out experiments/rules/rules.json --stats experiments/rules/rules_stats.json` |
| Size-3 rules only (seconds) | `python -m superopt.rules --max-len 3 --out experiments/rules/rules_size3.json --stats experiments/rules/rules_size3_stats.json` |
| Benchmarks (Table, `experiments/benchmarks.csv`) | `python benchmarks/run_benchmarks.py` |
| + measurement-error sweep (`experiments/noise_sweep.csv`) | `python benchmarks/run_benchmarks.py --sweep` |
| Fig. 2 / Fig. 3 | `python experiments/plot_fig2.py` / `python experiments/plot_fig3.py` |

Using the rewrite pass after Qiskit's level-3 transpile:

```python
from qiskit import transpile
from qiskit.transpiler import PassManager
from superopt.rewrite_pass import DynamicRulesPass
from superopt.reverify import reverify

pm = PassManager([DynamicRulesPass("experiments/rules/rules.json")])
# The rules use h, s, x, cx: compile logically to Clifford+T first (a Clifford-only basis makes
# level 3 fail on many circuits), then compile the result onto Kingston (superopt.baseline).
o3 = transpile(circuit, basis_gates=["h", "s", "sdg", "x", "z", "t", "tdg", "rz", "cx", "measure", "reset", "if_else"],
               optimization_level=3, seed_transpiler=0)
optimized = pm.run(o3)
check = reverify(o3, optimized, pm.property_set["dynamic_rules_log"])   # check["ok"] must be True
```

Note: run Aer with `AerSimulator(enable_truncation=False)`. Aer 0.18.4 fails ("unordered_map::at") on some dynamic circuits with idle qubits otherwise.
