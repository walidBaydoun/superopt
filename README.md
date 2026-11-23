# Dynamic-circuit superoptimizer

EECE 435 course project (AUB): automatically discovering exactly verified rewrite rules for dynamic circuits (mid-circuit measurement, reset, feed-forward) and measuring which ones Qiskit's level-3 transpiler misses.

Al Waleed Baydoun, Rayen Tabet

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
| `superopt/semantics.py` | superoperators for the 36 ops | Walid |
| `superopt/verifier.py` | numeric + exact equivalence | Walid |
| `superopt/enumerate.py` | enumeration, relabeling, grouping | Walid |
| `superopt/rules.py` | extraction, directing, pruning | Walid |
| `superopt/rewrite_pass.py` | Qiskit TransformationPass | Walid |
| `superopt/qiskit_io.py` | `to_qiskit()`, `cost()` | Rayen |
| `superopt/census.py` | Qiskit O3 comparison, Table I | Rayen |
| `benchmarks/` | 4 circuit families | Rayen |
| `experiments/` | sweep scripts, results CSVs, plots | Rayen |
| `tests/` | pytest, including the 3 test rules | both |
| `report/` | LaTeX, IEEE template | both |

## Working rules

- One branch per component; the other person skims each pull request before merging.
- The circuit format and `rules.json` schema are frozen after the Nov 22 call; change them only after telling the other person.
- Nothing unverified gets in: every rule and pass output goes through the verifier.
- Code freeze Thu Dec 10.

## Reproducing results

One command per table and figure: to be filled in by Dec 11.
