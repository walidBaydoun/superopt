# Rule files of the installed package

Both files cover Clifford+T circuits on four qubits and two bits, and load in about a second.

| File | Contents | Made by |
|---|---|---|
| `rules.npz` | The 727,325 rules of `experiments/v2/rules/clifford_t_4q/ecc_kingston5_rules.json.gz`, packed | `PackedTable.from_file(that file, 4).save(...)` |
| `alternatives.npz` | 317,795 equal pieces that may schedule better, for 248,421 left sides | `experiments/v2/alternatives.py` (20 minutes) |

They are the files that the results of version 2.1 were made with. `tests/test_package.py` checks both against their sources.
