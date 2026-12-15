# Rewrite databases

`manifest.json` records the SHA-256 hash, size and counts of each file.

| File | Contents |
|---|---|
| `rules.json` | Complete copy-aware database: 149,254 rules; 38,864 non-redundant, 57,296 with discard context, 58,389 involving copy |
| `rules_stats.json` | Extraction statistics for `rules.json` |
| `copy_aware/rules_minimal.json` | The 38,864 non-redundant rules of `rules.json` |
| `copy_aware/ecc_groups.json` | 14,192 context-separated connected groups with cost-effect and structural labels; 14,313,310 implicit directed pairs |
| `copy_aware/ecc_weight_rules.json` | ECC-W runtime table: 144,447 strict weighted-cost improvements |
| `copy_aware/ecc_kingston_rules.json` | ECC-K runtime table: 136,385 strict serial-duration improvements |
| `copy_aware/recovery_manifest.json` | Hash of the source database used to build the copy-aware files |

`superopt/group_rules.py` builds connected components of verified rules, separated by discard
context. `superopt/label_ecc.py` assigns structural and cost-effect labels; labels do not prove
equivalence. `superopt/prepare_copy_aware.py` checks the source hash, writes the minimal subset
and annotates the groups. `superopt/ecc_dual.py` selects representatives using only existing
wires and re-verifies every generated rule; it does not overwrite existing tables.

For a fresh derivation use a separate output directory: `label_ecc.py` annotates its target
file in place. ECC group IDs appear in the rewrite logs of `experiments/final_100/raw_results`.
