# Rewrite databases: purpose and provenance

All original JSON databases remain at their original paths and are byte-identical to the
pre-audit repository. `manifest.json` records hashes, sizes and observed cardinalities.
The files with similar names are **not duplicates**.

| File | Role / measured size |
|---|---|
| `rules.json` | Complete copy-aware source: 149,254 rules; 38,864 non-redundant, 57,296 with discard context, 58,389 involving copy |
| `copy_aware/rules_minimal.json` | Correct minimal subset of the complete copy-aware source: 38,864 entries |
| `copy_aware/ecc_groups.json` | Final 14,192 context-separated connected groups, with labels; 14,313,310 implicit directed pairs |
| `copy_aware/ecc_weight_rules.json` | Final ECC-W table: 144,447 strict weighted improvements |
| `copy_aware/ecc_kingston_rules.json` | Final ECC-K table: 136,385 strict serial-duration improvements |
| `copy_aware/recovery_manifest.json` | Pins the source hash used to recover final copy-aware groups and minimal rules |
| `rules_minimal.json` | Historical 17,417-entry minimal table; contains no copy operations; used by the original census, not the final source's minimal subset |
| `ecc_groups.json` | Historical 10,670-group table; do not substitute it for the final copy-aware groups |
| `ecc_runtime_rules.json` | Historical 89,586-entry runtime table, no copy; earlier 100-circuit ECC experiment |
| `rules_size3.json` | Separate bounded size-three extraction, 2,872 entries; differs from filtering the full source by size |
| `rules_stats.json`, `rules_size3_stats.json` | Preserved extraction statistics for their respective runs |

The old minimal/ECC tables are retained in place because historical workers and module defaults
refer to them. Their historical role is explicit here rather than silently changing their meaning.
The complete source contains 3,081 size-two/three entries; the independently generated
`rules_size3.json` has 2,872. Do not replace one with the other for reproducing reported counts.

`superopt/group_rules.py` builds connected components of verified edges, separated by discard
context. `label_ecc.py` assigns structural/cost-effect labels; labels do not prove equivalence.
`prepare_copy_aware.py` pins the complete source, prepares its minimal subset and annotates
copy-aware components. `ecc_dual.py` selects representatives using only existing wires and
re-verifies all generated transformations. `ecc_lookup.py` preserves the earlier selector.

Fresh offline reproduction should use a separate output directory/checkout. Annotation can
mutate its target JSON; do not run a historical module's defaults on final tables. Final ECC
IDs are used in application logs and should be preserved when comparing results. Existing
selected tables are intentionally not overwritten by `python -m superopt.ecc_dual`.
