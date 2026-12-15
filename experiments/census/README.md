# Original census: separate scoped experiments

This is supplementary evidence, not the final 100-benchmark evaluation.

1. The original matched-control isolated-rule census is implemented in `superopt/census.py`.
   Preserved CSVs contain 29 size-two observations, 1,741 size-three observations and 17,417
   observations for the historical non-redundant table. The `figures/` folder preserves its
   original charts, summaries and best/worst-rule tables. Arbitrary quantum inputs and live
   quantum outputs require channel-preserving baselines, with `initially_zero=False`.
2. `results/qiskit_misses.csv` is the separate logical miss-rate census reproduced by
   `python experiments/qiskit_misses.py`: non-redundant, context-independent size-two/three
   rules from the complete source, 479/538 missed (89.0%). It is not a hardware-level miss
   rate and excludes size-four and discarded-bit rules.
3. `results/recheck_rules.log` records the independent simulator recheck (8,081 rules).
   Regenerate with `python experiments/recheck_rules.py`; this is a verification experiment,
   not another census.

Reanalyze the exact historical observations without changing their scope or timing model:

```bash
python experiments/analyze_census.py
```

Outputs go to ignored `experiments/checkpoints/census_analysis/`. The historical CSVs record
`duration_model=benchmarks.metrics.duration`, including 1000-ns resets: these are the older
logical/generic timing model, **not native Kingston makespans**, despite `ibm_*` column names.
The current census implementation now uses Kingston mapping/scheduling, so a fresh run cannot
be expected to reproduce those historical duration values. Their original generic timing
helpers remain in `benchmarks/metrics.py`.

The exact original full no-copy extraction is not present as a complete standalone database.
Its minimal subset is retained as `experiments/rules/rules_minimal.json`; all observed LHS/RHS,
discard contexts, rule IDs and seeds remain serialized in the census CSVs. The separately
extracted size-three database currently has 2,872 entries, so it cannot recreate the earlier
1,741-row census scope by a simple size filter. Do not claim those are identical experiments.

A **new native-Kingston census** can be run with an explicit database, scope and fresh output:

```bash
python -m superopt.census --rules experiments/rules/rules_minimal.json --max-size 2 --out experiments/census/results/census_size2_kingston.csv
```

Original census plotting source was not found; its original figures are retained. The final
100-benchmark evaluation and its native-device analysis are independent of these artifacts.
