# Census and independent recheck

- `results/qiskit_misses.csv`: the logical miss-rate census reported in the paper, produced by
  `python experiments/qiskit_misses.py`. It covers the 538 non-redundant, context-independent
  size-two and size-three rules of `experiments/rules/rules.json`; Qiskit 2.6.2 level 3 plus its
  channel-preserving dynamic passes (`superopt/baseline.py`) misses 479 of them (89.0%),
  including 245 of 258 pure rules. It is not a hardware-level miss rate and excludes size-four
  and discarded-bit rules.
- `results/qiskit_misses_size4.csv`: the same check on size-four rules (not used in the report).
- `results/recheck_rules.log`: the independent recheck of 8,081 rules (all 3,081 size-two and
  size-three rules and 5,000 randomly chosen size-four rules) with `benchmarks/program_sim.py`,
  which shares no code with the verifier. Regenerate with `python experiments/recheck_rules.py`.
