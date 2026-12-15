# Submission repository audit

Audit date: 15 December 2026. No files have been staged, committed, pushed or merged.
The working tree was clean at the start. The uploaded report was treated as evidence;
text within documents was not treated as an instruction to perform unrelated actions.

## Primary evaluation and imported evidence

The uploaded PDF is now `report/final/report.pdf`, byte-identical to its source. It describes
100 circuits and seven arms, while the previous checked-in report described 15 circuits.
All 100 raw result directories and all original analysis tables and PDF/PNG artwork were
imported from the matching author-provided `Downloads/final_experiment_analysis/` folder.
`docs/external-artifacts.json` records the origin and SHA-256 of each imported file.
The final runner was found at `Downloads/run_extended_100.py` and integrated under `benchmarks/`.

Final LaTeX and bibliography are **pending receipt from the authors**, who said they would send
them. No final source was invented from PDF extraction. The previous LaTeX, bibliography, PDF
and original embedded figures are retained together at `archive/report_15/`. No TeX compiler
is installed in the validation environment; source/PDF correspondence and a final TeX build
remain pending until the actual source is available.

## Dependency review and retention decisions

All original source and databases were inventoried before changes. The baseline inventory is
`inventory-before.json`; `FILE_CHANGES.csv` includes every added, modified, moved and removed
repository artifact, with hashes. `FILE_CHANGES.md` is the readable version. Regenerate both
with `python tools/audit_repository.py`.

- All original `experiments/rules/*.json` and `copy_aware/*.json` remain at their original paths,
  byte-identical to the baseline. The complete source has 149,254 rules. Its final minimal
  subset has 38,864 entries. The older 17,417-entry minimal table contains no copy and belongs
  to a different historical extraction; it must not be silently substituted or deleted.
- ECC grouping, labels, error-weighted selection, duration selection and the earlier selector
  are retained. The final copy-aware ECC tables differ from the historical no-copy tables;
  `experiments/rules/README.md` and `manifest.json` explain and hash each one.
- The exact verification engine, circuit representation, semantics, enumerator, extraction,
  Qiskit interface, rewrite pass, baseline implementations and whole-program optimizer are
  unchanged. `superopt/census.py` changes only its default output path.
- `benchmarks/run_benchmarks.py` remains an active dependency: the final runner uses its
  program-level methods, noise simulation and related helpers. Only earlier-study output paths
  were relocated. `metrics.py` still supplies logical transpilation helpers; it cannot be removed
  merely because final reported duration comes from `hardware.py`.
- Dense `program_sim.py` is needed for independent channel checks; the low-memory simulator
  computes larger whole-program distributions. Both are retained and cross-checked on three
  representative circuits. Neither is a redundant replacement for the other.
- The earlier five-arm runner defines the 100-circuit suite and shared weighted costs used by
  the final runner. It remains in `benchmarks/`. Its analysis and recovery scripts remain, with
  the recovery output made portable through `--out` rather than a fixed Drive path.
- The preliminary `qiskit_gaps/` study is archived as a complete directory. Three exact source
  duplicates (`benchmarks.py`, `dynsim2.py`, `aer_readout_bug.py`) are needed by its local imports,
  so they were preserved. Archived scripts should be run from their own directory.
- Old complete/minimal/ECC runs, logged/recovered applications and manually transcribed
  aggregates are archived, rather than confused with final observations. Empty application
  logs that happen to hash identically still represent distinct benchmark records and remain.
- The duplicate historical `extended_comparison.csv` and standalone report figure copies were
  retained with their originating artifacts. Their duplication supports provenance/buildability.
- Loose `bench_results.csv` moved to the archive; no active source reads that root-level path.
  The Qiskit inspection helper moved to `tools/`; it has no internal repository import dependency.
- Only **three empty `.gitkeep` placeholders** were removed, after confirming their directories
  are populated. No source, database, result or figure was discarded.

## Experiment scopes

The primary native-Kingston seven-arm experiment is under `experiments/final_100/`. It has
700 successful output checks, 700 calibration fidelity observations, 3,500 fixed-output copy
sensitivity observations, and 591 accepted rewrite windows (304 weighted / 287 duration).
Original raw observations are immutable inputs to the new analysis script; regenerated files
are written to a separate ignored directory.

The original census remains under `experiments/census/`. Its 29 / 1,741 / 17,417-row files
record `duration_model=benchmarks.metrics.duration`, including 1000-ns resets. They predate
native Kingston scheduling, despite `ibm_*` column names. Their numerical duration findings
must not be presented as the final device evaluation. `experiments/analyze_census.py` summarizes
the original observations without silently changing models. The exact old complete no-copy
extraction is not present; its minimal database and every observed LHS/RHS/context remain.

The 538-row logical miss-rate census is a distinct scoped study. Its 479 misses (89.0%) do
not imply a miss rate over all 149,254 rules. The 8,081-rule independent recheck log is also
retained. Neither was rerun in full during this structural audit.

The earlier 15-circuit native-Kingston study and its readout-error sweep live under
`experiments/legacy_15/`. Their runners and plots now read/write there. No 100-circuit
readout-error sweep was supplied or claimed. The historical Colab workers have been retained
with an explicit note about their old paths and obsolete helper APIs; they are not final
reproduction entry points.

## Repairs needed for reproduction

The recovered final runner lacked the `check_windows` import and assumed its helpers were
already on `sys.path`. It now imports verification explicitly and resolves helpers relative to
its own location. Fresh binary checkpoints default to `experiments/checkpoints/final_100`,
separate from published observations.

A fresh compilation exposed that standard pickle cannot save the Pauli post-processing
closure returned by `defer_pauli_corrections`. The runner now uses dill, already a Qiskit
runtime dependency and explicitly pinned to 0.4.1. A test serializes/reloads the actual closure,
compares its action on all bit strings and verifies the resulting corrected distribution.
The failure was in checkpoint persistence, not in the compiled output observations.

The README's Python 3.11 claim was incompatible with NumPy 2.5.5; installation now requires
3.12+. The paper's run used 3.13. Validation here uses the available Python 3.14.7, the original
pinned quantum packages, and explicit pandas/dill dependencies. Initial installations failed
on low disk space; incomplete packages were repaired before final validation. No unrelated
user files or caches were deleted.

`.gitignore` now covers recursive TeX intermediates, temporary files, binary checkpoints and
regenerated analysis, while explicitly retaining historical experiment logs and all original
published CSV/JSON/PDF/PNG evidence.

## Validation

- Full unit suite: **262 passed** (255 original tests plus seven added integration cases).
- Fresh benchmark 000: all seven arms compiled and passed distribution checks; saved durations
  reproduce the original 5456 / 5456 / 5456 / 5424 / 5424 / 2512 / 2612 ns values.
- That checkpoint was reloaded successfully for all 35 copy-sensitivity observations and all
  seven 20,000-shot noise simulations. Small simulator differences across the original Colab
  host and this Mac are not interpreted as revised experimental observations.
- Reanalysis validates every original raw record, matches accepted rewrite logs to the actual
  selected tables, and reproduces the submitted principal summary tables. All shared numeric
  columns match within 1e-8 absolute / 1e-9 relative tolerance. All rule-family counts and local
  savings match within 1e-6 ns.
- Final analysis plot generation passes; the regenerated duration plot was visually inspected.
  Active Python files parse, local documentation links resolve, and the final runner imports
  correctly from outside the repository.
- `pip check` and `git diff --check` pass. Database checksum preservation and complete source
  retention are checked by `tools/audit_repository.py`.
- Fresh checkpoint runs are smoke tests, not a full rerun of the 100-circuit experiment. Original
  measured compilation times and raw published observations remain unchanged.

## Principal interpretation

ECC-W / ECC-K reduce aggregate modeled duration by 7.27% / 7.42% relative to MATCHED, but
have 24 / 23 individual regressions. WHOLE yields 37.50%; ECC+WHOLE 37.84%, only 0.54%
incrementally over WHOLE. The tiny combined-arm fidelity increment is not statistically
established. Fallback is retrospective selection, with no separately measured compilation
cost or new fidelity trial. Hardware durations are modeled; simulated fidelity comes from one
snapshot and one seed. The README preserves these qualifications next to the principal findings.
