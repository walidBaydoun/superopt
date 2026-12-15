# Historical evidence retained for review

No code or database was discarded during reorganization. Files here are superseded or
exploratory and are not inputs to the final 100-benchmark evaluation.

| Path | Why archived / dependencies |
|---|---|
| `qiskit_gaps/` | First exploratory study: generic measurement/reset timing, no-copy enumeration. Its scripts import one another locally; retained together so those dependencies remain available. Run from that directory. |
| `root_bench_results.csv` | Loose root-level exploratory results; no active source references this path. Historical scripts using a relative `bench_results.csv` remain together under `qiskit_gaps/`. |
| `experiments/isolated_benchmarks_lowmem/` | Earlier extended complete/minimal comparison, preserved per-benchmark records |
| `experiments/isolated_benchmarks_ecc/` | Earlier ECC lookup comparison and failure record |
| `experiments/ecc_logged/` | Earlier logged ECC experiment; per-application evidence retained even where empty log files are identical |
| `experiments/extended_comparison.csv`, `comparison_with_ecc.csv` | Earlier aggregated comparisons, distinct from final native-device seven-arm evaluation |
| `experiments/kingston_recovered_logs/` | Earlier five-arm recovered logs and family plots, not newly generated measurements |
| `recorded/` | Explicitly manual transcriptions of prior displayed aggregates; cannot reconstruct individual observations |
| `report_15/` | Earlier report PDF, LaTeX, bibliography and embedded figures; source still compiles relative to its own folder |
| `report_drafts/` | Earlier methods draft; not included by any active TeX source |

Three source duplicates in the exploratory study (`benchmarks.py`, `dynsim2.py`,
`aer_readout_bug.py`) are retained because the archived scripts import them by local name.
Earlier standalone report figures are also duplicated intentionally to preserve that report's
build. The duplicate `extended_comparison.csv` is retained with the originating run as evidence.

`experiments/colab/` remains in place as historical worker source. It contains original
Colab-specific paths and references to earlier runner APIs; it is not a supported entry point
for the final evaluation. Use `benchmarks/run_extended_100.py` instead. The standalone
`benchmarks/run_ecc_kingston.py` and log recovery utilities are also retained for the earlier
five-arm experiment; they do not recreate the seven-arm final evaluation by themselves.
