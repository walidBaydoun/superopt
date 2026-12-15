# Earlier 15-benchmark Kingston study

These are the original `benchmarks.csv`, `noise_sweep.csv`, copy-latency notes, rule-family
counts and Fig. 2/3 artwork from the earlier report. The matching report source, bibliography
and self-contained figure copies are preserved under `archive/report_15/`.

`python benchmarks/run_benchmarks.py --quick` or `--sweep` writes results here;
`python experiments/plot_fig2.py` and `plot_fig3.py` regenerate these figures here.
`python experiments/rules_fired.py` regenerates the earlier family census here.

The 15-circuit noise sweep does not belong to the 100-circuit final evaluation. Its 45%
combined duration improvement and 0.934→0.959 fidelity are historical findings; use the
100-circuit report for the submission's principal results.
