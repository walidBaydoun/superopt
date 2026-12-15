# Historical Colab workers

These original scripts supported earlier complete/minimal and ECC lookup comparisons,
now archived under `archive/experiments/`. They assume `/content/superopt`, Drive/output
paths and the runner APIs present in those experiments. They have been retained as source
evidence and are not claimed to work against the final runner API. In particular, earlier
`b.rules`, `b.o3_dyn`, `b.duration` and related helpers are no longer exported under those names.

For the final 100-benchmark experiment use `benchmarks/run_extended_100.py`, which imports
the maintained shared implementations and uses local checkpoint paths. No final data depends
on executing these historical workers.
