
import os
import sys
import csv
import json
import gc
import time

from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["QISKIT_NUM_PROCS"] = "1"

ROOT = Path("/content/superopt")
os.chdir(ROOT)

sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT))

import numpy as np
import run_benchmarks as b

# Use the validated low-memory simulator
from program_sim_lowmem import output_distribution

b.output_distribution = output_distribution

from benchmarks import (
    teleport_chain,
    iterative_phase_estimation,
    dynamic_ghz,
    repetition_memory,
    random_dynamic
)

# =============================================
# Benchmark specifications
# =============================================

specs = []

for h in range(1, 5):
    for reuse in (True, False):

        name = f"teleport_chain_{h}"

        if not reuse:
            name += "_no_reset"

        specs.append((
            name,
            "teleportation",
            teleport_chain,
            (h, reuse)
        ))

for bits in (3, 4, 5):
    for phase in (1, 2, 2**(bits-1), 2**bits-1):

        name = f"iterative_qpe_{bits}"

        if phase != 2**bits-1:
            name += f"_phase_{phase}"

        specs.append((
            name,
            "iqpe",
            iterative_phase_estimation,
            (bits, phase)
        ))

for n in range(3, 7):

    specs.append((
        f"dynamic_ghz_{n}",
        "ghz",
        dynamic_ghz,
        (n,)
    ))

for rounds in range(1, 7):

    specs.append((
        f"repetition_{rounds}rounds",
        "repetition",
        repetition_memory,
        (rounds,)
    ))

for n in (4, 5, 6, 7, 8):
    for depth in (24, 48):
        for seed in range(100, 107):

            specs.append((
                f"random_n{n}_d{depth}_s{seed}",
                "random",
                random_dynamic,
                (n, depth, seed, 2)
            ))

assert len(specs) == 100

# =============================================
# Construct one benchmark only
# =============================================

index = int(sys.argv[1])

name, family, builder, args = specs[index]

circuit = builder(*args)

n = circuit.num_qubits
m = circuit.num_clbits

print(f"Benchmark: {name}", flush=True)
print(f"Qubits: {n}, classical bits: {m}", flush=True)

ideal = output_distribution(circuit, n, m)

rows = []


def record(label, qc, hits=None, runtime_ms=None):

    actual = output_distribution(qc, n, m)

    assert np.allclose(
        actual,
        ideal,
        atol=1e-9,
        rtol=0
    ), f"Output changed: {label}"

    row = {
        "benchmark": name,
        "family": family,
        "qubits": n,
        "classical_bits": m,
        "pipeline": label,

        **b.counts_of(qc),

        "duration_ns": float(b.duration(qc)),

        "rule_rewrites": hits,

        "rule_pipeline_ms": runtime_ms,

        "output_match": True
    }

    rows.append(row)

    print(
        f"{label}: {row['duration_ns']} ns",
        flush=True
    )


# =============================================
# Default O3
# =============================================

print("Running O3...", flush=True)

qc = b.best_transpile(circuit)

record("o3", qc)

del qc
gc.collect()


# =============================================
# Enhanced baseline
# =============================================

print("Running enhanced baseline...", flush=True)

qc = b.o3_dyn(circuit)

record("o3_dyn", qc)

del qc
gc.collect()


# =============================================
# Matched O3 without rules
# =============================================

print("Running matched baseline...", flush=True)

best = None

for seed in range(3):

    mid = b.transpile(
        circuit,
        basis_gates=b.CLIFFORD_T,
        optimization_level=3,
        seed_transpiler=seed
    )

    out = b.best_transpile(mid)

    if best is None or b.duration(out) < b.duration(best):

        best = out

record("matched_o3", best, hits=0)

del best, mid, out
gc.collect()


# =============================================
# Complete and minimal rule databases
# =============================================

for label, minimal in [
    ("rules_complete", False),
    ("rules_minimal", True)
]:

    print(f"Loading {label}...", flush=True)

    start = time.perf_counter()

    with open(b.RULES) as f:

        entries = json.load(f)

    if minimal:

        entries = [
            r for r in entries
            if not r["redundant"]
        ]

    rule_pass = b.DynamicRulesPass(entries)

    del entries
    gc.collect()

    optimized, hits = b.rules(
        circuit,
        rule_pass
    )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    record(
        label,
        optimized,
        hits,
        elapsed
    )

    del optimized, rule_pass
    gc.collect()


# =============================================
# Save verified results
# =============================================

output = Path(os.environ.get(
    "BENCHMARK_OUTPUT",
    "/content/isolated_benchmarks_lowmem"
))

output.mkdir(
    parents=True,
    exist_ok=True
)

target = output / f"benchmark_{index:03d}.csv"

temporary = target.with_suffix(".tmp")

with temporary.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0])
    )

    writer.writeheader()

    writer.writerows(rows)

temporary.replace(target)

print("Saved:", target, flush=True)
