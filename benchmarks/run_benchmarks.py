"""Compare compilers on the 15 dynamic-circuit benchmarks. Run from the repo root:

    python benchmarks/run_benchmarks.py            # ~5-10 min, writes experiments/benchmarks.csv
    python benchmarks/run_benchmarks.py --quick    # no Aer simulation, seconds

Pipelines (every output ends in IBM's gate set rz, sx, x, cx, so durations are comparable):
  o3        Qiskit 2.6.2 level 3 (best of 3 seeds)
  o3_dyn    superopt.baseline.baseline_dynamic: level 3 + RemoveResetInZeroState +
            ResetAfterMeasureSimplification (the "applicable dynamic-circuit
            simplifications" baseline)
  rules     level 3 into Clifford+T (h s sdg x z t tdg rz cx), our DynamicRulesPass with
            experiments/rules/rules.json, then level 3 into the IBM gate set
  full      starting from the better of `rules` and `o3_dyn`, the whole-program prototype in benchmarks/dynopt.py (known values,
            dead code, if-cleanup, reset trade when faster, Pauli corrections deferred to
            classical post-processing)

Checks: every output is compared EXACTLY with the original program (start |0..0>, bits 0,
distribution of all classical bits; for deferred corrections the post-processing is
applied first), and every rule window the pass applied is re-verified (check_windows).
"""
import csv
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.append(ROOT)

import numpy as np  # noqa: E402
from qiskit import transpile  # noqa: E402
from qiskit.quantum_info import hellinger_fidelity  # noqa: E402
from qiskit.transpiler import PassManager  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402

from benchmarks import suite  # noqa: E402
from dynopt import (defer_pauli_corrections, dyn_optimize, post_counts, post_dist,  # noqa: E402
                    reset_after_measure_to_cond_x)
from metrics import (IBM, SHOTS, back_to_original_bits, best_transpile, counts_of,  # noqa: E402
                     dist_to_counts_dict, duration, fresh_bits, noise_model, rewrites_a_bit,
                     with_idle_noise)
from program_sim import output_distribution  # noqa: E402
from superopt.baseline import baseline_dynamic  # noqa: E402
from superopt.reverify import check_windows  # noqa: E402
from superopt.rewrite_pass import DynamicRulesPass  # noqa: E402

warnings.filterwarnings("ignore")
RULES = os.path.join(ROOT, "experiments", "rules", "rules.json")
CLIFFORD_T = ["h", "s", "sdg", "x", "z", "t", "tdg", "rz", "cx", "measure", "reset", "if_else"]
# A Clifford-only basis (h s sdg x z cx) makes level 2/3 fail ("Unable to translate") on 8 of
# these 15 circuits, so the rules pass runs on Clifford+T; gates outside its set are opaque.


def o3_dyn(c):
    outs = [best_transpile(baseline_dynamic(c, seed=s, initially_zero=True, basis_gates=IBM)) for s in range(3)]
    return min(outs, key=duration)


def rules(c, rule_pass):
    best, best_n = None, 0
    for s in range(3):
        o3 = transpile(c, basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=s)
        pm = PassManager([rule_pass])
        out = pm.run(o3)
        log = pm.property_set["dynamic_rules_log"] or []
        assert check_windows(log), "a rule window failed re-verification"
        out = best_transpile(out)
        if best is None or duration(out) < duration(best):
            best, best_n = out, len(log)
    return best, best_n


def full(start):
    opt = start
    for _ in range(2):
        opt = best_transpile(dyn_optimize(opt, assume_zero_start=True, bits_zero_start=True, classical_output=True))
    tr = best_transpile(reset_after_measure_to_cond_x(opt))
    if duration(tr) < duration(opt):
        opt = tr
    d = defer_pauli_corrections(opt)
    if d is not None and d[1].n_corrections > 0:
        dc = best_transpile(dyn_optimize(d[0], assume_zero_start=True, bits_zero_start=True, classical_output=True))
        return dc, d[1]
    return opt, None


def fidelities(sim, variants, ideal, m):
    runs, lasts = [], []
    for x in [c for _, c, _ in variants] + [with_idle_noise(c) for _, c, _ in variants]:
        fb = fresh_bits(x)                         # Aer readout-error work-around
        runs.append(fb[0] if fb else x)
        lasts.append(fb[1] if fb else None)
    res = sim.run(runs, shots=SHOTS).result()
    for j, x in enumerate(runs):
        assert not (res.results[j].metadata.get("measure_sampling") and rewrites_a_bit(x))
    out = []
    for i, (_, _, post) in enumerate(variants):
        fs = []
        for j in (i, i + len(variants)):
            counts = res.get_counts(j)
            if lasts[j] is not None:
                counts = back_to_original_bits(counts, lasts[j], m)
            if post is not None:
                counts = post_counts(counts, post, m)
            fs.append(hellinger_fidelity(dist_to_counts_dict(ideal, m),
                                         {k.replace(" ", ""): v for k, v in counts.items()}))
        out.append(fs)
    return out


def main(quick=False):
    rule_pass = DynamicRulesPass(RULES)
    sim = AerSimulator(noise_model=noise_model(), seed_simulator=11, enable_truncation=False)
    rows = []
    for name, circ in suite():
        n, m = circ.num_qubits, circ.num_clbits
        ideal = output_distribution(circ, n, m)
        r, n_rules = rules(circ, rule_pass)
        base_dyn = o3_dyn(circ)
        f, post = min((full(r), full(base_dyn)), key=lambda fp: duration(fp[0]))
        variants = [("o3", best_transpile(circ), None), ("o3_dyn", base_dyn, None),
                    ("rules", r, None), ("full", f, post)]
        for label, c, p in variants:
            out = output_distribution(c, n, m)
            if p is not None:
                out = post_dist(out, p)
            assert np.allclose(out, ideal, atol=1e-9), f"{name} {label}: output changed"
        fids = [[float("nan")] * 2] * len(variants) if quick else fidelities(sim, variants, ideal, m)
        for (label, c, p), (F, Fi) in zip(variants, fids):
            row = dict(benchmark=name, pipeline=label, **counts_of(c), duration_ns=round(duration(c)),
                       F=round(F, 4), F_idle=round(Fi, 4), rule_rewrites=n_rules if label == "rules" else "",
                       post_processing=p is not None, exact_equivalent=True)
            rows.append(row)
            print(f"{name:20} {label:7} cx={row['cx']:3} sx/x={row['sx/x']:3} meas={row['meas']:2} "
                  f"reset={row['reset']:2} if={row['if_blocks']:2}  {row['duration_ns']:6} ns  "
                  f"F={row['F']:.4f}  F_idle={row['F_idle']:.4f}", flush=True)
    os.makedirs(os.path.join(ROOT, "experiments"), exist_ok=True)
    path = os.path.join(ROOT, "experiments", "benchmarks_quick.csv" if quick else "benchmarks.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tot = {p: sum(r["duration_ns"] for r in rows if r["pipeline"] == p) for p in ("o3", "o3_dyn", "rules", "full")}
    print("\ntotal duration (ns):", tot)
    print(f"full vs o3_dyn: {100 * (1 - tot['full'] / tot['o3_dyn']):.0f}% shorter;  wrote {path}")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
