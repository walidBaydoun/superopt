"""Compare compilers on the 15 dynamic-circuit benchmarks, all on ONE device model:
IBM Kingston (Heron r2), calibration snapshot 2026-04-15 (see benchmarks/hardware.py).

Run from the repo root:
    python benchmarks/run_benchmarks.py --quick          # durations + exact checks only
    python benchmarks/run_benchmarks.py                  # + noisy Aer fidelity (~10-15 min)
    python benchmarks/run_benchmarks.py --copy-ns 300    # other copy latency (default 600)
    python benchmarks/run_benchmarks.py --sweep          # + measurement-error sweep
                                                         #   -> experiments/checkpoints/benchmarks_15/noise_sweep.csv
    python benchmarks/run_benchmarks.py --sweep-only     # only the sweep (leaves benchmarks.csv)

Extra row `o3_4_rules_raw` (a record, not a pipeline): the rules output BEFORE the
"keep only if faster" check, so the rules' changes can be reported even when duration did
not improve. The `o3_4_rules` row says in `rules_kept` whether it was kept.

Pipelines - each row builds on the previous one. Every row ends with the SAME final step:
Qiskit level 3 onto the Kingston chip (layout, routing, cz gate set), best of 3 seeds, then
Qiskit's 4 unused dynamic-circuit passes (except the plain `o3` row).
  o3          Qiskit 2.6.2 level 3 onto Kingston
  o3_4        o3 + RemoveResetInZeroState, RemoveFinalReset, OptimizeSwapBeforeMeasure,
              ResetAfterMeasureSimplification (kept only if faster). THE BASELINE.
  o3_4_rules  + our DynamicRulesPass (experiments/rules/rules.json), kept only if faster
  full        + the whole-program methods (benchmarks/dynopt.py), the rules retried in
              between, and repeated measurement -> classical copy; fastest order kept
              (column winning_order). Never slower than o3_4_rules.

Checks: every final, device-mapped circuit is compared EXACTLY with the original program
(start |0..0>, bits 0, distribution of all classical bits; post-processing applied first
where corrections were deferred). Every rule window the pass applied is re-verified.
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
from qiskit.transpiler.passes import (OptimizeSwapBeforeMeasure, RemoveFinalReset,  # noqa: E402
                                      RemoveResetInZeroState, ResetAfterMeasureSimplification)
from qiskit_aer import AerSimulator  # noqa: E402

import hardware as hw  # noqa: E402
from benchmarks import suite  # noqa: E402
from dynopt import (defer_pauli_corrections, dyn_optimize, post_counts, post_dist,  # noqa: E402
                    repeated_measure_to_copy, reset_after_measure_to_cond_x)
from metrics import IBM, best_transpile  # noqa: E402   (logical-stage helpers only)
from metrics import duration as logical_duration  # noqa: E402
from program_sim import output_distribution  # noqa: E402
from superopt.qiskit_fixes import ResetAfterMeasureSimplificationFixed  # noqa: E402  (Qiskit 2.6.2 bug fix)
from superopt.reverify import check_windows  # noqa: E402
from superopt.rewrite_pass import DynamicRulesPass  # noqa: E402

warnings.filterwarnings("ignore")
RESULTS = os.path.join(ROOT, "experiments", "checkpoints", "benchmarks_15")
RULES = os.path.join(ROOT, "experiments", "rules", "rules.json")
CLIFFORD_T = ["h", "s", "sdg", "x", "z", "t", "tdg", "rz", "cx", "measure", "reset", "if_else"]
# A Clifford-only basis (h s sdg x z cx) makes level 2/3 fail ("Unable to translate") on 8 of
# these 15 circuits, so the rules pass runs on Clifford+T; gates outside its set are opaque.
SHOTS = 20000
SWEEP_PM = (0.005, 0.01, 0.02, 0.05)
SWEEP_SEEDS = (1, 2, 3, 4, 5)
SEED_STRIDE = 1_000_003   # Aer seeds shot i with seed + i, so seeds 1, 2, 3 would share almost all
                          # shots on dynamic circuits; seed k uses k * SEED_STRIDE (> shots) instead
SWEEP_SHOTS = 8192

# ---------- logical stage (before the common final step onto the device) ----------


def logical_o3_4(c):
    """Level 3 + the 4 passes, still in logical qubits (input to the rules pass)."""
    def one(seed):
        base = transpile(c, basis_gates=IBM, optimization_level=3, seed_transpiler=seed)
        own = best_transpile(PassManager([RemoveResetInZeroState(), RemoveFinalReset(),
                                          OptimizeSwapBeforeMeasure()]).run(base))
        alt = best_transpile(PassManager([ResetAfterMeasureSimplificationFixed()]).run(own))
        return alt if logical_duration(alt) < logical_duration(own) else own
    return min((one(s) for s in range(3)), key=logical_duration)


def apply_rules(c, rule_pass):
    """Our DynamicRulesPass: to Clifford+T, rules, back to logical IBM gates."""
    best = None
    for s in range(3):
        ct = transpile(c, basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=s)
        pm = PassManager([rule_pass])
        out = pm.run(ct)
        log = pm.property_set["dynamic_rules_log"] or []
        assert check_windows(log), "a rule window failed re-verification"
        out = best_transpile(out)
        if best is None or logical_duration(out) < logical_duration(best[0]):
            best = (out, len(log))
    return best


def methods(start):
    opt = start
    for _ in range(2):
        opt = best_transpile(dyn_optimize(opt, assume_zero_start=True, bits_zero_start=True, classical_output=True))
    tr = best_transpile(reset_after_measure_to_cond_x(opt))
    if logical_duration(tr) < logical_duration(opt):
        opt = tr
    d = defer_pauli_corrections(opt)
    if d is not None and d[1].n_corrections > 0:
        dc = best_transpile(dyn_optimize(d[0], assume_zero_start=True, bits_zero_start=True, classical_output=True))
        return dc, d[1]
    return opt, None


def logical_candidates(starts, passes):
    """(name, logical circuit, post) for every order we try."""
    cands = []
    for sname, start in starts.items():
        m, post = methods(start)
        cands.append((f"{sname} -> methods", m, post))
        for pname, rp in passes.items():
            r2 = apply_rules(m, rp)[0]
            if post is None:
                cands.append((f"{sname} -> methods -> rules({pname}) -> methods", *methods(r2)))
            else:
                cands.append((f"{sname} -> methods -> rules({pname})", r2, post))
    with_copy = []
    for name, c, post in cands:
        cc = repeated_measure_to_copy(c)
        if any(i.operation.name == "store" for i in cc.data):
            with_copy.append((name + " -> copy", cc, post))
    return cands + with_copy


# ---------- checks and measurements on the device-mapped circuit ----------


def exact_ok(mapped, post, ideal):
    small, _ = hw.compact(mapped)
    assert small.num_qubits <= 10, "too many qubits for the exact check"
    out = output_distribution(small, small.num_qubits, small.num_clbits)
    if post is not None:
        out = post_dist(out, post)
    return bool(np.allclose(out, ideal, atol=1e-9))


def fidelity_pair(mapped, post, ideal, m, t_copy, readout=None, seed=11, shots=SHOTS):
    """(F, F_idle) for one device-mapped circuit."""
    small, phys = hw.compact(mapped)
    sim = AerSimulator(noise_model=hw.noise_model(phys, readout), seed_simulator=seed, enable_truncation=False)
    ideal_counts = {format(v, f"0{m}b"): float(p) for v, p in enumerate(ideal) if p > 1e-12}
    fs = []
    for circ in (small, hw.with_idle_noise(small, phys, t_copy)):
        fb = hw.fresh_bits(circ)                     # Aer readout-error work-around
        counts = sim.run(fb[0] if fb else circ, shots=shots).result().get_counts()
        if fb:
            counts = hw.back_to_original_bits(counts, fb[1], m)
        if post is not None:
            counts = post_counts(counts, post, m)
        fs.append(hellinger_fidelity(ideal_counts, {k.replace(" ", ""): v for k, v in counts.items()}))
    return fs


def fidelities(variants, ideal, m, t_copy):
    return [fidelity_pair(mapped, post, ideal, m, t_copy) for _, mapped, post in variants]


def _key(mapped, t_copy):
    """Pick the fastest; ties broken by total operation count (same rule as before)."""
    c = hw.counts_of(mapped)
    return (hw.duration(mapped, t_copy), sum(c[k] for k in ("cz", "sx/x", "meas", "reset", "copy", "cond_ops", "if_blocks")))


def build_variants(circ, rule_pass, passes, t_copy):
    """The four pipelines (unchanged) plus the raw rules output. Returns (variants, info)."""
    o3 = hw.to_device(circ, with_own_passes=False)
    o3_4 = hw.to_device(circ)
    lb4 = logical_o3_4(circ)
    lr, n_rules = apply_rules(lb4, rule_pass)
    raw = hw.to_device(lr)
    kept = hw.duration(raw) < hw.duration(o3_4)
    o3_4_rules, lr_used = (raw, lr) if kept else (o3_4, lb4)
    best = ("(no change)", o3_4_rules, None)
    for cname, c, post in logical_candidates({"o3_4_rules": lr_used, "o3_4": lb4}, passes):
        mapped = hw.to_device(c)
        if _key(mapped, t_copy) < _key(best[1], t_copy):
            best = (cname, mapped, post)
    variants = [("o3", o3, None), ("o3_4", o3_4, None), ("o3_4_rules", o3_4_rules, None),
                ("full", best[1], best[2]), ("o3_4_rules_raw", raw, None)]
    return variants, dict(n_rules=n_rules, kept=kept, order=best[0])


def noise_sweep(all_variants, path):
    """Fig. 3 data: readout error pm in SWEEP_PM on top of Kingston gate noise, 5 simulator
    seeds, 8192 shots, pipelines o3, o3_4, o3_4_rules, full."""
    rows = []
    for name, (variants, ideal, m) in all_variants.items():
        for label, mapped, post in variants:
            if label == "o3_4_rules_raw":
                continue
            for pm in SWEEP_PM:
                for seed in SWEEP_SEEDS:
                    sim_seed = seed * SEED_STRIDE
                    F, Fi = fidelity_pair(mapped, post, ideal, m, hw.T_COPY, readout=pm, seed=sim_seed, shots=SWEEP_SHOTS)
                    rows.append(dict(benchmark=name, pipeline=label, pm=pm, seed=seed, simulator_seed=sim_seed,
                                     F=round(F, 5), F_idle=round(Fi, 5)))
            print(f"  sweep {name:20} {label:10} done", flush=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} runs)")


def main(quick=False, copy_ns=600.0, sweep=False, sweep_only=False):
    t_copy = copy_ns * 1e-9
    hw.T_COPY = t_copy
    rule_pass = DynamicRulesPass(RULES)
    passes = {"all": rule_pass, "no_trades": DynamicRulesPass(RULES, kinds=("pure", "secondary"))}
    print(f"device: {hw.BACKEND.name} (Heron r2), calibration snapshot {hw.SNAPSHOT}; "
          f"feed-forward {hw.T_FF * 1e9:.0f} ns, copy {copy_ns:.0f} ns\n")
    rows, all_variants = [], {}
    part = os.environ.get("SWEEP_PART")            # "k/N": this process does benchmarks k, k+N, ...
    for idx, (name, circ) in enumerate(suite()):
        if sweep_only and part and idx % int(part.split("/")[1]) != int(part.split("/")[0]):
            continue
        n, m = circ.num_qubits, circ.num_clbits
        ideal = output_distribution(circ, n, m)
        variants, info = build_variants(circ, rule_pass, passes, t_copy)
        for label, mapped, post in variants:
            assert exact_ok(mapped, post, ideal), f"{name} {label}: output changed"
        all_variants[name] = (variants, ideal, m)
        if sweep_only:
            continue
        fids = [[float("nan")] * 2] * len(variants) if quick else fidelities(variants, ideal, m, t_copy)
        for (label, mapped, post), (F, Fi) in zip(variants, fids):
            row = dict(benchmark=name, pipeline=label, **hw.counts_of(mapped),
                       duration_ns=round(hw.duration(mapped, t_copy) * 1e9),
                       F=round(F, 4), F_idle=round(Fi, 4),
                       rule_rewrites=info["n_rules"] if label in ("o3_4_rules", "o3_4_rules_raw") else "",
                       rules_kept=info["kept"] if label == "o3_4_rules" else "",
                       post_processing=post is not None, exact_equivalent=True,
                       winning_order=info["order"] if label == "full" else "")
            rows.append(row)
            print(f"{name:20} {label:14} cz={row['cz']:3} meas={row['meas']:2} (mid {row['mid_meas']:2}) "
                  f"cond={row['cond_ops']:2}  |  depth={row['depth']:3} sx/x={row['sx/x']:3} reset={row['reset']:2} "
                  f"copy={row['copy']:2} if={row['if_blocks']:2} {row['duration_ns']:6} ns  "
                  f"F={row['F']:.4f} F_idle={row['F_idle']:.4f}  {row['winning_order']}", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    if sweep_only:
        suffix = f"_part{part.split('/')[0]}" if part else ""
        noise_sweep(all_variants, os.path.join(RESULTS, f"noise_sweep{suffix}.csv"))
        return
    path = os.path.join(RESULTS, "benchmarks_quick.csv" if quick else "benchmarks.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\ntotals over the 15 benchmarks (proposal metrics first, duration extra):")
    print(f"{'pipeline':16} {'CZ':>5} {'meas':>5} {'mid':>5} {'cond':>5} | {'duration ns':>11}")
    tot = {}
    for p in ("o3", "o3_4", "o3_4_rules", "full", "o3_4_rules_raw"):
        r = [x for x in rows if x["pipeline"] == p]
        t = {k: sum(x[k] for x in r) for k in ("cz", "meas", "mid_meas", "cond_ops", "duration_ns")}
        tot[p] = t
        print(f"{p:16} {t['cz']:5} {t['meas']:5} {t['mid_meas']:5} {t['cond_ops']:5} | {t['duration_ns']:11}")
    d = {p: tot[p]["duration_ns"] for p in tot}
    print(f"vs baseline o3_4: rules {100 * (1 - d['o3_4_rules'] / d['o3_4']):.0f}% shorter, "
          f"full {100 * (1 - d['full'] / d['o3_4']):.0f}% shorter;  wrote {path}")
    if sweep:
        noise_sweep(all_variants, os.path.join(RESULTS, "noise_sweep.csv"))


if __name__ == "__main__":
    ns = 600.0
    if "--copy-ns" in sys.argv:
        ns = float(sys.argv[sys.argv.index("--copy-ns") + 1])
    main(quick="--quick" in sys.argv, copy_ns=ns, sweep="--sweep" in sys.argv,
         sweep_only="--sweep-only" in sys.argv)
