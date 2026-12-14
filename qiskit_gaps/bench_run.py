"""Real improvements on realistic dynamic circuits.

Pipelines:
  qiskit   : Qiskit 2.6.2 transpile(..., optimization_level=3), IBM gate set (rz, sx, x, cx)
  +own     : BASELINE 2: level 3 + the 4 passes Qiskit ships but never runs at level 3
             (RemoveResetInZeroState, RemoveFinalReset, OptimizeSwapBeforeMeasure, and
             ResetAfterMeasureSimplification when it makes the schedule shorter)
  rows below are OURS (each builds on the previous one, starting from plain level 3):
  +dynopt  : qiskit, then dynopt (rules R1-R10), then level 3 again to tidy up
  +reset   : +dynopt, then 'measure; reset' -> 'measure; if(c) x' (Qiskit's own
             ResetAfterMeasureSimplification, which level 3 never runs), kept only if faster
  +defer   : previous best, then Pauli corrections moved to classical post-processing

Every output is checked EXACTLY against the original circuit (whole-program semantics:
start in |0...0>, bits 0, compare the distribution of all classical bits; for +defer the
post-processing map is applied first).

Duration model (ns, IBM-Heron-like, from Malarchick 2026 'qlin' and Shirgure et al. 2026):
  rz 0 (virtual), sx/x 32, cx 68, measure 800, reset 1000, feed-forward wait 600 after
  the condition's measurement. ASAP schedule; an if-block occupies all its qubits until its
  body ends.
Noise model (the proposal's): depolarizing 0.1% on sx/x, 1% on cx, readout error 1% on every
measurement (mid-circuit included). Hellinger fidelity to the ideal distribution -> column F.
Second noise model, column F_idle: the same, plus T1/T2 decay (thermal relaxation, T1 = T2 =
200 us; IBM quotes a median T1 of about 200 us) inserted explicitly wherever a qubit sits idle
in the same ASAP schedule as the duration column - waiting for another qubit, for a
measurement, or for feed-forward. This is what turns a shorter schedule into higher fidelity.
"""
import csv
import warnings

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import (OptimizeSwapBeforeMeasure, RemoveFinalReset, RemoveResetInZeroState,
                                      ResetAfterMeasureSimplification)
from qiskit.quantum_info import hellinger_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, thermal_relaxation_error

from benchmarks import suite
from dynopt import defer_pauli_corrections, dyn_optimize, post_counts, post_dist, reset_after_measure_to_cond_x
from dynsim2 import output_distribution

warnings.filterwarnings("ignore")
IBM = ["rz", "sx", "x", "cx", "measure", "reset", "if_else"]
DUR = {"rz": 0, "sx": 32, "x": 32, "cx": 68, "measure": 800, "reset": 1000}
T_FF = 600
T1 = T2 = 200_000.0          # ns
SHOTS = 20000


def counts_of(circ):
    c = {"cx": 0, "sx/x": 0, "meas": 0, "reset": 0, "cond_ops": 0, "if_blocks": 0}

    def walk(cc, inside):
        for inst in cc.data:
            op = inst.operation
            if op.name == "if_else":
                c["if_blocks"] += 1
                for b in op.blocks:
                    if b is not None:
                        walk(b, True)
                continue
            if op.name == "cx":
                c["cx"] += 1
            elif op.name in ("sx", "x"):
                c["sx/x"] += 1
            elif op.name == "measure":
                c["meas"] += 1
            elif op.name == "reset":
                c["reset"] += 1
            if inside and op.name not in ("rz",):
                c["cond_ops"] += 1
    walk(circ, False)
    return c


def duration(circ):
    qt = [0.0] * circ.num_qubits
    bt = [0.0] * circ.num_clbits

    def sched(cc, qmap, cmap, start_floor=0.0):
        for inst in cc.data:
            op = inst.operation
            qs = [qmap[cc.find_bit(q).index] for q in inst.qubits]
            cs = [cmap[cc.find_bit(c).index] for c in inst.clbits]
            if op.name in ("barrier", "delay"):
                continue
            if op.name == "if_else":
                ready_bits = max([bt[c] for c in cs] or [0.0])
                start = max([qt[q] for q in qs] + [ready_bits + T_FF, start_floor])
                for q in qs:
                    qt[q] = start
                end = start
                for b in op.blocks:
                    if b is None:
                        continue
                    saved = qt[:]
                    sched(b, qs, cs, start)
                    end = max(end, max(qt[q] for q in qs))
                    qt[:] = saved
                for q in qs:
                    qt[q] = end
                continue
            start = max([qt[q] for q in qs] + [start_floor])
            if op.name == "measure":
                start = max(start, bt[cs[0]])
                end = start + DUR["measure"]
                bt[cs[0]] = end
            else:
                end = start + DUR.get(op.name, 32 if op.num_qubits == 1 else 68)
            for q in qs:
                qt[q] = end

    sched(circ, list(range(circ.num_qubits)), list(range(circ.num_clbits)))
    return max(qt + bt)


def with_idle_noise(circ):
    """Copy of circ with explicit T1/T2 decay wherever a qubit waits (top level, same ASAP
    model as duration(); time inside a short if-body is not split further)."""
    out = circ.copy_empty_like()
    qt = [0.0] * circ.num_qubits
    bt = [0.0] * circ.num_clbits
    used = [False] * circ.num_qubits

    def wait(q, t):
        if used[q] and t > 1e-9:            # a qubit never touched is still |0>: decay does nothing
            out.append(thermal_relaxation_error(T1, T2, t), [q])

    for inst in circ.data:
        op = inst.operation
        qs = [circ.find_bit(q).index for q in inst.qubits]
        cs = [circ.find_bit(c).index for c in inst.clbits]
        if op.name in ("barrier", "delay"):
            out.append(inst)
            continue
        if op.name == "if_else":
            ready = max([bt[c] for c in cs] or [0.0])
            start = max([qt[q] for q in qs] + [ready + T_FF])
            end = start + max(duration(b) for b in op.blocks if b is not None)
        elif op.name == "measure":
            start = max(qt[qs[0]], bt[cs[0]])
            end = start + DUR["measure"]
            bt[cs[0]] = end
        else:
            start = max(qt[q] for q in qs)
            end = start + DUR.get(op.name, 32 if op.num_qubits == 1 else 68)
        for q in qs:
            wait(q, start - qt[q])
        out.append(inst)
        for q in qs:
            qt[q] = end
            used[q] = True
    return out


def fresh_bits(circ):
    """Work-around for a Qiskit Aer 0.18.4 bug (see aer_readout_bug.py): when Aer uses its
    'measure sampling' shortcut, readout errors of several measurements written to the SAME
    classical bit pile up (3 writes at 10% error -> 24% flipped instead of 10%). For a circuit
    without control flow we give every measurement its own bit and keep the last write of each
    original bit afterwards - exactly the original semantics. Returns (circuit, last) or None."""
    if any(getattr(i.operation, "blocks", None) for i in circ.data):
        return None
    meas = sum(1 for i in circ.data if i.operation.name == "measure")
    out = QuantumCircuit(circ.num_qubits, meas, global_phase=circ.global_phase)
    last = [None] * circ.num_clbits
    k = 0
    for inst in circ.data:
        qs = [circ.find_bit(q).index for q in inst.qubits]
        if inst.operation.name == "measure":
            out.measure(qs[0], k)
            last[circ.find_bit(inst.clbits[0]).index] = k
            k += 1
        else:
            out.append(inst.operation, qs, [])
    return out, last


def back_to_original_bits(counts, last, m):
    out = {}
    for key, v in counts.items():
        bits = key.replace(" ", "")[::-1]          # bits[k] = fresh bit k
        val = sum(int(bits[k]) << b for b, k in enumerate(last) if k is not None)
        s = format(val, f"0{m}b")
        out[s] = out.get(s, 0) + v
    return out


def rewrites_a_bit(circ):
    seen = set()
    for inst in circ.data:
        if inst.operation.name == "measure":
            c = circ.find_bit(inst.clbits[0]).index
            if c in seen:
                return True
            seen.add(c)
    return False


def noise_model(pm=0.01):
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(0.001, 1), ["sx", "x"])
    nm.add_all_qubit_quantum_error(depolarizing_error(0.01, 2), ["cx"])
    nm.add_all_qubit_readout_error(ReadoutError([[1 - pm, pm], [pm, 1 - pm]]))
    return nm


def dist_to_counts_dict(p, nbits):
    return {format(v, f"0{nbits}b"): float(pv) for v, pv in enumerate(p) if pv > 1e-12}


def best_transpile(c):
    outs = [transpile(c, basis_gates=IBM, optimization_level=3, seed_transpiler=s) for s in range(3)]
    return min(outs, key=lambda o: (duration(o), sum(counts_of(o).values())))


def qiskit_plus_own_passes(base):
    own = best_transpile(PassManager([RemoveResetInZeroState(), RemoveFinalReset(),
                                      OptimizeSwapBeforeMeasure()]).run(base))
    alt = best_transpile(PassManager([ResetAfterMeasureSimplification()]).run(own))
    return alt if duration(alt) < duration(own) else own


def main():
    sim = AerSimulator(noise_model=noise_model(), seed_simulator=11)
    rows = []
    for name, circ in suite():
        n, m = circ.num_qubits, circ.num_clbits
        ideal = output_distribution(circ, n, m)
        base = best_transpile(circ)
        opt = base
        for _ in range(2):
            opt = dyn_optimize(opt, assume_zero_start=True, bits_zero_start=True, classical_output=True)
            opt = best_transpile(opt)
        variants = [("qiskit", base, None), ("+own", qiskit_plus_own_passes(base), None), ("+dynopt", opt, None)]
        tr = best_transpile(reset_after_measure_to_cond_x(opt))
        if duration(tr) < duration(opt):
            variants.append(("+reset", tr, None))
            opt = tr
        d = defer_pauli_corrections(opt)
        if d is not None and d[1].n_corrections > 0:
            dc, post = d
            dc = dyn_optimize(dc, assume_zero_start=True, bits_zero_start=True, classical_output=True)
            dc = best_transpile(dc)
            variants.append(("+defer", dc, post))
        runs, lasts = [], []
        for x in [c for _, c, _ in variants] + [with_idle_noise(c) for _, c, _ in variants]:
            fb = fresh_bits(x)
            runs.append(fb[0] if fb else x)
            lasts.append(fb[1] if fb else None)
        res = sim.run(runs, shots=SHOTS).result()
        for j, x in enumerate(runs):            # the work-around must have covered every risky run
            assert not (res.results[j].metadata.get("measure_sampling") and rewrites_a_bit(x)), name
        for i, (label, c, post) in enumerate(variants):
            p = output_distribution(c, n, m)
            if post is not None:
                p = post_dist(p, post)
            exact = bool(np.allclose(p, ideal, atol=1e-9))
            assert exact, f"{name} {label}: output NOT equivalent"
            fids = []
            for j in (i, i + len(variants)):
                counts = res.get_counts(j)
                if lasts[j] is not None:
                    counts = back_to_original_bits(counts, lasts[j], m)
                if post is not None:
                    counts = post_counts(counts, post, m)
                fids.append(hellinger_fidelity(dist_to_counts_dict(ideal, m),
                                               {k.replace(" ", ""): v for k, v in counts.items()}))
            row = dict(benchmark=name, pipeline=label, **counts_of(c), duration_ns=round(duration(c)),
                       F=round(fids[0], 4), F_idle=round(fids[1], 4), exact_equivalent=exact)
            rows.append(row)
            print(f"{name:22} {label:8} cx={row['cx']:3} sx/x={row['sx/x']:3} meas={row['meas']:2} reset={row['reset']:2} "
                  f"if={row['if_blocks']:2} cond_ops={row['cond_ops']:2}  {row['duration_ns']:6} ns  "
                  f"F={row['F']:.4f}  F_idle={row['F_idle']:.4f}", flush=True)
    with open("bench_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
