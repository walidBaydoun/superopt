"""Device model for the benchmarks. Every constant comes from superopt/kingston.py:
IBM Kingston (Heron r2), calibration snapshot 2026-04-15 (FakeKingston, qiskit-ibm-runtime
0.52.1), plus T_FF = 600 ns (IBM, Nov 2025) and T_COPY = 600 ns (assumption).

Schedule: ASAP, like the hardware: an operation starts when its qubits are free (and, for a
measure, when its classical bit is free; for an if, T_FF after its condition bits are
ready). Duration = when the last operation ends.
Noise for F: per-qubit depolarizing errors matching each gate's reported error, per-qubit
readout errors. F_idle: also T1/T2 decay (per-qubit values) wherever a qubit waits.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import (OptimizeSwapBeforeMeasure, RemoveFinalReset, RemoveResetInZeroState,
                                      ResetAfterMeasureSimplification)
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, thermal_relaxation_error

from superopt import kingston as _k
from superopt.qiskit_fixes import ResetAfterMeasureSimplificationFixed, condition_clbits

BACKEND, TARGET, PROPS, SNAPSHOT = _k.BACKEND, _k.TARGET, _k.PROPS, _k.SNAPSHOT
T_FF = _k.T_FF
T_COPY = _k.T_COPY
SEEDS = (0, 1, 2)


def _dur(name, qargs):
    if name in ("rz", "barrier", "delay", "id"):
        return 0.0
    return TARGET[name][tuple(qargs)].duration


def duration(circ, t_copy=None):
    """Seconds, ASAP schedule on the device. Works on circuits mapped to the device
    (qubit index = physical qubit)."""
    t_copy = T_COPY if t_copy is None else t_copy
    qt = [0.0] * circ.num_qubits
    bt = [0.0] * circ.num_clbits

    def sched(cc, qmap, cmap, floor):
        for inst in cc.data:
            op = inst.operation
            if op.name == "store":
                dst = cmap[cc.find_bit(op.lvalue.var).index]
                src = cmap[cc.find_bit(op.rvalue.var).index]
                bt[dst] = max(bt[dst], bt[src], floor) + t_copy
                continue
            qs = [qmap[cc.find_bit(q).index] for q in inst.qubits]
            cs = [cmap[cc.find_bit(c).index] for c in inst.clbits]
            if op.name in ("barrier", "delay"):
                continue
            if op.name == "if_else":
                # condition bits too: Qiskit 2.6.2's ResetAfterMeasureSimplification leaves them
                # out of the instruction (see superopt/qiskit_fixes.py)
                ready = max([bt[c] for c in cs] + [bt[cmap[cc.find_bit(c).index]] for c in condition_clbits(op)] or [0.0])
                start = max([qt[q] for q in qs] + [ready + T_FF, floor])
                end = start
                for b in op.blocks:
                    if b is None:
                        continue
                    saved = qt[:]
                    for q in qs:
                        qt[q] = start
                    sched(b, qs, cs, start)
                    end = max([end] + [qt[q] for q in qs])   # a block can act on no qubit
                    qt[:] = saved
                for q in qs:
                    qt[q] = end
                continue
            start = max([qt[q] for q in qs] + [floor])
            if op.name == "measure":
                start = max(start, bt[cs[0]])
                end = start + _dur("measure", qs)
                bt[cs[0]] = end
            else:
                end = start + _dur(op.name, qs)
            for q in qs:
                qt[q] = end

    sched(circ, list(range(circ.num_qubits)), list(range(circ.num_clbits)), 0.0)
    return max(qt + bt)


def own_passes(mapped):
    """The 4 dynamic-circuit passes Qiskit ships but level 3 never runs."""
    return _own_passes(mapped)[0]


def _own_passes(mapped):
    """own_passes and the duration of its result."""
    a = PassManager([RemoveResetInZeroState(), RemoveFinalReset(), OptimizeSwapBeforeMeasure()]).run(mapped)
    b = PassManager([ResetAfterMeasureSimplificationFixed()]).run(a)
    da, db = duration(a), duration(b)
    return (b, db) if db < da else (a, da)


def to_device(circ, with_own_passes=True):
    """Final step of EVERY pipeline: Qiskit level 3 onto Kingston (layout, routing, cz
    basis), best of 3 seeds, then (except for the plain o3 row) Qiskit's 4 unused passes.
    Each candidate's duration is computed once."""
    best, best_d = None, None
    for s in SEEDS:
        out = transpile(circ, target=TARGET, optimization_level=3, seed_transpiler=s)
        if with_own_passes:
            out, d = _own_passes(out)
        else:
            d = duration(out)
        if best is None or d < best_d:
            best, best_d = out, d
    return best


def share_threads(workers):
    """Before starting `workers` processes that map circuits: give each process an equal share of
    the CPU threads for Qiskit's Rust code (RAYON_NUM_THREADS; its default is every thread, in
    every process). Qiskit's results do not depend on the number of threads. Leaves a value
    set by the user alone."""
    import os
    os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 1) // max(1, workers))))


def compact(mapped):
    """Keep only the physical qubits the circuit uses. Returns (circuit, physical ids)."""
    used = sorted({mapped.find_bit(q).index for inst in mapped.data for q in _all_qubits(inst, mapped)})
    pos = {p: i for i, p in enumerate(used)}
    out = QuantumCircuit(len(used), mapped.num_clbits, global_phase=mapped.global_phase)
    for inst in mapped.data:
        qs = [pos[mapped.find_bit(q).index] for q in inst.qubits]
        cs = [mapped.find_bit(c).index for c in inst.clbits]
        if inst.operation.name == "if_else":
            out.append(_remap_block_op(inst.operation), qs, cs)
        else:
            out.append(inst.operation, qs, cs)
    return out, used


def _all_qubits(inst, circ):
    return list(inst.qubits)


def _remap_block_op(op):
    return op                      # blocks use their own local wires; nothing to remap


def mid_circuit_measurements(circ):
    """Measurements that are not terminal: another operation acts on the qubit afterwards,
    or a later if-block (or copy) reads the bit in real time."""
    n = 0
    data = circ.data
    for i, inst in enumerate(data):
        if inst.operation.name != "measure":
            continue
        q = circ.find_bit(inst.qubits[0]).index
        c = circ.find_bit(inst.clbits[0]).index
        for later in data[i + 1:]:
            op = later.operation
            if q in {circ.find_bit(x).index for x in later.qubits} and op.name != "barrier":
                n += 1
                break
            if op.name == "if_else" and c in {circ.find_bit(x).index for x in later.clbits}:
                n += 1
                break
            if op.name == "store" and circ.find_bit(op.rvalue.var).index == c:
                n += 1
                break
            if op.name == "measure" and circ.find_bit(later.clbits[0]).index == c:
                break                               # bit overwritten before anyone read it
    return n


def depth(circ):
    """Circuit depth on the active qubits (an if-block counts as one layer)."""
    return compact(circ)[0].depth()


def counts_of(circ):
    """Proposal metrics first: two-qubit gates (CZ on Kingston), measurements, conditional
    operations; then the rest."""
    c = {"cz": 0, "meas": 0, "mid_meas": 0, "cond_ops": 0, "if_blocks": 0, "sx/x": 0, "reset": 0, "copy": 0,
         "depth": 0}

    def walk(cc, inside):
        for inst in cc.data:
            n = inst.operation.name
            if n == "if_else":
                c["if_blocks"] += 1
                for b in inst.operation.blocks:
                    if b is not None:
                        walk(b, True)
                continue
            key = {"cz": "cz", "sx": "sx/x", "x": "sx/x", "measure": "meas", "reset": "reset", "store": "copy"}.get(n)
            if key:
                c[key] += 1
            if inside and n != "rz":
                c["cond_ops"] += 1
    walk(circ, False)
    c["mid_meas"] = mid_circuit_measurements(circ)
    c["depth"] = depth(circ)
    return c


# ---------------- noise, all from the same snapshot ----------------

def _depol_param(err, nq):
    d = 2 ** nq
    return min(err * d / (d - 1), 1.0)       # average gate error -> depolarizing parameter


def noise_model(phys, readout=None):
    """Noise for a compacted circuit whose qubit i is physical qubit phys[i].
    readout=None: each qubit's own readout error from the snapshot. readout=p: every qubit
    gets a symmetric readout error p (used by the measurement-error sweep); gate noise
    stays Kingston's."""
    nm = NoiseModel()
    for i, p in enumerate(phys):
        for g in ("sx", "x"):
            e = TARGET[g][(p,)].error or 0.0
            if e > 0:
                nm.add_quantum_error(depolarizing_error(_depol_param(e, 1), 1), g, [i])
        if readout is None:
            p10 = PROPS.qubit_property(p)["prob_meas1_prep0"][0]
            p01 = PROPS.qubit_property(p)["prob_meas0_prep1"][0]
        else:
            p10 = p01 = readout
        nm.add_readout_error(ReadoutError([[1 - p10, p10], [p01, 1 - p01]]), [i])
    for i, p in enumerate(phys):
        for j, q in enumerate(phys):
            if (p, q) in TARGET["cz"]:
                e = TARGET["cz"][(p, q)].error or 0.0
                if e > 0:
                    nm.add_quantum_error(depolarizing_error(_depol_param(e, 2), 2), "cz", [i, j])
    return nm


def with_idle_noise(compact_circ, phys, t_copy=None):
    """Insert T1/T2 decay (per physical qubit) wherever a qubit waits in the device schedule."""
    t_copy = T_COPY if t_copy is None else t_copy
    c = compact_circ
    out = c.copy_empty_like()
    qt = [0.0] * c.num_qubits
    bt = [0.0] * c.num_clbits
    used = [False] * c.num_qubits

    def d(name, qs):
        return _dur(name, [phys[q] for q in qs])

    def body_len(block, qs):
        tmp = [0.0] * len(qs)
        for inst in block.data:
            bq = [block.find_bit(q).index for q in inst.qubits]
            s = max(tmp[k] for k in bq) if bq else 0.0
            e = s + (d(inst.operation.name, [qs[k] for k in bq]) if bq and inst.operation.name not in ("measure",) else 0.0)
            for k in bq:
                tmp[k] = e
        return max(tmp) if tmp else 0.0

    for inst in c.data:
        op = inst.operation
        if op.name == "store":
            dst = c.find_bit(op.lvalue.var).index
            src = c.find_bit(op.rvalue.var).index
            bt[dst] = max(bt[dst], bt[src]) + t_copy
            out.append(inst)
            continue
        qs = [c.find_bit(q).index for q in inst.qubits]
        cs = [c.find_bit(x).index for x in inst.clbits]
        if op.name in ("barrier", "delay"):
            out.append(inst)
            continue
        if op.name == "if_else":
            ready = max([bt[x] for x in cs] + [bt[c.find_bit(x).index] for x in condition_clbits(op)] or [0.0])
            start = max([qt[q] for q in qs] + [ready + T_FF])
            end = start + max(body_len(b, qs) for b in op.blocks if b is not None)
        elif op.name == "measure":
            start = max(qt[qs[0]], bt[cs[0]])
            end = start + d("measure", qs)
            bt[cs[0]] = end
        else:
            start = max([qt[q] for q in qs] + [0.0])
            end = start + d(op.name, qs)
        for q in qs:
            wait = start - qt[q]
            if used[q] and wait > 1e-12:
                qp = BACKEND.qubit_properties(phys[q])
                t1 = qp.t1 or _k.MEDIAN["t1"]          # one qubit has no T1 in the snapshot
                t2 = min(qp.t2 or _k.MEDIAN["t2"], 2 * t1)
                out.append(thermal_relaxation_error(t1, t2, wait), [q])
        out.append(inst)
        for q in qs:
            qt[q] = end
            used[q] = True
    return out


def fresh_bits(circ):
    """Aer 0.18.4 readout-error work-around (see aer_readout_bug.py): for circuits without
    control flow, give every measurement its own bit; a copy just points at its source.
    Returns (circuit, last) where last[b] = fresh bit holding original bit b, or None."""
    if any(getattr(i.operation, "blocks", None) for i in circ.data):
        return None
    meas = sum(1 for i in circ.data if i.operation.name == "measure")
    out = QuantumCircuit(circ.num_qubits, max(meas, 1), global_phase=circ.global_phase)
    last = [None] * circ.num_clbits
    k = 0
    for inst in circ.data:
        if inst.operation.name == "store":
            last[circ.find_bit(inst.operation.lvalue.var).index] = last[circ.find_bit(inst.operation.rvalue.var).index]
            continue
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
        bits = key.replace(" ", "")[::-1]
        val = sum(int(bits[k]) << b for b, k in enumerate(last) if k is not None)
        s = format(val, f"0{m}b")
        out[s] = out.get(s, 0) + v
    return out
