"""Measurement helpers for the benchmarks: gate counts, modeled duration (ASAP schedule),
noise models, idle decay, and a work-around for a Qiskit Aer readout-error bug.

Duration model (ns, IBM-Heron-like, from qlin arXiv:2611.19618 and Shirgure et al.
arXiv:2604.03360): rz 0, sx/x 32, cx 68, measure 800, reset 1000, feed-forward wait 600
after the condition's measurement. An if-block occupies its qubits until its body ends.
Noise (the proposal's): depolarizing 0.1% on sx/x, 1% on cx, 1% readout error.
F_idle adds T1 = T2 = 200 us decay wherever a qubit waits in that schedule.
"""
import warnings

from qiskit import QuantumCircuit, transpile
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, thermal_relaxation_error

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


