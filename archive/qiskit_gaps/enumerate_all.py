"""Exhaustive search: every dynamic circuit up to K operations on N qubits and M classical
bits, grouped by exact channel; every *minimal* cost-reducing rewrite is tested against
Qiskit optimization level 3.

Op set (as in the proposal, plus Z and Sdg so Qiskit's basis is matched):
  h s sdg x z (each qubit), cx (ordered pairs), measure q->c, reset q,
  if(c){x q}, if(c){z q}
Generation is RepGen-style (Quartz): only extend representatives, and only keep a new
circuit if dropping its first op also gives a representative. A rewrite L -> rep is
*minimal* when both L minus its first op and L minus its last op are representatives,
i.e. no smaller rewrite explains it.

Usage: python enumerate_all.py N M K   (default 2 2 4)
"""
import csv
import itertools
import sys
import time
import warnings

import numpy as np
from qiskit import QuantumCircuit, transpile

from dynsim2 import apply_circuit
from run_gaps import cost as qcost

warnings.filterwarnings("ignore")
N, M, K = (int(x) for x in sys.argv[1:4]) if len(sys.argv) >= 4 else (2, 2, 4)
# Clifford+T so Qiskit uses its discrete pipeline (a Clifford-only basis crashes levels 2-3)
BASIS = ["h", "s", "sdg", "x", "z", "t", "tdg", "cx", "cz", "measure", "reset", "if_else"]
COST_ORDER = ("meas", "reset", "cond", "2q", "1q")   # lexicographic "cheaper" for picking reps


def ops_list():
    ops = []
    for g in ("h", "s", "sdg", "x", "z"):
        ops += [(g, q) for q in range(N)]
    ops += [("cx", a, b) for a in range(N) for b in range(N) if a != b]
    ops += [("measure", q, c) for q in range(N) for c in range(M)]
    ops += [("reset", q) for q in range(N)]
    ops += [("ifx", c, q) for c in range(M) for q in range(N)]
    ops += [("ifz", c, q) for c in range(M) for q in range(N)]
    return ops


OPS = ops_list()


def op_cost(op):
    k = op[0]
    return {"meas": k == "measure", "reset": k == "reset", "cond": k in ("ifx", "ifz"),
            "2q": k == "cx", "1q": k in ("h", "s", "sdg", "x", "z")}


def seq_cost(seq):
    c = dict.fromkeys(COST_ORDER, 0)
    for op in seq:
        for k, v in op_cost(op).items():
            c[k] += int(v)
    return tuple(c[k] for k in COST_ORDER)


def to_qiskit(seq):
    qc = QuantumCircuit(N, M)
    for op in seq:
        k = op[0]
        if k in ("h", "s", "sdg", "x", "z"):
            getattr(qc, k)(op[1])
        elif k == "cx":
            qc.cx(op[1], op[2])
        elif k == "measure":
            qc.measure(op[1], op[2])
        elif k == "reset":
            qc.reset(op[1])
        else:
            with qc.if_test((qc.clbits[op[1]], 1)):
                (qc.x if k == "ifx" else qc.z)(op[2])
    return qc


def show(seq):
    parts = []
    for op in seq:
        k = op[0]
        if k in ("h", "s", "sdg", "x", "z", "reset"):
            parts.append(f"{k} q{op[1]}")
        elif k == "cx":
            parts.append(f"cx q{op[1]},q{op[2]}")
        elif k == "measure":
            parts.append(f"measure q{op[1]}->c{op[2]}")
        else:
            parts.append(f"if(c{op[1]}) {k[2]} q{op[2]}")
    return "; ".join(parts) if parts else "(nothing)"


# ---- superoperators of single ops, built with the verified checker ----
D = 2 ** N
SIZE = (2 ** M) * D * D


def superop(seq):
    qc = to_qiskit(seq)
    Mx = np.zeros((SIZE, SIZE), complex)
    for k in range(SIZE):
        e = np.zeros(SIZE, complex)
        e[k] = 1
        Mx[:, k] = apply_circuit(e.reshape(2 ** M, D, D), qc).ravel()
    return Mx


OPMAT = {op: superop((op,)) for op in OPS}
rng = np.random.default_rng(7)
PROBE = rng.normal(size=(SIZE, 8)) + 1j * rng.normal(size=(SIZE, 8))   # random inputs


def order_key(seq):
    return (seq_cost(seq), len(seq), tuple(OPS.index(o) for o in seq))


def superop_seq(seq):
    Mx = np.eye(SIZE, dtype=complex)
    for op in seq:
        Mx = OPMAT[op] @ Mx
    return Mx


def bucket_key(fp):
    return np.round(fp * 1e6).astype(np.int64).tobytes()


def main():
    t0 = time.time()
    # Memory-light RepGen: keep an 8-column fingerprint only for representatives;
    # verify every bucket match EXACTLY by rebuilding both full channels from their sequences.
    buckets = {}          # bucket key -> list of classes [rep_seq, members]
    fp_of = {(): PROBE.copy()}
    reps = {()}
    buckets[bucket_key(PROBE)] = [[(), [()]]]
    level_reps = {0: [()]}
    n_checked = 0
    for j in range(1, K + 1):
        new = []
        for L in level_reps[j - 1]:
            fpL = fp_of[L]
            for op in OPS:
                L2 = L + (op,)
                if j > 1 and L2[1:] not in reps:
                    continue
                new.append((L2, OPMAT[op] @ fpL))
        kept = []
        for L2, fp in new:
            classes = buckets.setdefault(bucket_key(fp), [])
            S2 = None
            for cl in classes:
                S2 = superop_seq(L2) if S2 is None else S2
                n_checked += 1
                if np.allclose(superop_seq(cl[0]), S2, atol=1e-9):
                    cl[1].append(L2)
                    if order_key(L2) < order_key(cl[0]):
                        reps.discard(cl[0])
                        fp_of.pop(cl[0], None)
                        cl[0] = L2
                        reps.add(L2)
                        fp_of[L2] = fp
                    break
            else:
                classes.append([L2, [L2]])
                reps.add(L2)
                fp_of[L2] = fp
        level_reps[j] = [L for L, _ in new if L in reps]
        print(f"size {j}: {len(new)} circuits generated, {len(level_reps[j])} new representatives, "
              f"{n_checked} exact checks ({time.time() - t0:.0f}s)", flush=True)

    # ---- minimal rewrites: L not a rep, L[1:] and L[:-1] both reps ----
    rules = []
    for classes in buckets.values():
        for rep, members in classes:
            rc = seq_cost(rep)
            for L in members:
                if L == rep or L[1:] not in reps or L[:-1] not in reps:
                    continue
                lc = seq_cost(L)
                if lc == rc:
                    continue
                dominated = all(r <= l for r, l in zip(rc, lc))
                rules.append((L, rep, "win" if dominated else "trade"))
    print(f"minimal rewrites with a cost change: {len(rules)} "
          f"({sum(r[2] == 'win' for r in rules)} wins, {sum(r[2] == 'trade' for r in rules)} trades)")

    # ---- dedupe by qubit/bit relabeling, then ask Qiskit ----
    def relabel(seq, qp, cp):
        out = []
        for op in seq:
            k = op[0]
            if k in ("h", "s", "sdg", "x", "z", "reset"):
                out.append((k, qp[op[1]]))
            elif k == "cx":
                out.append((k, qp[op[1]], qp[op[2]]))
            elif k == "measure":
                out.append((k, qp[op[1]], cp[op[2]]))
            else:
                out.append((k, cp[op[1]], qp[op[2]]))
        return tuple(out)

    perms = [(qp, cp) for qp in itertools.permutations(range(N)) for cp in itertools.permutations(range(M))]
    canon = {}
    for L, rep, kind in rules:
        c = min(tuple(OPS.index(o) for o in relabel(L, qp, cp)) for qp, cp in perms)
        canon.setdefault(c, (L, rep, kind, 0))
        L0, r0, k0, cnt = canon[c]
        canon[c] = (L0, r0, k0, cnt + 1)
    print(f"distinct up to relabeling: {len(canon)}")

    IBM = ["rz", "sx", "x", "cx", "measure", "reset", "if_else"]

    def vec(out):
        c = qcost(out)
        return (c["meas"], c["reset"], c["cond"], c["2q"], c["1q"])

    def best_vec(circ, basis):
        best = None
        for seed in (0, 1):
            try:
                v = vec(transpile(circ, basis_gates=basis, optimization_level=3, seed_transpiler=seed))
            except Exception:  # noqa: BLE001
                continue
            if best is None or v < best:
                best = v
        return best

    rows = []
    for i, (L, rep, kind, cnt) in enumerate(canon.values()):
        lhs, rhs = to_qiskit(L), to_qiskit(rep)
        rc = seq_cost(rep)
        # pipeline 1: Clifford+T, compare directly with the rewrite's right side
        cl = best_vec(lhs, BASIS)
        found_cliff = cl is not None and all(b <= r for b, r in zip(cl, rc))
        # pipeline 2: IBM gates; compare Qiskit(lhs) with Qiskit(rhs) in the same units
        il, ir = best_vec(lhs, IBM), best_vec(rhs, IBM)
        found_ibm = il is not None and ir is not None and all(a <= b for a, b in zip(il, ir))
        status = "found" if (found_cliff or found_ibm) else ("ERROR" if cl is None and il is None else "MISSED")
        touches = sorted({op[0] for op in L} & {"measure", "reset", "ifx", "ifz"})
        rows.append(dict(kind=kind, qiskit=status, found_by=("clifford+t " if found_cliff else "") + ("ibm" if found_ibm else ""),
                         dynamic=",".join(touches) or "unitary-only", lhs=show(L), rhs=show(rep),
                         lhs_cost=dict(zip(COST_ORDER, seq_cost(L))), rhs_cost=dict(zip(COST_ORDER, rc)),
                         qiskit_cliffordT=dict(zip(COST_ORDER, cl)) if cl else "crash",
                         qiskit_ibm_lhs=dict(zip(COST_ORDER, il)) if il else "crash",
                         qiskit_ibm_rhs=dict(zip(COST_ORDER, ir)) if ir else "crash", variants=cnt))
        if (i + 1) % 200 == 0:
            print(f"  asked Qiskit about {i + 1}/{len(canon)} ({time.time() - t0:.0f}s)", flush=True)
    out = f"enum_n{N}_m{M}_k{K}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for kind in ("win", "trade"):
        for dyn in ("unitary-only", "dynamic"):
            sel = [r for r in rows if r["kind"] == kind and ((r["dynamic"] == "unitary-only") == (dyn == "unitary-only"))]
            miss = sum(r["qiskit"] == "MISSED" for r in sel)
            print(f"{kind:5} {dyn:12}: {len(sel):4} rewrites, Qiskit misses {miss}")
    print(f"wrote {out} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
