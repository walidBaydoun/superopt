"""Independent floating-point check of the complete exact partition (extension 2).

The exact partition (classes.py) is built from space.py's Z[w] channels. Here every
op's channel is rebuilt from Qiskit's own gate matrices by benchmarks/program_sim.py,
which shares no code with space.py, semantics.py or the verifier, and every circuit
of length <= 4 gets a floating-point fingerprint  w_p^T Phi_C s_p  (4 random complex
probe pairs, normalized channels, meet in the middle). Then, for the plain context and
both discard contexts:

  * no false merge:  all circuits of one exact class have fingerprints equal to within
                     1e-9 (absolute; fingerprints are O(1));
  * no false split:  representatives of different exact classes have fingerprints that
                     differ (distinct after rounding to 1e-6; any collision is reported).

    python experiments/v2/independent_check.py --gates clifford+t
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

TAG = {"clifford": "clifford", "clifford+t": "clifford_t"}


def float_fingerprints(E, s, w, max_len):
    """(N, P) complex fingerprints of all circuits of length 0..max_len, index order as in Universe."""
    n = E.shape[0]
    out = []
    for L in range(max_len + 1):
        a = (L + 1) // 2
        b = L - a
        R = s[:, None, :]
        for _ in range(a):
            R = np.tensordot(R, E, axes=([2], [2])).reshape(s.shape[0], -1, E.shape[1])
        Lv = w[:, None, :]
        for _ in range(b):
            new = np.tensordot(Lv, E, axes=([2], [1])).transpose(0, 2, 1, 3)
            Lv = np.ascontiguousarray(new).reshape(w.shape[0], -1, E.shape[1])
        F = np.matmul(R, Lv.transpose(0, 2, 1)).reshape(s.shape[0], -1)
        out.append(F.T)
    return np.concatenate(out)


def check(fp, classes, label):
    perm = np.argsort(classes, kind="stable")
    cs = classes[perm]
    starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
    rep = fp[perm[starts]]                                   # one fingerprint per class
    dev = np.abs(fp[perm] - np.repeat(rep, np.diff(np.r_[starts, len(perm)]), axis=0)).max()
    rounded = np.round(np.concatenate([rep.real, rep.imag], axis=1) * 1e6).astype(np.int64)
    distinct = len(np.unique(rounded, axis=0))
    res = {"context": label, "circuits": int(len(classes)), "classes": int(len(starts)),
           "max_deviation_within_class": float(dev), "distinct_rounded_fingerprints": int(distinct),
           "no_false_merge": bool(dev < 1e-9), "no_false_split": bool(distinct == len(starts))}
    print(f"  {label}: {res}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", default="clifford+t", choices=["clifford", "clifford+t"])
    args = ap.parse_args()
    from program_sim import channel as qiskit_channel
    from superopt.circuit import all_ops
    from superopt.qiskit_io import to_qiskit
    t0 = time.time()
    ops = all_ops(gates=args.gates)
    E = np.stack([qiskit_channel(to_qiskit((op,)), 3, 2) for op in ops])       # independent channels
    rng = np.random.default_rng(2027)
    P, size = 4, E.shape[1]
    s = (rng.normal(size=(P, size)) + 1j * rng.normal(size=(P, size))) / np.sqrt(size)
    w = (rng.normal(size=(P, size)) + 1j * rng.normal(size=(P, size))) / np.sqrt(size)
    data = np.load(os.path.join(ROOT, "experiments", "checkpoints", "v2", f"universe_{TAG[args.gates]}.npz"))
    cls = data["cls"]
    results = []
    from superopt.space import Space
    sp = Space(3, 2, args.gates)
    for label, classes, D in [("plain", cls, None), ("discard_c0", data["d0"][cls], 0),
                              ("discard_c1", data["d1"][cls], 1)]:
        ww = w if D is None else w @ sp.discard_matrix(D).toarray().real
        fp = float_fingerprints(E, s, ww, 4)
        assert len(fp) == len(classes)
        results.append(check(fp, classes, label))
    out = {"gates": args.gates, "probes": P, "seed": 2027, "op_channels": "benchmarks/program_sim.py (Qiskit matrices)",
           "results": results, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(HERE, "results", f"independent_check_{TAG[args.gates]}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    assert all(r["no_false_merge"] and r["no_false_split"] for r in results)
    print(f"all checks passed ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
