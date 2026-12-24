"""When our circuits are shorter than quspect's and when they are not: results/quspect_when.json.

Splits the two comparisons with quspect (final_compare.json: 105 circuits of the suite; blind_test.json: 72 new
circuits) by the number of qubits and by the kind of circuit. Nothing is run here. Both splits were made after the
results were seen, so they describe these circuits and predict nothing.

Qubits: the number a circuit is written on. The RevLib files are all written on 16 although most use fewer; "qubits_used"
counts those with a gate. Kinds: every circuit is in exactly one, by its name (KINDS). The interval of a ratio resamples
whole families, because the widths of one family are not independent.

  python experiments/v2/quspect_when.py
"""
import io
import json
import math
import os
import re
import statistics as st
import tarfile

import numpy as np
from qiskit import qpy

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
WIDE = 17
LIMITS = (8, 10, 12, 14, 16, 17, 20, 24, 32, 50)
KINDS = [                                             # the first pattern that fits the name counts
    ("SWAP test and kNN", r"swap_test|knn"),
    ("Bernstein-Vazirani, Deutsch-Jozsa", r"_bv_|_dj_"),
    ("GHZ and cat states", r"_ghz|_cat"),
    ("GF(2^n) multipliers", r"gf2_"),
    ("Random, supremacy, quantum volume", r"supre_|quantum_volume|rand_cliff|randomcircuit"),
    ("Modular and Draper adders", r"modular_adder|draper"),
    ("QFT, phase and amplitude estimation", r"mqt_qft|qasmbench_qft|qpe|mqt_ae"),
    ("Variational and learning", r"vqe|qaoa|qnn|dnn|qugan|HFVQE|QCNN"),
    ("RevLib", r"revlib"),
    ("Toffoli chains", r"feynman_(barenco_)?tof"),
    ("Other Feynman arithmetic", r"feynman"),
    ("Ripple-carry adders", r"ripple_carry_adder|qasmbench_adder"),
    ("Integer multipliers", r"multiplier"),
    ("Ising, W and graph states, others", r"ising|wstate|graphstate|qubit_mapping|gcm")]


def kind(key):
    return next(name for name, pattern in KINDS if re.search(pattern, key))


def family(key):
    """Without the numbers, which are widths, depths or instances; RevLib functions have only one circuit each."""
    return key if "revlib" in key else re.sub(r"_\d+", "", re.sub(r"(_[nd]\d+)|(_i\d+)|\d+x\d+|_\d+$", "", key))


def group(rows, draws=20_000):
    """Mean cuts, geometric mean of ours / quspect's with a 95% interval over families, wins / ties / losses."""
    out = {"circuits": len(rows), "quspect_cut": round(st.mean(r["tool_cut"] for r in rows), 3),
           "ours_cut": round(st.mean(r["ours_cut"] for r in rows), 3),
           "shorter_of_both_cut": round(st.mean(max(r["tool_cut"], r["ours_cut"]) for r in rows), 3)}
    logs, fams = [math.log(r["ours_us"] / r["tool_us"]) for r in rows], [family(r["key"]) for r in rows]
    out["ours_over_quspect"] = round(math.exp(st.mean(logs)), 3)
    names = sorted(set(fams))
    out["families"] = len(names)
    if len(names) > 2:
        total = np.array([sum(x for x, f in zip(logs, fams) if f == n) for n in names])
        size = np.array([fams.count(n) for n in names])
        pick = np.random.default_rng(0).integers(len(names), size=(draws, len(names)))
        out["ratio_ci95_families"] = [round(float(math.exp(x)), 3) for x in np.percentile(total[pick].sum(1) / size[pick].sum(1), [2.5, 97.5])]
    out["win_tie_loss"] = [sum(r["result"] == x for r in rows) for x in ("win", "tie", "loss")]
    return out


def load(name):
    with open(os.path.join(RESULTS, name + ".json"), encoding="utf-8") as fh:
        return json.load(fh)


def used_qubits(keys):
    """{key: qubits that carry a gate} from the committed inputs of the blind test."""
    out = {}
    with tarfile.open(os.path.join(RESULTS, "blind_test_inputs.tgz")) as tar:
        for k in keys:
            circ = qpy.load(io.BytesIO(tar.extractfile(f"physical/pre/{k}.qpy").read()))[0]
            out[k] = len({q for i in circ.data if i.operation.name not in ("measure", "barrier") for q in i.qubits})
    return out


def summary():
    suite = [{"key": k, "qubits": int(k.rsplit("_", 1)[1]), **v} for k, v in load("final_compare")["quspect"]["one_run"]["per_circuit"].items()]
    width = {c["key"]: c["qubits"] for c in load("blind_test_circuits")["circuits"]}
    per = load("blind_test")["quspect"]["one_run"]["per_circuit"]
    used = used_qubits(per)
    blind = [{"key": k, "qubits": width[k], "qubits_used": used[k], **v} for k, v in per.items()]
    res = {"wide": WIDE, "note": "both splits were made after the results were seen"}
    for name, rows in (("suite", suite), ("blind", blind)):
        res[name] = {"all": group(rows), "wide": group([r for r in rows if r["qubits"] >= WIDE]),
                     "narrow": group([r for r in rows if r["qubits"] < WIDE]),
                     "ratio_from_qubits": {n: group([r for r in rows if r["qubits"] >= n], 1)["ours_over_quspect"] for n in LIMITS}}
    res["blind"]["narrow_revlib"] = group([r for r in blind if "revlib" in r["key"]])
    res["blind"]["narrow_others"] = group([r for r in blind if r["qubits"] < WIDE and "revlib" not in r["key"]])
    res["blind"]["wide_by_qubits_used"] = group([r for r in blind if r["qubits_used"] >= WIDE])
    res["blind"]["revlib_qubits_used"] = sorted(r["qubits_used"] for r in blind if "revlib" in r["key"])
    both = suite + blind
    res["kinds"] = {name: {**group([r for r in both if kind(r["key"]) == name]),
                           "suite": sum(kind(r["key"]) == name for r in suite), "blind": sum(kind(r["key"]) == name for r in blind)}
                    for name, _ in KINDS}
    res["circuits"] = {r["key"]: {k: r[k] for k in ("qubits", "qubits_used") if k in r} | {"kind": kind(r["key"]), "family": family(r["key"])} for r in both}
    with open(os.path.join(RESULTS, "quspect_when.json"), "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    return res


if __name__ == "__main__":
    print(json.dumps({k: v for k, v in summary().items() if k != "circuits"}, indent=1))
