"""Checkpointed 100-circuit extension. Run with --stage and --index (0..99).
Whole-program ablation uses the same fixed-order methods in both arms.
QPY and trusted, locally generated post-processing objects are cached under --out.
Run from any directory: python /path/to/benchmarks/run_extended_100.py --stage compile --index 0.
Published raw CSVs are separate from regenerable binary checkpoints.
"""
import argparse
import csv
import json
import os
import dill as pickle
import time
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT))

import numpy as np
from qiskit import qpy
from qiskit.transpiler import PassManager

import run_ecc_kingston as e
import run_benchmarks as b
import hardware as hw
from superopt.reverify import check_windows

COPY_NS = 600.0
PIPELINES = (
    "o3", "o3_dyn", "matched_o3_dyn", "ecc_weight", "ecc_kingston",
    "whole_only", "ecc_kingston_whole",
)


def atomic(path, writer, mode="w"):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open(mode) as f:
        writer(f)
    tmp.replace(path)


def csv_write(path, rows):
    if not rows:
        raise ValueError("No rows")
    def write(f):
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    atomic(path, write)


def distribution(mapped, post, ideal):
    small, _ = hw.compact(mapped)
    if small.num_qubits > 18:
        raise MemoryError(f"Too many active physical qubits: {small.num_qubits}")
    observed = e.output_distribution(small, small.num_qubits, small.num_clbits)
    if post is not None:
        observed = b.post_dist(observed, post)
    return bool(np.allclose(observed, ideal, rtol=0, atol=1e-9))


def whole(start, unchanged):
    """Same search in both ablation arms; only their starting circuits differ."""
    candidates = [("unchanged", unchanged, None)]
    logical = b.best_transpile(start)
    opt, post = b.methods(logical)
    candidates.append(("methods", hw.to_device(opt), post))
    copied = b.repeated_measure_to_copy(opt)
    if copied != opt:
        candidates.append(("methods+copy", hw.to_device(copied), post))
    return min(candidates, key=lambda c: hw.duration(c[1]))


def compile_one(index, folder):
    marker = folder / "compile.csv"
    if marker.exists():
        for required in ("mapped.qpy", "posts.pkl", "ideal.npy", "metadata.json"):
            if not (folder / required).exists():
                raise RuntimeError(f"Incomplete checkpoint: {folder / required}")
        print(f"Already compiled {index}", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    name, original = e.suite_extended()[index]
    n, m = original.num_qubits, original.num_clbits
    ideal = e.output_distribution(original, n, m)
    rows, mapped_list, posts = [], [], []
    def record(label, mapped, post, ms, rewrites=0, load_ms=0, order=""):
        assert distribution(mapped, post, ideal), f"{name}/{label}: output changed"
        counts = hw.counts_of(mapped)
        rows.append(dict(benchmark=name, pipeline=label, logical_qubits=n,
                         classical_bits=m, **counts, duration_ns=hw.duration(mapped)*1e9,
                         weighted_cost=e.weighted_physical_cost(counts),
                         compile_ms=ms, database_load_ms=load_ms,
                         rule_rewrites=rewrites, output_match=True,
                         post_processing=post is not None, winning_order=order))
        mapped_list.append(mapped)
        posts.append(post)
        print(f"{name} {label:20s} {rows[-1]['duration_ns']:10.1f} ns", flush=True)

    # Pipelines 1-5: O3, enhanced O3, matched enhanced O3, then ECC-W and ECC-K
    # applied to the matched logical (Clifford+T) circuit.
    start = time.perf_counter()
    pre = e.transpile(original, basis_gates=e.CLIFFORD_T,
                      optimization_level=3, seed_transpiler=0)
    pre_ms = (time.perf_counter()-start)*1000
    matched = None
    for label, circuit, enhanced, extra in [
        ("o3", original, False, 0),
        ("o3_dyn", original, True, 0),
        ("matched_o3_dyn", pre, True, pre_ms),
    ]:
        start = time.perf_counter()
        mapped = hw.to_device(circuit, with_own_passes=enhanced)
        ms = (time.perf_counter()-start)*1000 + extra
        record(label, mapped, None, ms)
        if label == "matched_o3_dyn":
            matched, matched_ms = mapped, ms
    for label, filename in [
        ("ecc_weight", "ecc_weight_rules.json"),
        ("ecc_kingston", "ecc_kingston_rules.json"),
    ]:
        start = time.perf_counter()
        rp = e.DynamicRulesPass(str(e.RULES / filename))
        load_ms = (time.perf_counter()-start)*1000
        start = time.perf_counter()
        pm = PassManager([rp])
        logical = pm.run(pre.copy())
        log = pm.property_set["dynamic_rules_log"] or []
        assert check_windows(log)
        physical = hw.to_device(logical)
        ms = (time.perf_counter()-start)*1000 + pre_ms
        record(label, physical, None, ms, len(log), load_ms)
        atomic(folder / f"log_{label}.json", lambda f: json.dump(log, f))
        if label == "ecc_kingston":
            kl, kp, km, kn, kload = logical, physical, ms, len(log), load_ms

    # Matched whole-program ablation: same candidate policy, differing only
    # in whether the duration-selected ECC pass ran before the methods.
    for label, logical, physical, initial_ms, count, load in [
        ("whole_only", pre, matched, matched_ms, 0, 0),
        ("ecc_kingston_whole", kl, kp, km, kn, kload),
    ]:
        start = time.perf_counter()
        order, mapped, post = whole(logical, physical)
        ms = (time.perf_counter()-start)*1000 + initial_ms
        record(label, mapped, post, ms, count, load, order)

    # Pauli post-processing is a closure; dill preserves its captured frame and
    # metadata, whereas standard pickle cannot serialize this callable.
    # Only load checkpoints generated locally by this script.
    atomic(folder/"mapped.qpy", lambda f: qpy.dump(mapped_list, f), "wb")
    atomic(folder/"posts.pkl", lambda f: pickle.dump(posts, f), "wb")
    atomic(folder/"ideal.npy", lambda f: np.save(f, ideal, allow_pickle=False), "wb")
    atomic(folder/"metadata.json", lambda f: json.dump(
        {"index":index, "benchmark":name, "pipelines":list(PIPELINES), "classical_bits":m,
         "copy_ns":COPY_NS, "snapshot":str(hw.SNAPSHOT)}, f))
    csv_write(marker, rows)


def load_one(folder):
    assert (folder/"compile.csv").exists(), "Compile this benchmark first"
    meta = json.loads((folder/"metadata.json").read_text())
    with (folder/"mapped.qpy").open("rb") as f:
        mapped = qpy.load(f)
    # Trusted checkpoint from this experiment only.
    with (folder/"posts.pkl").open("rb") as f:
        posts = pickle.load(f)
    ideal = np.load(folder/"ideal.npy", allow_pickle=False)
    assert len(mapped) == len(posts) == len(meta["pipelines"])
    return meta, list(zip(meta["pipelines"],mapped,posts)), ideal


def noise_one(folder, sweep=False, seeds=(1,2,3,4,5)):
    meta, variants, ideal = load_one(folder)
    name, m = meta["benchmark"], meta["classical_bits"]
    target = folder/("noise_sweep.csv" if sweep else "fidelity.csv")
    rows = list(csv.DictReader(target.open())) if target.exists() else []
    keys = {(r["pipeline"], r["pm"], int(r["seed"])) for r in rows}
    configs = [(str(p),p,s*b.SEED_STRIDE,b.SWEEP_SHOTS)
               for p in b.SWEEP_PM for s in seeds] if sweep else [("calibration",None,11,b.SHOTS)]
    for label,mapped,post in variants:
        for pm_label,readout,seed,shots in configs:
            if (label,pm_label,seed) in keys: continue
            F,Fi = b.fidelity_pair(mapped,post,ideal,m,COPY_NS*1e-9,
                                   readout=readout,seed=seed,shots=shots)
            rows.append(dict(benchmark=name,pipeline=label,pm=pm_label,
                             seed=seed,shots=shots,F=F,F_idle=Fi))
            csv_write(target,rows)
            print(f"{name} {label} {pm_label} seed={seed}: {F:.4f} {Fi:.4f}",flush=True)


def copy_one(folder):
    meta, variants, _ = load_one(folder)
    rows=[]
    for label,mapped,_ in variants:
        for ns in (0,300,600,1200,2280):
            rows.append(dict(benchmark=meta["benchmark"],pipeline=label,copy_ns=ns,
                             duration_ns=hw.duration(mapped,ns*1e-9)*1e9,
                             policy="fixed_mapped_circuit"))
    csv_write(folder/"copy_sensitivity.csv",rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "experiments/checkpoints/final_100"))
    p.add_argument("--index",type=int,required=True,choices=range(100),metavar="0..99")
    p.add_argument("--stage",choices=["compile","noise","sweep","copy"],required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=[1,2,3,4,5],choices=[1,2,3,4,5])
    a=p.parse_args()
    folder=Path(a.out)/f"benchmark_{a.index:03d}"
    hw.T_COPY=COPY_NS*1e-9
    if a.stage=="compile": compile_one(a.index,folder)
    elif a.stage=="noise": noise_one(folder)
    elif a.stage=="sweep": noise_one(folder,True,a.seeds)
    else: copy_one(folder)

if __name__=="__main__": main()
