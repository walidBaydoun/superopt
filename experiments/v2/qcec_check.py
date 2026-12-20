"""Outside check of the rewritten circuits with MQT QCEC, on their deferred-measurement forms.

QCEC 3.12's own dynamic-circuit transformation rejects almost every circuit here (it
reads neither classical copies nor if-conditions written as expressions, needs each bit
to be measured from one qubit, and cannot reuse a qubit after measuring it: 8 of 266
benchmark outputs decided in verify_outputs.py). So each circuit is first rewritten
into gates only by superopt/deferred.py (measurement = CX onto a fresh qubit, reset =
a fresh qubit, if = controlled gates; tests/test_deferred.py checks that this is the same
channel), and QCEC compares the two gate circuits in two ways:

  exact    same unitary, up to global phase, on every input with the extra qubits in
           |0>, on every output qubit. Implies the two dynamic circuits are the same
           channel, but is stronger: two equal channels can leave different things on
           the discarded qubits (a rewrite that removes a measurement whose bit is
           overwritten, or a reset), and then this says 'not_equivalent'.
  channel  (the verdict reported) QCEC's partial equivalence of the gate circuits with
           extra selector qubits that choose each data qubit's input among |0>, |1>,
           |+>, |->, |+i>, |-i> and its readout among Z, X, Y (deferred.tomography_form),
           the discarded qubits as garbage: the same output probabilities for every
           computational-basis input. This holds exactly when the two dynamic circuits
           are the same channel, so 'not_equivalent' here would be a counterexample.

Control: for every pair, the rewritten circuit with one extra X on a data qubit at the
end, checked in channel mode, should come out 'not_equivalent' (it can legitimately be
equal, if that qubit's output does not change under X).

    python experiments/v2/qcec_check.py --part benchmarks|random|large [--workers 16]
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from multiprocessing import get_context  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(ROOT, "benchmarks"))
sys.path.insert(2, ROOT)
RESULTS = os.path.join(HERE, "results")
CKPT = os.path.join(ROOT, "experiments", "checkpoints", "v2")

PUB = os.path.join(ROOT, "experiments", "rules", "copy_aware")
V2 = os.path.join(HERE, "rules")
OLD3 = os.path.join(V2, "clifford_t", "ecc_kingston_rules.json.gz")
NEW3 = os.path.join(V2, "clifford_t", "ecc_kingston5_rules.json.gz")
OLD4 = os.path.join(V2, "clifford_t_4q", "ecc_kingston_rules.json.gz")
NEW4 = os.path.join(V2, "clifford_t_4q", "ecc_kingston5_rules.json.gz")

# part: {table label: (rules file, width of its alphabet, matchers)}
PIPELINES = {
    "benchmarks": {   # rerun_100.py's tables and matchers, then five_ops.py's new ones
        "ecc_weight": (os.path.join(PUB, "ecc_weight_rules.json"), 3, ("window", "graph")),
        "ecc_kingston": (os.path.join(PUB, "ecc_kingston_rules.json"), 3, ("window", "graph")),
        "ecc_kingston_complete": (os.path.join(V2, "clifford", "ecc_kingston_rules.json.gz"), 3, ("window", "graph")),
        "ecc_weight_complete_t": (os.path.join(V2, "clifford_t", "ecc_weight_rules.json.gz"), 3, ("window", "graph")),
        "ecc_kingston_complete_t": (OLD3, 3, ("window", "graph")),
        "ecc_ft_complete_t": (os.path.join(V2, "clifford_t", "ecc_ft_rules.json.gz"), 3, ("window", "graph")),
        "ecc_kingston5_complete_t": (NEW3, 3, ("graph",)),
        "ecc_kingston_complete_t_4q": (OLD4, 4, ("graph",)),
        "ecc_kingston5_complete_t_4q": (NEW4, 4, ("graph",)),
    },
    "random": {       # population.py --part time
        "ecc_k_published": (os.path.join(PUB, "ecc_kingston_rules.json"), 3, ("window",)),
        "ecc_k_complete_t_4q": (OLD4, 4, ("graph",)),
        "ecc_k5_complete_t_4q": (NEW4, 4, ("graph",)),
    },
    "large": {        # large_circuits.py, plus the 5-operation table
        "ecc_w_published": (os.path.join(PUB, "ecc_weight_rules.json"), 3, ("window", "graph")),
        "ecc_w_complete_t": (os.path.join(V2, "clifford_t", "ecc_weight_rules.json.gz"), 3, ("window", "graph")),
        "ecc_k_complete_t": (OLD3, 3, ("window", "graph")),
        "ecc_ft_complete_t": (os.path.join(V2, "clifford_t", "ecc_ft_rules.json.gz"), 3, ("window", "graph")),
        "ecc_w_complete_t_4q": (os.path.join(V2, "clifford_t_4q", "ecc_weight_rules.json.gz"), 4, ("window", "graph")),
        "ecc_k5_complete_t_4q": (NEW4, 4, ("graph",)),
    },
}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def circuits(part, per_size):
    """[(name, builder)] of a part."""
    if part == "benchmarks":
        import run_ecc_kingston as e
        return [(name, lambda c=c: c) for name, c in e.suite_extended()]
    if part == "large":
        import large_circuits as L
        return L.suite()
    from benchmarks import random_dynamic
    from population import TIME_POOL, TIME_SEED0
    return [(f"random_n{n}_s{TIME_SEED0 + i}", lambda n=n, s=TIME_SEED0 + i: random_dynamic(n, 6 * n, s, m=2))
            for n in TIME_POOL for i in range(per_size)]


def _dump(circs):
    from qiskit import qpy
    buf = io.BytesIO()
    qpy.dump(circs, buf)
    return buf.getvalue()


def _load(data):
    from qiskit import qpy
    return qpy.load(io.BytesIO(data))


def _o3(args):
    part, per_size, i = args
    from qiskit import transpile
    from large_circuits import CLIFFORD_T
    name, build = circuits(part, per_size)[i]
    return i, _dump([transpile(build(), basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=0)])


def _passes(args):
    """Every matcher of one table on every circuit of the part: [(i, label, qpy)]."""
    label, (path, nq, matchers), pre_file = args
    from qiskit.transpiler import PassManager
    from superopt.packed_table import PackedTable
    from superopt.rewrite_pass import DynamicRulesPass, load_rules, rules_objective
    if nq == 4 and "kingston" in path:
        import five_ops as F
        table, objective = PackedTable.from_file(F.packed(path, 4), 4), "duration"
    elif "5_rules" in path:
        import five_ops as F
        table, objective = PackedTable.from_file(F.packed(path, nq), nq), "duration"
    else:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            rules = json.load(fh)
        table, objective = load_rules(rules), rules_objective(rules)
        del rules
    with open(pre_file, "rb") as fh:
        pres = _load(fh.read())
    out = []
    for m in matchers:
        rp = DynamicRulesPass(table, matcher=m, objective=objective)
        name = label if m == "window" else f"{label}_graph"
        for i, pre in enumerate(pres):
            out.append((i, name, _dump([PassManager([rp]).run(pre.copy())])))
    return out


def _key(circ):
    from qiskit import qasm3
    try:
        return qasm3.dumps(circ)
    except Exception:  # noqa: BLE001
        return repr([(i.operation.name, [circ.find_bit(q).index for q in i.qubits],
                      [circ.find_bit(c).index for c in i.clbits], i.operation.params) for i in circ.data])


def _mutant(circ):
    """circ with an X on a data qubit at the end: the last qubit whose last operation is a gate."""
    last = {}
    for inst in circ.data:
        for q in inst.qubits:
            last[circ.find_bit(q).index] = inst.operation.name
    cands = [q for q, name in last.items() if name not in ("measure", "reset")] or [0]
    mut = circ.copy()
    mut.x(max(cands))
    return mut


def _check(args):
    k, data, timeout = args
    from superopt.deferred import lowered_pair
    from superopt.reverify import qcec_lowered_hard
    pre, post = _load(data)
    row = {"pair": k}
    try:
        la, _, _, _ = lowered_pair(pre, post)
        row["lowered_qubits"] = la.num_qubits
    except Exception as e:  # noqa: BLE001
        row["lowered_qubits"] = f"error: {type(e).__name__}"
    t = time.perf_counter()
    row["qcec_exact"] = qcec_lowered_hard(pre, post, mode="exact", deadline=timeout)
    row["qcec_exact_s"] = round(time.perf_counter() - t, 3)
    t = time.perf_counter()
    if row["qcec_exact"] == "equivalent":          # implies the same channel
        row["qcec"], row["decided_by"] = "equivalent", "exact"
    else:
        row["qcec"] = qcec_lowered_hard(pre, post, mode="channel", deadline=timeout)
        row["decided_by"] = "channel"
    row["qcec_s"] = round(time.perf_counter() - t, 3)
    t = time.perf_counter()
    if row["qcec"] == "equivalent":    # a control only means something where QCEC decides
        row["control"] = qcec_lowered_hard(pre, _mutant(post), mode="channel", deadline=timeout)
    else:
        row["control"] = "skipped"
    row["control_s"] = round(time.perf_counter() - t, 3)
    return row


def structure(c):
    ops = c.count_ops()
    return tuple(int(ops.get(k, 0)) for k in ("measure", "reset", "store", "if_else"))


def _generate(part, names, args, ctx, pre_file, t0):
    with ctx.Pool(args.workers) as pool:
        pres = dict(pool.imap_unordered(_o3, [(part, args.per_size, i) for i in range(len(names))]))
    pres = [_load(pres[i])[0] for i in range(len(names))]
    with open(pre_file, "wb") as fh:
        fh.write(_dump(pres))
    log(f"{len(names)} circuits through O3 ({time.time() - t0:.0f}s)")
    outs = {}
    with ctx.Pool(args.table_workers) as pool:
        for res in pool.imap_unordered(_passes, [(lab, spec, pre_file) for lab, spec in PIPELINES[part].items()]):
            for i, label, data in res:
                outs[(i, label)] = _load(data)[0]
            log(f"  {res[0][1]}: done ({time.time() - t0:.0f}s)")
    labels = sorted({label for _, label in outs})
    pairs, rows = [], []
    for i, name in enumerate(names):
        seen = {}
        k_pre = _key(pres[i])
        for label in labels:
            post = outs[(i, label)]
            k = _key(post)
            row = {"circuit": name, "qubits": pres[i].num_qubits, "clbits": pres[i].num_clbits,
                   "pipeline": label, "ops_in": len(pres[i].data), "ops_out": len(post.data),
                   "changed": k != k_pre, "same_structure": structure(post) == structure(pres[i])}
            if k in seen:
                row["duplicate_of"] = seen[k]
            elif row["changed"]:
                seen[k] = label
                row["pair"] = len(pairs)
                pairs.append(_dump([pres[i], post]))
            rows.append(row)
    log(f"{len(pairs)} distinct changed outputs to check ({time.time() - t0:.0f}s)")
    return rows, pairs, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=list(PIPELINES), required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--table-workers", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--per-size", type=int, default=20, help="random part: circuits per size")
    args = ap.parse_args()
    t0 = time.time()
    part = args.part
    names = [n for n, _ in circuits(part, args.per_size)]
    ctx = get_context("spawn")
    pre_file = os.path.join(CKPT, f"qcec_{part}_pre.qpy")
    pairs_file = os.path.join(CKPT, f"qcec_{part}_pairs.pkl")
    if os.path.exists(pairs_file):
        import pickle
        with open(pairs_file, "rb") as fh:
            saved = pickle.load(fh)
        assert saved["names"] == names and saved["per_size"] == args.per_size
        rows, pairs, labels = saved["rows"], saved["pairs"], saved["labels"]
        log(f"{len(pairs)} distinct changed outputs, from {pairs_file}")
    else:
        rows, pairs, labels = _generate(part, names, args, ctx, pre_file, t0)
        import pickle
        with open(pairs_file, "wb") as fh:
            pickle.dump({"names": names, "per_size": args.per_size, "rows": rows, "pairs": pairs,
                         "labels": labels}, fh)
    done_file = os.path.join(CKPT, f"qcec_{part}_checks.jsonl")
    checks = {}
    if os.path.exists(done_file):
        with open(done_file) as fh:
            for line in fh:
                r = json.loads(line)
                # a decided check stands; an undecided one is redone with a longer time limit
                if r.get("timeout_s") == args.timeout or r["qcec"] in ("equivalent", "not_equivalent"):
                    checks[r["pair"]] = r
        log(f"{len(checks)} checks already done")
    todo = [(k, d, args.timeout) for k, d in enumerate(pairs) if k not in checks]
    with ctx.Pool(args.workers) as pool, open(done_file, "a") as out:
        for r in pool.imap_unordered(_check, todo):
            r["timeout_s"] = args.timeout
            out.write(json.dumps(r) + "\n")
            out.flush()
            checks[r["pair"]] = r
            if len(checks) % 25 == 0 or len(checks) == len(pairs):
                c = Counter(x["qcec"] for x in checks.values())
                log(f"  {len(checks)}/{len(pairs)}: {dict(c)} ({time.time() - t0:.0f}s)")
    for row in rows:
        if "pair" in row:
            row.update({k: v for k, v in checks[row["pair"]].items() if k != "pair"})
    distinct = [r for r in rows if "pair" in r]

    def tally(rs):
        return {"outputs": len(rs), "qcec": dict(Counter(r["qcec"] for r in rs)),
                "qcec_exact": dict(Counter(r["qcec_exact"] for r in rs)),
                "decided_by_exact": sum(r.get("decided_by") == "exact" for r in rs),
                "qcec_equivalent": sum(r["qcec"] == "equivalent" for r in rs),
                "same_structure": sum(r["same_structure"] for r in rs),
                "qcec_equivalent_same_structure": sum(r["qcec"] == "equivalent" and r["same_structure"] for r in rs),
                "control": dict(Counter(r["control"] for r in rs)),
                "max_lowered_qubits": max([r["lowered_qubits"] for r in rs if isinstance(r["lowered_qubits"], int)],
                                          default=0),
                "qcec_seconds_median": sorted(r["qcec_s"] for r in rs)[len(rs) // 2] if rs else None,
                "qcec_seconds_max": max((r["qcec_s"] for r in rs), default=None)}
    summary = {"part": part, "circuits": len(names), "pipelines": labels, "rows": len(rows),
               "unchanged_outputs": sum(not r["changed"] for r in rows),
               "duplicate_outputs": sum("duplicate_of" in r for r in rows),
               "distinct_changed": tally(distinct),
               "by_qubits": {q: tally([r for r in distinct if r["qubits"] == q])
                             for q in sorted({r["qubits"] for r in distinct})},
               "by_pipeline": {p: tally([r for r in distinct if r["pipeline"] == p]) for p in labels},
               "timeout_s": dict(Counter(r.get("timeout_s") for r in checks.values())),
               "seconds_this_run": round(time.time() - t0, 1)}
    if part == "random":
        summary["per_size"] = args.per_size
    with gzip.open(os.path.join(RESULTS, f"qcec_{part}.csv.gz"), "wt", newline="") as fh:
        import csv
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(RESULTS, f"qcec_{part}.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    log(f"done: {json.dumps(summary['distinct_changed'])}")


if __name__ == "__main__":
    main()
