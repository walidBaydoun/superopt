"""The circuits of if_option_test.py that the two later fixes can touch, run again (README Section 16.23, "After the test")

The fixes: a conditional block is searched on its own couplers (search_rewrite.rewrite_block), and with conditionals=True a program that the time router cannot read also competes as it is
(time_search.search_times). They can only matter for a circuit with a two-qubit gate inside a conditional or one that the router cannot read. The test's own rows stay as they are.

  python experiments/v2/if_option_fixed.py --part run --workers 4
  python experiments/v2/if_option_fixed.py --part summary
"""
import argparse
import gzip
import json
import os

import if_option_test as T

T.RAW, T.OUTPUTS = os.path.join(T.P.CKPT, "if_option_fixed.jsonl"), os.path.join(T.P.CKPT, "if_option_fixed_outputs")
ROWS = os.path.join(T.P.RESULTS, "if_option_fixed_rows.jsonl.gz")


def inside(circ):
    """Whether a conditional block of the circuit holds a two-qubit gate."""
    return any(b is not None and (any(len(j.qubits) > 1 and j.operation.name != "barrier" for j in b.data) or inside(b))
               for i in circ.data for b in getattr(i.operation, "blocks", ()) or ())


def touched():
    import hardware as hw

    from superopt import time_search as S
    from superopt.qiskit_fixes import attach_condition_bits
    out = set()
    for c in T.D.listed():
        circ = attach_condition_bits(T.P.load(os.path.join(T.P.PRE, c["key"])))
        if inside(circ) or not S.Problem(S._prepared(S.one_qubit_conditionals(circ), hw.TARGET, 0)).known:
            out.add(c["key"])
    return out


def run(workers):
    T.run(workers, touched())
    with open(T.RAW) as fh:
        last = {(r["key"], r["seed"]): r for r in map(json.loads, fh)}
    with open(ROWS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
        fh.write("".join(json.dumps(last[k]) + "\n" for k in sorted(last)).encode())


def summary():
    old, new = ({(r["key"], r["seed"]): r for r in map(json.loads, gzip.open(path, "rt"))} for path in (T.ROWS, ROWS))
    print(len(new), "runs, errors:", [k for k, r in new.items() if "error" in r], "refused extra runs:", [k for k, r in new.items() if "failed_extra_runs" in r])
    print("largest distance from the program:", max(r[a]["distance"] or 0 for r in new.values() for a in ("v21", "new", "new_ibm")))
    for a in ("o3", "v21", "new", "qlin", "v21_ibm", "new_ibm"):
        print(a, "changed:", [(*k, old[k][a]["ns"], r[a]["ns"]) for k, r in sorted(new.items()) if (r[a]["ns"], r[a]["cz"]) != (old[k][a]["ns"], old[k][a]["cz"])])
    info = {c["key"]: c for c in T.D.listed()}
    for name, rows in (("before", old), ("after", {**old, **new})):
        per = {k: [r for (key, _), r in sorted(rows.items()) if key == k] for k in info}
        print(name, "claim 1", T.clearly_better(T.table(per, info, "new", "v21_time")), "\n  claim 2", T.W.ratio(T.table(per, info, "new", "qlin")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("run", "summary"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    run(args.workers) if args.part == "run" else summary()
