"""Small test of one change: conditional blocks on several qubits (README Section 16.13).

In the dynamic-circuit test we lost to qlin on TFIM and on one fan-out circuit. The cause: a conditional block that acts on several qubits was neither
replaced by gates nor given to the time router. feedforward.one_qubit_conditionals now writes such a block as one conditional per qubit. This
test asks whether that helps on circuits that played no part in finding or making the change. All tests before it used the old version.

CLAIMS      1. The new version is shorter on Kingston than the old one (commit OLD).
            2. The new version is shorter than qlin (O3 on qlin's program, the faster of two inputs).
            Both with the gates option ("ours_gates"). The normal version is reported beside them and decides nothing.
MEASURE     As in dynamic_test.py: x = mean over the seeds of ln(ours / other), R = exp of the mean over circuits, a 95% interval from 20,000 resamples
            of whole families within each group, a circuit is won by more than 0.05%.
VERDICT     For each claim: "holds" if the whole interval of R is below 1 and more than half of the circuits are won, "fails" if R is 1 or more or
            fewer circuits are won than lost, "not shown" otherwise.
CIRCUITS    Every circuit of conditionals_export.py that qlin can compile, is still dynamic after O3 and is not in an earlier test. All have a
            conditional on several qubits (also after O3), so this measures the change where it applies, not on dynamic circuits in general.
            LIMITS, known before the run: fan-out and TFIM are the families in which the gap was found, here at new sizes; the
            other five families were written by us. The two groups are therefore shown apart. There are 7 families, so the intervals are rough.

  python experiments/v2/conditionals_test.py --part select --circuits DIR --qlin CLONE
  python experiments/v2/conditionals_test.py --part programs --qlin CLONE          # after the list is committed
  python experiments/v2/conditionals_test.py --part run --version new --seeds 10
  python experiments/v2/conditionals_test.py --part run --version old --seeds 10   # this file in a checkout of OLD, with the same checkpoints folder
  python experiments/v2/conditionals_test.py --part summary
"""
import argparse
import gzip
import json
import os

import dynamic_test as D
import blind_test as B
import physical_search as P
import wide_test as W

OLD = "71bba5e"
D.GROUPS = {"dynamarq": ("fanout", "tfim"), "textbook": ("pauli_gadget", "ghz_fusion", "logical_teleport", "measured_uncompute", "random_blocks")}
D.TOTAL = D.GROUP = D.FAMILY = 100                               # no limit: all that pass
DYNAMIC = D.listed()
D.LIST, D.INPUTS = (os.path.join(P.RESULTS, "conditionals_test_" + f) for f in ("circuits.json", "inputs.tgz"))
D.PROGRAMS = os.path.join(P.RESULTS, "conditionals_test_qlin_programs.json")
D.ORIG = os.path.join(P.CKPT, "conditionals", "orig")
ROWS, OUT = os.path.join(P.RESULTS, "conditionals_test_rows.jsonl.gz"), os.path.join(P.RESULTS, "conditionals_test.json")


def raw(version):
    return os.path.join(P.CKPT, f"conditionals_test_{version}.jsonl")


def select(root, qlin_root):
    earlier = W.earlier
    W.earlier = lambda: earlier() + [P.load(os.path.join(P.PRE, c["key"])) for c in DYNAMIC]
    candidates = D.candidates
    D.candidates = lambda *a: {g: {f: [(lib, name, lambda make=make: spanning(make())) for lib, name, make in circs] for f, circs in fams.items()}
                               for g, fams in candidates(*a).items()}
    D.select(root, qlin_root, None)


def spanning(circ):
    if not any(i.operation.name == "if_else" and len(i.qubits) > 1 for i in circ.data):
        raise ValueError("no conditional on several qubits")
    return circ


def run(version, seeds, workers, only=None):
    import superopt.feedforward as F
    assert hasattr(F, "one_qubit_conditionals") == (version == "new"), f"{F.__file__} is not the {version} version"
    B.circuits, B.ORIG, B.out_file = lambda _: D.listed(), D.ORIG, lambda _: raw(version)
    B.run("run", seeds, workers, only)


def summary():
    import final_compare_summary as FS
    if os.path.exists(raw("new")):
        rows = {}
        for version in ("new", "old"):
            with open(raw(version)) as fh:
                for r in map(json.loads, fh):
                    rows[r["key"], r["seed"], version] = r
        with open(ROWS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
            fh.write("".join(json.dumps({"version": k[2], **rows[k]}) + "\n" for k in sorted(rows)).encode())
    with gzip.open(ROWS, "rt") as fh:
        rows = [json.loads(line) for line in fh]
    info = {c["key"]: c for c in D.listed()}
    old = {(r["key"], r["seed"]): r for r in rows if r["version"] == "old" and "error" not in r}
    good = [{**r, "old_gates": old[r["key"], r["seed"]]["ours_gates"], "old_normal": old[r["key"], r["seed"]]["ours"]}
            for r in rows if r["version"] == "new" and "error" not in r and (r["key"], r["seed"]) in old]
    res = {"runs": len(good), "errors": [[r["version"], r["key"], r["seed"], r["error"]] for r in rows if "error" in r],
           "missing": sorted(set(info) - {r["key"] for r in good}),
           "not_legal": [[r["key"], r["seed"], a] for r in good for a in ("ours", "ours_gates", "old_gates", "old_normal") if not r[a]["legal"]]}
    for name, first, second in (("claim_1_new_against_old", "ours_gates", "old_gates"), ("claim_2_new_against_qlin", "ours_gates", "tool"),
                                ("old_against_qlin", "old_gates", "tool"), ("normal_new_against_old", "ours", "old_normal"),
                                ("normal_new_against_qlin", "ours", "tool"), ("new_against_qlin_same_compile_time", "ours_gates", "tool_time")):
        res[name] = D.against(good, info, first, second)
    res["cut_against_o3"] = {a: FS.cuts(good, a) for a in ("ours", "ours_gates", "old_normal", "old_gates", "tool")}
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps({k: ({g: x for g, x in v.items() if g != "per_circuit"} if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["select", "programs", "unpack", "run", "summary"])
    ap.add_argument("--circuits")
    ap.add_argument("--qlin")
    ap.add_argument("--version", choices=["new", "old"], default="new")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.part == "select":
        select(a.circuits, os.path.abspath(a.qlin))
    elif a.part == "programs":
        D.programs(os.path.abspath(a.qlin))
    elif a.part == "unpack":
        D.unpack()
    elif a.part == "summary":
        summary()
    else:
        run(a.version, a.seeds, a.workers, a.only)


if __name__ == "__main__":
    main()
