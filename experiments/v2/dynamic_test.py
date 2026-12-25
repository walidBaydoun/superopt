"""The dynamic-circuit test: ours against qlin on new dynamic circuits (README Section 16.10).

In the blind test ours was shorter than qlin's on average, but the whole lead came from error correction. This test has many kinds of dynamic
circuits, none used before. The claim, what counts as a win and the list are committed before anything runs; superopt/ stays as it is.

THE CLAIM   On dynamic circuits that qlin can compile, ours is shorter on Kingston than qlin's (O3 on qlin's program, the faster of two
            inputs). Ours is "ours_gates", the version that may replace feed-forward by gates: qlin does the same replacement, a textbook method, so
            this compares the full tools. "ours", the normal version without it, is reported right beside it and decides nothing.
            For a circuit without a conditional gate the two are the same.
            CHANGED before anything had run: at first (2c95c9f) the normal version carried the claim. The option was chosen after it had done
            well in the blind test, whose circuits are not in this list. Circuits, measure and verdict rule were not changed.

MEASURE     As in wide_test.py: x = mean over the seeds of ln(ours / qlin's) for each circuit, R = exp of the mean of x over circuits, a 95%
            interval from 20,000 resamples of whole families within each group, and a circuit is won by more than 0.05%.
VERDICT     "holds" if the whole interval of R is below 1 and more than half of all circuits are won, "fails" if R is
            1 or more or fewer circuits are won than lost, "not shown" otherwise. A seed that ends in an error is left out and listed.

CIRCUITS    Six groups, at most GROUP circuits each and at most FAMILY of one family, so that no kind decides the average:
            gates       long-range and teleported gates            codes       error correction
            patterns    measurement-based programs                 arithmetic  adders, comparisons and lookup with ANDs undone by a measurement
            algorithms  simulation, estimation, circuit cutting    random      random dynamic circuits
            GROUPS lists the families. A family of the earlier tests is left out, unless qlin was the better one there (fan-out, long-range CNOT, CNOT
            ladder, teleportation, measurement patterns): those are in, at new sizes. That works against us.
            The groups take turns, in each the families, in each family the circuits, all in the order of a hash, until TOTAL are taken or none is
            left. A circuit is left out if
              * it is one of the suite, of the blind test or an earlier one of the list, or is no longer dynamic after O3, or
              * it has a loop, or a measurement or reset inside a conditional block, as no earlier test had, or
              * it has more than 156 qubits or more than 3,000 operations as O3's Clifford+T circuit, or
              * qlin cannot compile it within tools_qlin.LIMIT_S seconds from either input. It simulates each program: up to 12 qubits, or Clifford
                circuits, and up to 40 conditional blocks. Only whether it finishes enters the rule, not what it returns; the ones it cannot do are listed.

  python experiments/v2/dynamic_test.py --part select --circuits DIR --qlin CLONE   # DIR/LIBRARY/FAMILY-SIZE.{json,qpy}
  python experiments/v2/dynamic_test.py --part programs --qlin CLONE                # after the list is committed: qlin's programs
  python experiments/v2/dynamic_test.py --part unpack                               # on the test machine
  python experiments/v2/dynamic_test.py --part trial --workers 4                    # two dynamic circuits of the blind test
  python experiments/v2/dynamic_test.py --part run --seeds 10 --workers 4
  python experiments/v2/dynamic_test.py --part summary
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import re
import statistics as st
import subprocess
import sys
import tarfile
import tempfile

import final_compare  # noqa: F401  first: sets the paths
import blind_test as B
import compare_tools as C
import physical_search as P
import wide_test as W

W.P = P
TOTAL, GROUP, FAMILY = 50, 12, 3
GROUPS = {"gates": ("fanout", "cnot_ladder", "long_range_cnot", "long_range_cnot_sparse", "teleportation", "chain_teleport"),
          "codes": ("shors_nine_qubit_code", "color_code"),
          "patterns": ("mbqc_rotation", "mbqc_ising", "mbqc_ansatz", "mbqc_fourier", "mbqc_toffoli"),
          "arithmetic": ("qualtran_add", "qualtran_controlled_add", "qualtran_subtract", "qualtran_add_constant", "qualtran_greater_than",
                         "qualtran_less_than_constant", "qualtran_qrom", "qualtran_multi_and", "qualtran_out_of_place_adder", "pennylane_semi_adder",
                         "pennylane_controlled_semi_adder", "pennylane_select"),
          "algorithms": ("tfim", "mlqae", "quantum_metropolis", "shor_n5", "gate_cut", "wire_cut"),
          "random": ("random_dynamic",)}
TRIAL = ("blind_qlin_hand_decode_reset", "blind_qlin_dynamarq_fanout4")
LIST, INPUTS = (os.path.join(P.RESULTS, "dynamic_test_" + f) for f in ("circuits.json", "inputs.tgz"))
ROWS, OUT = os.path.join(P.RESULTS, "dynamic_test_rows.jsonl.gz"), os.path.join(P.RESULTS, "dynamic_test.json")
PROGRAMS = os.path.join(P.RESULTS, "dynamic_test_qlin_programs.json")
ORIG, QLIN = os.path.join(P.CKPT, "dynamic", "orig"), os.path.join(C.TOOLS, "qlin")


# ---------- the list ----------

def digest(name):
    return hashlib.sha256(f"dynamic/{name}".encode()).hexdigest()


def built(data):
    """A Qiskit circuit from {"qubits", "bits", "ops"} (dynamic_test_export.py)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr
    circ = QuantumCircuit(data["qubits"], data["bits"])

    def add(ops):
        for op in ops:
            if op[0] == "gate":
                getattr(circ, op[1])(*op[2], *op[3])
            elif op[0] == "measure":
                circ.measure(op[1], op[2])
            elif op[0] == "reset":
                circ.reset(op[1])
            else:
                with circ.if_test(condition(op[1])):
                    add(op[2])

    def condition(bits):
        if len(bits) == 1:
            return (circ.clbits[bits[0]], 1)
        out = expr.lift(circ.clbits[bits[0]])
        for b in bits[1:]:
            out = expr.bit_xor(out, circ.clbits[b])
        return out
    add(data["ops"])
    return circ


def finished(circ):
    """Without barriers, and with a measurement of every qubit whose last operation is a gate."""
    from qiskit import ClassicalRegister
    out, last = circ.copy_empty_like(), {}
    for i in circ.data:
        if i.operation.name == "barrier":
            continue
        out.append(i)
        for q in i.qubits:
            last[q] = i.operation.name
    rest = [q for q in circ.qubits if last.get(q, "reset") not in ("measure", "reset")]
    if rest:
        bits = ClassicalRegister(len(rest), "final")
        out.add_register(bits)
        out.measure(rest, bits)
    return out


def simple_blocks(circ):
    for i in circ.data:
        if i.operation.name in ("while_loop", "for_loop", "switch_case"):
            raise ValueError("a loop or switch")
        for block in getattr(i.operation, "blocks", ()):
            if {"measure", "reset"} & set(block.count_ops()):
                raise ValueError("a measurement or reset inside a conditional block")
            simple_blocks(block)


def candidates(root, benchpress):
    """{group: {family: [(source, name, f() -> circuit)]}}, each family in hash order."""
    from qiskit import qasm2, qpy
    group_of = {f: g for g, fams in GROUPS.items() for f in fams}
    out = {g: {} for g in GROUPS}

    def load(path):
        if path.endswith(".json"):
            with open(path) as fh:
                return built(json.load(fh))
        if path.endswith(".qasm"):
            return qasm2.load(path, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
        with open(path, "rb") as fh:
            return qpy.load(fh)[0]
    files = [(lib, f, os.path.join(root, lib, f)) for lib in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, lib)) for f in sorted(os.listdir(os.path.join(root, lib)))]
    if benchpress:
        files.append(("qasmbench", "shor_n5-5.qasm", os.path.join(benchpress, "benchpress", "qasm", "qasmbench-small", "shor_n5", "shor_n5.qasm")))
    for lib, f, path in files:
        family, size = f.rsplit(".", 1)[0].split("-", 1)
        out[group_of[family]].setdefault(family, []).append((lib, f"{family}-{size}", lambda p=path: load(p)))
    for fams in out.values():
        for circs in fams.values():
            circs.sort(key=lambda c: digest(c[0] + "/" + c[1]))
    return out


def bridge(root):
    import pathlib
    sys.path.insert(0, os.path.join(root, "bench"))
    import qlin_qiskit as Q
    Q.ROOT = pathlib.Path(tempfile.mkdtemp())                    # its bridge writes temporary files to ROOT/target
    (Q.ROOT / "target").mkdir()
    return Q


def qlin_accepts(circ, Q):
    """Whether qlin compiles it. What it returns is thrown away unread."""
    import tools_qlin as T
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "c.qlin")
        with open(src, "w") as fh:
            fh.write(Q.from_qiskit(circ))
        try:
            p = subprocess.run([str(Q.QLIN), *T.VARIANTS["opt"], *T.MODEL, src], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=T.LIMIT_S)
        except subprocess.TimeoutExpired:
            return f"over {T.LIMIT_S} s"
        return p.stderr.strip()[:100] or "no reason given" if p.returncode else None


def select(root, qlin_root, benchpress):
    from qiskit import qpy, transpile
    Q = bridge(qlin_root)
    os.makedirs(ORIG, exist_ok=True)
    os.makedirs(P.PRE, exist_ok=True)
    seen, chosen, left_out = W.earlier(), [], []
    queues = {g: {f: list(c) for f, c in sorted(fams.items(), key=lambda x: digest("family/" + x[0]))} for g, fams in candidates(root, benchpress).items()}
    count = lambda what, name: sum(c[what] == name for c in chosen)  # noqa: E731

    def take(group, family):
        """The family's next circuit that passes, if any."""
        queue = queues[group][family]
        while queue and count("family", family) < FAMILY:
            source, name, make = queue.pop(0)
            try:
                circ = finished(make())
                simple_blocks(circ)
                circ = transpile(circ, basis_gates=C.IN_GATES + ["if_else", "measure", "reset"], optimization_level=0)
                pre = B.clifford_t(circ)
                if circ.num_qubits > B.MAX_QUBITS or pre.size() > B.MAX_OPS:
                    raise ValueError(f"{circ.num_qubits} qubits, {pre.size()} operations")
                if not C.is_dynamic(pre):
                    raise ValueError("not dynamic after O3")
                if any(pre == other for other in seen):
                    raise ValueError("same circuit as an earlier one")
                reasons = [qlin_accepts(c, Q) for c in (pre, circ)]
                if all(reasons):
                    raise ValueError(f"qlin: {reasons[0]}")
            except Exception as e:
                left_out.append([group, family, name, f"{type(e).__name__}: {e}"[:200]])
                print("   left out", *left_out[-1], flush=True)
                continue
            seen.append(pre)
            key = "dynamic_" + source + "_" + re.sub(r"[^A-Za-z0-9]+", "_", name)
            P.save(pre, os.path.join(P.PRE, key))
            with open(os.path.join(ORIG, key + ".qpy"), "wb") as fh:
                qpy.dump(circ, fh)
            ops = pre.count_ops()
            chosen.append({"key": key, "group": group, "family": family, "source": source, "qubits": pre.num_qubits, "ops": pre.size(),
                           "conditions": ops.get("if_else", 0), "resets": ops.get("reset", 0)})
            print(json.dumps(chosen[-1]), flush=True)
            return True
        return False
    turn = {g: 0 for g in GROUPS}
    active = [g for g in GROUPS if queues[g]]
    while active and len(chosen) < TOTAL:
        for g in list(active):
            fams = list(queues[g])
            got = False
            for _ in fams:                                       # the next family of this group that still has one
                family = fams[turn[g] % len(fams)]
                turn[g] += 1
                if take(g, family):
                    got = True
                    break
            if not got or count("group", g) >= GROUP:
                active.remove(g)
            if len(chosen) >= TOTAL:
                break
    with open(LIST, "w") as fh:
        json.dump({"circuits": chosen, "left_out": left_out}, fh, indent=1)
        fh.write("\n")


def listed():
    with open(LIST) as fh:
        return json.load(fh)["circuits"]


def programs(qlin_root):
    """qlin's search on both inputs of every circuit, as in the blind test, and the archive for the test machine."""
    import tools_qlin as T
    Q = bridge(qlin_root)
    T.VARIANTS = {"opt": T.VARIANTS["opt"]}
    os.makedirs(QLIN, exist_ok=True)
    rows = [r for c in listed() for r in T.programs(c["key"], os.path.join(ORIG, c["key"] + ".qpy"), QLIN, Q)]
    with open(PROGRAMS, "w") as fh:
        json.dump(rows, fh, indent=1)
    keys = {c["key"] for c in listed()}
    with tarfile.open(INPUTS, "w:gz") as tar:
        for d in (P.PRE, ORIG, QLIN):
            for f in sorted(os.listdir(d)):
                if f.split(".")[0] in keys and f.endswith((".qpy", ".pkl")):
                    tar.add(os.path.join(d, f), os.path.relpath(os.path.join(d, f), P.CKPT).replace(os.sep, "/"))


def unpack():
    for archive in (INPUTS, B.INPUTS):
        with tarfile.open(archive) as tar:
            tar.extractall(P.CKPT, filter="data")


# ---------- runs: the arms of final_compare.run_job ----------

def run(part, seeds, workers, only=None):
    if part == "trial":
        known = [c for c in B.circuits("run") if c["key"] in TRIAL]
        B.circuits = lambda _: known
    else:
        B.circuits, B.ORIG = lambda _: listed(), ORIG
    B.out_file = lambda p: os.path.join(P.CKPT, f"dynamic_test_{p}.jsonl")
    B.run(part, seeds, workers, only)


# ---------- summary ----------

def against(good, info, first, second):
    """R, interval, wins and verdict of one arm against another."""
    import compare_summary as S
    table = []
    for key in sorted({r["key"] for r in good if first in r and second in r}):
        rs = [r for r in good if r["key"] == key and first in r and second in r]
        a, b, o = ([r[arm]["ns"] for r in rs] for arm in (first, second, "o3"))
        table.append({"key": key, "half": info[key]["group"], "family": info[key]["family"], "x": round(st.mean(math.log(x / y) for x, y in zip(a, b)), 5), **S._versus(a, b, o)})
    whole = W.ratio(table)
    return {"all": {**whole, "verdict": W.verdict(whole)}, **{g: W.ratio([r for r in table if r["half"] == g]) for g in GROUPS if any(r["half"] == g for r in table)},
            "per_circuit": sorted(table, key=lambda r: r["x"])}


def summary():
    import final_compare_summary as FS
    raw = os.path.join(P.CKPT, "dynamic_test_run.jsonl")
    if os.path.exists(raw):
        last = {}
        with open(raw) as fh:
            for r in map(json.loads, fh):
                last[r["key"], r["seed"]] = r
        with open(ROWS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
            fh.write("".join(json.dumps(last[k]) + "\n" for k in sorted(last)).encode())
    with gzip.open(ROWS, "rt") as fh:
        rows = [json.loads(line) for line in fh]
    info = {c["key"]: c for c in listed()}
    good = [{**r, "ours_gates": r.get("ours_gates", r["ours"])} for r in rows if "error" not in r]   # no condition, no gates to put in its place
    res = {"runs": len(good), "errors": [[r["key"], r["seed"], r["error"]] for r in rows if "error" in r], "missing": sorted(set(info) - {r["key"] for r in good}),
           "not_legal": [[r["key"], r["seed"], a] for r in good for a in ("ours", "ours_gates") if not r[a]["legal"]]}
    for name, first, second in (("gates_option_against_qlin", "ours_gates", "tool"), ("normal_version_against_qlin", "ours", "tool"),
                                ("gates_option_against_qlin_same_compile_time", "ours_gates", "tool_time"),
                                ("normal_version_against_qlin_same_compile_time", "ours", "tool_time"),
                                ("gates_option_against_o3_same_compile_time", "ours_gates", "o3_time")):
        res[name] = against(good, info, first, second)
    res["cut_against_o3"] = {a: FS.cuts(good, a) for a in ("ours", "ours_gates", "tool")}
    res["verdict"] = res["gates_option_against_qlin"]["all"]["verdict"]      # the claim; the others are for information
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps({k: ({g: x for g, x in v.items() if g != "per_circuit"} if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["select", "programs", "unpack", "trial", "run", "summary"])
    ap.add_argument("--circuits")
    ap.add_argument("--qlin")
    ap.add_argument("--benchpress")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.part == "select":
        select(a.circuits, os.path.abspath(a.qlin), a.benchpress)
    elif a.part == "programs":
        programs(os.path.abspath(a.qlin))
    elif a.part == "unpack":
        unpack()
    elif a.part == "summary":
        summary()
    else:
        run(a.part, 1 if a.part == "trial" else a.seeds, a.workers, a.only)


if __name__ == "__main__":
    main()
