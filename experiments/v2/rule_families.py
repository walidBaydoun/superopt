"""Which families of rules save the most time (README Section 16.30).

Every rule of the table and every alternative piece is put in exactly one family, by what it takes away. The first line that fits counts, slow operations first:

  measurement to copy       fewer measurements, more copies
  measurement removed       fewer measurements
  reset to conditional      fewer resets, more conditionals
  reset removed             fewer resets
  feed-forward to CX        fewer conditionals, more CX
  conditional removed       fewer conditionals
  CX to feed-forward        fewer CX, more conditionals
  CX removed                fewer CX
  copy removed              fewer copies
  one-qubit gates           none of these, but fewer H and X
  rearranged                no fewer of anything that takes time (alternatives only: another order or other wires)

The test, fixed before it was run:

CIRCUITS    of the 615 circuits of final_21.py (Section 16.25) one of each of the 264 families of programs, the first by the hash of its name. No two are sizes of the same algorithm
ARMS        the arm `rules` of rules_search.py (Section 16.26: the rules and the search over Qiskit's own SABRE mappings, nothing else of ours), seed 0, with
            all             every rule
            none            the same search with none
            without X       every rule but those of family X
            only X          the rules of family X alone
            fixed angles    every rule, but only for rotations by multiples of pi/4 (all other arms use them for rotations by any angle)
            best 2, 3, 4    the two, three and four families that gain the most alone, together (--part best, after the other arms)
CLOCK       as in the paper: Kingston's gate times; circuits with a conditional by the model of IBM's schedule and in time order, for every arm. A program without a conditional whose output gets
            one is compiled again without the rules that make it
RESULTS     cut 100 (1 - arm / O3). For a family X: what it gains alone, cut(only X) - cut(none), and what is lost without it, cut(all) - cut(without X); means over the circuits with a 95%
            interval, and one at 99.55% (11 families are looked at). A family is said to matter if the wider interval of either is above 0
CAUTION     The rules of "measurement to copy" save time only if a copy of a bit is as fast as the model assumes (kingston.T_COPY), which nobody has measured
NOT TESTED  the router by device time, the step on the slowest path, parities and gates in place of feed-forward are off, so the numbers are about the rules inside this search only

  python experiments/v2/rule_families.py --part run --workers 4
  python experiments/v2/rule_families.py --part best --workers 4
  python experiments/v2/rule_families.py --part summary
"""
import argparse
import functools
import gzip
import hashlib
import json
import math
import os
import statistics as st
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "benchmarks")]

SLOW = ("measure", "reset", "if", "cx", "copy", "one")
KIND = {"measure": 0, "reset": 1, "if_x": 2, "if_z": 2, "cx": 3, "copy": 4, "h": 5, "x": 5}
FAMILIES = ("measurement to copy", "measurement removed", "reset to conditional", "reset removed", "feed-forward to CX", "conditional removed", "CX to feed-forward", "CX removed", "copy removed",
            "one-qubit gates", "rearranged")


def counts(codes, table):
    """For every circuit code how many operations of each of the SLOW kinds it has."""
    codes, n = np.asarray(codes, dtype=np.int64), len(table.ops)
    offsets = np.array([o for o in table.offsets if o < 2 ** 63], dtype=np.int64)
    kind = np.array([KIND.get(op[0], len(SLOW)) for op in table.ops])
    length = np.searchsorted(offsets, codes, side="right") - 1
    rest, out = codes - offsets[length], np.zeros((len(codes), len(SLOW) + 1), np.int16)
    for step in range(int(length.max(initial=0))):
        here = step < length
        np.add.at(out, (np.flatnonzero(here), kind[rest[here] % n]), 1)
        rest = rest // n
    return out[:, :len(SLOW)]


def family(left, right, table):
    """The number in FAMILIES of each rule left -> right (circuit codes)."""
    d = counts(right, table) - counts(left, table)
    m, r, c, x, k, o = d.T
    tests = (m < 0) & (k > 0), m < 0, (r < 0) & (c > 0), r < 0, (c < 0) & (x > 0), c < 0, (x < 0) & (c > 0), x < 0, k < 0, o < 0
    return np.select(tests, range(len(tests)), len(tests))


def of_table(table):
    return family(table.keys // 3, table.values, table)


def of_alternatives(alts):
    return family(np.repeat(np.fromiter(alts._pos, np.int64, len(alts._pos)), np.diff(alts.start)), alts.values, alts)


def without(table, alts, names):
    """The table and the alternatives without some families."""
    if not names:
        return table, alts
    import copy

    from superopt.packed_table import PackedTable
    off = [FAMILIES.index(n) for n in names]
    keep = ~np.isin(of_table(table), off)
    small = PackedTable(table.keys[keep], table.values[keep], table.n_qubits)
    keep, fewer = ~np.isin(of_alternatives(alts), off), copy.copy(alts)
    fewer.values = np.asarray(alts.values)[keep].tolist()
    fewer.start = np.concatenate([[0], np.cumsum(keep)])[np.asarray(alts.start)].tolist()
    return small, fewer


# ---------- the test ----------

ARMS = ("all", "none", "fixed angles", *(f"without {x}" for x in FAMILIES), *(f"only {x}" for x in FAMILIES))


def files():
    import physical_search as P
    return {"raw": os.path.join(P.CKPT, "rule_families.jsonl"), "rows": os.path.join(P.RESULTS, "rule_families_rows.jsonl.gz"), "out": os.path.join(P.RESULTS, "rule_families.json")}


def circuits():
    import final_21 as F
    found = {}
    for c in sorted(F.listed(), key=lambda c: hashlib.sha256(c["key"].encode()).digest()):
        found.setdefault(c["family"], c)
    return list(found.values())


def off(arm):
    """The families that an arm leaves out."""
    if arm in ("all", "fixed angles"):
        return ()
    if arm.startswith("without "):
        return (arm.removeprefix("without "),)
    kept = () if arm == "none" else arm.removeprefix("only ").split(" + ")
    return tuple(x for x in FAMILIES if x not in kept)


@functools.lru_cache(maxsize=2)
def rules_of(arm):
    import physical_search as P
    g = P._setup()
    return without(g["table"], g["alts"], off(arm))


def job(c, arm):
    import any_angle as A
    import compare_tools as C
    import conditionals_test_verify as CV
    import final_21 as F
    import hardware as hw
    import physical_search as P
    import time_search as T
    from superopt.mapping_search import search_mappings
    from superopt.time_search import without_conditionals
    row = {"key": c["key"], "arm": arm}
    try:
        pre, ibm = P.load(os.path.join(P.PRE, c["key"])), c.get("clock") == "ibm"
        if arm == "o3":
            return row | F.described(*F.level_3(pre, 0, ibm))
        table, alts = rules_of(arm)
        A._forget()
        table.local_options.clear()
        options, cpu, t = {"angles": arm != "fixed angles", "fast": True, "measure": T._measure_ibm if ibm else T._measure}, time.process_time(), time.perf_counter()
        out, end, _ = search_mappings(pre, hw.TARGET, 0, table, alts, **options)
        if not ibm and not c["conditional"] and "if_else" in out.count_ops():
            row["again"] = True
            out, end, _ = search_mappings(pre, hw.TARGET, 0, *map(without_conditionals, (table, alts)), **options)
        row |= {**F.described(out, end, time.perf_counter() - t), "cpu": round(time.process_time() - cpu, 3), "legal": C.legal(out), "copies": out.count_ops().get("store", 0)}
        if pre.num_qubits <= F.CHECK_QUBITS and pre.num_clbits <= F.CHECK_BITS:
            try:
                row["distance"] = CV.compared(pre, out)[0]
            except Exception as e:
                row["why"] = f"{type(e).__name__}: {e}"[:100]
    except Exception as e:
        row |= {"error": f"{type(e).__name__}: {e}"[:300], "traceback": traceback.format_exc()[-1500:]}
    return row


def stored(path):
    if not os.path.exists(path):
        return {}
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as fh:
        return {(r["key"], r["arm"]): r for r in map(json.loads, fh)}


def run(workers, arms, only=None):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    raw = files()["raw"]
    done = {at for at, r in stored(raw).items() if "error" not in r}
    jobs = [(c, a) for a in arms for c in circuits() if (c["key"], a) not in done and (not only or c["key"] in only)]
    start = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), max_tasks_per_child=80) as pool, open(raw, "a") as fh:
        for n, f in enumerate(as_completed([pool.submit(job, *j) for j in jobs]), 1):
            r = f.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{time.time() - start:7.0f} s  {n}/{len(jobs)}  {r['arm']}  {r['key']}  {r.get('error', r.get('cpu'))}", flush=True)


def interval(x, level=0.95):
    from scipy.stats import t
    x = list(x)
    return [round(st.mean(x), 2), round(float(t.ppf((1 + level) / 2, len(x) - 1)) * st.stdev(x) / math.sqrt(len(x)), 2)]


def cuts(rows, keys):
    return {a: {k: 100 * (1 - rows[k, a]["ns"] / rows[k, "o3"]["ns"]) for k in keys} for a in sorted({a for _, a in rows} - {"o3"})}


def ranked(rows, keys):
    """The families, the one that gains the most alone first."""
    cut = cuts(rows, keys)
    return sorted(FAMILIES, key=lambda x: -st.mean(cut[f"only {x}"].values()))


def best(rows, keys):
    order = ranked(rows, keys)
    return [f"only {' + '.join(order[:n])}" for n in (2, 3, 4)]


def summary():
    f, info = files(), {c["key"]: c for c in circuits()}
    rows = stored(f["raw"]) or stored(f["rows"])
    errors = {at: r["error"] for at, r in rows.items() if "error" in r}
    keys = [k for k in info if not any(k == e for e, _ in errors)]
    cut, tables = cuts(rows, keys), {"all": keys, "with conditionals": [k for k in keys if info[k]["conditional"]], "without conditionals": [k for k in keys if not info[k]["conditional"]]}
    out = {"circuits": len(keys), "errors": [[*at, e] for at, e in errors.items()], "groups": {},
           "checks": {"outputs": len(rows) - len(errors), "not_legal": [list(at) for at, r in rows.items() if r.get("legal") is False], "simulated": sum(bool(r.get("distance")) for r in rows.values()),
                      "above_1e-9": [list(at) for at, r in rows.items() if r.get("distance") and max(r["distance"]) > 1e-9]}}
    for name, some in tables.items():
        g = out["groups"][name] = {"circuits": len(some), "cut": {a: interval(v[k] for k in some) for a, v in cut.items()}, "families": {}}
        for x in FAMILIES:
            alone, lost = ([cut[a][k] - cut[b][k] for k in some] for a, b in ((f"only {x}", "none"), ("all", f"without {x}")))
            wide = [interval(v, 1 - 0.05 / len(FAMILIES)) for v in (alone, lost)]
            g["families"][x] = {"gains_alone": interval(alone), "lost_without": interval(lost), "wide": wide, "matters": any(m > w for m, w in wide),
                                "circuits_changed": [sum(abs(v) > 0.05 for v in y) for y in (alone, lost)]}
    if os.path.exists(f["raw"]):
        with gzip.GzipFile(f["rows"], "wb", mtime=0) as fh:
            fh.write("".join(json.dumps(rows[at]) + "\n" for at in sorted(rows)).encode())
    with open(f["out"], "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=("run", "best", "summary"), required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    if a.part == "summary":
        summary()
    else:
        found = stored(files()["raw"])
        run(a.workers, ("o3", *ARMS) if a.part == "run" else best(found, [c["key"] for c in circuits() if all("error" not in found[c["key"], x] for x in ("o3", *ARMS))]), a.only)
