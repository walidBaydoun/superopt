"""Summary of clock_check.py: results/clock_check.json. Each test's own summary runs three times: on its stored rows, with our affected outputs timed by the model of IBM's
schedule ("same circuits", tests wide and final), and with the affected runs repeated ("repeated"). Nothing of the tests' own results is overwritten."""
import contextlib
import copy
import gzip
import io
import json
import math
import os
import statistics as st
import tempfile

import clock_check as K


def repeated(raw_rows):
    """The rows, those of runs that crashed left out."""
    with open(K.files()["rows"], "wb") as out, gzip.GzipFile("", "wb", fileobj=out, mtime=0) as fh:
        fh.write("".join(json.dumps(raw_rows[k]) + "\n" for k in sorted(raw_rows)).encode())


def rows():
    if os.path.exists(K.files()["raw"]):
        repeated(K.done())
    with gzip.open(K.files()["rows"], "rt") as fh:
        return {(r["test"], r["key"], r["seed"]): r for r in map(json.loads, fh)}


def changed(test, old, new, how):
    """The stored rows of a test with the affected runs replaced. how: "repeated", or "same circuits": the stored time times schedule / usual clock of the circuit that had a conditional
    (exactly its time by IBM's schedule where the repeated run gave the same circuit)."""
    out = []
    for r in copy.deepcopy(old):
        mine = new.get((test, r["key"], r["seed"]))
        if mine and "ours" in r and r["ours"].get("if_else"):
            x = mine["ours"]
            if how == "repeated":
                r["ours"] |= {k: x[k] for k in ("ns", "cz", "if_else", "legal")}
            elif "with_conditionals" in x:
                r["ours"]["ns"] *= x["with_conditionals"]["schedule"] / x["with_conditionals"]["time"]
        elif mine and r.get("arm") in mine and not r.get("timed"):
            r |= {k: mine[r["arm"]][k] for k in ("ns", "o3", "cz", "cpu", "legal")}
        out.append(r)
    return out


def summary_of(test, some):
    """The test's own summary on these rows, as it would write it."""
    with tempfile.TemporaryDirectory() as folder:
        path, out = os.path.join(folder, "rows.gz"), os.path.join(folder, "out.json")
        with gzip.open(path, "wt") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in some))
        nowhere = os.path.join(folder, "none")
        with contextlib.redirect_stdout(io.StringIO()):
            if test == "wide":
                import physical_search as P
                import wide_test as T
                T.LIST, T.ROWS, T.OUT, ckpt = os.path.join(P.RESULTS, "wide_test_circuits.json"), path, out, P.CKPT
                T.P, P.CKPT = P, nowhere
                try:
                    T.summary()
                finally:
                    P.CKPT = ckpt
            elif test == "final":
                import final_compare as F
                import final_compare_summary as T
                before, F.OUT, T.ROWS, T.OUT = F.OUT, {p: os.path.join(nowhere, p) for p in F.OUT}, path, out
                try:
                    T.summary()
                finally:
                    F.OUT = before
            else:
                T = __import__(K.SOURCE[test])
                usual = T.files
                T.files = lambda: usual() | {"raw": nowhere, "rows": path, "out": out}
                try:
                    T.summary()
                finally:
                    T.files = usual
        with open(out) as fh:
            return json.load(fh)


def short(x):
    return {k: short(v) for k, v in x.items() if not k.startswith("per_circuit") and k not in ("losses", "not_legal")} if isinstance(x, dict) else x


def picked(test, res):
    if test == "wide":
        return {k: short(res[k]) for k in ("verdict", "tool", "tool_time", "o3", "o3_time", "cut_against_o3")}
    if test == "final":
        return {k: short(res[k]) for k in ("cut_against_o3", "o3_same_compile_time", "quspect", "mirage")}
    if test == "parity":
        return {k: short(v) for k, v in res.items() if k in ("verdict", "cut_against_o3") or " / " in k}
    return {k: short(res[k]) for k in ("verdict", "worth_adding", "groups")}


def main():
    new, res = rows(), {}
    for test in K.ARMS:
        mine, old = {k: r for k, r in new.items() if k[0] == test}, K.stored(test)
        if not mine:
            continue
        had = [(k, a, x, x["with_conditionals"]) for k, r in mine.items() for a, x in r.items() if isinstance(x, dict) and "with_conditionals" in x]
        mean = lambda f: round(math.exp(st.mean(math.log(f(x, w)) for _, _, x, w in had)), 4) if had else None          # noqa: E731
        stored_ns = {(r["key"], r["seed"], r.get("arm", "ours")): (r["ours"] if "ours" in r else r).get("ns") for r in old if not r.get("timed") and "error" not in r and r.get("part") != "mirage"}
        again = [stored_ns.get((*k[1:], a)) == (x["with_conditionals"]["time"] if "with_conditionals" in x else x["ns"]) for k, r in mine.items() for a, x in r.items()
                 if isinstance(x, dict) and a != "more"]
        ratio = [math.log((x["with_conditionals"]["time"] if "with_conditionals" in x else x["ns"]) / stored_ns[(*k[1:], a)]) for k, r in mine.items() for a, x in r.items()
                 if isinstance(x, dict) and a != "more" and stored_ns.get((*k[1:], a))]
        res[test] = {"runs": len(mine), "usual clock, today's code / stored": round(math.exp(st.mean(ratio)), 4), "circuits": len({k[1] for k in mine}), "outputs_with_new_conditionals": len(had), "same_as_stored": [sum(again), len(again)],
                     "still_with_a_conditional": sum(bool(x["if_else"]) for r in mine.values() for x in r.values() if isinstance(x, dict)),
                     "schedule / usual clock": mean(lambda x, w: w["schedule"] / w["time"]), "most": round(max((w["schedule"] / w["time"] for *_, w in had), default=0), 3),
                     "repeated / usual clock": mean(lambda x, w: x["ns"] / w["time"]), "repeated / schedule": mean(lambda x, w: x["ns"] / w["schedule"]),
                     "repeated_longer_than_schedule": sum(x["ns"] > w["schedule"] * 1.0005 for _, _, x, w in had),
                     "stored": picked(test, summary_of(test, old)), "repeated": picked(test, summary_of(test, changed(test, old, new, "repeated")))}
        if test in ("wide", "final"):
            res[test]["same circuits"] = picked(test, summary_of(test, changed(test, old, new, "same circuits")))
    with open(K.files()["out"], "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    for test, r in res.items():
        print("==", test)
        for k, v in r.items():
            print("  ", k, json.dumps(v))


if __name__ == "__main__":
    main()
