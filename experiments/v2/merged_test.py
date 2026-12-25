"""The merged optimizer on the circuits of the two main tests, next to the version that those tests measured (README Section 16.15).

The tables of Sections 16.6 (180 suite circuits) and 16.7 (97 circuits of the blind test) are for the version before the parity rewrites of
Section 16.14. Here both versions run on the same circuits, with the same seeds, on the same machine.

This is a check for consistency and NO new evidence: the parity rewrites were built and tuned on circuits of these two tests, so they are not
blind for the merged version. The 93 new circuits of Section 16.14 are the evidence. Nothing in superopt/ is changed because of these results.

ARMS        before        time_search.search_times at commit BEFORE, the version of Sections 16.6 and 16.7
            merged        time_search.search_times of this commit: the parity rewrites, and the fix for conditionals of Section 16.13
            each also with the gates option (final_compare.GATES) on circuits with conditionals, and O3 with the same seed
MACHINE     The stored rows of Sections 16.6 and 16.7 come mostly from a Windows laptop, where Qiskit's mapping differs from Linux. So `before` runs again
            here, and merged / before uses only rows of this machine. The stored rows serve to see how much the machine matters.
            Against quspect and qlin, the tools' stored rows (10 seeds) are used: the time of a finished circuit does not depend on the machine.
            3 seeds, not 10: one seed of both versions takes this machine 1.5 hours.
MEASURE     Kingston's model. Cuts against O3 as in Sections 16.6 and 16.7: per circuit the mean over seeds, per group the mean over circuits.
            Ratios as in Section 16.14: x = mean over the seeds of ln(a / b), R = exp of the mean over circuits; a circuit is won by more than 0.05%.
            Compile time: processor time, one thread per run, WORKERS runs at once.
CHECKS      Every output on Kingston's gates and couplers. The outputs of seed 0 of `merged` are simulated against the input (conditionals_test_verify.compared).

  python experiments/v2/merged_test.py --part run --before DIR     # DIR: a checkout of BEFORE with the same checkpoints folder
  python experiments/v2/merged_test.py --part verify
  python experiments/v2/merged_test.py --part summary
  python experiments/v2/merged_test.py --part fix --before DIR                # added after the results: DIR is a checkout of 1d2ee96, the version
                                                                              # with the fix for conditionals and without the parity rewrites
"""
import argparse
import gzip
import json
import math
import os
import re
import statistics as st
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BEFORE, PATIENCE = "95b217b", 240                                # seconds for the simulation of one output


def paths():
    import physical_search as P
    return {"raw": os.path.join(P.CKPT, "merged_test.jsonl"), "outputs": os.path.join(P.CKPT, "merged"),
            **{k: os.path.join(P.RESULTS, f"merged_test{v}") for k, v in (("rows", "_rows.jsonl.gz"), ("out", ".json"), ("verify", "_verify.json"))}}


def circuits():
    """[(key, "suite" or "blind")]"""
    import blind_test as B
    import physical_search as P
    return [(k, "suite") for k, _ in P.circuits()] + [(c["key"], "blind") for c in B.circuits("run")]


def stored():
    """{key: rows of Sections 16.6 and 16.7}"""
    import physical_search as P
    out = {}
    for name in ("final_compare", "blind_test"):
        last = {}
        with gzip.open(os.path.join(P.RESULTS, name + "_rows.jsonl.gz"), "rt") as fh:
            for r in map(json.loads, fh):
                if r.get("part", "run") == "run":
                    last[r["key"], r["seed"]] = r
        for (key, _), r in last.items():
            if "error" not in r:
                out.setdefault(key, []).append(r)
    return out


# ---------- runs ----------

def serve(root, version):
    """Compiles what comes in on stdin, [key, seed] per line, with the checkout `root`."""
    sys.path[:0] = [root, os.path.join(root, "experiments", "v2"), os.path.join(root, "benchmarks")]
    import any_angle as A
    import compare_tools as C
    import final_compare as F
    import hardware as hw
    import physical_search as P
    import superopt
    import time_search as T
    from superopt.time_search import search_times
    assert os.path.realpath(superopt.__file__).startswith(os.path.realpath(root) + os.sep), superopt.__file__
    os.environ["SUPEROPT_THREADS"] = "1"
    g, folder = P._setup(), os.path.join(P.CKPT, "merged")
    os.makedirs(folder, exist_ok=True)

    def ours(pre, key, seed, gates):
        A._forget()                                              # no result of an earlier circuit is reused
        cpu = time.process_time()
        out, end, rep = search_times(pre, hw.TARGET, seed, g["table"], g["alts"], measure=T._measure, gates=gates)
        cpu = time.process_time() - cpu
        if seed == 0 and version == "merged":
            P.save(out, os.path.join(folder, f"{key}.{gates}"))    # not every circuit fits Qiskit's own format
        return {**F.describe(out, end, cpu), "version": rep["best"]["version"] if "best" in rep else None, "legal": C.legal(out)}

    def one(key, seed):
        pre = P.load(os.path.join(P.PRE, key))
        row = {"o3": F.describe(*P.plain(pre, seed)), "ours": ours(pre, key, seed, 0)}
        if "if_else" in pre.count_ops():
            row["ours_gates"] = ours(pre, key, seed, F.GATES)
        return row
    one("mqt_dj_4", 1)
    one("mqt_dynamic_qft_4", 1)
    print("ready", flush=True)
    for line in sys.stdin:
        key, seed = json.loads(line)
        try:
            row = one(key, seed)
        except Exception as e:
            row = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps({"key": key, "seed": seed, "arm": version, **row}), flush=True)


class Server:
    def __init__(self, version, root):
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1")
        self.process = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--part", "serve", "--before", os.path.abspath(root), "--version", version],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self.line("ready")

    def line(self, start):
        for line in self.process.stdout:
            if line.startswith(start):
                return line
        raise RuntimeError("a worker ended")

    def ask(self, *job):
        self.process.stdin.write(json.dumps(job) + "\n")
        self.process.stdin.flush()
        return json.loads(self.line("{"))


def run(before, seeds, workers, only=None):
    """The jobs that are not in the raw file yet, seed after seed; both versions of a job right after one another."""
    raw, done = paths()["raw"], set()
    if os.path.exists(raw):
        with open(raw) as fh:
            done = {(r["key"], r["seed"], r["arm"]) for r in map(json.loads, fh) if "error" not in r}
    cost = {k: max(r.get("ours_gates", r["ours"])["s"] for r in rows) for k, rows in stored().items()}
    order = sorted((k for k, _ in circuits() if not only or k in only), key=lambda k: -cost[k])
    jobs = [(k, s) for s in seeds for k in order]                # within a seed, long ones first
    total, lock, start = len(jobs), threading.Lock(), time.time()
    roots = {"before": before, "merged": os.path.dirname(os.path.dirname(HERE))}
    with open(raw, "a") as write:
        def loop():
            servers = {v: Server(v, r) for v, r in roots.items()}
            while True:
                with lock:
                    if not jobs:
                        break
                    key, seed = jobs.pop(0)
                for v in servers:
                    if (key, seed, v) in done:
                        continue
                    try:
                        row = servers[v].ask(key, seed)
                    except (RuntimeError, OSError):              # its process died
                        row, servers[v] = {"key": key, "seed": seed, "arm": v, "error": "crashed"}, Server(v, roots[v])
                    with lock:
                        write.write(json.dumps(row) + "\n")
                        write.flush()
                print(f"{time.time() - start:7.0f} s  {total - len(jobs)}/{total}  {key} {seed}", flush=True)
            for s in servers.values():
                s.process.stdin.close()
        threads = [threading.Thread(target=loop) for _ in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()


# ---------- results ----------

def _late(*_):
    raise TimeoutError(f"not done after {PATIENCE} s")


def _verified(job):
    import signal
    import conditionals_test_verify as CV
    import physical_search as P
    key, gates = job
    out = P.load(os.path.join(paths()["outputs"], f"{key}.{gates}"))
    signal.signal(signal.SIGALRM, _late)
    signal.alarm(PATIENCE)                                       # iterative phase estimation on 64 bits has too many branches
    try:
        far, how = CV.compared(P.load(os.path.join(P.PRE, key)), out)
    except Exception as e:                                       # too large for either simulator
        far, how = None, f"{type(e).__name__}: {e}"[:200]
    signal.alarm(0)
    return {"key": key, "gates": gates, "distance": far, "method": how}


def verify(workers=3, widest=22):
    from concurrent.futures import ProcessPoolExecutor
    rows = {(r["key"], r["seed"], r["arm"]): r for r in measured()}
    jobs = [(k, g) for k, r in ((k, rows.get((k, 0, "merged"))) for k, _ in circuits()) if r
            for g, arm in ((0, "ours"), (4, "ours_gates")) if arm in r and stored()[k][0]["qubits"] <= widest]
    with ProcessPoolExecutor(workers) as pool:
        done = []
        for r in pool.map(_verified, jobs):
            done.append(r)
            print(len(done), len(jobs), json.dumps(r), flush=True)
    far = [r for r in done if r["distance"]]
    res = {"outputs": len(done), "simulated": len(far), "largest": max(max(r["distance"]) for r in far),
           "over_1e-9": [[r["key"], r["gates"], r["distance"]] for r in far if max(r["distance"]) > 1e-9],
           "not_simulated": [[r["key"], r["gates"], r["method"]] for r in done if not r["distance"]]}
    with open(paths()["verify"], "w") as fh:
        json.dump({**res, "rows": done}, fh, indent=1)
        fh.write("\n")
    print(json.dumps(res, indent=1))


def measured():
    """The rows of this test; the raw file, where there is one, is saved as the committed one first."""
    f = paths()
    if os.path.exists(f["raw"]):
        rows = {}
        with open(f["raw"]) as fh:
            for r in map(json.loads, fh):
                at = r["key"], r["seed"], r["arm"]
                if at not in rows or "error" in rows[at]:
                    rows[at] = r
        with open(f["rows"], "wb") as out, gzip.GzipFile("", "wb", fileobj=out, mtime=0) as fh:
            fh.write("".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)).encode())
    with gzip.open(f["rows"], "rt") as fh:
        return [json.loads(line) for line in fh]


def fix(root):
    """Added after the results were seen: on circuits with conditionals that got shorter or longer (seed 0), how much is the fix of Section 16.13 alone?"""
    rows, out = {}, []
    for r in measured():
        if r["seed"] == 0 and "ours_gates" in r:
            rows.setdefault(r["key"], {})[r["arm"]] = r
    arms, server = ("ours", "ours_gates"), Server("fix", root)
    for key, v in rows.items():
        if any(abs(v["merged"][a]["ns"] / v["before"][a]["ns"] - 1) > 5e-4 for a in arms):
            mid = server.ask(key, 0)
            out.append({"key": key, **{a: [v["before"][a]["ns"], mid[a]["ns"], v["merged"][a]["ns"]] for a in arms}})
            print(json.dumps(out[-1]), flush=True)
    with open(paths()["out"].replace(".json", "_fix.json"), "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")


def summary():
    import blind_test as B
    import wide_test as W
    rows, old, test = measured(), stored(), dict(circuits())
    good = [r for r in rows if "error" not in r]
    family = {c["key"]: c["family"] for c in B.circuits("run")} | {k: re.sub(r"_\d+$", "", k) for k, t in test.items() if t == "suite"}
    source = {c["key"]: c["source"] for c in B.circuits("run")}
    dynamic = {k for k, rs in old.items() if any("ours_gates" in r for r in rs)}
    tool = {k: next((r["tool_name"] for r in rs if "tool" in r), None) for k, rs in old.items()}
    got = {}                                                     # {arm: {key: {seed: time}}}; "best": with the gates option where there is one
    for r in good:
        for arm, x in ((r["arm"], r["ours"]), (r["arm"] + "_best", r.get("ours_gates", r["ours"])), (r["arm"] + "_o3", r["o3"])):
            got.setdefault(arm, {}).setdefault(r["key"], {})[r["seed"]] = x["ns"]
    for k, rs in old.items():
        for r in rs:
            for arm, x in (("stored", r["ours"]), ("stored_best", r.get("ours_gates", r["ours"])), ("tool", r.get("tool")), ("stored_o3", r["o3"])):
                if x:
                    got.setdefault(arm, {}).setdefault(k, {})[r["seed"]] = x["ns"]

    def ratio(a, b, keys):
        out = []
        for k in keys:
            x, y = got[a].get(k), got[b].get(k)
            if not x or not y:
                continue
            both = set(x) & set(y) if b.startswith("before") else None          # the same machine: seed by seed
            x, y = ([v[s] for s in (both or v)] for v in (x, y))
            diff = st.mean(map(math.log, x)) - st.mean(map(math.log, y))
            out.append({"key": k, "half": test[k], "family": family[k], "x": diff,
                        "result": "win" if diff < math.log(1 - 5e-4) else "loss" if diff > -math.log(1 - 5e-4) else "tie"})
        return {**W.ratio(out), "per_circuit": {r["key"]: round(math.exp(r["x"]), 4) for r in sorted(out, key=lambda r: r["x"])}} if out else None

    def cut(arm, keys):
        o3 = got[arm.split("_")[0] + "_o3"]
        per = [100 * st.mean(1 - ns / o3[k][s] for s, ns in got[arm][k].items()) for k in keys if k in got[arm]]
        return round(st.mean(per), 2) if per else None
    import mapping_search as M
    suite, blind = ([k for k, t in test.items() if t == want] for want in ("suite", "blind"))
    groups = {"suite": suite, "suite_held_out": [k for k in suite if k not in M.DEVELOP], "blind": blind,
              **{f"blind_{s}": [k for k in blind if source[k] == s] for s in dict.fromkeys(source.values())},
              "suite_dynamic": [k for k in suite if k in dynamic], "blind_dynamic": [k for k in blind if k in dynamic],
              "blind_without_revlib": [k for k in blind if source[k] != "revlib"], "blind_ordinary_without_revlib": [k for k in blind if source[k] != "revlib" and tool[k] == "quspect"],
              **{f"{name}_{t}": [k for k in keys if tool[k] == t] for name, keys in (("suite", suite), ("blind", blind)) for t in ("quspect", "qlin")}}
    res = {"circuits": len(test), "runs": len(good), "errors": [[r["key"], r["seed"], r["arm"], r["error"]] for r in rows if "error" in r],
           "not_legal": [[r["key"], r["seed"], r["arm"]] for r in good if not all(r[a]["legal"] for a in ("ours", "ours_gates") if a in r)],
           "o3_differs_between_versions": sum(got["before_o3"][k][s] != ns for k, v in got["merged_o3"].items() for s, ns in v.items() if s in got["before_o3"].get(k, {}))}
    for name, keys in groups.items():
        res[name] = {"circuits": len(keys), "cut_against_o3": {arm: cut(arm, keys) for arm in ("stored", "before", "merged", "stored_best", "before_best", "merged_best")},
                     "merged / before": ratio("merged", "before", keys), "merged / before, gates option": ratio("merged_best", "before_best", keys)}
    for name, keys in (("suite", suite), ("blind", blind)):
        for t, option in (("quspect", ""), ("qlin", ""), ("qlin", "_best")):
            some = [k for k in keys if tool[k] == t]
            res[f"{name} against {t}{', gates option' if option else ''}"] = {v: ratio(v + option, "tool", some) for v in ("stored", "before", "merged")}
    res["machine"] = {"before / stored": ratio("before", "stored", test), "o3 here / o3 stored": ratio("before_o3", "stored_o3", test)}
    pairs = {}
    for r in good:
        pairs.setdefault((r["key"], r["seed"]), {})[r["arm"]] = r
    pairs = [p for p in pairs.values() if len(p) == 2]
    res["processor_seconds"] = {a: {v: [round(f(p[v][a]["s"] for p in pairs if a in p[v]), 2) for f in (st.mean, st.median)] for v in ("before", "merged")} for a in ("ours", "ours_gates")}
    with open(paths()["out"], "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    short = lambda x: {k: short(v) for k, v in x.items() if k != "per_circuit"} if isinstance(x, dict) else x          # noqa: E731
    for k, v in res.items():
        print(k, json.dumps(short(v)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["run", "verify", "summary", "fix", "serve"])
    ap.add_argument("--before")
    ap.add_argument("--version")
    ap.add_argument("--seeds", type=int, nargs="+", default=[3], help="a number of seeds, or a first and a last one")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.part == "serve":
        serve(a.before, a.version)
        return
    import final_compare  # noqa: F401  first: sets the paths
    if a.part == "run":
        run(a.before, range(a.seeds[0]) if len(a.seeds) == 1 else range(a.seeds[0], a.seeds[1] + 1), a.workers, set(a.only) if a.only else None)
    elif a.part == "fix":
        fix(a.before)
    else:
        {"verify": verify, "summary": summary}[a.part]()


if __name__ == "__main__":
    main()
