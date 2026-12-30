"""Earlier tests of our outputs, repeated where the clock was wrong for them (README Section 16.25).

Some rules measure a CNOT's control first and then set the target by the result, so that a program without a conditional gets one. The usual clock (hardware.py) lets such
conditionals overlap freely, which IBM's schedule does not (Section 16.17), so it is too short for these outputs, and the search chose by it. The other compilers never make a
conditional, and level 3 with the extra passes only from a reset after a measurement (four circuits of the dynamic test). Here every affected run of the earlier tests is compiled again with search_times(feedforward=True), which leaves these rules out where the output
would have a conditional, and with the other options, seeds and measures of its test. All other runs stay. The verdict rules of the tests are not changed.

    wide      Section 16.9, ours against quspect: the runs of ours with a conditional (the rows have their number)
    final     Section 16.6, the same
    parity    Section 16.14: arms old, new and more. The rows do not have the number of conditionals, so all runs of these circuits are repeated: those whose output has one in
              final_21.py (any seed, with or without the step on the slowest path; it uses the same seeds). A run whose output had none gives the same time again
    critical  Section 16.24, in the same way: arms old, new and more. Where only a further seed of `more` had a conditional, that stays, which is against the new version

  python experiments/v2/clock_check.py --part run --workers 4       # after final_21.py --part clock
  python experiments/v2/clock_check.py --part summary
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OLD = {"parity": 0}                                                  # version 2.0 as in Sections 16.6 to 16.10, before the rewrites by parities; today's code, whose circuits can differ a little
ARMS = {"wide": {"ours": OLD}, "final": {"ours": OLD}, "parity": {"old": OLD, "new": {}}, "critical": {"old": {}, "new": {"critical": True}}}
SOURCE = {"wide": "wide_test", "final": "final_compare", "parity": "parity_test", "critical": "critical_test"}


def files():
    import final_compare  # noqa: F401  first: sets the paths
    import physical_search as P
    return {"raw": os.path.join(P.CKPT, "clock_check.jsonl"), "rows": os.path.join(P.RESULTS, "clock_check_rows.jsonl.gz"), "out": os.path.join(P.RESULTS, "clock_check.json")}


def stored(test):
    files()
    import physical_search as P
    with gzip.open(os.path.join(P.RESULTS, SOURCE[test] + "_rows.jsonl.gz"), "rt") as fh:
        return [json.loads(line) for line in fh]


def touched():
    """Circuits without a conditional whose output had one in final_21.py, any seed, with or without the step."""
    import final_21 as T
    info = {c["key"]: c for c in T.listed()}
    found = set()
    for (key, _), r in T.rows_so_far(T.files()["raw"]).items():
        if not info[key]["conditional"] and any(r.get(a, {}).get("if_else") for a in ("final", "no_step")):
            found.add(key)
    return found


def jobs():
    out, circuits = [], touched()
    for test in ("wide", "final"):
        out += [(test, r["key"], r["seed"]) for r in stored(test) if r.get("ours", {}).get("if_else") and r.get("o3", {}).get("if_else") == 0]
    for test in ("critical", "parity"):
        out += sorted({(test, r["key"], r["seed"]) for r in stored(test) if r["key"] in circuits and r["arm"] in ("old", "new")})
    return out


def serve():
    files()
    import any_angle as A
    import compare_tools as C
    import hardware as hw
    import physical_search as P
    import time_search as T
    from qiskit import QuantumCircuit
    from superopt.time_search import search_times
    g = P._setup()

    def compiled(circ, seed, **options):
        A._forget()                                                  # no result of an earlier circuit is reused
        cpu = time.process_time()
        out, end, rep = search_times(circ, hw.TARGET, seed, g["table"], g["alts"], measure=T._measure, feedforward=True, **options)
        cpu, ops = time.process_time() - cpu, out.count_ops()
        o3 = next((c["time"] for c in rep["candidates"] if "qiskit" in (c.get("rank"), c.get("mapping"))), None)
        return {"ns": round(end * 1e9, 1), "o3": o3 and round(o3 * 1e9, 1), "cpu": round(cpu, 3), "cz": ops.get("cz", 0), "if_else": ops.get("if_else", 0), "legal": C.legal(out),
                **({"with_conditionals": {k: round(v * 1e9, 1) for k, v in rep["with_conditionals"].items()}} if "with_conditionals" in rep else {})}

    def job(test, key, seed, more):
        circ, row = P.load(os.path.join(P.PRE, key)), {"test": test, "key": key, "seed": seed}
        for arm, options in ARMS[test].items():
            row[arm] = compiled(circ, seed, **options)
        if more:                                                     # old with further seeds until it has used the time of new, as in both tests
            used, runs, best = 0.0, 0, None
            while used < row["new"]["cpu"]:
                x = row["old"] if runs == 0 else compiled(circ, seed + 1000 * runs, **ARMS[test]["old"])
                used, runs = used + x["cpu"], runs + 1
                best = x if best is None else min(best, x, key=lambda r: r["ns"])
            row["more"] = {**best, "cpu": round(used, 3), "searches": runs}
        return row
    bell = QuantumCircuit(2, 2)
    bell.h(0), bell.cx(0, 1), bell.measure([0, 1], [0, 1])
    compiled(bell, 0, critical=True)
    print("ready", flush=True)
    for line in sys.stdin:
        test, key, seed, more = json.loads(line)
        try:
            row = job(test, key, seed, more)
        except Exception as e:
            row = {"test": test, "key": key, "seed": seed, "error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(row), flush=True)


class Server:
    def __init__(self):
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1", SUPEROPT_THREADS="1")
        self.process = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--part", "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self.jobs = 0
        self.line("ready")

    def line(self, start):
        for line in self.process.stdout:
            if line.startswith(start):
                return line
        raise RuntimeError("crashed")

    def ask(self, *job):
        self.jobs += 1
        self.process.stdin.write(json.dumps(job) + "\n")
        self.process.stdin.flush()
        return json.loads(self.line("{"))

    def close(self):
        self.process.stdin.close()
        self.process.wait()


def done():
    rows = {}
    if os.path.exists(files()["raw"]):
        with open(files()["raw"]) as fh:
            for r in map(json.loads, fh):
                if "error" not in r:
                    rows[r["test"], r["key"], r["seed"]] = r
    return rows


def run(workers, tests):
    have = done()
    more = {(t, r["key"], r["seed"]) for t in ("critical", "parity") for r in stored(t) if r["arm"] == "more"}
    todo = [(*j, j in more) for j in jobs() if j not in have and j[0] in tests]
    total, start, lock = len(todo), time.time(), threading.Lock()
    print({t: sum(j[0] == t for j in todo) for t in tests}, flush=True)

    def loop():
        server = None
        while True:
            with lock:
                if not todo:
                    break
                j = todo.pop(0)
            if server is None or server.jobs >= 40:
                if server:
                    server.close()
                server = Server()
            try:
                row = server.ask(*j)
            except (RuntimeError, OSError, ValueError):              # out of memory, say
                row, server = {"test": j[0], "key": j[1], "seed": j[2], "error": "crashed"}, None
            with lock, open(files()["raw"], "a") as fh:
                fh.write(json.dumps(row) + "\n")
                print(f"{time.time() - start:7.0f} s  {total - len(todo)}/{total}  {json.dumps(row)[:260]}", flush=True)
        if server:
            server.close()
    threads = [threading.Thread(target=loop) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["run", "summary", "serve", "count"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tests", nargs="*", default=list(ARMS))
    a = ap.parse_args()
    if a.part == "run":
        run(a.workers, a.tests)
    elif a.part == "serve":
        serve()
    elif a.part == "count":
        print({t: (sum(j[0] == t for j in jobs()), len({j[1] for j in jobs() if j[0] == t})) for t in ARMS}, len(touched()))
    else:
        import clock_check_summary
        clock_check_summary.main()


if __name__ == "__main__":
    main()
