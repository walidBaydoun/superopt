"""The second and last test of the timing model (superopt/feedforward_time.py) on circuits it was not built from (README Section 16.20)

The first test (timing_test.py, Section 16.19) failed. The model was corrected with its schedules, so its circuits count as seen now. Here are new ones. The
circuits were chosen and compiled before the corrected model existed; the predictions are written and pushed before the job is sent.

CIRCUITS    all of timing_export.py, as O3 and as our optimizer compile them (seed 0, no gates in place of feed-forward), that still have a conditional, at most
            50, and that IBM's documented rules allow. Two that come out the same count once. They need not compute anything useful.
RUNS        10 shots each, one job. Only IBM's schedule is read; the answers are not looked at.
CLAIM       As in the first test: the mean size of the error is at most 5%; at least 90% of the compiled circuits are within 5%; and where the model and the usual
            one (benchmarks/hardware.duration) differ by more than 5%, the model is nearer to IBM's time for at least 90%. If one is missed the claim "fails".
            Nothing in the model may be changed between the job and this verdict. If it fails, the model does not go into the optimizer.
ALSO        without a claim: the errors apart for each kind of circuit; how often every readout is in the right group; the cut of ours against O3 on IBM's
            schedule and by both models.
LIMITS      As in Section 16.19. Conditions on an XOR of bits cannot be tested. The arithmetic circuits are other sizes of families in the first test.

NOTHING IS SENT TO THE CHIP unless --submit is given and the question that follows is answered with RUN.

  python experiments/v2/timing_test_2.py --part compile --inputs DIR   # cloud: DIR from timing_export.py
  python experiments/v2/timing_test_2.py --part choose                 # writes the compiled circuits, without predictions
  python experiments/v2/timing_test_2.py --part predict                # once the model is final
  python experiments/v2/timing_test_2.py --part check                  # chip time. Sends nothing
  python experiments/v2/timing_test_2.py --part timing2 --submit       # one job
  python experiments/v2/timing_test_2.py --part fetch
  python experiments/v2/timing_test_2.py --part summary
"""
import argparse
import gzip
import json
import os
import re

import numpy as np

import kingston_run as K
import timing_test as T

CIRCUITS, INFO = (os.path.join(K.RESULTS, "timing_test_2_circuits." + e) for e in ("qpy.gz", "json"))
FOLDER = os.path.join(K.ROOT, "experiments", "checkpoints", "v2", "timing2")
NEAR, SHARE = T.NEAR, T.SHARE


# ---------- circuits ----------

def compile_one(args):
    import time

    import any_angle as A
    import dynamic_test as D
    import final_compare  # noqa: F401  sets the paths
    import hardware as hw
    import physical_search as P
    import time_search as TS
    from large_circuits import CLIFFORD_T
    from qiskit import qpy, transpile

    from superopt.time_search import search_times
    folder, name = args
    t, path, stem = time.time(), os.path.join(folder, name), os.path.join(FOLDER, name.rsplit(".", 1)[0])
    if name.endswith(".json"):
        with open(path) as fh:
            circ = D.built(json.load(fh))
    else:
        with open(path, "rb") as fh:
            circ = qpy.load(fh)[0]
    pre, g = transpile(D.finished(circ), basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=0), P._setup()
    A._forget()
    for arm, out in (("o3", P.plain(pre, 0)[0]), ("ours", search_times(pre, hw.TARGET, 0, g["table"], g["alts"], measure=TS._measure, gates=0, time_order=False)[0])):
        with open(f"{stem}_{arm}.qpy", "wb") as fh:
            qpy.dump(out, fh)
    return f"{name} {time.time() - t:.0f} s"


def compile_all(folder, workers):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(FOLDER, exist_ok=True)
    os.environ.setdefault("SUPEROPT_THREADS", "1")
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for line in pool.map(compile_one, [(folder, n) for n in sorted(os.listdir(folder))]):
            print(line, flush=True)


def why_not(circ, target):
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit
    n = circ.count_ops().get("if_else", 0)
    if not n:
        return "no conditional left"
    if n > T.MANY:
        return f"{n} conditionals"
    if any(i.operation.name == "if_else" and not i.qubits for i in circ.data):
        return "a conditional without a qubit"
    return K.not_allowed(circ) or is_isa_circuit(circ, target)


def choose():
    from qiskit import qpy

    from superopt.kingston import BACKEND as fake
    circs, info, left_out = [], [], []
    for key in sorted(f.removesuffix("_ours.qpy") for f in os.listdir(FOLDER) if f.endswith("_ours.qpy")):
        for arm in ("o3", "ours"):
            with open(os.path.join(FOLDER, f"{key}_{arm}.qpy"), "rb") as fh:
                circ = qpy.load(fh)[0]
            why = why_not(circ, fake.target) or ("the same circuit as O3's" if any(i["key"] == key and c == circ for i, c in zip(info, circs)) else None)
            if why:
                left_out.append([key, arm, why])
                continue
            circs.append(circ)
            ops = circ.count_ops()
            info.append({"key": key, "arm": arm, "kind": key.split("_")[0] if key.startswith(("mixed", "qualtran", "pennylane")) else "constructions", "conditionals": ops["if_else"],
                         "cz": ops.get("cz", 0), "usual_us": round(K.timeline(circ, fake.target)[0] * 1e6, 3)})
    with open(CIRCUITS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
        qpy.dump(circs, fh)
    write({"circuits": info, "left_out": left_out})
    print(f"{len(info)} compiled circuits of {len({i['key'] for i in info})}, {len(left_out)} left out")


def write(data):
    with open(INFO, "w") as fh:
        json.dump(data, fh, indent=1)
        fh.write("\n")


def stored():
    from qiskit import qpy
    with open(INFO) as fh, gzip.open(CIRCUITS, "rb") as f:
        return json.load(fh), qpy.load(f)


def predicted(circ, target):
    """(us, groups of readouts by qubit, in order of time)"""
    from superopt.feedforward_time import length
    end, order = length(circ, target)
    return round(end * 1e6, 3), [sorted(circ.find_bit(circ.data[n].qubits[0]).index for n in x.index) for _, x in sorted(order, key=lambda o: o[0]) if x.kind == "measure"]


def predict():
    from superopt.kingston import BACKEND as fake
    data, circs = stored()
    for i, c in zip(data["circuits"], circs):
        i["predicted_us"], i["groups"] = predicted(c, fake.target)
    write(data)
    far = sum(abs(i["predicted_us"] / i["usual_us"] - 1) > NEAR for i in data["circuits"])
    print(f"{len(circs)} predictions, {far} of them more than 5% from the usual model")


# ---------- job ----------

def plan(backend):
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit
    data, circs = stored()
    assert all("predicted_us" in i for i in data["circuits"]), "no predictions yet"
    chip, runs = K.Chip(backend), []
    for i, c in zip(data["circuits"], circs):
        if is_isa_circuit(c, backend.target):                    # a coupler that is out of use today
            c = K.place(c, chip)
        wrong = K.not_allowed(c) or is_isa_circuit(c, backend.target)
        if wrong:
            raise RuntimeError(f"{i['key']} {i['arm']}: {wrong}")
        runs.append((i["key"], i["arm"], 0, 0, c))
    return [("timing2", T.SHOTS, runs)], chip


# ---------- results ----------

def ibm_groups(text):
    """The groups of readouts by qubit, in order of time."""
    start, first = {}, {}
    for line in text.strip().splitlines():
        part = [x.strip() for x in line.split(",")]
        if len(part) >= 6 and part[1].startswith("measure") and part[2].startswith("AWGR"):
            start.setdefault(int(part[-3]), set()).add(int(part[1].rsplit("_", 1)[1]))
    for t in sorted(start):
        first[t] = sorted(start[t])
    return list(first.values())


def summary(rows):
    with open(INFO) as fh:
        info = {(i["key"], i["arm"]): i for i in json.load(fh)["circuits"]}
    table = []
    for r in rows:
        if r.get("ibm_us") is not None:
            i = info[r["key"], r["arm"]]
            table.append({**i, "ibm_us": round(r["ibm_us"], 3), "error": i["predicted_us"] / r["ibm_us"] - 1, "usual_error": i["usual_us"] / r["ibm_us"] - 1,
                          "ibm_groups": ibm_groups(r["timing"])})
    errors = {n: {"circuits": len(e), "mean": round(float(np.mean(e)), 4), "largest": round(max(e), 4), "within_5_percent": round(float(np.mean([x <= NEAR for x in e])), 3)}
              for n, e in [("model", [abs(t["error"]) for t in table]), ("usual_model", [abs(t["usual_error"]) for t in table])]
              + [(k, [abs(t["error"]) for t in table if t["kind"] == k]) for k in sorted({t["kind"] for t in table})]}
    differ = [t for t in table if abs(t["predicted_us"] / t["usual_us"] - 1) > NEAR]
    nearer = sum(abs(t["error"]) < abs(t["usual_error"]) for t in differ)
    pairs = {}
    for t in table:
        pairs.setdefault(t["key"], {})[t["arm"]] = t
    pairs = [p for p in pairs.values() if len(p) == 2]
    m = errors["model"]
    res = {**errors, "nearer_than_usual_where_they_differ": f"{nearer} of {len(differ)}",
           "groups_right": f"{sum(t['groups'] == t['ibm_groups'] for t in table)} of {len(table)}",
           "cut_against_o3": {"pairs": len(pairs), "ours_shorter": sum(p["ours"]["ibm_us"] < p["o3"]["ibm_us"] for p in pairs),
                              **{n: round(float(np.mean([1 - p["ours"][n] / p["o3"][n] for p in pairs])), 4) for n in ("ibm_us", "predicted_us", "usual_us")}} if pairs else None,
           "verdict": "invalid" if len(table) < len(info) else
                      "holds" if m["mean"] <= NEAR and m["within_5_percent"] >= SHARE and nearer >= SHARE * len(differ) else "fails"}
    print(f"{'circuit':44} {'arm':5} {'IBM us':>8} {'model':>8} {'error':>7} {'usual':>7}  groups")
    for t in sorted(table, key=lambda t: -abs(t["error"])):
        print(f"{t['key']:44} {t['arm']:5} {t['ibm_us']:8.2f} {t['predicted_us']:8.2f} {t['error']:+7.1%} {t['usual_error']:+7.1%}  {'right' if t['groups'] == t['ibm_groups'] else 'wrong'}")
    print(json.dumps(res, indent=1))
    return {**res, "table": table}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["compile", "choose", "predict", "check", "timing2", "fetch", "summary"])
    ap.add_argument("--submit", action="store_true", help="really send the job, after a question")
    ap.add_argument("--inputs")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.part == "compile":
        compile_all(a.inputs, a.workers)
    elif a.part == "choose":
        choose()
    elif a.part == "predict":
        predict()
    elif a.part in ("check", "timing2"):
        service, backend = K.connect()
        jobs, chip = plan(backend)
        K.send(service, backend, chip, "timing2", jobs, a.part == "timing2" and a.submit, T.MOST_SECONDS)
    elif a.part == "fetch":
        K.fetch("timing2")
    else:
        for name in sorted(f for f in os.listdir(os.path.dirname(K.files(""))) if re.fullmatch(r"timing2_\d+_\d+_results\.json\.gz", f)):
            with gzip.open(K.files(name), "rt") as fh:
                res = summary(json.load(fh)["rows"])
            with open(K.files(name.replace("_results.json.gz", "_summary.json")), "w") as fh:
                json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
