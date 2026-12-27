"""Does superopt/feedforward_time.py predict IBM's schedule for circuits it was not built from? (README Section 16.19)

The model's rules and numbers were read from the schedules of six families of circuits. It fits those within 2%, which proves nothing. Here it has to
predict the schedules of other circuits, with the model and the predictions fixed and pushed before the job is sent.

Fixed before any run on the chip:

CIRCUITS    every dynamic circuit of the dynamic test (Section 16.10), the conditionals test (16.13), the blind test (16.7) and the 180-circuit suite (12)
            that still has a conditional and that IBM's documented rules allow, seed 0, as O3 compiles it and as our optimizer does (normal version, no
            gates in place of feed-forward). The circuits the model was built from are left out, and two that come out the same count once.
RUNS        10 shots each. Circuits with more than 50 conditionals go in a job of their own, because IBM may refuse them; they do not count for the claim. Only IBM's schedule is read; the answers are not looked at.
MEASURE     error = predicted length / length on IBM's schedule - 1, for each compiled circuit.
CLAIM       The model predicts IBM's time: the mean size of the error is at most 5%, and at least 90% of the compiled circuits are within 5%.
            And it is better than the usual model where that matters: on the compiled circuits for which the two differ by more than 5%, it is nearer to
            IBM's time for at least 90%. If one of the three is missed the claim "fails". Nothing in the model may be changed between the job and this verdict.
ALSO        without a claim: the same for the usual model (benchmarks/hardware.duration); the errors apart for families the model never saw and for other sizes
            of families it did; how often the readout groups are right; the circuits with more than 50 conditionals; whether ours is still shorter than O3's on IBM's schedule.
LIMITS      Our circuits for repetition codes condition on an XOR of bits and cannot be tested, although their times matter for the paper. One chip, one day, one
            version of IBM's compiler. The circuits are not random: they are those of our own comparisons.

NOTHING IS SENT TO THE CHIP unless --submit is given and the question that follows is answered with RUN.

  python experiments/v2/timing_test.py --part circuits           # cloud, once: writes circuits and predictions (after order_test.py --part run)
  python experiments/v2/timing_test.py --part check              # chip time. Sends nothing
  python experiments/v2/timing_test.py --part timing --submit    # two jobs
  python experiments/v2/timing_test.py --part fetch
  python experiments/v2/timing_test.py --part summary
"""
import argparse
import gzip
import json
import os
import re
import sys

import numpy as np

import kingston_run as K

SHOTS, MOST_SECONDS, NEAR, SHARE, MANY = 10, 60, 0.05, 0.9, 50
USED = ("dynamic_dynamarq_tfim_3_4", "dynamic_textbook_logical_teleport_2", "dynamic_textbook_ghz_fusion_3_2", "parity_random_blocks_10_2",
        "dynamic_stim_color_code_3_3", "dynamic_textbook_random_blocks_10_4")                                    # the model was built from these
SEEN = ("tfim", "logical_teleport", "ghz_fusion", "random_blocks", "color_code")                                  # and so knows these families
CIRCUITS, INFO = (os.path.join(K.RESULTS, "timing_test_circuits." + e) for e in ("qpy.gz", "json"))
sys.path[:0] = [K.ROOT]


# ---------- circuits ----------

def compiled(args):
    """[(arm, circuit)] of one circuit that may run, or why not."""
    from qiskit import qpy
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit

    import order_test as O
    from superopt.kingston import BACKEND as fake
    group, key, path = args
    out, why = [], {}
    pre = O.P.o3_circuit(key, path)
    if group == "suite" and not O.C.is_dynamic(pre):
        return key, [], {}
    for arm in ("o3", "ours"):
        try:
            if arm == "o3":
                circ = O.P.plain(pre, 0)[0]
            else:
                with open(os.path.join(O.OUTPUTS, f"{key}_0_ours.qpy"), "rb") as fh:
                    circ = qpy.load(fh)[0]
            wrong = K.not_allowed(circ) or ([] if "if_else" in circ.count_ops() else ["no conditional left"]) or \
                (["a conditional without a qubit"] if any(i.operation.name == "if_else" and not i.qubits for i in circ.data) else []) or is_isa_circuit(circ, fake.target)
        except Exception as e:
            wrong = f"{type(e).__name__}: {e}"[:120]
        if wrong:
            why[arm] = wrong
        else:
            out.append((arm, circ))
    return key, out, why


def predicted(circ, target):
    from superopt.feedforward_time import length
    end, order = length(circ, target)
    return round(end * 1e6, 3), sorted((len(x.index) for _, x in order if x.kind == "measure"), reverse=True)


def circuits(workers):
    from concurrent.futures import ProcessPoolExecutor

    from qiskit import qpy

    import order_test as O
    from superopt.kingston import BACKEND as fake
    todo, circs, info, left_out = [(g, k, p) for g, cs in O.sets().items() for k, p in cs if k not in USED], [], [], []
    with ProcessPoolExecutor(workers) as pool:
        for key, found, why in pool.map(compiled, todo):
            left_out += [[key, a, w] for a, w in why.items()]
            for arm, c in found:
                if any(i["key"] == key and c == d for i, d in zip(info, circs)):
                    left_out.append([key, arm, "the same circuit as O3's"])
                    continue
                us, groups = predicted(c, fake.target)
                circs.append(c)
                info.append({"key": key, "arm": arm, "seen_family": any(s in key for s in SEEN), "conditionals": c.count_ops()["if_else"], "cz": c.count_ops().get("cz", 0),
                             "predicted_us": us, "usual_us": round(K.timeline(c, fake.target)[0] * 1e6, 3), "groups": groups})
    with open(CIRCUITS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
        qpy.dump(circs, fh)
    with open(INFO, "w") as fh:
        json.dump({"circuits": info, "left_out": left_out}, fh, indent=1)
        fh.write("\n")
    print(f"{len(info)} compiled circuits of {len({i['key'] for i in info})}, {len(left_out)} left out")


# ---------- job ----------

def stored():
    from qiskit import qpy
    with open(INFO) as fh, gzip.open(CIRCUITS, "rb") as f:
        return json.load(fh)["circuits"], qpy.load(f)


def plan(backend):
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit
    chip, runs = K.Chip(backend), []
    for i, c in zip(*stored()):
        if is_isa_circuit(c, backend.target):                    # a coupler that is out of use today
            c = K.place(c, chip)
        wrong = K.not_allowed(c) or is_isa_circuit(c, backend.target)
        if wrong:
            raise RuntimeError(f"{i['key']} {i['arm']}: {wrong}")
        runs.append((i["key"], i["arm"], 0, 0, c))
    many = [r[4].count_ops()["if_else"] > MANY for r in runs]
    return [(name, SHOTS, [r for r, m in zip(runs, many) if m == which]) for name, which in (("timing", False), ("many", True))], chip


# ---------- results ----------

def ibm_groups(text):
    """Sizes of the groups of readouts that start together, largest first."""
    start = {}
    for line in text.strip().splitlines():
        part = [x.strip() for x in line.split(",")]
        if len(part) >= 6 and part[1].startswith("measure") and part[2].startswith("AWGR"):
            start.setdefault(int(part[-3]), set()).add(part[1])
    return sorted(map(len, start.values()), reverse=True)


def summary(rows):
    with open(INFO) as fh:
        info = {(i["key"], i["arm"]): i for i in json.load(fh)["circuits"]}
    table = []
    for r in rows:
        i = info[r["key"], r["arm"]]
        if r.get("ibm_us") is None:
            table.append({**i, "ibm_us": None})
            continue
        table.append({**i, "ibm_us": round(r["ibm_us"], 3), "error": round(i["predicted_us"] / r["ibm_us"] - 1, 4), "usual_error": round(i["usual_us"] / r["ibm_us"] - 1, 4),
                      "groups_right": ibm_groups(r["timing"]) == i["groups"]})
    have = [t for t in table if t["ibm_us"] is not None]
    timed, large = [t for t in have if t["conditionals"] <= MANY], [t for t in have if t["conditionals"] > MANY]
    differ = [t for t in timed if abs(t["predicted_us"] / t["usual_us"] - 1) > NEAR]
    nearer = sum(abs(t["error"]) < abs(t["usual_error"]) for t in differ)

    def errors(part, name="error"):
        e = [abs(t[name]) for t in part]
        return {"circuits": len(e), "mean": round(float(np.mean(e)), 4), "largest": round(max(e), 4), "within_5_percent": round(float(np.mean([x <= NEAR for x in e])), 3)} if e else None
    new = errors(timed)
    pairs = {}
    for t in have:
        pairs.setdefault(t["key"], {})[t["arm"]] = t["ibm_us"]
    both = [p for p in pairs.values() if len(p) == 2]
    res = {"model": new, "usual_model": errors(timed, "usual_error"), "families_never_seen": errors([t for t in timed if not t["seen_family"]]),
           "other_sizes_of_seen_families": errors([t for t in timed if t["seen_family"]]), "groups_right": f"{sum(t['groups_right'] for t in timed)} of {len(timed)}",
           "ours_shorter_than_o3": f"{sum(p['ours'] < p['o3'] for p in both)} of {len(both)}", "more_than_50_conditionals": errors(large), "nearer_than_usual_where_they_differ": f"{nearer} of {len(differ)}",
           "verdict": "invalid" if len(timed) < sum(i["conditionals"] <= MANY for i in info.values()) else
                      "holds" if new["mean"] <= NEAR and new["within_5_percent"] >= SHARE and nearer >= SHARE * len(differ) else "fails"}
    print(f"{'circuit':52} {'arm':5} {'IBM us':>8} {'model':>8} {'error':>7} {'usual':>7}  groups")
    for t in sorted(have, key=lambda t: -abs(t["error"])):
        print(f"{t['key']:52} {t['arm']:5} {t['ibm_us']:8.2f} {t['predicted_us']:8.2f} {t['error']:+7.1%} {t['usual_error']:+7.1%}  {'right' if t['groups_right'] else 'wrong'}")
    print(json.dumps(res, indent=1))
    return {**res, "table": table}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["circuits", "check", "timing", "fetch", "summary"])
    ap.add_argument("--submit", action="store_true", help="really send the job, after a question")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.part == "circuits":
        circuits(a.workers)
    elif a.part in ("check", "timing"):
        service, backend = K.connect()
        jobs, chip = plan(backend)
        K.send(service, backend, chip, "timing", jobs, a.part == "timing" and a.submit, MOST_SECONDS)
    elif a.part == "fetch":
        K.fetch("timing")
    else:
        for name in sorted(f for f in os.listdir(os.path.dirname(K.files(""))) if re.fullmatch(r"timing_\d+_\d+_results\.json\.gz", f)):
            with gzip.open(K.files(name), "rt") as fh:
                res = summary(json.load(fh)["rows"])
            with open(K.files(name.replace("_results.json.gz", "_summary.json")), "w") as fh:
                json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
