"""The numbers that rest on IBM's own schedules and on its raw answers, computed again from the published results (results/ibm_schedules).

Each file is what a chip job returned: for every circuit IBM's schedule (`timing`, with `ibm_us`, its length by kingston_run.schedule_us) and, where answers were asked for, the counts.
The first two runs of the picked circuits are in results/kingston_run_results.json.gz and kingston_run_2_results.json.gz.

  python experiments/v2/ibm_schedules.py           # prints, and writes results/ibm_schedules.json
"""
import contextlib
import glob
import gzip
import io
import json
import os
import statistics as st

import kingston_run as K

FOLDER, OUT = os.path.join(K.RESULTS, "ibm_schedules"), os.path.join(K.RESULTS, "ibm_schedules.json")


def rows(kind):
    """{day: rows} of the jobs of one kind."""
    found = {}
    for name in sorted(glob.glob(os.path.join(FOLDER, f"{kind}_2*_results.json.gz"))):
        with gzip.open(name, "rt") as fh:
            data = json.load(fh)
        found[os.path.basename(name).split("_")[1]] = data["rows"]
    return found


def only(kind):
    (one,) = rows(kind).values()
    return one


def summaries():
    import clock_test
    import feedforward_test
    import kingston_known
    import kingston_random
    import kingston_wait
    import order_check
    import timing_test
    import timing_test_2
    with contextlib.redirect_stdout(io.StringIO()):
        waited, known = only("wait"), kingston_known.summary(rows("known"))
        return {"timing_test": timing_test.summary(only("timing")), "timing_test_2": timing_test_2.summary(only("timing2")), "choice": feedforward_test.verdict(only("choice")),
                "wait": kingston_wait.summary(waited), "random": kingston_random.summary(rows("random")), "known": known, "model_on_known": model_on_known(known),
                "order_check": order_check.summary(only("sorted")), "clock_test": clock_test.summary(only("clock"))}


def model_on_known(known):
    """The model of IBM's schedule on the 120 circuits of the test on known algorithms, which it was not built from: its error, by kind. As stored, before the placement on the day."""
    from qiskit import qpy

    from superopt.feedforward_time import length
    from superopt.kingston import BACKEND
    with open(os.path.join(K.RESULTS, "kingston_known_circuits.json")) as fh, gzip.open(os.path.join(K.RESULTS, "kingston_known_circuits.qpy.gz"), "rb") as f:
        info, circs = json.load(fh)["circuits"], qpy.load(f)
    ibm, out = {c["key"]: c["ibm_us"] for c in known["circuits"]}, {}
    for kind in ("plain", "feedback"):
        errors = []
        for n, c in enumerate(info):
            if c["kind"] == kind:
                for arm, circ in zip(("o3", "old", "final"), circs[3 * n:3 * n + 3]):
                    errors.append(abs(length(circ, BACKEND.target)[0] * 1e6 / ibm[c["key"]][arm] - 1))
        out[kind] = {"circuits": len(errors), "mean_error": round(st.mean(errors), 4), "largest": round(max(errors), 4)}
    return out


if __name__ == "__main__":
    res = summaries()
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps({k: {a: b for a, b in v.items() if not isinstance(b, list)} for k, v in res.items()}, indent=1))
