"""The circuits of the test on the real ibm_kingston: choice, compiled versions, exact answers, checks (README Section 16.16). kingston_run.py runs them.

Everything before this used a model of Kingston. The questions here: does the real chip's schedule agree with the model, and are the answers of our
shorter circuits closer to the exact ones? The plan, the claims and the circuits are committed before anything runs on the chip.

ARMS        o3      Qiskit's level 3 and its four unused passes for dynamic circuits, the baseline of all tests
            ours    time_search.search_times of this commit; for dynamic circuits with the gates option (final_compare.GATES)
            Seeds 0, 1 and 2 for both. On the day, both go through the same step that puts a finished circuit on the best qubits of that day's
            calibration (kingston_run.place). Without it the choice of qubits could decide the result: our search looks at time only, level 3 also at errors.
RUNS        Each compiled circuit 2 x 2,000 shots, ours next to O3's, in the order A B ... B A. No error suppression or mitigation.
ANSWERS     Hellinger fidelity between the measured and the exact distribution of the program's answer bits, rescaled to 0 for a uniformly random answer
            and 1 for the exact one. gain = ours - O3's, mean over the seeds.
CLAIMS      1. Time. By IBM's own schedule, ours is shorter on every circuit, and the ratio ours / O3 is within 10% of the model's for the typical
               (median) circuit.
            2. Answers. The mean gain over the circuits is above 0: the 95% interval (20,000 resamples of circuits) is above 0 and more than half of
               the circuits gain.
            Shown beside them, whatever they say: the circuits where ours has MORE CZ gates than O3's, and the dynamic ones. They are too few for a claim.
CIRCUITS    From the 93 + 10 circuits of parity_test.py and the 27 of conditionals_test.py, which played no part in building the optimizer.
            The answer is the measurement of every qubit at the end of the circuit, added where the circuit has none. A circuit whose answer from |0...0>
            is a single bit string starts from a random bit string instead, since decay to |0> would otherwise help it. A gate conditioned on an
            expression (a parity of bits) is written as one conditional for each bit, the same program in the form that IBM documents.
            Kept: at most MAX_QUBITS qubits; at most MAX_CZ CZ gates in O3's circuit (seed 0); exact answer far from uniform (fidelity of a uniform answer at most MAX_UNIFORM) and with
            at most MAX_ANSWERS possible bit strings, so that 4,000 shots measure it well; all six compiled
            circuits within IBM's rules (kingston_run.not_allowed); rough chance of no error at least MIN_CHANCE on average over both arms, or
            there would be only noise to compare; ours at least MIN_CUT shorter on the model, or there would be nothing to test.
            Chosen in hash order: N_DYNAMIC dynamic, N_ORDINARY ordinary, of these first MORE_CZ (as far as there are any) where ours has more CZ
            gates. Every family (RevLib counts as one) comes once before any comes twice, and at most PER_FAMILY times.
            LIMITS, known before the run: small circuits, picked where ours is clearly shorter on the model. So this tests whether shorter on the model
            means better on the chip, not how often ours is shorter. One chip, one day per run, 12 circuits.

  python experiments/v2/parity_test.py --part unpack; python experiments/v2/conditionals_test.py --part unpack; python experiments/v2/alternatives.py
  python experiments/v2/kingston_test.py --part compile --workers 4        # all candidates
  python experiments/v2/kingston_test.py --part select                     # writes results/kingston_test_circuits.json and .qpy.gz
  python experiments/v2/kingston_test.py --part verify                     # simulates every chosen compiled circuit, before and after placement
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor

import final_compare as F  # first: sets the paths
import kingston_run as K
import physical_search as P

SEEDS, MAX_QUBITS, MAX_UNIFORM, MAX_CZ, MIN_CHANCE, MIN_CUT = (0, 1, 2), 10, 0.5, 200, 0.3, 0.1
MAX_ANSWERS, N_DYNAMIC, N_ORDINARY, MORE_CZ, PER_FAMILY = 64, 4, 8, 3, 3
WORK = os.path.join(P.CKPT, "kingston", "candidates")
VERIFY = os.path.join(P.RESULTS, "kingston_test_verify.json")


def digest(text):
    return hashlib.sha256(f"kingston/{text}".encode()).hexdigest()


def candidates():
    """[(key, family, dynamic)] of the two tests, at most MAX_QUBITS qubits."""
    out = []
    for name in ("parity_test_circuits.json", "conditionals_test_circuits.json"):
        with open(os.path.join(P.RESULTS, name)) as fh:
            got = json.load(fh)
        for c in got["circuits"] if isinstance(got, dict) else got:
            if c["qubits"] <= MAX_QUBITS:
                group = c.get("half", "dynamic")
                out.append((c["key"], "revlib" if group == "revlib" else c["family"], group == "dynamic"))
    return out


def answer(circ):
    """{answer bits as Qiskit prints them: probability}, exact."""
    import dynamic_pairs as DP
    bits = [circ.find_bit(b).index for b in next(r for r in circ.cregs if r.name == "out")]
    return {"".join(str(b) for b in reversed(k)): p for k, p in DP.distribution(circ, bits).items() if p > 1e-12}


def program(key):
    """with_answer for a circuit of the earlier tests."""
    return with_answer(P.load(os.path.join(P.PRE, key)), key)


def with_answer(pre, key):
    """(circuit, exact answer, number of answer bits): the circuit in the form that IBM accepts, with its answer in the register
    `out` and the bits that it reads on the way in `mid`. A Pauli on the parity of several bits is written as one conditional for each bit."""
    from qiskit import ClassicalRegister, QuantumCircuit
    from superopt.qiskit_fixes import condition_clbits
    if any(i.operation.name == "if_else" and not isinstance(i.operation.condition, tuple) for i in pre.data):
        from conditionals_test_verify import single_bits
        pre = single_bits(pre)
    final, busy, last = {}, set(), {}                            # final: position of a measurement whose qubit and bit are not used again
    for n in range(len(pre.data) - 1, -1, -1):
        i = pre.data[n]
        if i.operation.name == "barrier":
            continue
        wires = {*i.qubits, *i.clbits, *(condition_clbits(i.operation) if i.operation.name == "if_else" else ())}
        for q in i.qubits:
            last.setdefault(q, n)
        if i.operation.name == "measure" and not wires & busy:
            final[n] = i.qubits[0]
        busy |= wires
    ends = [q for q in pre.qubits if q in last and (last[q] in final or pre.data[last[q]].operation.name not in ("measure", "reset"))]
    read = [c for c in pre.clbits if any(c in i.clbits for n, i in enumerate(pre.data) if n not in final)]

    def build(start):
        out = QuantumCircuit(pre.qubits, name=key)
        if read:
            out.add_register(ClassicalRegister(name="mid", bits=read))
        for q in start:
            out.x(q)
        for n, i in enumerate(pre.data):
            if n not in final and i.operation.name != "barrier":
                out.append(i)
        answers = ClassicalRegister(len(ends), "out")
        out.add_register(answers)
        for q, c in zip(ends, answers):
            out.measure(q, c)
        return out
    circ = build([])
    exact = answer(circ)
    if len(exact) == 1:
        rng = random.Random(digest(key))
        circ = build([q for q in pre.qubits if q in last and rng.random() < 0.5])
        exact = answer(circ)
    return circ, exact, len(ends)


def compiled(circ, arm, seed, dynamic):
    import any_angle as A
    import hardware as hw
    import time_search as T
    from superopt.time_search import search_times
    if arm == "o3":
        return P.plain(circ, seed)[:2]
    g = P._setup()
    A._forget()
    return search_times(circ, hw.TARGET, seed, g["table"], g["alts"], measure=T._measure, gates=F.GATES if dynamic else 0)[:2]


def job(args):
    """Compiles one candidate with all seeds; the file is the only output."""
    from qiskit import qpy
    key, family, dynamic = args
    path = os.path.join(WORK, key + ".json")
    if os.path.exists(path):
        return key, "there"
    try:
        circ, exact, bits = program(key)
        circs, rows = [circ], []
        uniform = sum(math.sqrt(p / 2 ** bits) for p in exact.values()) ** 2
        if uniform <= MAX_UNIFORM:
            chip = K.Chip(_fake())
            for seed in SEEDS:
                for arm in K.ARMS:
                    out, end = compiled(circ, arm, seed, dynamic)
                    row = {"arm": arm, "seed": seed, "ns": round(end * 1e9, 1), "cz": sum(n == "cz" for n, _ in K.walk(out)), "ifs": out.count_ops().get("if_else", 0), "wrong": K.not_allowed(out)}
                    if not row["wrong"]:
                        assert abs(K.timeline(out, chip.target)[0] - end) < 1e-12, "the two schedules differ"
                        row["chance"] = round(chip.expected(out), 4)
                    rows.append(row)
                    circs.append(out)
                    if rows[0]["cz"] > MAX_CZ:
                        break
                if rows[0]["cz"] > MAX_CZ:                       # far too long for the chip: not worth compiling further
                    break
        with gzip.open(os.path.join(WORK, key + ".qpy.gz"), "wb") as fh:
            qpy.dump(circs, fh)
        res = {"key": key, "family": family, "dynamic": dynamic, "answer_bits": bits, "uniform": round(uniform, 4), "answer": exact, "rows": rows}
    except Exception as e:
        return key, f"{type(e).__name__}: {e}"[:300]
    with open(path, "w") as fh:
        json.dump(res, fh)
    return key, "ok"


def _fake():
    from superopt.kingston import BACKEND
    return BACKEND


def compile_all(workers):
    os.makedirs(WORK, exist_ok=True)
    os.environ["SUPEROPT_THREADS"] = "1"
    import hardware as hw
    hw.share_threads(workers)
    jobs = sorted(candidates(), key=lambda c: digest(c[0]))
    with ProcessPoolExecutor(workers) as pool:
        for key, how in pool.map(job, jobs):
            if how != "ok":
                print(key, how, flush=True)


def select():
    from qiskit import qpy
    pool, dropped = [], {}
    for key, _, _ in candidates():
        path = os.path.join(WORK, key + ".json")
        if not os.path.exists(path):
            dropped[key] = "not compiled"
            continue
        with open(path) as fh:
            c = json.load(fh)
        if c["rows"] and c["rows"][0]["cz"] > MAX_CZ:
            dropped[key] = f"{c['rows'][0]['cz']} CZ gates"
            continue
        mean = lambda x: {a: sum(r[x] for r in c["rows"] if r["arm"] == a) / len(SEEDS) for a in K.ARMS}          # noqa: E731
        if c["uniform"] > MAX_UNIFORM:
            dropped[key] = "exact answer near uniform"
        elif len(c["answer"]) > MAX_ANSWERS:
            dropped[key] = f"{len(c['answer'])} possible answers"
        elif any(r["wrong"] for r in c["rows"]):
            dropped[key] = "outside IBM's rules: " + ", ".join(sorted({w for r in c["rows"] for w in r["wrong"]}))
        elif sum(mean("chance").values()) / 2 < MIN_CHANCE:
            dropped[key] = f"chance of no error {sum(mean('chance').values()) / 2:.2f}"
        elif mean("ns")["ours"] > (1 - MIN_CUT) * mean("ns")["o3"]:
            dropped[key] = f"ours / O3 = {mean('ns')['ours'] / mean('ns')['o3']:.2f} in time"
        else:
            pool.append({**{k: c[k] for k in ("key", "family", "dynamic", "answer_bits", "uniform", "answer")},
                         "us": {a: round(v / 1000, 3) for a, v in mean("ns").items()}, "cz": {a: round(v, 2) for a, v in mean("cz").items()},
                         "chance": {a: round(v, 3) for a, v in mean("chance").items()}, "rows": c["rows"]})
    pool.sort(key=lambda c: digest(c["key"]))
    chosen, count = [], {}

    def take(some, n):
        for most in range(1, PER_FAMILY + 1):                    # every family once before any comes twice
            for c in some:
                if n and c not in chosen and count.get(c["family"], 0) < most:
                    chosen.append(c)
                    count[c["family"]] = count.get(c["family"], 0) + 1
                    n -= 1
        return n
    more = [c for c in pool if not c["dynamic"] and c["cz"]["ours"] > c["cz"]["o3"]]
    short = {"dynamic": take([c for c in pool if c["dynamic"]], N_DYNAMIC), "more_cz": take(more, MORE_CZ)}
    short["ordinary"] = take([c for c in pool if not c["dynamic"]], N_ORDINARY - (MORE_CZ - short["more_cz"]))
    circs, order = [], []
    for c in chosen:
        with gzip.open(os.path.join(WORK, c["key"] + ".qpy.gz"), "rb") as fh:
            program_circ, *outs = qpy.load(fh)
        c["qubits"] = program_circ.num_qubits
        for r, out in zip(c["rows"], outs):
            circs.append(out)
            order.append([c["key"], r["arm"], r["seed"]])
    with gzip.GzipFile(K.CIRCUITS, "wb", mtime=0) as fh:
        qpy.dump(circs, fh)
    with open(K.INFO, "w") as fh:
        json.dump({"candidates": len(candidates()), "kept": [c["key"] for c in pool], "dropped": dropped, "missing_from_quota": short, "order": order, "circuits": chosen}, fh, indent=1)
        fh.write("\n")
    print("kept", len(pool), "of", len(candidates()), "| missing", short)
    for k, v in dropped.items():
        print("  dropped", k, "|", v)
    for c in chosen:
        print(c["key"], "dynamic" if c["dynamic"] else "", c["qubits"], "us", c["us"], "cz", c["cz"], "chance", c["chance"], "answers", len(c["answer"]))


def _verified(args):
    key, arm, seed, circ, exact = args
    far = lambda a: 0.5 * sum(abs(a.get(k, 0) - exact.get(k, 0)) for k in set(a) | set(exact))          # noqa: E731
    return {"key": key, "arm": arm, "seed": seed, "distance": far(answer(circ)), "distance_placed": far(answer(K.place(circ, K.Chip(_fake()))))}


def verify():
    """The exact answer of every circuit that is sent, from the compiled circuit and again after placement, against the program's."""
    circs, info = K.stored()
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(_verified, [(*k, c, info[k[0]]["answer"]) for k, c in circs.items()]))
    res = {"circuits": len(rows), "largest_distance": max(max(r["distance"], r["distance_placed"]) for r in rows), "rows": rows}
    with open(VERIFY, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print({k: v for k, v in res.items() if k != "rows"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["compile", "select", "verify"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"compile": lambda: compile_all(a.workers), "select": select, "verify": verify}[a.part]()


if __name__ == "__main__":
    main()
