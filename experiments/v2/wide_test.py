"""The wide-circuit test: ours against quspect on new circuits of 17 or more qubits (README Section 16.9).

Section 16.8 found, after the results were seen, that ours is shorter than quspect's on most circuits of 17 or more qubits. This
test asks whether that holds on circuits chosen before anything runs. The claim, what counts as a win and the list of
circuits are committed first; superopt/ stays as it is.

THE CLAIM   On circuits that use 17 to 156 qubits, ours is shorter on Kingston than quspect's (its level 3, the faster of two inputs).

            The first list, of 50 circuits (804ee3c), was enlarged to 100 before anything had run on any of them, for a clearer answer. More
            sizes of the same families would hardly help, so Qualtran and PennyLane were added for new families. Claim, measure and
            verdict were not changed.

MEASURE     For a circuit x = mean over the seeds of ln(ours / quspect's). The ratio R = exp of the mean of x, every circuit
            counting the same. Its 95% interval comes from 20,000 resamples of whole families, drawn within each of the two
            halves below. A circuit is won if the mean over seeds of ours is shorter by more than 0.05%, as in the earlier tests.

VERDICT     holds       the whole interval of R is below 1, and ours wins more than half of all circuits
            fails       R is 1 or more, or ours wins fewer circuits than quspect
            not shown   anything else
            A seed that ends in an error is left out, and a circuit without any finished seed is listed as missing. Nothing else decides. R and wins of each half and against O3 are reported next to it, whatever they are.

CIRCUITS    Two halves of HALF circuits each, so that quspect's strong side is not left out:
            logic   reversible Boolean circuits: adders, multipliers, comparators, Toffoli chains, hwb and the like. quspect won most of
                    the ripple-carry adders and multipliers and all Toffoli chains and RevLib circuits of the earlier tests.
            other   everything else: simulation, variational, feature maps, codes, linear and Clifford circuits
            CATALOGUE lists the families of each half: files of public benchmarks and the builders of MQT Bench, Qiskit, Qualtran and PennyLane (wide_test_export.py). A family
            of the earlier tests is left out, because its result is known, unless quspect was the better one there (adders,
            multipliers, Toffoli chains): those are in, at new widths. That choice works against us.
            Every family is tried at WIDTHS qubits or with its files, in the order of a hash. The families of a half take turns, also in
            hash order, until it is full. A circuit is left out if it uses fewer than 17 or more than 156 qubits (qubits
            with a gate other than a measurement; idle ones are removed), has more than MAX_OPS operations or fewer than 17
            two-qubit gates as O3's Clifford+T circuit, has a reset or a condition, is one of the earlier circuits or an earlier one of the list, or
            cannot be read by quspect's parser (its compiler is not run). Not tried, because they
            are far over MAX_OPS at 17 qubits already: MQT Bench's Shor and Qiskit's greedy integer comparator.

  python experiments/v2/wide_test.py --part mqt --out DIR             # in an environment with mqt.bench==2.4.0
  python experiments/v2/wide_test_export.py ...                       # the same for Qualtran and PennyLane
  python experiments/v2/wide_test.py --part select --mqt DIR --qualtran DIR --pennylane DIR --veriq DIR --feynman DIR --tket DIR --benchpress DIR
  python experiments/v2/wide_test.py --part unpack                    # the committed inputs, on the test machine
  python experiments/v2/wide_test.py --part trial --workers 4         # two circuits of the earlier blind test, to see that the machine is ready
  python experiments/v2/wide_test.py --part run --seeds 10 --workers 4
  python experiments/v2/wide_test.py --part summary
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import zlib

HALF, WIDTHS, MAX_OPS, MIN_QUBITS, MAX_QUBITS, MIN_PAIRS = 50, (20, 50, 100), 3000, 17, 156, 17
SOURCES = ("mqt", "qualtran", "pennylane", "veriq", "feynman", "tket", "benchpress")
LIBRARIES = {"mqt": "mqt.bench 2.4.0", "qualtran": "qualtran 0.7.0", "pennylane": "pennylane 0.45.1"}
TRIAL = ("blind_feynman_tof_10", "blind_veriq_supre_circuit_inst_7x7_10_0")          # known results
MQT = {"logic": ["full_adder", "half_adder"],
       "other": ["bmw_quark_cardinality", "bmw_quark_copula", "hhl", "mlqae", "quantum_metropolis", "seven_qubit_steane_code",
                 "shors_nine_qubit_code", "simon"]}
FILES = {                                             # family: (half, source, folder, pattern of the file name)
    "hwb_ps": ("logic", "veriq", "combinational/rev_circuit", r"hwb\d+ps"),
    "permanent": ("logic", "veriq", "combinational/rev_circuit", r"permanent"),
    "mod1024adder": ("logic", "veriq", "combinational/rev_circuit", r"mod1024adder"),
    "adder_n": ("logic", "veriq", "combinational/adder", r"adder_n\d+"),
    "mod_adder": ("logic", "feynman", "benchmarks/qasm", r"mod_adder_"),
    "cycle": ("logic", "feynman", "benchmarks/qasm", r"cycle_"),
    "square_heisenberg": ("other", "benchpress", "benchpress/qasm/square-heisenberg", r"square_heisenberg"),
    "product_formula_1": ("other", "tket", "active/qasm_files", r"pf1_\d+_before"),
    "product_formula_2": ("other", "tket", "active/qasm_files", r"pf2_\d+_before"),
    "product_formula_4": ("other", "tket", "active/qasm_files", r"pf4_\d+_before"),
    "chemistry_ucc": ("other", "tket", "active/chem_qasm", r""),
    "chemistry_tlos": ("other", "tket", "compilation_strategy/TLOS_qasm_files", r"")}


def _bound(circ, seed):
    import numpy as np
    return circ.assign_parameters(np.random.default_rng(seed).uniform(0, 2 * np.pi, circ.num_parameters)) if circ.num_parameters else circ


def _invertible(n, seed):
    from qiskit.synthesis.linear import random_invertible_binary_matrix
    return random_invertible_binary_matrix(n, seed=seed)


def _symmetric(n, rng):
    import numpy as np
    m = np.triu(rng.integers(0, 2, (n, n)), 1)
    return (m + m.T).astype(bool)


def _evolution(terms, n, reps=1):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.synthesis import LieTrotter
    out = QuantumCircuit(n)
    out.append(PauliEvolutionGate(SparsePauliOp.from_sparse_list(terms, n), time=0.7, synthesis=LieTrotter(reps=reps)), range(n))
    return out.decompose(reps=2)


def builders():
    """{family: (half, f(size, seed) -> circuit)} from Qiskit's library and synthesis functions. The size is raised until the
    circuit uses the wanted number of qubits."""
    import numpy as np
    import qiskit.circuit.library as L
    import qiskit.synthesis as Y
    rng = np.random.default_rng
    logic = {
        "adder_ripple_c04": lambda n, s: Y.adder_ripple_c04(n, "half"),
        "adder_ripple_v95": lambda n, s: Y.adder_ripple_v95(n, "half"),
        "adder_ripple_r25": lambda n, s: Y.adder_ripple_r25(n),
        "multiplier_cumulative_h18": lambda n, s: Y.multiplier_cumulative_h18(n),
        "multiplier_qft_r17": lambda n, s: Y.multiplier_qft_r17(n),
        "integer_comparator_2s": lambda n, s: Y.synth_integer_comparator_2s(n, int(rng(s).integers(1, 2**min(n, 60)))),
        "weighted_sum_carry": lambda n, s: Y.synth_weighted_sum_carry(L.WeightedSumGate(n, [int(w) for w in rng(s).integers(1, 8, n)])),
        "mcx_n_clean_m15": lambda n, s: Y.synth_mcx_n_clean_m15(n),
        "mcx_n_dirty_i15": lambda n, s: Y.synth_mcx_n_dirty_i15(n),
        "mcx_n_dirty_m15": lambda n, s: Y.synth_mcx_n_dirty_m15(n),
        "mcx_1_clean_b95": lambda n, s: Y.synth_mcx_1_clean_b95(n),
        "mcx_1_clean_kg24": lambda n, s: Y.synth_mcx_1_clean_kg24(n),
        "mcx_1_dirty_kg24": lambda n, s: Y.synth_mcx_1_dirty_kg24(n),
        "mcx_2_clean_kg24": lambda n, s: Y.synth_mcx_2_clean_kg24(n),
        "mcx_2_dirty_kg24": lambda n, s: Y.synth_mcx_2_dirty_kg24(n),
        "mcx_noaux_hp24": lambda n, s: Y.synth_mcx_noaux_hp24(n),
        "mcx_noaux_v24": lambda n, s: Y.synth_mcx_noaux_v24(n)}

    def mcmt(n, s):
        from qiskit.circuit.library import XGate
        return Y.synth_mcmt_vchain(XGate().control(1).base_gate, n, 3)
    logic["mcmt_vchain"] = mcmt

    def lattice(n, terms, reps):
        """terms(a, b) on the edges of the squarest grid of at least n qubits."""
        rows = max(r for r in range(1, int(n**0.5) + 1) if n % r == 0) if n > 3 else 1
        cols = n // rows
        edges = [(r * cols + c, r * cols + c + 1) for r in range(rows) for c in range(cols - 1)] + [(r * cols + c, (r + 1) * cols + c) for r in range(rows - 1) for c in range(cols)]
        return _evolution([t for e in edges for t in terms(*e)] + [("X", [q], 0.9) for q in range(n)], n, reps)

    def strings(n, s):
        """Evolution under n random Pauli strings on 3 to 5 qubits."""
        g = rng(s)
        out = []
        for _ in range(n):
            k = int(g.integers(3, 6))
            out.append(("".join(g.choice(list("XYZ"), k)), [int(q) for q in g.choice(n, k, replace=False)], float(g.uniform(0.1, 1))))
        return _evolution(out, n)

    def hubbard(n, s):
        """One step of a Fermi-Hubbard chain with n/2 sites, Jordan-Wigner, spins one after the other."""
        m = n // 2
        hop = [(p, [a + i, a + i + 1], 0.5) for a in (0, m) for i in range(m - 1) for p in ("XX", "YY")]
        return _evolution(hop + [("ZZ", [i, i + m], 0.25) for i in range(m)] + [("Z", [q], -0.25) for q in range(2 * m)], 2 * m)

    def overlap(n, s):
        a = L.efficient_su2(n, reps=1, entanglement="linear")
        return L.unitary_overlap(_bound(a, s), _bound(a, s + 1))

    def cnot_phase(n, s):
        g = rng(s)
        return Y.synth_cnot_phase_aam(g.integers(0, 2, (n, n)).tolist(), [str(a) for a in g.choice(["t", "s", "tdg", "sdg", "z"], n)])

    other = {
        "zz_feature_map": lambda n, s: _bound(L.zz_feature_map(n, reps=1, entanglement="linear"), s),
        "pauli_feature_map": lambda n, s: _bound(L.pauli_feature_map(n, reps=1, paulis=["Z", "XY"], entanglement="circular"), s),
        "excitation_preserving": lambda n, s: _bound(L.excitation_preserving(n, reps=2, entanglement="linear"), s),
        "pauli_two_design": lambda n, s: _bound(L.pauli_two_design(n, reps=3, seed=s), s),
        "random_iqp": lambda n, s: L.random_iqp(n, seed=s),
        "hidden_linear_function": lambda n, s: L.hidden_linear_function(_symmetric(n, rng(s))),
        "unitary_overlap": overlap,
        "ising_2d": lambda n, s: lattice(n, lambda a, b: [("ZZ", [a, b], 0.6)], 2),
        "heisenberg_2d": lambda n, s: lattice(n, lambda a, b: [(p, [a, b], 0.6) for p in ("XX", "YY", "ZZ")], 1),
        "fermi_hubbard": hubbard,
        "random_pauli_strings": strings,
        "cnot_pmh": lambda n, s: Y.synth_cnot_count_full_pmh(_invertible(n, s)),
        "cnot_kms": lambda n, s: Y.synth_cnot_depth_line_kms(_invertible(n, s)),
        "cnot_phase_aam": cnot_phase,
        "cz_depth_line": lambda n, s: Y.synth_cz_depth_line_mr(_symmetric(n, rng(s))),
        "permutation": lambda n, s: Y.synth_permutation_basic(rng(s).permutation(n))}
    return {**{f: ("logic", b) for f, b in logic.items()}, **{f: ("other", b) for f, b in other.items()}}


def key_of(source, name):
    return "wide_" + source + "_" + re.sub(r"[^A-Za-z0-9]+", "_", name)


def digest(name):
    return hashlib.sha256(f"wide/{name}".encode()).hexdigest()


def seed_of(name):
    return zlib.crc32(name.encode())


def write_mqt(out):
    """MQT Bench's families at the wanted widths, or the next width that a family takes."""
    import random

    import numpy as np
    from mqt.bench import BenchmarkLevel, get_benchmark
    from qiskit import qpy
    os.makedirs(out, exist_ok=True)
    for family in [f for fs in MQT.values() for f in fs]:
        for w in WIDTHS:
            for n in range(w, w + 17):
                np.random.seed(seed_of(f"{family}/{w}"))
                random.seed(seed_of(f"{family}/{w}"))
                try:
                    circ = get_benchmark(family, BenchmarkLevel.ALG, n)
                except Exception as e:
                    print(family, n, type(e).__name__, str(e)[:100])
                    continue
                with open(os.path.join(out, f"{family}_{w}.qpy"), "wb") as fh:
                    qpy.dump(circ.decompose(), fh)
                print(family, w, n, circ.size(), flush=True)
                break


def compact(circ):
    """Without idle qubits and barriers, every qubit measured at the end into its own bit."""
    from qiskit import QuantumCircuit
    circ = circ.copy()
    circ.remove_final_measurements()
    busy = {q for i in circ.data if i.operation.name != "barrier" for q in i.qubits}
    where = {q: k for k, q in enumerate(q for q in circ.qubits if q in busy)}
    out = QuantumCircuit(len(where), len(where))
    out.global_phase = circ.global_phase
    for i in circ.data:
        if i.operation.name != "barrier":
            if i.clbits or i.operation.name in ("reset", "if_else"):
                raise ValueError("a measurement, reset or condition inside")
            out.append(i.operation, [where[q] for q in i.qubits])
    out.measure(range(len(where)), range(len(where)))
    return out


def toffolis(text):
    """VeriQBench's reversible files. Many define the gate mcx more than once, or for one number of controls and use it for another, so
    no parser reads them; every gate in them is an X with all but its last qubit as controls."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import MCXGate
    circ = QuantumCircuit(int(re.search(r"qreg \w+\[(\d+)\]", text)[1]))
    for line in text.splitlines():
        if line.startswith(("OPENQASM", "include", "gate", "qreg", "creg", "//")) or not line.strip():
            continue
        name, args = re.fullmatch(r"(\w+) (.*);", line.strip()).groups()
        qs = [int(q) for q in re.findall(r"\[(\d+)\]", args)]
        if not re.fullmatch(r"x|cx|ccx|mcx\w*", name) or {"x": 1, "cx": 2, "ccx": 3}.get(name, len(qs)) != len(qs):
            raise ValueError(f"gate {name} on {len(qs)} qubits")
        circ.x(qs[0]) if len(qs) == 1 else circ.append(MCXGate(len(qs) - 1), qs)
    return circ


def candidates(roots):
    """{half: {family: [(source, name, f() -> circuit)]}}, each family's circuits in hash order."""
    from qiskit import qasm2, qpy
    out = {"logic": {}, "other": {}}

    def from_qasm(path):
        if os.path.getsize(path) > 2 * 10**6:
            raise ValueError("file over 2 MB")
        with open(path) as fh:
            text = fh.read()
        if "rev_circuit" in path:
            return toffolis(text)
        return qasm2.loads(text, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)

    def from_qpy(path):
        with open(path, "rb") as fh:
            return qpy.load(fh)[0]

    def built(make, family, w):
        for size in range(2, w + 2):
            try:
                circ = make(size, seed_of(f"{family}/{w}"))
            except Exception:                                    # too small for this builder
                continue
            if circ.num_qubits >= w:
                return circ
        raise ValueError("no size with that many qubits")

    for family, (half, make) in builders().items():
        out[half][family] = [("qiskit", f"{family}_{w}", lambda m=make, f=family, w=w: built(m, f, w)) for w in WIDTHS]
    for half, fams in MQT.items():
        for family in fams:
            out[half][family] = [("mqt", f"{family}_{w}", lambda p=os.path.join(roots["mqt"], f"{family}_{w}.qpy"): from_qpy(p)) for w in WIDTHS]
    for family, (half, source, folder, pattern) in FILES.items():
        d = os.path.join(roots[source], folder)
        out[half][family] = [(source, f[:-5], lambda p=os.path.join(d, f): from_qasm(p))
                             for f in sorted(os.listdir(d)) if f.endswith(".qasm") and re.match(pattern, f)]
    for half, source in (("logic", "qualtran"), ("other", "pennylane")):
        for f in sorted(os.listdir(roots[source])):
            out[half].setdefault(source + "_" + f.rsplit("_", 1)[0], []).append((source, f[:-5], lambda p=os.path.join(roots[source], f): from_qasm(p)))
    for fams in out.values():
        for circs in fams.values():
            circs.sort(key=lambda c: digest(c[0] + "/" + c[1]))
    return out


def earlier():
    """O3's Clifford+T circuits of the suite and of the blind test."""
    import blind_test as B
    keys = [k for k, _ in P.circuits()] + [c["key"] for c in B.circuits(None)]
    return [P.load(os.path.join(P.PRE, k)) for k in keys]


def select(roots):
    import blind_test as B
    import compare_tools as C
    from qiskit import qasm2, qpy, transpile
    from quspect.ir import qasm2_loads
    commits = {s: subprocess.run(["git", "-C", r, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
               for s, r in roots.items() if s not in LIBRARIES}
    os.makedirs(ORIG, exist_ok=True)
    os.makedirs(P.PRE, exist_ok=True)
    seen, chosen, left_out = earlier(), [], []
    for half, fams in candidates(roots).items():
        queues = {f: list(fams[f]) for f in sorted(fams, key=lambda f: digest("family/" + f))}
        taken = 0
        while taken < HALF and any(queues.values()):
            for family, queue in queues.items():
                while queue and taken < HALF:
                    source, name, make = queue.pop(0)
                    try:
                        circ = transpile(compact(make()), basis_gates=C.IN_GATES + ["measure"], optimization_level=0)
                        if not MIN_QUBITS <= circ.num_qubits <= MAX_QUBITS:
                            raise ValueError(f"{circ.num_qubits} qubits used")
                        if circ.size() > 20 * MAX_OPS:
                            raise ValueError(f"{circ.size()} operations as given")
                        pre = B.clifford_t(circ)
                        busy = len({q for i in pre.data if i.operation.name not in ("measure", "barrier") for q in i.qubits})
                        pairs = sum(len(i.qubits) == 2 and i.operation.name != "barrier" for i in pre.data)
                        if busy < MIN_QUBITS or pre.size() > MAX_OPS or pairs < MIN_PAIRS:
                            raise ValueError(f"after O3 {busy} qubits used, {pre.size()} operations, {pairs} two-qubit gates")
                        if any(pre == other for other in seen):
                            raise ValueError("same circuit as an earlier one")
                        for c in (circ, pre):
                            qasm2_loads(qasm2.dumps(C.split_measures(c)[0]))
                    except Exception as e:
                        left_out.append([half, family, name, f"{type(e).__name__}: {e}"[:200]])
                        print("   left out", *left_out[-1], flush=True)
                        continue
                    seen.append(pre)
                    key = key_of(source, name)
                    P.save(pre, os.path.join(P.PRE, key))
                    with open(os.path.join(ORIG, key + ".qpy"), "wb") as fh:
                        qpy.dump(circ, fh)
                    chosen.append({"key": key, "half": half, "family": family, "source": source, "qubits": busy, "ops": pre.size(), "two_qubit": pairs})
                    print(json.dumps(chosen[-1]), flush=True)
                    taken += 1
                    break
    with open(LIST, "w") as fh:
        json.dump({"commits": commits, "libraries": LIBRARIES, "circuits": chosen, "left_out": left_out}, fh, indent=1)
        fh.write("\n")
    with tarfile.open(INPUTS, "w:gz") as tar:
        keys = {c["key"] for c in chosen}
        for d in (P.PRE, ORIG):
            for f in sorted(os.listdir(d)):
                if f.rsplit(".", 1)[0] in keys:
                    tar.add(os.path.join(d, f), os.path.relpath(os.path.join(d, f), P.CKPT).replace(os.sep, "/"))


def listed():
    with open(LIST) as fh:
        return json.load(fh)["circuits"]


def unpack():
    import blind_test as B
    for archive in (INPUTS, B.INPUTS):
        with tarfile.open(archive) as tar:
            tar.extractall(P.CKPT, filter="data")


def run(part, seeds, workers, only=None):
    """blind_test.run on this list; the trial takes two circuits of the blind test, whose results are known."""
    import blind_test as B
    if part == "trial":
        known = [c for c in B.circuits("run") if c["key"] in TRIAL]
        B.circuits = lambda _: known
    else:
        B.circuits, B.ORIG = lambda _: listed(), ORIG
    B.out_file = lambda p: os.path.join(P.CKPT, f"wide_test_{p}.jsonl")
    B.run(part, seeds, workers, only)


# ---------- summary ----------

def ratio(rows, draws=20_000):
    """R with its interval, and wins. rows: {"half", "family", "x", "result"} per circuit."""
    import numpy as np
    import statistics as st
    rng, total, size = np.random.default_rng(0), np.zeros(draws), 0
    for half in sorted({r["half"] for r in rows}):
        fams = {}
        for r in rows:
            if r["half"] == half:
                fams.setdefault(r["family"], []).append(r["x"])
        s, n = np.array([sum(v) for v in fams.values()]), np.array([len(v) for v in fams.values()])
        pick = rng.integers(len(n), size=(draws, len(n)))
        total += s[pick].sum(1) / n[pick].sum(1) * n.sum()               # the half keeps its weight
        size += n.sum()
    lo, hi = np.percentile(total / size, [2.5, 97.5])
    return {"circuits": len(rows), "families": len({r["family"] for r in rows}), "ratio": round(float(np.exp(st.mean(r["x"] for r in rows))), 4),
            "ci95": [round(float(np.exp(v)), 4) for v in (lo, hi)], **{w: sum(r["result"] == w for r in rows) for w in ("win", "tie", "loss")}}


def verdict(g):
    if g["ratio"] >= 1 or g["win"] < g["loss"]:
        return "fails"
    return "holds" if g["ci95"][1] < 1 and 2 * g["win"] > g["circuits"] else "not shown"


def summary():
    import gzip
    import math
    import statistics as st

    import compare_summary as S
    import final_compare_summary as FS
    raw = os.path.join(P.CKPT, "wide_test_run.jsonl")
    if os.path.exists(raw):
        last = {}
        with open(raw) as fh:
            for r in map(json.loads, fh):
                last[r["key"], r["seed"]] = r
        with open(ROWS, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as fh:
            fh.write("".join(json.dumps(last[k]) + "\n" for k in sorted(last)).encode())
    with gzip.open(ROWS, "rt") as fh:
        rows = [json.loads(line) for line in fh]
    good, info = [r for r in rows if "error" not in r], {c["key"]: c for c in listed()}
    res = {"runs": len(good), "errors": [[r["key"], r["seed"], r["error"]] for r in rows if "error" in r]}
    for arm in ("tool", "tool_time", "o3", "o3_time"):
        per = {k: S._versus(*(list(x) for x in zip(*v))) for k, v in FS.collect(good, "ours", arm).items()}
        table = []
        for k, v in per.items():
            x = st.mean(math.log(r["ours"]["ns"] / r[arm]["ns"]) for r in good if r["key"] == k and arm in r)
            table.append({"key": k, "half": info[k]["half"], "family": info[k]["family"], "qubits": info[k]["qubits"], "x": round(x, 5), **v})
        res[arm] = {"all": ratio(table), **{h: ratio([r for r in table if r["half"] == h]) for h in ("logic", "other")},
                    "per_circuit": sorted(table, key=lambda r: r["x"])}
    res["cut_against_o3"] = {a: FS.cuts(good, a) for a in ("ours", "tool")}
    res["not_legal"] = [[r["key"], r["seed"]] for r in good if not r["ours"]["legal"]]
    res["missing"] = sorted(set(info) - {r["key"] for r in good})
    res["verdict"] = verdict(res["tool"]["all"])
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(json.dumps({k: ({g: x for g, x in v.items() if g != "per_circuit"} if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["mqt", "select", "unpack", "trial", "run", "summary"])
    ap.add_argument("--out")
    for s in SOURCES:
        ap.add_argument("--" + s)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.part == "mqt":
        return write_mqt(a.out)
    global P, LIST, INPUTS, ORIG, ROWS, OUT
    import final_compare  # noqa: F401  first: sets the paths
    import physical_search as P
    LIST, INPUTS = (os.path.join(P.RESULTS, "wide_test_" + f) for f in ("circuits.json", "inputs.tgz"))
    ROWS, OUT = os.path.join(P.RESULTS, "wide_test_rows.jsonl.gz"), os.path.join(P.RESULTS, "wide_test.json")
    ORIG = os.path.join(P.CKPT, "wide", "orig")
    if a.part == "select":
        select({s: os.path.abspath(getattr(a, s)) for s in SOURCES})
    elif a.part == "unpack":
        unpack()
    elif a.part == "summary":
        summary()
    else:
        run(a.part, 1 if a.part == "trial" else a.seeds, a.workers, a.only)


if __name__ == "__main__":
    main()
