"""Re-verification of rewrite-pass outputs.

Nothing unverified goes into a table or plot. For each circuit the pass changed:

1. Windows: every rewrite the pass applied is re-checked with the exact
   verifier (in local labels, with the discarded bit if the rule needed one).
2. Whole circuit, MQT QCEC: the original and the rewritten circuit are compared
   with QCEC's dynamic-circuit transformation (Burgholzer & Wille, DAC 2022).
3. Whole circuit, Aer fallback: QCEC can answer "not equivalent" or give up on
   some dynamic circuits that are in fact equivalent (we observed this with
   resets). If it does not confirm equivalence, both circuits are run in Aer on
   several random product input states, and their output distributions are
   compared with a chi-square two-sample test.

A circuit passes when (1) holds for every window and either QCEC confirms
equivalence or every Aer comparison passes. The report says which check
confirmed each circuit.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from scipy.stats import chi2_contingency

from .verifier import equivalent


def check_windows(log):
    """Re-verify every (lhs, rhs, discard) rewrite recorded by the pass.

    Windows on at most 3 qubits and 2 bits use the exact channel verifier; wider ones
    (from tables built on 4 qubits) the Kraus-Gram certificate, which works at any width.
    """
    from .kraus import _wires, equivalent as kraus_equivalent
    from .angles import equivalent as angles_equivalent
    from .circuit import ANGLE_ARGS
    for lhs, rhs, discard in log:
        if any(op[0] in ANGLE_ARGS for op in (*lhs, *rhs)):
            if not angles_equivalent(lhs, rhs, discard):
                return False
            continue
        qs, cs = _wires([tuple(map(tuple, lhs)), tuple(map(tuple, rhs))])
        if max(qs, default=0) < 3 and max(cs, default=0) < 2:
            ok = equivalent(lhs, rhs, discard)
        else:
            ok = kraus_equivalent(lhs, rhs, discard)
        if not ok:
            return False
    return True


def qcec_verdict(a, b, timeout=60):
    """'equivalent', 'not_equivalent' or 'no_information' (or 'error') from MQT QCEC."""
    try:
        from mqt import qcec
        res = qcec.verify(a, b, transform_dynamic_circuit=True, timeout=timeout)
        name = str(res.equivalence).split(".")[-1]
        return "equivalent" if name.startswith("equivalent") else name
    except Exception as e:  # noqa: BLE001  QCEC rejects some circuits
        return f"error: {type(e).__name__}"


def qcec_lowered(a, b, mode="exact", timeout=60):
    """MQT QCEC on the deferred-measurement forms of a and b (superopt.deferred).

    mode "exact": the two lowered circuits, every extra qubit starting in |0>, must be
    the same unitary on those inputs, up to global phase, on every output qubit,
    discarded ones included. That implies the two circuits are the same channel (it is
    stronger: two equal channels can discard different things).
    mode "partial_z" / "partial_x": QCEC's partial equivalence, discarded qubits traced
    out: for every input state, the same probabilities of the data qubits and bits read
    in the computational basis ("x": data qubits read in the X basis). Necessary for
    equal channels, not sufficient (it ignores, e.g., a final Z on a data qubit in "z").
    mode "channel": partial equivalence of superopt.deferred.tomography_form, whose
    selector qubits choose a spanning set of inputs and the Z, X or Y readout of every
    data qubit: equivalent exactly when the two circuits are the same channel.
    Returns 'equivalent', 'not_equivalent', 'no_information', 'timeout' or 'error: ...'.
    """
    from mqt import qcec
    from mqt.core.plugins.qiskit import qiskit_to_mqt
    from .deferred import lowered_pair, tomography_form
    try:
        la, lb, n, m = lowered_pair(a, b, readout="x" if mode == "partial_x" else "z")
        partial = mode != "exact"
        if mode == "channel":
            la, garbage = tomography_form(la, n, m)
            lb, _ = tomography_form(lb, n, m)
            qa, qb = qiskit_to_mqt(la), qiskit_to_mqt(lb)
            for q in (qa, qb):
                for k in range(5 * n, q.num_qubits):
                    q.set_circuit_qubit_ancillary(k)
                for k in garbage:
                    q.set_circuit_qubit_garbage(k)
        else:
            qa, qb = qiskit_to_mqt(la), qiskit_to_mqt(lb)
            for q in (qa, qb):
                for k in range(n, q.num_qubits):
                    q.set_circuit_qubit_ancillary(k)
                    if partial and k >= n + m:
                        q.set_circuit_qubit_garbage(k)
        res = qcec.verify(qa, qb, check_partial_equivalence=partial, timeout=timeout,
                          parallel=False, elide_permutations=False, reconstruct_swaps=False,
                          backpropagate_output_permutation=False)
        name = str(res.equivalence).split(".")[-1]
        return "equivalent" if name.startswith("equivalent") else name
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}: {str(e)[:80]}"


def qcec_lowered_hard(a, b, mode="channel", deadline=60):
    """qcec_lowered in a separate process killed after deadline seconds ('timeout')."""
    import io
    import os
    import subprocess
    import sys
    from qiskit import qpy
    buf = io.BytesIO()
    qpy.dump([a, b], buf)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""),
               OPENBLAS_NUM_THREADS="1")
    try:
        done = subprocess.run([sys.executable, "-m", "superopt.qcec_worker", mode, str(int(deadline))],
                              input=buf.getvalue(), capture_output=True, timeout=deadline + 15, env=env, cwd=root)
    except subprocess.TimeoutExpired:
        return "timeout"
    for line in done.stdout.decode(errors="replace").splitlines():
        if line.startswith("VERDICT "):
            return line[8:]
    return f"error: worker exit {done.returncode}: {done.stderr.decode(errors='replace')[-80:]}"


def _with_random_input(circuit, rng):
    prep = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
    for q in range(circuit.num_qubits):
        prep.u(*rng.uniform(0, 2 * np.pi, size=3), q)
    return prep.compose(circuit)


def aer_pvalues(a, b, n_inputs=5, shots=20_000, seed=435):
    """p-values of a chi-square test between a's and b's output counts, per random input."""
    # enable_truncation=False: Aer 0.18.4 fails ("unordered_map::at") on some dynamic
    # circuits with idle qubits when it truncates them.
    sim = AerSimulator(seed_simulator=seed, enable_truncation=False)
    out = []
    for k in range(n_inputs):
        ca, cb = (_with_random_input(c, np.random.default_rng(seed + k)) for c in (a, b))
        ra = sim.run(transpile(ca, sim), shots=shots, seed_simulator=seed + 2 * k).result().get_counts()
        rb = sim.run(transpile(cb, sim), shots=shots, seed_simulator=seed + 2 * k + 1).result().get_counts()
        keys = sorted(set(ra) | set(rb))
        if len(keys) == 1:
            out.append(1.0)
            continue
        table = np.array([[ra.get(x, 0) for x in keys], [rb.get(x, 0) for x in keys]]) + 0.5
        out.append(float(chi2_contingency(table)[1]))
    return out


def reverify(before, after, log=(), alpha=1e-3, **aer_kwargs):
    """Re-verify one rewritten circuit. Returns a dict with each check and the verdict."""
    result = {"windows_ok": check_windows(log), "qcec": qcec_verdict(before, after)}
    if result["qcec"] == "equivalent":
        result["confirmed_by"] = "qcec"
        result["ok"] = result["windows_ok"]
        return result
    p = aer_pvalues(before, after, **aer_kwargs)
    result["aer_pvalues"] = p
    result["confirmed_by"] = "aer"
    result["ok"] = result["windows_ok"] and min(p) > alpha
    return result
