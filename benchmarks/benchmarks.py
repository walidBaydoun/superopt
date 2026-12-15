"""Realistic dynamic-circuit benchmarks, written the way people normally write them
(qubit reuse with reset, feed-forward corrections, final measurements)."""
import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.classical import expr


def teleport_chain(hops, reuse=True):
    """Teleport a prepared state through `hops` Bell pairs, then undo the preparation and
    measure (ideal result: always 0). Qubits: source + 2 per hop. Measured qubits are reset
    for reuse, the usual pattern on hardware."""
    n = 1 + 2 * hops
    qc = QuantumCircuit(n, 2 * hops + 1)
    src = 0
    qc.h(src)
    qc.s(src)                                   # state to teleport: S H |0>
    for k in range(hops):
        a, b = 1 + 2 * k, 2 + 2 * k
        qc.h(a)
        qc.cx(a, b)                             # Bell pair (a, b)
        qc.cx(src, a)
        qc.h(src)
        qc.measure(src, 2 * k)
        qc.measure(a, 2 * k + 1)
        with qc.if_test((qc.clbits[2 * k + 1], 1)):
            qc.x(b)
        with qc.if_test((qc.clbits[2 * k], 1)):
            qc.z(b)
        if reuse:
            qc.reset(src)
            qc.reset(a)
        src = b
    qc.sdg(src)
    qc.h(src)                                   # undo the preparation
    qc.measure(src, 2 * hops)
    return qc


def iterative_phase_estimation(bits, phase_num=None):
    """Iterative QPE with one reused ancilla; the phase is exactly representable in `bits`
    bits, so the ideal output is deterministic."""
    phase_num = (2 ** bits - 1) if phase_num is None else phase_num
    theta = 2 * math.pi * phase_num / 2 ** bits
    qc = QuantumCircuit(2, bits)
    qc.x(1)                                     # eigenstate |1> of the phase gate
    for j in range(bits):                       # least significant bit first
        k = bits - 1 - j
        qc.reset(0)
        qc.h(0)
        qc.cp(theta * 2 ** k, 0, 1)
        for i in range(j):                      # feed-forward phase corrections
            with qc.if_test((qc.clbits[i], 1)):
                qc.p(-math.pi / 2 ** (j - i), 0)
        qc.h(0)
        qc.measure(0, j)
    return qc


def dynamic_ghz(n):
    """Constant-depth GHZ state on n data qubits with n-1 ancillas (the pattern in IBM's
    dynamic-circuits guide): parities measured on ancillas, then parity-conditioned X
    corrections, then final measurement of the data qubits."""
    data = [2 * i for i in range(n)]
    anc = [2 * i + 1 for i in range(n - 1)]
    qc = QuantumCircuit(2 * n - 1, (n - 1) + n)
    qc.reset(range(2 * n - 1))                  # explicit initialisation, as in the guide
    for d in data:
        qc.h(d)
    for i, a in enumerate(anc):
        qc.cx(data[i], a)
        qc.cx(data[i + 1], a)
        qc.measure(a, i)
        qc.reset(a)
    # data[j] must flip iff the parity of all preceding ancilla results is 1
    for j in range(1, n):
        parity = qc.clbits[0] if j == 1 else None
        if j > 1:
            parity = expr.lift(qc.clbits[0])
            for i in range(1, j):
                parity = expr.bit_xor(parity, qc.clbits[i])
        with qc.if_test(parity if j > 1 else (qc.clbits[0], 1)):
            qc.x(data[j])
    for j, d in enumerate(data):
        qc.measure(d, (n - 1) + j)
    return qc


def repetition_memory(rounds):
    """Distance-3 bit-flip repetition code holding the superposition (|000>+|111>)/sqrt2 for
    `rounds` syndrome rounds (ancillas measured and reset each round), majority-vote X
    correction from the last round, then decode and read out in the X basis.
    Ideal output on the three data bits: 000."""
    qc = QuantumCircuit(5, 2 * rounds + 3)
    d0, d1, d2, a0, a1 = range(5)
    qc.h(d0)
    qc.cx(d0, d1)
    qc.cx(d0, d2)                               # encode |+>_L
    for r in range(rounds):
        qc.cx(d0, a0)
        qc.cx(d1, a0)
        qc.cx(d1, a1)
        qc.cx(d2, a1)
        qc.measure(a0, 2 * r)
        qc.measure(a1, 2 * r + 1)
        qc.reset(a0)
        qc.reset(a1)
    s0, s1 = qc.clbits[2 * rounds - 2], qc.clbits[2 * rounds - 1]
    with qc.if_test(expr.logic_and(s0, expr.logic_not(s1))):
        qc.x(d0)
    with qc.if_test(expr.logic_and(s0, s1)):
        qc.x(d1)
    with qc.if_test(expr.logic_and(expr.logic_not(s0), s1)):
        qc.x(d2)
    qc.cx(d0, d2)
    qc.cx(d0, d1)
    qc.h(d0)                                    # decode, X-basis readout of the logical qubit
    for j, d in enumerate((d0, d1, d2)):
        qc.measure(d, 2 * rounds + j)
    return qc


def _parity(qc, bits):
    """Condition 'XOR of these classical bits is 1' (a single bit needs no expression)."""
    if len(bits) == 1:
        return (qc.clbits[bits[0]], 1)
    p = expr.lift(qc.clbits[bits[0]])
    for b in bits[1:]:
        p = expr.bit_xor(p, qc.clbits[b])
    return p


def long_range_cnot(n, inputs="+0", basis="y"):
    """Measurement-based long-range CNOT between the two ends of a line of n qubits (n odd,
    n >= 3), in constant depth: control q0, target q(n-1), ancillas in between. The control's
    Z value is copied onto the first ancilla, teleported along the chain through Bell pairs
    (all Bell measurements at once, entanglement swapping), applied to the target by one CX,
    and the last ancilla is read out in the X basis. Two parity-conditioned corrections at the
    end: X on the target, Z on the control. Every interaction is between neighbours.

    `inputs` gives the control and target states (each of 0, 1, +, -) and `basis` the final
    readout of both (z, x or y). The benchmark uses '+0' and 'y': the CNOT makes a Bell pair,
    and in the Y basis its two bits always differ, so both corrections matter.
    Classical bits: one per ancilla, then control, then target."""
    assert n >= 3 and n % 2 == 1
    k = n - 2
    c, t, anc = 0, n - 1, list(range(1, n - 1))
    qc = QuantumCircuit(n, k + 2)
    for q, s in ((c, inputs[0]), (t, inputs[1])):
        if s in "1-":
            qc.x(q)
        if s in "+-":
            qc.h(q)
    qc.cx(c, anc[0])                            # copy the control's Z value onto ancilla 1
    for i in range(1, k, 2):                    # Bell pairs (a2,a3), (a4,a5), ...
        qc.h(anc[i])
        qc.cx(anc[i], anc[i + 1])
    zbits, xbits = [], []
    for i in range(0, k - 1, 2):                # Bell measurements (a1,a2), (a3,a4), ...
        qc.cx(anc[i], anc[i + 1])
        qc.h(anc[i])
        qc.measure(anc[i], i)
        qc.measure(anc[i + 1], i + 1)
        zbits.append(i)
        xbits.append(i + 1)
    qc.cx(anc[-1], t)                           # the last ancilla now holds the copy
    qc.h(anc[-1])
    qc.measure(anc[-1], k - 1)
    zbits.append(k - 1)
    if xbits:
        with qc.if_test(_parity(qc, xbits)):
            qc.x(t)
    with qc.if_test(_parity(qc, zbits)):
        qc.z(c)
    for q, b in ((c, k), (t, k + 1)):
        if basis == "y":
            qc.sdg(q)
        if basis in "xy":
            qc.h(q)
        qc.measure(q, b)
    return qc


def random_dynamic(n, depth, seed, m=None):
    """Random dynamic circuit: Clifford+T layers, mid-circuit measurements, resets and
    conditional gates, final measurement of all qubits."""
    rng = np.random.default_rng(seed)
    m = m or n
    qc = QuantumCircuit(n, m + n)
    written = set()
    for _ in range(depth):
        kind = rng.choice(["1q", "1q", "cx", "measure", "reset", "if"], p=[0.25, 0.15, 0.25, 0.12, 0.08, 0.15])
        q = int(rng.integers(n))
        if kind == "1q":
            getattr(qc, str(rng.choice(["h", "s", "sdg", "x", "z", "t"])))(q)
        elif kind == "cx":
            a, b = rng.choice(n, 2, replace=False)
            qc.cx(int(a), int(b))
        elif kind == "measure":
            c = int(rng.integers(m))
            qc.measure(q, c)
            written.add(c)
        elif kind == "reset":
            qc.reset(q)
        else:
            c = int(rng.choice(sorted(written))) if written else int(rng.integers(m))
            with qc.if_test((qc.clbits[c], 1)):
                getattr(qc, str(rng.choice(["x", "z", "h", "s"])))(q)
    for q in range(n):
        qc.measure(q, m + q)
    return qc


def suite():
    out = []
    for h in (1, 2, 3):
        out.append((f"teleport_chain_{h}", teleport_chain(h)))
    for b in (3, 4, 5):
        out.append((f"iterative_qpe_{b}", iterative_phase_estimation(b)))
    for n in (5, 7, 9, 11):
        out.append((f"long_range_cnot_{n}", long_range_cnot(n)))
    for n in (3, 4):
        out.append((f"dynamic_ghz_{n}", dynamic_ghz(n)))
    for r in (1, 2):
        out.append((f"repetition_{r}rounds", repetition_memory(r)))
    for s in range(5):
        out.append((f"random_{s}", random_dynamic(4, 24, seed=s, m=2)))
    return out
