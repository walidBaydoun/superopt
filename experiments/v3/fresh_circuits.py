"""Fresh dynamic circuits for the test of conditionals=True, fixed before any compiler ran on them.

QUESTION  How much do the new rules (conditionals=True) add on dynamic circuits that were not used to build them?
CIRCUITS  12 random programs (timing_export.mixed, seeds 500 to 511; the generator, but none of these seeds, was used in development) and 24 constructions from 12 families
          that no earlier test had, two sizes each. They were written by the same author as the rules, so they show that the rules carry over, not an average over real programs.
ARMS      o3; none (router without rules); rules21, full21 (version 2.1 without and with the gates option); rules_new, full_new (the same with conditionals=True). Seeds 0 and 1.
CLOCK     feedforward_time.length for every arm: a model, not the chip.
MEASURE   mean cut against o3; ratio full_new / full21, geometric mean with a 95% interval over whole families. full_new also tries everything full21 tries, so it cannot be longer:
          the size of the gain is the result, not the number of wins. "Five times": (cut of rules_new - cut of none) / (cut of rules21 - cut of none).
"""
import math
import random

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.classical import expr


def _start(qc, r, qs):
    for q in qs:
        qc.ry(r.uniform(0.3, 2.8), q)


def _and(qc, a, b, t):                          # logical AND into |0>, 4 T
    qc.h(t); qc.t(t); qc.cx(b, t); qc.tdg(t); qc.cx(a, t); qc.t(t); qc.cx(b, t); qc.tdg(t); qc.h(t); qc.s(t)


def _undo(qc, a, b, t, c):                      # AND removed by a measurement
    qc.h(t); qc.measure(t, c)
    with qc.if_test((c, 1)):
        qc.cz(a, b)


def mbu_adder(n, r):
    """a += b with carries in ANDs that a measurement removes"""
    a, b, k, c, o = QuantumRegister(n), QuantumRegister(n), QuantumRegister(n - 1), ClassicalRegister(n - 1), ClassicalRegister(n)
    qc = QuantumCircuit(a, b, k, c, o); _start(qc, r, [*a, *b])
    for i in range(n - 1):
        if i:
            qc.cx(k[i - 1], a[i]); qc.cx(k[i - 1], b[i])
        _and(qc, a[i], b[i], k[i])
        if i:
            qc.cx(k[i - 1], k[i])
    qc.cx(k[n - 2], b[n - 1])
    for i in reversed(range(n - 1)):
        if i:
            qc.cx(k[i - 1], k[i])
        _undo(qc, a[i], b[i], k[i], c[i])
        if i:
            qc.cx(k[i - 1], a[i])
    for i in range(n):
        qc.cx(a[i], b[i])
    qc.measure(b, o); return qc


def register_qpe(bits, r):
    """one ancilla used again and again, its correction read from the whole register"""
    q, c = QuantumRegister(2), ClassicalRegister(bits); qc = QuantumCircuit(q, c); qc.x(1); x = r.uniform(0.2, 2.9)
    for i in range(bits):
        qc.h(0); qc.cp(x * 2 ** (bits - 1 - i), 0, 1)
        for v in range(1, 1 << i):
            with qc.if_test((c, v)):
                qc.p(-math.pi * v / 2 ** i, 0)
        qc.h(0); qc.measure(0, c[i])
        if i < bits - 1:
            qc.reset(0)
    return qc


def injected_t(k, r):
    qc = QuantumCircuit(k + 2, k + 2); _start(qc, r, (0, 1))
    for i in range(k):
        t = i % 2; m = 2 + i
        qc.h(m); qc.t(m); qc.cx(t, m); qc.measure(m, i)
        with qc.if_test((qc.clbits[i], 1)):
            qc.s(t)
        qc.h(t); qc.cx(0, 1)
    qc.measure((0, 1), (k, k + 1)); return qc


def lookup_code(d, r):
    """bit-flip code, correction looked up from the syndrome register"""
    q, a, s, o = QuantumRegister(d), QuantumRegister(d - 1), ClassicalRegister(d - 1), ClassicalRegister(d)
    qc = QuantumCircuit(q, a, s, o); _start(qc, r, q[:1])
    for i in range(1, d):
        qc.cx(q[0], q[i])
    for i in range(d):
        qc.rx(0.3, q[i])
    for i in range(d - 1):
        qc.cx(q[i], a[i]); qc.cx(q[i + 1], a[i]); qc.measure(a[i], s[i])
    for i in range(d):
        v = sum(1 << j for j in (i - 1, i) if 0 <= j < d - 1)
        with qc.if_test((s, v)):
            qc.x(q[i])
    qc.h(q); qc.measure(q, o); return qc


def prefix_ghz(n, r):
    q, a, m, o = QuantumRegister(n), QuantumRegister(n - 1), ClassicalRegister(n - 1), ClassicalRegister(n); qc = QuantumCircuit(q, a, m, o); qc.h(q)
    for i in range(n - 1):
        qc.cx(q[i], a[i]); qc.cx(q[i + 1], a[i]); qc.measure(a[i], m[i])
    for i in range(1, n):
        x = expr.lift(m[0])
        for j in range(1, i):
            x = expr.bit_xor(x, m[j])
        with qc.if_test(x):
            qc.x(q[i])
    qc.ry(0.7, q); qc.measure(q, o); return qc


def repeat_until_success(k, r):
    qc = QuantumCircuit(3, k + 2); _start(qc, r, (1, 2))
    for i in range(k):
        qc.h(0); qc.t(0); qc.cx(0, 1 + i % 2); qc.h(0); qc.measure(0, i); qc.reset(0)
        with qc.if_test((qc.clbits[i], 1)):
            qc.rx(-math.pi / 4, 1 + i % 2); qc.z(1 + i % 2)
        qc.cx(1, 2)
    qc.measure((1, 2), (k, k + 1)); return qc


def remote_ccz(k, r):
    """k times: a value sent by a measured link controls a doubly controlled phase"""
    qc = QuantumCircuit(3 + 2 * k, 2 * k + 3); _start(qc, r, range(3))
    for i in range(k):
        e, f = 3 + 2 * i, 4 + 2 * i
        qc.h(e); qc.cx(e, f); qc.cx(i % 3, e); qc.measure(e, 2 * i)
        with qc.if_test((qc.clbits[2 * i], 1)):
            qc.x(f)
        qc.cp(0.9, f, (i + 1) % 3); qc.h(f); qc.measure(f, 2 * i + 1)
        with qc.if_test((qc.clbits[2 * i + 1], 1)):
            qc.z(i % 3)
        qc.h(range(3))
    qc.measure(range(3), range(2 * k, 2 * k + 3)); return qc


def adaptive_rotation(k, r):
    qc = QuantumCircuit(4, k + 3); _start(qc, r, range(3))
    for i in range(k):
        t = i % 3; qc.cx(t, 3); qc.measure(3, i); qc.reset(3)
        with qc.if_test((qc.clbits[i], 1)) as other:
            qc.ry(r.uniform(-2, 2), (t + 1) % 3)
        with other:
            qc.rz(r.uniform(-2, 2), (t + 1) % 3)
        qc.h(t); qc.cx(t, (t + 1) % 3)
    qc.measure(range(3), range(k, k + 3)); return qc


def two_bit_choice(k, r):
    qc = QuantumCircuit(5, 2 * k + 3); _start(qc, r, range(3))
    for i in range(k):
        for j in (0, 1):
            qc.cx((i + j) % 3, 3 + j); qc.rx(0.8, 3 + j); qc.measure(3 + j, 2 * i + j); qc.reset(3 + j)
        with qc.if_test(expr.bit_and(qc.clbits[2 * i], qc.clbits[2 * i + 1])):
            qc.cz(0, 1)
        with qc.if_test(expr.bit_or(qc.clbits[2 * i], qc.clbits[2 * i + 1])):
            qc.rz(0.6, 2)
        qc.h(range(3))
    qc.measure(range(3), range(2 * k, 2 * k + 3)); return qc


def teleported_rzz(n, r):
    qc = QuantumCircuit(2 * n - 1, 2 * n - 1); _start(qc, r, range(n))
    for i in range(n - 1):
        a = n + i; qc.cx(i, a); qc.cx(i + 1, a); qc.rz(r.uniform(0.2, 2), a); qc.h(a); qc.measure(a, i)
        with qc.if_test((qc.clbits[i], 1)):
            qc.z(i); qc.z(i + 1)
        qc.rx(0.5, (i, i + 1))
    qc.measure(range(n), range(n - 1, 2 * n - 1)); return qc


def and_lookup(k, r):
    """data loaded by a chain of ANDs that measurements remove"""
    a, t, d, c, o = QuantumRegister(3), QuantumRegister(1), QuantumRegister(2), ClassicalRegister(k), ClassicalRegister(5); qc = QuantumCircuit(a, t, d, c, o); _start(qc, r, a)
    for i in range(k):
        x, y = a[i % 3], a[(i + 1) % 3]
        _and(qc, x, y, t[0]); qc.cx(t[0], d[i % 2]); _undo(qc, x, y, t[0], c[i])
        with qc.if_test((c[i], 1)):
            qc.x(t[0])
        qc.h(x)
    qc.measure([*a, *d], o); return qc


def measured_wire_cut(k, r):
    qc = QuantumCircuit(4, 2 * k + 3); _start(qc, r, range(3))
    for i in range(k):
        q = i % 3; qc.h(q); qc.measure(q, 2 * i); qc.reset(q)
        with qc.if_test((qc.clbits[2 * i], 1)):
            qc.x(q); qc.h(q)
        qc.cx(q, 3); qc.cx((q + 1) % 3, 3); qc.measure(3, 2 * i + 1); qc.reset(3)
        with qc.if_test((qc.clbits[2 * i + 1], 0)):
            qc.sx((q + 1) % 3)
    qc.measure(range(3), range(2 * k, 2 * k + 3)); return qc


FAMILIES = {mbu_adder: (3, 5), register_qpe: (3, 4), injected_t: (3, 7), lookup_code: (3, 5), prefix_ghz: (4, 7), repeat_until_success: (2, 5), remote_ccz: (1, 3),
            adaptive_rotation: (3, 6), two_bit_choice: (2, 4), teleported_rzz: (4, 7), and_lookup: (2, 4), measured_wire_cut: (2, 4)}


def circuits():
    """{name: (family, circuit)}"""
    from timing_export import mixed
    out = {f"random_{k}": (f"random_{k}", mixed(500 + k, random.Random(f"v3/{k}"))) for k in range(12)}
    for make, sizes in FAMILIES.items():
        for n in sizes:
            out[f"{make.__name__}_{n}"] = (make.__name__, make(n, random.Random(f"v3/{make.__name__}/{n}")))
    return out
