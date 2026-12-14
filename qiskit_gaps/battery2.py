"""Second battery: dynamic-circuit patterns beyond simple peephole rules.

Each entry: (id, group, n, m, lhs, rhs, mode, discard_bits, kind, note, discard_qubits)
kind: "win"   = rhs is cheaper on every counted cost
      "trade" = rhs swaps one cost for another (e.g. a conditional gate for a classical store)
mode/discard as in battery.py.
"""
from qiskit import QuantumCircuit
from qiskit.circuit.classical import expr


def C(n, m):
    return QuantumCircuit(n, m)


def build(n, m, f):
    qc = C(n, m)
    f(qc)
    return qc


def b(qc, i):
    return qc.clbits[i]


CASES = []


def case(cid, group, n, m, lhs_f, rhs_f, mode="rule", discard=(), kind="win", note="", discard_q=()):
    CASES.append((cid, group, n, m, build(n, m, lhs_f), build(n, m, rhs_f), mode, tuple(discard), kind, note, tuple(discard_q)))


# ---------------- A. conditional Pauli right before a measurement ----------------
def A1l(q):
    with q.if_test((b(q, 0), 1)):
        q.z(1)
    q.measure(1, 1)
case("A1", "cond-before-measure", 2, 2, A1l, lambda q: q.measure(1, 1),
     note="conditional Z right before measuring that qubit (e.g. end of teleportation)")


def A2l(q):
    with q.if_test((b(q, 0), 1)):
        q.s(1)
    q.measure(1, 1)
case("A2", "cond-before-measure", 2, 2, A2l, lambda q: q.measure(1, 1),
     note="conditional S right before measuring that qubit")


def A3l(q):
    with q.if_test((b(q, 0), 1)):
        q.x(1)
    q.measure(1, 1)
def A3r(q):
    q.measure(1, 1)
    q.store(b(q, 1), expr.bit_xor(b(q, 1), b(q, 0)))
case("A3", "cond-before-measure", 2, 2, A3l, A3r, kind="trade", discard_q=(1,),
     note="conditional X before a FINAL measurement -> flip the result classically (Pauli frame)")


def _a4(corrections):
    qc = QuantumCircuit(3, 2)
    if corrections:
        with qc.if_test((qc.clbits[1], 1)):
            qc.x(2)
        with qc.if_test((qc.clbits[0], 1)):
            qc.z(2)
        qc.measure(2, 0)          # overwrite bit 0 after its last use
    else:
        qc.measure(2, 0)
        qc.store(qc.clbits[0], expr.bit_xor(qc.clbits[0], qc.clbits[1]))
    return qc
CASES.append(("A4", "cond-before-measure", 3, 2, _a4(True), _a4(False), "rule", (), "trade",
              "teleportation tail: X and Z corrections then FINAL measure -> drop Z, XOR the X into the result", (2,)))

# ---------------- B. conditional gate right before a reset ----------------
def B1l(q):
    with q.if_test((b(q, 0), 1)):
        q.x(1)
    q.reset(1)
case("B1", "cond-before-reset", 2, 1, B1l, lambda q: q.reset(1),
     note="conditional X right before a reset of that qubit")


def B2l(q):
    with q.if_test((b(q, 0), 1)):
        q.h(1)
        q.s(1)
    q.reset(1)
case("B2", "cond-before-reset", 2, 1, B2l, lambda q: q.reset(1),
     note="any conditional 1-qubit block right before a reset")

# ---------------- C. dead conditional at the end of the program ----------------
def C1l(q):
    q.h(0)
    q.measure(0, 0)
    with q.if_test((b(q, 0), 1)):
        q.x(0)
def C1r(q):
    q.h(0)
    q.measure(0, 0)
case("C1", "dead-code", 1, 1, C1l, C1r, mode="program",
     note="conditional reset idiom (measure; if c: X) on a qubit never used again")

# ---------------- D. nested and complementary conditions ----------------
def D1l(q):
    with q.if_test((b(q, 0), 1)):
        with q.if_test((b(q, 0), 1)):
            q.x(1)
def D1r(q):
    with q.if_test((b(q, 0), 1)):
        q.x(1)
case("D1", "conditions", 2, 1, D1l, D1r, note="nested if on the same bit")


def D2l(q):
    with q.if_test((b(q, 0), 1)) as e:
        q.x(1)
    with e:
        with q.if_test((b(q, 0), 1)):
            q.z(1)
def D2r(q):
    with q.if_test((b(q, 0), 1)):
        q.x(1)
case("D2", "conditions", 2, 1, D2l, D2r, note="unreachable inner if inside the else branch")


def D3l(q):
    with q.if_test((b(q, 0), 1)):
        q.x(1)
    with q.if_test((b(q, 0), 0)):
        q.x(1)
case("D3", "conditions", 2, 1, D3l, lambda q: q.x(1),
     note="if c==1: X and if c==0: X -> plain X")


def D4l(q):
    with q.if_test((b(q, 0), 1)):
        q.x(1)
    with q.if_test((b(q, 0), 0)):
        q.z(1)
def D4r(q):
    with q.if_test((b(q, 0), 1)) as e:
        q.x(1)
    with e:
        q.z(1)
case("D4", "conditions", 2, 1, D4l, D4r,
     note="two ifs on complementary conditions -> one if/else (one branch decision)")

# ---------------- E. constant / redundant classical expressions ----------------
def E1l(q):
    with q.if_test(expr.lift(True)):
        q.x(0)
case("E1", "constant-expr", 1, 1, E1l, lambda q: q.x(0), note="if (true) {X} -> X")


def E2l(q):
    with q.if_test(expr.lift(False)):
        q.x(0)
case("E2", "constant-expr", 1, 1, E2l, lambda q: None, note="if (false) {X} -> nothing")


def E3l(q):
    c = b(q, 0)
    with q.if_test(expr.logic_and(c, expr.logic_not(c))):
        q.x(1)
case("E3", "constant-expr", 2, 1, E3l, lambda q: None, note="if (c and not c) -> never")


def E4l(q):
    c = b(q, 0)
    with q.if_test(expr.logic_or(c, expr.logic_not(c))):
        q.x(1)
case("E4", "constant-expr", 2, 1, E4l, lambda q: q.x(1), note="if (c or not c) -> always")


def E5l(q):
    c = b(q, 0)
    with q.if_test(expr.logic_and(c, c)):
        q.x(1)
def E5r(q):
    with q.if_test((b(q, 0), 1)):
        q.x(1)
case("E5", "constant-expr", 2, 1, E5l, E5r, note="if (c and c) -> if (c)")

# ---------------- F. switch ----------------
def F1l(q):
    with q.switch(b(q, 0)) as cs:
        with cs(0):
            q.x(1)
        with cs(1):
            q.x(1)
case("F1", "switch", 2, 1, F1l, lambda q: q.x(1), note="switch whose cases are identical -> plain gate")


def F2l(q):
    with q.switch(b(q, 0)) as cs:
        with cs(1):
            q.x(1)
def F2r(q):
    with q.if_test((b(q, 0), 1)):
        q.x(1)
case("F2", "switch", 2, 1, F2l, F2r, note="single-case switch -> if (IBM hardware runs if, not switch)")


def F3l(q):
    with q.switch(b(q, 0)) as cs:
        with cs(cs.DEFAULT):
            q.x(1)
case("F3", "switch", 2, 1, F3l, lambda q: q.x(1), note="switch with only a default case -> plain gate")

# ---------------- G. loops ----------------
def G1l(q):
    with q.for_loop(range(2)):
        q.x(0)
case("G1", "loops", 1, 0, G1l, lambda q: None, note="for 2 iterations of X -> nothing")


def G2l(q):
    with q.for_loop(range(0)):
        q.x(0)
case("G2", "loops", 1, 0, G2l, lambda q: None, note="for loop with zero iterations")


def G3l(q):
    with q.for_loop(range(1)):
        q.h(0)
case("G3", "loops", 1, 0, G3l, lambda q: q.h(0), note="for loop with one iteration -> body")


def G4l(q):
    with q.for_loop(range(3)):
        q.h(0)
        q.h(0)
case("G4", "loops", 1, 0, G4l, lambda q: None, note="loop whose body cancels to nothing")


def G5l(q):
    q.reset(0)
    q.measure(0, 0)
    with q.while_loop((b(q, 0), 1)):
        q.x(1)
        q.measure(0, 0)
def G5r(q):
    q.reset(0)
    q.measure(0, 0)
case("G5", "loops", 2, 1, G5l, G5r, note="while loop whose condition is false on entry")

# ---------------- H. box ----------------
def H1l(q):
    q.x(0)
    with q.box():
        q.x(0)
    q.x(0)
def H1r(q):
    with q.box():
        q.x(0)
case("H1", "box", 1, 0, H1l, H1r, note="X X around a box containing X (docs: may commute through a box)")


def H2l(q):
    with q.box():
        q.h(0)
        q.h(0)
case("H2", "box", 1, 0, H2l, lambda q: None, kind="win",
     note="box whose contents cancel (box is a compiler scope; removal may be intentional)")

# ---------------- I. classical stores and deterministic measurements ----------------
def I1l(q):
    q.store(b(q, 1), b(q, 0))
    q.store(b(q, 1), b(q, 0))
def I1r(q):
    q.store(b(q, 1), b(q, 0))
case("I1", "classical", 1, 2, I1l, I1r, note="the same store twice")


def I2l(q):
    q.store(b(q, 1), b(q, 0))
    q.measure(0, 1)
case("I2", "classical", 1, 2, I2l, lambda q: q.measure(0, 1), note="dead store (overwritten before read)")


def I3l(q):
    q.reset(0)
    q.measure(0, 0)
def I3r(q):
    q.reset(0)
    q.store(b(q, 0), expr.lift(False))
case("I3", "classical", 1, 1, I3l, I3r, kind="trade",
     note="measuring a just-reset qubit always gives 0 -> store 0 (saves a ~1 us measurement)")


def I4l(q):
    q.measure(0, 0)
    q.measure(0, 1)
def I4r(q):
    q.measure(0, 0)
    q.store(b(q, 1), b(q, 0))
case("I4", "classical", 1, 2, I4l, I4r, kind="trade",
     note="measuring the same qubit twice into two bits -> copy the bit (proposal rule 1)")
