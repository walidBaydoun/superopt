"""Candidate dynamic-circuit rewrites. Each entry: (id, category, n, m, lhs, rhs, mode, discard, note).

mode "rule": must hold on every classical-quantum input (can be pasted anywhere).
mode "program": whole-circuit semantics (start |0..0>, bits 0, only the classical
output distribution matters), i.e. the setting of your benchmark circuits.
"""
from qiskit import QuantumCircuit


def C(n, m, *steps):
    qc = QuantumCircuit(n, m)
    for s in steps:
        s(qc)
    return qc


def H(q): return lambda c: c.h(q)
def X(q): return lambda c: c.x(q)
def Z(q): return lambda c: c.z(q)
def S(q): return lambda c: c.s(q)
def CX(a, b): return lambda c: c.cx(a, b)
def CZ(a, b): return lambda c: c.cz(a, b)
def M(q, b): return lambda c: c.measure(q, b)
def R(q): return lambda c: c.reset(q)


def IF(bit, *body, orelse=None):
    def f(c):
        if orelse is None:
            with c.if_test((c.clbits[bit], 1)):
                for s in body:
                    s(c)
        else:
            with c.if_test((c.clbits[bit], 1)) as else_:
                for s in body:
                    s(c)
            with else_:
                for s in orelse:
                    s(c)
    return f


RULES = [
    # ---------- controls: things Qiskit is expected to handle ----------
    ("K1", "control", 1, 1, C(1, 1, Z(0), M(0, 0)), C(1, 1, M(0, 0)), "rule", (),
     "diagonal gate right before a measurement"),
    ("K2", "control", 2, 2, C(2, 2, CZ(0, 1), M(0, 0), M(1, 1)), C(2, 2, M(0, 0), M(1, 1)), "rule", (),
     "CZ whose both qubits are measured next"),
    ("K3", "control", 2, 1, C(2, 1, H(1), M(0, 0), H(1)), C(2, 1, M(0, 0)), "rule", (),
     "H H cancel across a measurement on another qubit"),
    ("K4", "control", 3, 1, C(3, 1, H(2), IF(0, X(1)), H(2)), C(3, 1, IF(0, X(1))), "rule", (),
     "H H cancel across an if-block on other qubits"),
    ("K5", "control", 2, 1, C(2, 1, IF(0, H(1), H(1))), C(2, 1), "rule", (),
     "H H cancel inside an if-block (block becomes empty)"),

    # ---------- measurement ----------
    ("M1", "measure", 1, 1, C(1, 1, M(0, 0), M(0, 0)), C(1, 1, M(0, 0)), "rule", (),
     "measuring the same qubit into the same bit twice"),
    ("M2", "measure", 1, 1, C(1, 1, M(0, 0), Z(0)), C(1, 1, M(0, 0)), "rule", (),
     "Z right after a measurement of that qubit"),
    ("M3", "measure", 1, 1, C(1, 1, M(0, 0), S(0)), C(1, 1, M(0, 0)), "rule", (),
     "S right after a measurement of that qubit"),
    ("M4", "measure", 2, 1, C(2, 1, M(0, 0), CZ(0, 1)), C(2, 1, M(0, 0), IF(0, Z(1))), "rule", (),
     "CZ after measuring its control = classically controlled Z (trade: 2q gate -> conditional)"),
    ("M5", "measure", 2, 1, C(2, 1, M(0, 0), CX(0, 1)), C(2, 1, M(0, 0), IF(0, X(1))), "rule", (),
     "CX after measuring its control = classically controlled X (trade: 2q gate -> conditional)"),

    # ---------- reset ----------
    ("R1", "reset", 1, 0, C(1, 0, R(0), R(0)), C(1, 0, R(0)), "rule", (),
     "two resets in a row"),
    ("R2", "reset", 1, 0, C(1, 0, H(0), R(0)), C(1, 0, R(0)), "rule", (),
     "any 1-qubit gate right before a reset"),
    ("R3", "reset", 1, 1, C(1, 1, M(0, 0), R(0)), C(1, 1, R(0)), "rule", (0,),
     "measure then reset, result never read"),
    ("R4", "reset", 2, 0, C(2, 0, R(0), CX(0, 1)), C(2, 0, R(0)), "rule", (),
     "CX controlled by a freshly reset qubit does nothing"),
    ("R5", "reset", 2, 0, C(2, 0, R(0), CZ(0, 1)), C(2, 0, R(0)), "rule", (),
     "CZ on a freshly reset qubit does nothing"),
    ("R6", "reset", 1, 0, C(1, 0, R(0), Z(0)), C(1, 0, R(0)), "rule", (),
     "Z on a freshly reset qubit does nothing"),
    ("R7", "reset", 1, 1, C(1, 1, M(0, 0), IF(0, X(0))), C(1, 1, R(0)), "rule", (0,),
     "measure + conditional X = reset (proposal rule 3; trade)"),

    # ---------- conditionals ----------
    ("C1", "conditional", 2, 1, C(2, 1, IF(0, X(1)), IF(0, X(1))), C(2, 1), "rule", (),
     "same conditional X twice cancels"),
    ("C2", "conditional", 2, 1, C(2, 1, IF(0, X(1)), IF(0, Z(1))), C(2, 1, IF(0, X(1), Z(1))), "rule", (),
     "two if-blocks on the same bit merge into one"),
    ("C3", "conditional", 2, 1, C(2, 1, IF(0, X(1), orelse=[X(1)])), C(2, 1, X(1)), "rule", (),
     "same gate in both branches = unconditional gate"),
    ("C4", "conditional", 3, 1, C(3, 1, IF(0, X(1), Z(2), orelse=[X(1)])), C(3, 1, X(1), IF(0, Z(2))), "rule", (),
     "hoist a gate common to both branches out of the if"),
    ("C5", "conditional", 2, 1, C(2, 1, X(1), IF(0, X(1)), X(1)), C(2, 1, IF(0, X(1))), "rule", (),
     "X X cancel around a conditional X on the same qubit (they commute)"),
    ("C6", "conditional", 1, 1, C(1, 1, M(0, 0), IF(0, Z(0))), C(1, 1, M(0, 0)), "rule", (),
     "Z on a qubit conditioned on its own measurement result does nothing"),
    ("C7", "conditional", 2, 1, C(2, 1, R(0), M(0, 0), IF(0, X(1))), C(2, 1, R(0), M(0, 0)), "rule", (),
     "condition is always false (bit just measured from a reset qubit)"),
    ("C8", "conditional", 3, 1, C(3, 1, IF(0, X(1)), IF(0, X(2))), C(3, 1, IF(0, X(1), X(2))), "rule", (),
     "two if-blocks on the same bit, different targets, merge"),
    ("C9", "conditional", 2, 1, C(2, 1, M(0, 0), IF(0, X(1))), C(2, 1, CX(0, 1), M(0, 0)), "rule", (),
     "deferred measurement: conditional X -> CX (proposal rule 2; trade)"),

    # ---------- whole-program (benchmark setting) ----------
    ("P1", "program", 2, 2, C(2, 2, IF(0, X(1)), H(1), M(1, 1)), C(2, 2, H(1), M(1, 1)), "program", (),
     "if on a bit that was never written (bits start at 0)"),
    ("P2", "program", 1, 1, C(1, 1, H(0), M(0, 0), R(0)), C(1, 1, H(0), M(0, 0)), "program", (),
     "final reset (Qiskit has RemoveFinalReset, not in level 3)"),
    ("P3", "program", 1, 1, C(1, 1, H(0), M(0, 0), H(0)), C(1, 1, H(0), M(0, 0)), "program", (),
     "gate after the last measurement of a qubit"),
    ("P4", "program", 1, 1, C(1, 1, R(0), H(0), M(0, 0)), C(1, 1, H(0), M(0, 0)), "program", (),
     "reset at the very start (Qiskit has RemoveResetInZeroState, not in level 3)"),
    ("P5", "program", 2, 2, C(2, 2, CX(0, 1), M(1, 1)), C(2, 2, M(1, 1)), "program", (),
     "CX whose control is still |0> at the start"),
]

# Rules the checker must REJECT (sanity: proves the checker can say no).
NEGATIVES = [
    ("N1", 2, 0, C(2, 0, CX(1, 0), R(0)), C(2, 0, R(0)), "rule", ()),
    ("N2", 1, 1, C(1, 1, M(0, 0), IF(0, X(0))), C(1, 1, R(0)), "rule", ()),   # c not discarded
    ("N3", 1, 1, C(1, 1, M(0, 0), X(0)), C(1, 1, M(0, 0)), "rule", ()),
    ("N4", 2, 1, C(2, 1, M(0, 0), IF(0, X(1))), C(2, 1, CX(1, 0), M(0, 0)), "rule", ()),
    ("N5", 2, 1, C(2, 1, IF(0, X(1)), M(1, 0), IF(0, X(1))), C(2, 1, M(1, 0)), "rule", ()),  # bit rewritten in between
]
