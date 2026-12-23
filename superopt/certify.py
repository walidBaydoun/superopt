"""Certified rewriting: replay a rewrite record and prove the output equals the input.

Exact equivalence of two large Clifford+T circuits has no efficient general algorithm
(it is NQP-complete, Tanaka 2010). But a rule-based optimizer can emit a proof of its
own run: the sequence of rewrites it made. This module checks such a record
independently of the matcher that wrote it (window or dependency graph), in time
linear in the circuit size per rewrite, at any width.

Record
------
The circuit is a list of instructions: an op tuple ("h", q), ("measure", q, c), ...,
or an opaque token ("@opaque", k) whose wires are given in a side table (opaque
instructions are taken to read and write every bit they touch). Each rewrite is

    {"S": [i, ...], "D": [j, ...], "rhs": [op, ...], "discard": c or None}

meaning: in the current list L, the instructions at positions S (the window, in order)
are replaced by rhs; the instructions at positions D (all between min S and max S)
are moved after it. The new list is A + rhs + B with A = the positions below max S
that are in neither S nor D, B = D followed by everything after max S.

A rewrite with rotations by any angle (angles.py) also has "rule": the right side with angles
over the positions of S. The listing gives each rotation's angle as a sum of the input's angles.

What the checker proves for every rewrite
-----------------------------------------
1. A + S + D is a reordering of L[0 .. max S] that only exchanges commuting
   instructions: on every qubit the order is unchanged; on every bit the order of the
   writes is unchanged and every read stays between the same two writes.
2. rhs acts only on wires of the window.
3. window == rhs exactly, as channels on their own wires (kraus.equivalent, an
   implementation independent of the rule tables, the enumerator and space.py); with
   a discarded bit c, equal after c is discarded, and the first instruction of B that
   touches c is a measurement into c (c is overwritten before it is read). With rotations: rhs is
   the rule with the window's angles put in, and window == rule for every value of the angles
   (angles.equivalent, which asks the same prover at finitely many angles).
4. Applying the record to the input gives exactly the output.
By locality, 1-3 make every step an exact identity of the whole circuit, so the output
is equivalent to the input. Bodies of opaque if_else blocks that the pass rewrote carry
their own nested record and are checked recursively.
"""
from .kraus import equivalent as kraus_equivalent, relabel
from .angles import equivalent as angles_equivalent, instantiate, symbolic
from .circuit import ALL_ARGS, ANGLE_ARGS


def op_wires(instr, opaque):
    """(qubits, reads, writes) of an instruction."""
    if instr[0] == "@opaque":
        o = opaque[instr[1]]
        bits = frozenset(o["clbits"])
        return frozenset(o["qubits"]), bits, bits
    name = instr[0]
    if name == "measure":
        return frozenset((instr[1],)), frozenset(), frozenset((instr[2],))
    if name in ("if_x", "if_z", "if_rz"):
        return frozenset((instr[2],)), frozenset((instr[1],)), frozenset()
    if name == "copy":
        return frozenset(), frozenset((instr[1],)), frozenset((instr[2],))
    if name == "rz":
        return frozenset((instr[1],)), frozenset(), frozenset()
    return frozenset(instr[1:]), frozenset(), frozenset()


def _signature(seq, wires):
    """Per wire: qubit -> order of instructions; bit -> writes in order, and each read's epoch."""
    sig = {}
    epoch = {}
    for x, (qs, rd, wr) in zip(seq, wires):
        for q in qs:
            sig.setdefault(("q", q), []).append(x)
        for c in wr:
            sig.setdefault(("w", c), []).append(x)
            epoch[c] = epoch.get(c, 0) + 1
        for c in rd - wr:
            sig.setdefault(("r", c), set()).add((x, epoch.get(c, 0)))
    return sig


def _op(x):
    """An instruction of a record as a tuple, also after a round trip through JSON."""
    return (*x[:-1], tuple((s, float(k)) for s, k in x[-1])) if x[0] in ANGLE_ARGS else tuple(x)


class CertificateError(AssertionError):
    pass


class Checker:
    def __init__(self, prove=kraus_equivalent):
        self.prove = prove
        self.proved = {}                 # local (window, rhs, discard) -> verdict
        self.steps = 0

    def _local(self, window, rhs, discard):
        qmap, cmap = {}, {}
        for op in list(window) + list(rhs):
            for kind, x in zip(ALL_ARGS[op[0]], op[1:]):
                (qmap if kind == "q" else cmap).setdefault(x, len(qmap if kind == "q" else cmap))
        return (relabel(window, qmap, cmap), relabel(rhs, qmap, cmap),
                None if discard is None else cmap.get(discard))

    def check(self, cert):
        """Check one certificate {"initial", "records", "final", "opaque"}; raises on failure."""
        opaque = {int(k): v for k, v in cert["opaque"].items()}
        for o in opaque.values():
            for block in o.get("blocks") or []:
                if block is not None:
                    self.check(block)
        L = [_op(x) for x in cert["initial"]]
        for n, rec in enumerate(cert["records"]):
            L = self._step(L, rec, opaque, n)
        if L != [_op(x) for x in cert["final"]]:
            raise CertificateError("replaying the record does not give the output")
        return True

    def _step(self, L, rec, opaque, n):
        S, D = sorted(rec["S"]), sorted(rec["D"])
        rhs = [_op(op) for op in rec["rhs"]]
        c = rec["discard"]
        if not S or len(set(S)) != len(S) or set(S) & set(D) or S[-1] >= len(L):
            raise CertificateError(f"record {n}: bad positions")
        lo, hi = S[0], S[-1]
        if any(not lo < j < hi for j in D):
            raise CertificateError(f"record {n}: moved instruction outside the window's span")
        window = [L[i] for i in S]
        if any(x[0] == "@opaque" for x in window):
            raise CertificateError(f"record {n}: opaque instruction in a window")
        Sset, Dset = set(S), set(D)
        A = [i for i in range(lo, hi) if i not in Sset and i not in Dset]
        # 1. the reordering of the span exchanges only commuting instructions
        before = list(range(lo, hi + 1))
        after = A + S + D
        w = {i: op_wires(L[i], opaque) for i in before}
        if _signature(before, [w[i] for i in before]) != _signature(after, [w[i] for i in after]):
            raise CertificateError(f"record {n}: reordering exchanges dependent instructions")
        # 2. rhs acts only on the window's wires
        wq, wc = set(), set()
        for op in window:
            q, r, wr = op_wires(op, opaque)
            wq |= q
            wc |= r | wr
        for op in rhs:
            q, r, wr = op_wires(op, opaque)
            if not q <= wq or not (r | wr) <= wc:
                raise CertificateError(f"record {n}: right side uses a wire outside the window")
        # 3. exact equivalence of window and rhs (and liveness for a discarded bit)
        B = D + list(range(hi + 1, len(L)))
        if c is not None:
            if c not in wc:
                raise CertificateError(f"record {n}: discarded bit not in the window")
            first = None
            for j in B:
                _, r, wr = op_wires(L[j], opaque)
                if c in r or c in wr:
                    first = L[j]
                    break
            if first is None or first[0] != "measure" or first[2] != c:
                raise CertificateError(f"record {n}: discarded bit c{c} is read (or kept) after the window")
        if rec.get("rule") is not None:
            # a rule with angles: rhs is the rule with the window's angles put in, and the rule holds
            # for every value of them
            rule = [_op(op) for op in rec["rule"]]
            if instantiate(window, rule) != rhs:
                raise CertificateError(f"record {n}: the right side is not the rule's")
            key, prove = self._local(symbolic([op[:-1] if op[0] in ANGLE_ARGS else op for op in window]), rule, c), angles_equivalent
        else:
            if any(op[0] in ANGLE_ARGS for op in window + rhs):
                raise CertificateError(f"record {n}: rotations without a rule")
            key, prove = self._local(window, rhs, c), self.prove
        if key not in self.proved:
            self.proved[key] = bool(prove(*key))
        if not self.proved[key]:
            raise CertificateError(f"record {n}: window {window} is not equivalent to {rhs}")
        self.steps += 1
        return L[:lo] + [L[i] for i in A] + rhs + [L[j] for j in B]


def check_certificate(cert, checker=None):
    """True if the certificate proves output == input; raises CertificateError otherwise."""
    return (checker or Checker()).check(cert)
