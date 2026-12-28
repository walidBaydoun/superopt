"""Search on the routed circuit: exact rewrites after layout and routing, on Kingston's couplers.

The search mode (search_rewrite.py) optimizes the schedule of the logical circuit, which
has no routing; on the device its outputs can be longer, because a rewrite that shortens
the logical schedule can need couplings the heavy-hex lattice does not have, and routing
depends on the order of the gates too (experiments/v2/README.md, Section 12). This pass
runs the same search where the device's time is decided: inside Qiskit's level-3
pipeline, after layout and routing and before translation into Kingston's gates.

What changes against the logical search
---------------------------------------
* Qubits are physical qubits. A rewrite may put a CX only on a pair of qubits that a
  coupler joins (`couplings`), so the output needs no routing and Qiskit's later stages
  (translation, optimization) keep every two-qubit gate where the search put it.
* SWAPs inserted by routing are three CX each, so rules can act on them like on any other
  CX (a SWAP next to a CX, a SWAP into a qubit in |0>, a measurement next to a SWAP).
* Optionally (`prepend_resets`), qubits get an explicit reset at the start: "ancillas" gives
  one to each physical qubit that holds no qubit of the input circuit (the qubits Qiskit adds
  as ancillas, which routing moves states through), True to every qubit. The device starts
  every qubit in |0>, so this does not change what the circuit does on the device; it lets
  rules see that a qubit is in |0> where it is (a SWAP with a qubit in |0> needs 2 CX, not 3).
  With "ancillas" the output equals the input for every state of the input circuit's own
  qubits; with True only for the all-|0> start, which lets rules simplify the program on its
  known input (close to known-value propagation). The schedule charges nothing for a reset of
  an untouched qubit, and the ones still first on their qubit after the search are removed
  again (Qiskit's RemoveResetInZeroState, which the baseline runs too).
* The schedule uses each coupler's own CZ duration (`pair_ps`), not the median.

Proof
-----
The same as every rule pass: every rewrite is a record that certify.Checker replays and
proves exactly, and every window is re-proved (reverify.check_windows); `check=True` does
both inside the pass and raises if anything fails. The proof is of the circuit with the
explicit resets, that is, for every input state on which the device runs it (every qubit
starts in |0>). What Qiskit does before and after the pass (layout, routing, translation,
1-qubit merging) is the same code the baseline runs.
"""
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler import PassManager
from qiskit.transpiler.basepasses import TransformationPass

from .parity import check as check_parity, rewrite
from .rewrite_pass import DynamicRulesPass


def kingston_couplings(target):
    """Coupled pairs of a Target (from its cz entries), and the cx duration (ps) of each pair:
    the coupler's CZ plus 2 SX (the logical cx of ecc_dual.D, with this pair's CZ)."""
    import numpy as np
    sx = float(np.median([p.duration for p in target["sx"].values() if p is not None and p.duration]))
    pairs, ps = set(), {}
    for qargs, p in target["cz"].items():
        a, b = qargs
        pairs.add((min(a, b), max(a, b)))
        ps[(min(a, b), max(a, b))] = round((p.duration + 2 * sx) * 1e12)
    return sorted(pairs), ps


def _expand_swaps(circuit, reset_qubits):
    """The circuit with every swap as three cx and a reset first on each qubit of reset_qubits
    that the circuit uses."""
    out = circuit.copy_empty_like()
    used = {circuit.find_bit(q).index for inst in circuit.data for q in inst.qubits}
    for q in sorted(used & set(reset_qubits)):
        out.reset(q)
    for inst in circuit.data:
        if inst.operation.name == "swap" and not inst.clbits:
            a, b = inst.qubits
            out.cx(a, b)
            out.cx(b, a)
            out.cx(a, b)
        else:
            out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def drop_initial_resets(circuit):
    """Remove a reset that is the first operation on its qubit (the qubit is in |0> there)."""
    out = circuit.copy_empty_like()
    touched = set()
    for inst in circuit.data:
        qs = [circuit.find_bit(q).index for q in inst.qubits]
        if inst.operation.name == "reset" and qs[0] not in touched:
            continue
        touched.update(qs)
        out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def check_proof(name, log, certificate, circuits=None):
    """Prove a rule pass's rewrites (module docstring); raises if anything fails. circuits: the pass's input and output and the angles' values (property
    "dynamic_rules_circuits"), to prove that the record is about them."""
    from .certify import Checker, check_circuits
    from .reverify import check_windows
    if not check_windows(log or []):
        raise AssertionError(name + ": a rewrite window failed exact re-verification")
    Checker().check(certificate)
    if circuits is not None:
        check_circuits(certificate, *circuits)


def gate_pairs(circuit, index=None):
    """The qubit pairs of the two-qubit gates, those inside conditional blocks included. A block itself is no gate:
    it may hold one-qubit gates on qubits that are not neighbours."""
    index = index or {q: i for i, q in enumerate(circuit.qubits)}
    for inst in circuit.data:
        blocks = getattr(inst.operation, "blocks", None)
        if blocks:
            for block in blocks:
                yield from gate_pairs(block, {inner: index[outer] for inner, outer in zip(block.qubits, inst.qubits)})
        elif len(inst.qubits) == 2 and inst.operation.name != "barrier":
            yield frozenset(index[q] for q in inst.qubits)


class PhysicalSearchPass(TransformationPass):
    """The search mode on a routed circuit (module docstring). Put it in a level-3 staged pass
    manager at post_routing (`with_physical_search`)."""

    def __init__(self, table, couplings, pair_ps=None, search_options=None, prepend_resets=True, check=True,
                 angles=False, parity=False):
        super().__init__()
        self.table = table
        self.couplings = list(couplings)
        self.pair_ps = pair_ps
        self.search_options = dict(search_options or {})
        self.prepend_resets = prepend_resets
        self.check = check
        self.angles = angles                   # rules for rotations by any angle (angles.py)
        self.parity = parity                   # first rebuild groups of CNOTs over the couplers (parity.py), SWAPs included
        self.stats = {}
        self.proof = None                      # what check_proof takes, after run
        self.proofs = []                       # all of them, as (function, arguments)

    def _reset_qubits(self, n):
        """Physical qubits that get an explicit reset first: every qubit (True), none (False), or
        "ancillas": the qubits the layout gives no qubit of the input circuit (Qiskit's ancillas,
        which start in |0> on the device). With "ancillas" the proof holds for every state of the
        input circuit's own qubits."""
        if self.prepend_resets is True:
            return range(n)
        if not self.prepend_resets:
            return ()
        if self.prepend_resets != "ancillas":
            raise ValueError(self.prepend_resets)
        layout = self.property_set["layout"]
        if layout is None:
            return ()
        anc = set()
        for p, v in layout.get_physical_bits().items():
            regs = [r for r in layout.get_registers() if v in r]
            if any(r.name == "ancilla" for r in regs):
                anc.add(p)
        return anc

    def _pass(self):
        opts = dict(self.search_options, keep_couplings=self.couplings, pair_ps=self.pair_ps)
        return DynamicRulesPass(self.table, matcher="search", objective="duration", search_options=opts,
                                angles=self.angles)

    def estimate(self, circuit):
        """The modeled end (ps) of a routed circuit after the first pass of the search, without rewriting it."""
        used = {circuit.find_bit(q).index for inst in circuit.data for q in inst.qubits}
        return self._pass().first_end(circuit, [("reset", q) for q in sorted(used & set(self._reset_qubits(circuit.num_qubits)))])

    def run(self, dag):
        circuit, self.proofs, self.rewritten = dag_to_circuit(dag), [], False
        if self.parity:
            fewer = rewrite(circuit, self.couplings, widths=(4, 5), work=3e5, patience=3)
            if fewer:
                circuit, self.rewritten = fewer[0], True
                self.proofs.append((check_parity, fewer[1]))
        work = _expand_swaps(circuit, self._reset_qubits(circuit.num_qubits))
        rp = self._pass()
        pm = PassManager([rp])
        res = pm.run(work)
        log = pm.property_set["dynamic_rules_log"] or []
        cert = pm.property_set["dynamic_rules_certificate"]
        self.proof = ("physical search", log, cert, pm.property_set["dynamic_rules_circuits"])
        self.proofs.append((check_proof, self.proof))
        if self.check:
            for prove, proof in self.proofs:
                prove(*proof)
        pairs = {frozenset(p) for p in self.couplings}
        if not pairs.issuperset(gate_pairs(res)):
            raise AssertionError("physical search: a two-qubit gate off the couplers")
        self.stats = dict(getattr(rp.rewriter, "stats", {}), rewrites=len(log))
        self.property_set["physical_search_stats"] = self.stats
        self.property_set["physical_search_certificate"] = cert
        self.property_set["physical_search_log"] = log
        if self.prepend_resets:
            res = drop_initial_resets(res)
        return circuit_to_dag(res)


def with_physical_search(target, seed, table, search_options=None, prepend_resets=True, check=True, angles=False):
    """Qiskit's level-3 pass manager for target with PhysicalSearchPass after routing."""
    from qiskit.transpiler import generate_preset_pass_manager
    pm = generate_preset_pass_manager(3, target=target, seed_transpiler=seed)
    pairs, ps = kingston_couplings(target)
    sp = PhysicalSearchPass(table, pairs, ps, search_options, prepend_resets, check, angles)
    pm.post_routing = PassManager([sp])
    return pm, sp
