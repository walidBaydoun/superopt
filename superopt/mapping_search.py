"""Joint search over circuit versions and mappings: keep the pair that is fastest on the device.

Qiskit's level 3 maps a circuit by running SABRE from many random layouts and keeping the
result with the fewest SWAPs. The number of SWAPs is not the device's time: SWAPs that run in
parallel, or away from the slowest chain, cost nothing. And the rules can change which mapping
is best, because a version of the circuit that is slower on paper can need fewer SWAPs.
This module searches both choices together, for one seed:

1. Versions. The input circuit and its proved rewrites (the graph matcher and the search mode
   with alternative equal pieces), all equal to the input.
2. Mappings. For every version, `tries` runs of Qiskit's own SabreLayout (one random layout
   each, 20 routing trials), each scored by `routed_time`, the scheduled time of the routed
   circuit with the couplers' own CZ durations.
3. Finish. The `finish` best pairs of version and mapping go through the rest of level 3 with
   the search on the routed circuit (physical_search.py) after routing. So does the input on
   the mapping level 3 picks itself, with and without that search. The fastest result, as
   measured on the finished circuit (`measure`), is the output, so for a given seed the output
   is never slower than level 3 with the same seed.

With `gates` > 0, a dynamic circuit also competes in forms with quantum gates in place of measurement
and feed-forward (feedforward.py): each form is scored on GATE_TRIES mappings, the `gates` best go
through steps 1 to 3 as further inputs, with GATE_FINISH pairs finished for each. The candidates of the search without them are all still
finished, so for a given seed the output is never slower than with gates=0.

With `fast`, three steps that cost compile time and rarely change the result are cut: the search on
level 3's own mapping when that mapping is more than `within` slower than the best one found, Qiskit's
VF2PostLayout on the candidates (it moves a routed circuit to qubits with lower errors, which this
search does not score), and SABRE's separate mapping of every one-qubit conditional (_Closed). Level 3
itself still runs unchanged, so the output is never slower than it.

Proof
-----
Every rewrite of the output, before and after routing, is proved as in the other passes (certify.Checker
and reverify.check_windows); the candidates that lose are not. The mappings come from Qiskit's SabreLayout, unchanged; this module
only chooses between them. The forms with gates in place of feed-forward are exact by the argument
in feedforward.py. The choice uses the circuit and the device's gate times, nothing
about the circuit's input state.
"""
import copy
import time

import numpy as np
from qiskit.circuit import IfElseOp, Instruction
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler import PassManager, PropertySet, generate_preset_pass_manager
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.passes import SabreLayout, VF2Layout, VF2PostLayout

from .feedforward import gate_versions
from .mapper import mappings
from .physical_search import PhysicalSearchPass, check_proof, kingston_couplings
from .rewrite_pass import DynamicRulesPass
from .qiskit_fixes import attach_condition_bits, instruction_bits
from .search_rewrite import DURATION_PS, T_FF, _VIRTUAL, _body_ps, _gate_ps

VERSIONS = ("input", "greedy", "search")
SEARCH = {"beam": 1, "local_beam": 1, "children": 1}      # both searches: one state, one child
GATE_FINISH = 2              # pairs of version and mapping finished for each such form
GATE_TRIES = 10             # mappings that score a form with gates in place of feed-forward
VF2_MORE = 1000             # steps to look for a better layout once one without SWAPs is found, with vf2_calls
SX_PS = DURATION_PS["h"]
QUICK = {"fast": True, "mapper": "own", "screen": 6, "finish": 1, "vf2_calls": 50_000, "last": {"max_passes": 6, "idle": 2}}


def routed_time(dag, pair_ps):
    """Scheduled time (ps) of a routed dag. A cx is its coupler's CZ between two SX on the target,
    a SWAP is three cx (SX layers between the CZs shared), diagonal 1-qubit gates are free, and a
    conditional waits T_FF after its bits, as in the search's schedule (search_rewrite.plan).
    pair_ps is kingston_couplings' cx duration per pair (CZ + 2 SX)."""
    ready = {}
    get = ready.get
    for node in dag.topological_op_nodes():
        op, name, q = node.op, node.op.name, node.qargs
        if name in _VIRTUAL and name != "barrier":
            continue
        if len(q) == 2 and name in ("cx", "cz", "swap"):
            a, b = q
            pair = tuple(sorted((dag.find_bit(a).index, dag.find_bit(b).index)))
            cz = pair_ps[pair] - 2 * SX_PS
            if name == "swap":
                ready[a] = ready[b] = max(get(a, 0), get(b, 0)) + 3 * cz + 4 * SX_PS
            else:
                side = SX_PS if name == "cx" else 0
                end = max(get(a, 0), get(b, 0) + side) + cz
                ready[a], ready[b] = end, end + side
        elif getattr(op, "blocks", None):
            start = max([get(w, 0) for w in q] + [get(c, 0) + T_FF for c in instruction_bits(op, node.cargs)])
            end = start + max((_body_ps(b) for b in op.blocks if b is not None), default=0)
            for w in q:
                ready[w] = end
        else:
            wires = list(q) + list(node.cargs)
            ps = _gate_ps(name, len(q))
            if name == "reset" and q[0] not in ready:
                ps = 0
            end = max((get(w, 0) for w in wires), default=0) + ps
            for w in wires:
                ready[w] = end
    return max(ready.values(), default=0)


class Mapping:
    """One SABRE result: scheduled time, number of SWAPs, the routed dag and what the pass left
    in the property set (layout, final_layout, ...)."""
    __slots__ = ("time", "swaps", "dag", "properties")

    def __init__(self, time, swaps, dag, properties):
        self.time, self.swaps, self.dag, self.properties = time, swaps, dag, properties


class _Closed(Instruction):
    """A conditional on one qubit, closed for SabreLayout: to it, an instruction on that qubit and the
    bits it reads. Such a conditional never needs a SWAP, but SABRE maps every branch by itself, which
    makes it 20 to 25 times slower on a circuit with hundreds of them."""

    def __init__(self, op):
        super().__init__("conditional", op.num_qubits, op.num_clbits, [])
        self.op, self.blocks = op, op.blocks


def _close(dag):
    out = copy.deepcopy(dag)
    for node in out.op_nodes(IfElseOp):
        if len(node.qargs) == 1:
            out.substitute_node(node, _Closed(node.op))
    return out


def _open(dag):
    for node in dag.op_nodes(_Closed):
        dag.substitute_node(node, node.op.op)


class RankMappings(TransformationPass):
    """In place of SabreLayout: `tries` runs of it, one random layout each. The `keep` fastest
    different ones (time or number of SWAPs differs) are left in self.found, fastest first.

    The pass continues with the mapping of `qiskit`, level 3's own SabreLayout (_pass_manager
    sets it), which is left in self.own; with qiskit None, with the fastest. Nothing is found when the circuit fits the
    couplers without a SWAP: Qiskit's VF2Layout finds that first and SabreLayout does not run.
    close: hide conditionals on one qubit from SabreLayout (_Closed), which is much faster but can give
    other mappings than Qiskit's own; used for the forms with gates in place of feed-forward, and
    with `fast`.
    mapper: "own" ranks the mappings of mapper.py instead, where it can (it needs the compiled code, and
    instructions on at most two qubits)."""

    def __init__(self, target, pair_ps, seed, tries, keep, close=False, mapper="qiskit", close_own=False):
        super().__init__()
        self.close, self.mapper, self.seed, self.close_own = close, mapper, seed, close_own
        self.target, self.pair_ps, self.tries, self.keep = target, pair_ps, tries, keep
        self.seeds = [int(x) for x in np.random.default_rng(seed).integers(2**31 - 1, size=tries)]
        self.qiskit, self.own, self.found, self.seconds = None, None, [], 0.0

    def _map(self, sabre, dag, given):
        sabre.property_set = PropertySet(given)
        out = sabre.run(dag)
        return Mapping(routed_time(out, self.pair_ps), out.count_ops(recurse=False).get("swap", 0), out, dict(sabre.property_set))

    def run(self, dag):
        given = dict(self.property_set)
        if self.qiskit is not None:
            own = _close(dag) if self.close_own else dag
            self.own = self._map(self.qiskit, own, given)
            _open(self.own.dag)
        t, best = time.perf_counter(), {}
        routings = mappings(dag, self.target.num_qubits, self.pair_ps, self.seed, self.tries, self.keep) if self.mapper == "own" else None
        if routings:
            self.found = [Mapping(r.time, r.swaps, *_placed(r, given)) for r in routings]
            self.seconds = time.perf_counter() - t
            return _apply(self, self.own or self.found[0])
        if self.close:
            dag = _close(dag)
        for s in self.seeds:
            m = self._map(SabreLayout(self.target, max_iterations=4, seed=s, swap_trials=20, layout_trials=1), dag, given)
            if (m.time, m.swaps) not in best:
                best[m.time, m.swaps] = m
                if len(best) > self.keep:
                    del best[max(best)]
        self.found = [best[k] for k in sorted(best)]
        if self.close:
            for m in self.found:
                _open(m.dag)
        self.seconds = time.perf_counter() - t
        return _apply(self, self.own or self.found[0])


def _placed(routing, given):
    """The routed dag and the property set after it, as SabreLayout would leave them."""
    out, properties = routing.build()
    if given.get("final_layout") is not None:           # a permutation taken out of the circuit before
        properties["final_layout"] = given["final_layout"].compose(properties["final_layout"], out.qubits)
    return out, dict(given, **properties)


class _Keep(TransformationPass):
    """Leaves the routed dag and its layout in `mapping`."""

    def run(self, dag):
        self.mapping = Mapping(None, None, copy.deepcopy(dag), {"layout": self.property_set["layout"]})
        return dag


class UseMapping(TransformationPass):
    """In place of SabreLayout: a mapping found before."""

    def __init__(self, mapping):
        super().__init__()
        self.mapping = mapping

    def run(self, dag):
        return _apply(self, self.mapping)


def _apply(layout_pass, mapping):
    """Copies, because Qiskit's later passes edit the dag and the layouts in place."""
    for k, v in mapping.properties.items():
        layout_pass.property_set[k] = copy.deepcopy(v) if k == "final_layout" else v
    return copy.deepcopy(mapping.dag)


def _drop(stage, kind):
    """A stage of a pass manager without its passes of one kind."""
    out = PassManager()
    for task in stage._tasks:
        for c in (task if isinstance(task, list) else [task]):
            if not isinstance(c, kind) and not any(isinstance(t, kind) for t in getattr(c, "tasks", ())):
                out.append(c)
    return out


def _pass_manager(target, seed, layout_pass=None, after_routing=None, post_layout=True, vf2_calls=None):
    """Qiskit's level 3, with layout_pass in place of SabreLayout and after_routing after routing.
    With a mapping already found, VF2Layout (which looks for a layout without SWAPs, up to 10 s on
    a wide circuit) has failed on this circuit before, so it is left out.
    post_layout=False leaves out VF2PostLayout after routing. vf2_calls: a limit on VF2Layout's steps (its
    own is 30 million, a minute of work on 128 qubits), and no VF2PostLayout at all."""
    pm = generate_preset_pass_manager(3, target=target, seed_transpiler=seed)
    if not post_layout or vf2_calls:
        pm.routing = _drop(pm.routing, VF2PostLayout)
    if vf2_calls:
        pm.optimization = _drop(pm.optimization, VF2PostLayout)
        for task in pm.layout._tasks:
            for c in (task if isinstance(task, list) else [task]):
                for t in (c, *getattr(c, "tasks", ())):
                    if isinstance(t, VF2Layout):
                        t.call_limit = (vf2_calls, VF2_MORE)
    if layout_pass is not None:
        stage, hits = PassManager(), 0
        for task in pm.layout._tasks:
            for c in (task if isinstance(task, list) else [task]):
                tasks = getattr(c, "tasks", ())
                if isinstance(layout_pass, UseMapping) and any(isinstance(t, VF2Layout) for t in tasks):
                    continue
                for t in tasks:
                    if isinstance(t, SabreLayout):
                        hits += 1
                        layout_pass.qiskit = t
                if hits:
                    c.tasks = tuple(layout_pass if isinstance(t, SabreLayout) else t for t in tasks) if tasks else tasks
                stage.append(c)
        if hits != 1:
            raise RuntimeError("expected one SabreLayout in Qiskit's level-3 layout stage")
        pm.layout = stage
    if after_routing is not None:
        pm.post_routing = PassManager([after_routing])
    return pm


def circuit_versions(circuit, table, alternatives=None, names=VERSIONS, check=True, angles=False, proofs=None):
    """[(name, circuit)]: the input and its proved rewrites, without repeats. With a dict `proofs`, nothing is
    proved here: the dict gets {name: what physical_search.check_proof takes}."""
    out = []
    for name in names:
        if name == "input":
            res = circuit
        else:
            opts = {} if name == "greedy" else {
                "matcher": "search",
                "search_options": dict(SEARCH, alternatives=alternatives, alt_strict=True)}
            rules = DynamicRulesPass(table, objective="duration", angles=angles, **({"matcher": "graph"} | opts))
            pm = PassManager([rules])
            res = pm.run(circuit.copy())
            proof = (name, pm.property_set["dynamic_rules_log"], pm.property_set["dynamic_rules_certificate"], pm.property_set["dynamic_rules_circuits"])
            if proofs is not None:
                proofs[name] = proof
            elif check:
                check_proof(*proof)
        if not any(res == c for _, c in out):
            out.append((name, res))
    return out


def _up_to_layout(target, seed, rank, circuit, vf2_calls=None):
    """Level 3's stages up to the layout, with rank in place of SabreLayout."""
    pm = _pass_manager(target, seed, rank, vf2_calls=vf2_calls)
    rank.qiskit = None
    return PassManager([pm.init.to_flow_controller(), pm.layout.to_flow_controller()]).run(circuit)


def gate_forms(circuit, target, seed, pair_ps, keep):
    """The `keep` forms of feedforward.gate_versions that map to the shortest scheduled time."""
    scored = []
    for i, (name, form) in enumerate(gate_versions(circuit, target.num_qubits)):
        rank = RankMappings(target, pair_ps, seed, GATE_TRIES, 1, close=True)
        placed = _up_to_layout(target, seed, rank, form)
        ps = rank.found[0].time if rank.found else routed_time(circuit_to_dag(placed), pair_ps)
        scored.append((ps, i, name, form))
    return [(name, form) for _, _, name, form in sorted(scored, key=lambda s: s[:2])[:keep]]


def search_mappings(circuit, target, seed, table, alternatives=None, measure=None, versions=VERSIONS,
                    tries=100, finish=3, within=1.05, physical=True, prepend_resets="ancillas", check=True,
                    gates=0, fast=False, angles=False, mapper="qiskit", screen=0,
                    vf2_calls=None, last=None, quick=False):
    """The joint search (module docstring) for one seed.

    measure(mapped circuit) -> (circuit, time) gives the finished circuit's device time and may
    clean it up first (benchmarks/hardware._own_passes); by default Qiskit's estimate_duration.
    A shortlisted pair whose scheduled time is over `within` times the shortest is not finished.
    physical=False leaves out the search on the routed circuit (to measure what it adds).
    gates: how many forms with gates in place of feed-forward to try as well (module docstring).
    angles: use rules for rotations by any angle (angles.py), before and after routing.
    fast: cut compile time (module docstring); the mapping, and so the result, can differ a little.
    mapper: "own" takes the mappings to rank from mapper.py instead of SabreLayout, which is much faster and
    gives other mappings. Level 3 itself still runs with Qiskit's, so the output is never slower than it.
    screen: this many pairs are compared by the modeled end of the circuit after one pass of the search after
    routing (PhysicalSearchPass.estimate), together with the versions that fit without a SWAP and level 3's
    own mapping, and the `finish` best of them are finished (0: no such comparison).
    vf2_calls: a limit on Qiskit's search for a layout without SWAPs, and no search for qubits with lower
    errors (_pass_manager), also in the level-3 run the search compares with. The output is then never
    slower than that shortened level 3, which can differ from the full one.
    last: options for the search after routing (search_rewrite.SearchRewriter's), such as fewer passes.
    quick: the settings in QUICK, for the shortest compile time.
    check: prove the output: the rewrites of its version and those after routing (module docstring).
    Returns (circuit, time, report); report lists every finished candidate."""
    if quick:
        return search_mappings(circuit, target, seed, table, alternatives, measure, versions, tries, within=within, physical=physical,
                               prepend_resets=prepend_resets, check=check, gates=gates, angles=angles, **QUICK)
    circuit = attach_condition_bits(circuit)         # a _Closed conditional shows SabreLayout only the bits that it lists
    if measure is None:
        measure = lambda c: (c, c.estimate_duration(target))      # noqa: E731
    pairs, pair_ps = kingston_couplings(target)
    options = dict(SEARCH, alternatives=alternatives, alt_strict=False, **(last or {}))
    results, proofs, used = [], [{} for _ in range(gates + 1)], []        # used: the proofs behind each result

    def run(name, version, label, mapping=None, layout_pass=None, rules=physical, group=0, keep=None):
        after = PhysicalSearchPass(table, pairs, pair_ps, options, prepend_resets, False, angles) if rules else keep
        if mapping is not None:
            layout_pass = UseMapping(mapping)
        t = time.perf_counter()
        mapped, end = measure(_pass_manager(target, seed, layout_pass, after, mapping is None or not fast, vf2_calls).run(version))
        results.append((end, len(results), mapped, {
            "version": name, "mapping": label, "rules_after_routing": rules, "time": end,
            "routed_ps": getattr(mapping, "time", None), "seconds": time.perf_counter() - t}))
        used.append([p for p in (proofs[group].get(name.split(", ")[-1]), after and getattr(after, "proof", None)) if p])

    def estimate(mapping):
        search = PhysicalSearchPass(table, pairs, pair_ps, options, prepend_resets, False, angles)
        search.property_set["layout"] = mapping.properties["layout"]
        return search.estimate(dag_to_circuit(mapping.dag))

    t0 = time.perf_counter()
    candidates = [(name, version, 0) for name, version in circuit_versions(circuit, table, alternatives, versions, check, angles, proofs[0])]
    t1 = time.perf_counter()
    forms = gate_forms(circuit, target, seed, pair_ps, gates) if gates else []
    t2 = time.perf_counter()
    for g, (form, c) in enumerate(forms, 1):
        candidates += [(f"{form}, {name}", version, g) for name, version in circuit_versions(c, table, alternatives, versions, check, angles, proofs[g])]
    t3 = time.perf_counter()
    ranked, ranking_s = [[] for _ in range(len(forms) + 1)], 0.0      # one list for the input, one for every form
    screen = screen if physical else 0
    screened = [[] for _ in ranked]                  # with screen: (modeled end, arguments of run)
    for i, (name, version, group) in enumerate(candidates):
        rank = RankMappings(target, pair_ps, seed, tries, max(finish, screen), close=fast or bool(group), mapper=mapper, close_own=bool(vf2_calls))
        if name == "input":
            keep = _Keep() if screen else None
            run(name, version, "qiskit", layout_pass=rank, rules=False, keep=keep)     # level 3 itself
            results[0][3]["seconds"] -= rank.seconds
            if physical and not (fast and rank.found and rank.own.time > within * rank.found[0].time):
                if screen:
                    screened[0].append((estimate(keep.mapping), (name, version, "qiskit", rank.own)))
                else:
                    run(name, version, "qiskit", rank.own)
        else:
            placed = _up_to_layout(target, seed, rank, version, vf2_calls)
            if not rank.found and screen:            # fits the couplers: one mapping, nothing to rank
                fits = Mapping(None, 0, circuit_to_dag(placed), {"layout": placed.layout.initial_layout})
                screened[group].append((estimate(fits), (name, version, "no swaps")))
            elif not rank.found:
                run(name, version, "no swaps", group=group)
        ranking_s += rank.seconds
        ranked[group].extend((m.time, i, k, name, version, m) for k, m in enumerate(rank.found))
    for g, pool in enumerate(ranked):
        pool.sort(key=lambda r: r[:3])
        wanted = screen or (finish if g == 0 else GATE_FINISH)
        chosen = [(name, version, f"rank {k}", m) for t, _, k, name, version, m in pool[:wanted] if t <= within * pool[0][0]]
        if screen:
            screened[g] += [(estimate(c[3]), c) for c in chosen]
            chosen = [c for _, c in sorted(screened[g], key=lambda s: s[0])[:finish]]
        for c in chosen:
            run(*c, group=g)
    end, number, best, _ = min(results, key=lambda r: r[:2])
    t4 = time.perf_counter()
    if check:                                        # the output's proofs; the other candidates are dropped
        for proof in used[number]:
            check_proof(*proof)
    report = {"candidates": [r[3] for r in results], "versions": [n for n, _, _ in candidates],
              "versions_s": t1 - t0 + t3 - t2, "forms_s": t2 - t1, "ranking_s": ranking_s, "proof_s": time.perf_counter() - t4, "seconds": time.perf_counter() - t0}
    return best, end, report
