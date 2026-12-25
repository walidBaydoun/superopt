"""Joint search with the time router (time_router.py): circuit versions x routings by device time.

The steps are those of mapping_search.search_mappings, with the 100 SabreLayout runs per version
replaced by the time router's search:

1. Versions: the input and its proved rewrites (mapping_search.circuit_versions).
2. Routings: for every version, time_router.search, which returns its fastest routings on the
   device's clock.
3. Finish: the `finish` fastest pairs of version and routing (within `within` of the fastest) go through
   the rest of Qiskit's level 3, with the search after routing (physical_search.py), and the fastest pair
   also without it. Level 3 on the input is a candidate too, so for a given seed the output is never
   slower than level 3 with the same seed.

The router takes conditionals on one qubit only, so a conditional block of one-qubit gates on several qubits is
first written as one conditional per qubit (feedforward.one_qubit_conditionals).

With `gates` > 0, a dynamic circuit also competes in forms with quantum gates in place of measurement and
feed-forward (feedforward.py). Every form is routed with little effort, and the `gates` fastest go through
steps 1 to 3 as further inputs.

Proof: the output's rewrites as in search_mappings; every routing that is finished is proved equal to its version, at any
width, by time_router.Routed.check. A circuit with an instruction the router does not know falls back
to search_mappings.
"""
import time

from qiskit.transpiler import PassManager

from .feedforward import gate_versions, one_qubit_conditionals
from .mapping_search import SEARCH, VERSIONS, UseMapping, _pass_manager, check_proof, circuit_versions, search_mappings
from .physical_search import PhysicalSearchPass, kingston_couplings
from .time_router import Device, Problem, Routed, search

FORM_EFFORT = 0.05                               # effort of the routing that ranks the forms with gates
FORM_WITHIN = 1.3                                # a form routed slower than this times the best form is dropped


def _prepared(circuit, target, seed):
    """The circuit after level 3's own first stage, which runs before the layout."""
    return PassManager([_pass_manager(target, seed).init.to_flow_controller()]).run(circuit)


def search_times(circuit, target, seed, table, alternatives=None, measure=None, versions=VERSIONS, finish=3,
                 within=1.05, effort=1.0, rules=True, prepend_resets="ancillas", check=True, gates=0, angles=True):
    """(circuit, time, report), like mapping_search.search_mappings; see the module docstring.

    effort: how many routings are tried; 1 means at most 250 starts and 3,000 local steps per version, fewer for long circuits.
    rules=False: no rule at all, neither before nor after routing (to measure what they add)."""
    if measure is None:
        measure = lambda c: (c, c.estimate_duration(target))      # noqa: E731
    device = Device(target)
    pairs, pair_ps = kingston_couplings(target)
    options = dict(SEARCH, alternatives=alternatives, alt_strict=False)
    names = versions if rules else ("input",)
    results, seconds = [], {"o3": 0.0, "versions": 0.0, "routing": 0.0, "finish": 0.0, "proof": 0.0}
    used = []                                        # the proofs behind each result

    def clock(name, start):
        seconds[name] += time.perf_counter() - start

    def finished(label, version, mapping=None, after=None, routed=None, proof=None):
        t = time.perf_counter()
        pm = _pass_manager(target, seed, mapping and UseMapping(mapping), after, mapping is None)
        out, end = measure(pm.run(version))
        clock("o3" if mapping is None else "finish", t)
        results.append((end, len(results), out, {**label, "time": end, "routed": routed}))
        used.append([p for p in (proof, getattr(after, "proof", None)) if p])

    def candidates(form, source, keep):
        """Steps 1 to 3 for one input."""
        t, proofs = time.perf_counter(), {}
        found = circuit_versions(source, table, alternatives, names, check, angles, proofs)
        clock("versions", t)
        t, pool = time.perf_counter(), []
        for i, (name, version) in enumerate(found):
            problem = Problem(_prepared(version, target, seed))
            if problem.known:
                pool += [(f[0], i, k, name, version, problem, f) for k, f in enumerate(search(problem, device, seed, effort))]
        pool.sort(key=lambda p: p[:3])
        clock("routing", t)
        for n, (ns, _, k, name, version, problem, f) in enumerate(pool[:keep]):
            if ns > within * pool[0][0]:
                break
            t = time.perf_counter()
            routed = Routed(problem, device, f)
            if check:
                routed.check()
            mapping = routed.mapping(target)
            clock("routing", t)
            label = {"form": form, "version": name, "rank": k}
            if n == 0:
                finished({**label, "rules_after_routing": False}, version, mapping, None, ns, proofs.get(name))
            if rules:
                after = PhysicalSearchPass(table, pairs, pair_ps, options, prepend_resets, False, angles)
                finished({**label, "rules_after_routing": True}, version, mapping, after, ns, proofs.get(name))
        return bool(pool)

    start = time.perf_counter()
    split = one_qubit_conditionals(circuit)          # the router only takes conditionals on one qubit
    if not Problem(_prepared(split, target, seed)).known:
        return search_mappings(circuit, target, seed, table, alternatives, measure, versions, finish=finish, within=within,
                               physical=rules, prepend_resets=prepend_resets, check=check, gates=gates, fast=True, angles=angles)
    finished({"form": None, "version": "input", "rank": "qiskit", "rules_after_routing": False}, circuit)
    candidates(None, split, finish)
    if gates:
        t, forms = time.perf_counter(), []
        for i, (name, form) in enumerate(gate_versions(split, target.num_qubits)):
            problem = Problem(_prepared(form, target, seed))
            found = problem.known and search(problem, device, seed, FORM_EFFORT, 1)
            if found:
                forms.append((found[0][0], i, name, form))
        forms.sort(key=lambda f: f[:2])
        clock("routing", t)
        for ns, _, name, form in forms[:gates]:
            if ns <= FORM_WITHIN * forms[0][0]:
                candidates(name, form, 2)
    end, number, best, label = min(results, key=lambda r: r[:2])
    t = time.perf_counter()
    if check:                                        # the output's rewrites; the other candidates are dropped
        for proof in used[number]:
            check_proof(*proof)
    clock("proof", t)
    return best, end, {"candidates": [r[3] for r in results], "best": label, "seconds": time.perf_counter() - start,
                       "seconds_by_step": {k: round(v, 3) for k, v in seconds.items()}}
