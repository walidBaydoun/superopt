"""Joint search with the time router (time_router.py): circuit versions x routings by device time.

The steps are those of mapping_search.search_mappings, with the 100 SabreLayout runs per version
replaced by the time router's search:

1. Versions: the input and its proved rewrites (mapping_search.circuit_versions). The same again for one rewrite of the input by
   parities (parity.py): PARITY of them are made, and a very short routing search picks the best one, or none if they do not help.
2. Routings: for every version, time_router.search, which returns its fastest routings on the
   device's clock. With more versions than usual, a short search first leaves the usual number.
3. Finish: the `finish` fastest pairs of version and routing (within `within` of the fastest) go through
   the rest of Qiskit's level 3, with the search after routing (physical_search.py), on the routed circuit as it is and on its
   rewrite by parities, and the fastest pair also without it. Level 3 on the input is a candidate too, so for a given seed the output is never
   slower than level 3 with the same seed.

With critical=True groups of CZs on the slowest path are built again so that the circuit ends earlier (critical_path.py), at two places:
   At the end, every finished circuit that takes at most CLOSE times as long as the fastest one gets this step, and the BEST fastest get it once more
   with more effort.
   At the start, the step makes a shallower version of the input. If a short routing search finds that promising, it goes through steps 1 to 3 as
   well, and those of its pairs are finished that are routed about as fast as the input's (PROMISING).
All other candidates stay as they are, so for a given seed the output is never slower than without the option.

With feedforward=True a circuit with a conditional is timed the way IBM schedules feed-forward (feedforward_time.py), every finished circuit is written
in time order if that is shorter on this schedule (feedforward_time.quickest_order), and more pairs of version and
routing are finished before the fastest is taken (FEEDFORWARD): the router's own clock, which ranks them, does not know that schedule. A circuit
without a conditional is compiled as without the option. But some rules put a conditional where the program has none (CNOT and measurement of its
control: measure first, then X if the bit is 1), and the usual clock then gives a shorter time than the device needs. An output with such a conditional
is not used: the circuit is compiled again without these rules. If even level 3's own output has a conditional (the passes in `measure` may turn a reset
after a measurement into one), the program counts as one with a conditional.

With time_order=True the output is always written in time order (time_order.py), also where that is not shorter. That changes neither the circuit nor
the time returned here. It is off: always sorting can make a circuit longer on IBM's schedule.

The router takes conditionals on one qubit only, so a conditional block of one-qubit gates on several qubits is
first written as one conditional per qubit (feedforward.one_qubit_conditionals).

With `gates` > 0, a dynamic circuit also competes in forms with quantum gates in place of measurement and
feed-forward (feedforward.py). Every form is routed with little effort, and the `gates` fastest go through
steps 1 to 3 as further inputs.

Proof: a form of a dynamic circuit (split conditionals, or gates in place of feed-forward) is proved to be the program by conversion_proof.py, and is not
used without that proof; the output's rewrites as in search_mappings; every routing that is finished is proved equal to its version, at any
width, by time_router.Routed.check; every step on the slowest path by critical_path.check. A circuit with an instruction the router does not know falls back
to search_mappings; if the router knows a converted form of it, both compete.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

from qiskit.transpiler import PassManager

from . import conditionals as split_conditionals
from . import critical_path
from .conversion_proof import NotProved, check as check_conversion, check_separate
from .feedforward import gate_versions, one_qubit_conditionals
from .feedforward_time import length, quickest_order, waiting
from .mapping_search import SEARCH, VERSIONS, UseMapping, _pass_manager, check_proof, circuit_versions, search_mappings
from .parity import check as check_parity, rewrite
from .physical_search import PhysicalSearchPass, kingston_couplings
from .qiskit_fixes import attach_condition_bits
from .time_order import in_time_order, same_circuit
from .time_router import Device, Problem, Routed, search

PARITY, PARITY_KEEP, PARITY_WORK = 8, 1, 3e5     # rewrites by parities that are made, those that go on, and the search steps for each
QUICK, BEHIND = 0.1, 1.15                        # effort of the short search, and how far behind its best a version may be
FORM_EFFORT = 0.05                               # effort of the routing that ranks the forms with gates
FORM_WITHIN = 1.3                                # a form routed slower than this times the best form is dropped
CLOSE, BEST = 1.1, 2                             # critical=True: which finished circuits get the step (this close to the fastest), and how many of them get it again,
AGAIN = {"rounds": 12, "loose": 10}              # with this effort
PROMISING = 1.05                                 # how far the shallower input may be behind the input, first in a short routing search and then with every pair
FEEDFORWARD = {"finish": 10, "within": 1.4, "forms": 5}      # pairs that are finished with feedforward=True: at most, how far behind, and of a form with gates


def _prepared(circuit, target, seed):
    """The circuit after level 3's own first stage, which runs before the layout."""
    return PassManager([_pass_manager(target, seed).init.to_flow_controller()]).run(circuit)


_WITHOUT = {}


def without_conditionals(rules):
    """The rules (a PackedTable, a dictionary, or Alternatives) without those whose right side has a conditional. The last few results are kept."""
    if rules is None:
        return None
    if id(rules) not in _WITHOUT or _WITHOUT[id(rules)][0] is not rules:
        if hasattr(rules, "without"):
            left = rules.without("if_x").without("if_z")
        else:
            left = {k: v for k, v in rules.items() if not any(op[0].startswith("if_") for op in v[0])}
        while len(_WITHOUT) >= 4:
            _WITHOUT.pop(next(iter(_WITHOUT)))
        _WITHOUT[id(rules)] = rules, left
    return _WITHOUT[id(rules)][1]


def _side_by_side(function, items):
    """[function(item) for item in items] on up to SUPEROPT_THREADS threads (default: one per core). Routing is compiled code that
    runs outside Python's lock. The results do not depend on the number of threads."""
    items, threads = list(items), int(os.environ.get("SUPEROPT_THREADS") or os.cpu_count() or 1)
    if threads < 2 or len(items) < 2:
        return [function(item) for item in items]
    with ThreadPoolExecutor(min(threads, len(items))) as pool:
        return list(pool.map(function, items))


def _ordered(circuit, target):
    """The circuit in time order, or as it is if it has no conditional or one that the schedule does not know (with a measurement inside, say)."""
    if "if_else" not in circuit.count_ops():
        return circuit
    try:
        moved = in_time_order(circuit, target)
        same = same_circuit(circuit, moved)
    except (ValueError, KeyError):
        return circuit
    if not same:
        raise RuntimeError("the time order changed the circuit")
    return moved


def search_times(circuit, target, seed, table, alternatives=None, measure=None, versions=VERSIONS, finish=3,
                 within=1.05, effort=1.0, rules=True, prepend_resets="ancillas", check=True, gates=0, angles=True, parity=PARITY,
                 time_order=False, feedforward=False, accept=None, conditionals=False, critical=False):
    """(circuit, time, report), like mapping_search.search_mappings; see the module docstring.

    effort: how many routings are tried; 1 means at most 250 starts and 3,000 local steps per version, fewer for long circuits.
    rules=False: no rule at all, neither before nor after routing (to measure what they add).
    parity: how many rewrites of the input by parities (parity.py) are tried, before routing and, if any, after it; 0 leaves them out.
    feedforward=True: see the module docstring. The time returned is then IBM's by feedforward_time.length, for a circuit with a conditional; for one
    without, the output has none either (report["with_conditionals"]: the times of the one that had, by the usual clock and by IBM's schedule).
    conditionals=True: every kind of conditional is split so that the rules can match it, and `gates` also tries the rules of free_phases.py (conditionals.py).
    critical=True: the step on the slowest path (critical_path.py), before routing and at the end; see the module docstring.
    accept: a function that says whether the device takes a finished circuit (IBM documents no copies of bits, for example). The fastest circuit that it
    accepts is returned; level 3's own circuit is always among the candidates. If it accepts none, the fastest of all is returned.
    time_order=True: the output in time order instead of the order in which the passes left it."""
    circuit = attach_condition_bits(circuit)
    scheduled = feedforward and any("if_else" in c.count_ops() for c in (circuit, *([measure(_pass_manager(target, seed, None, None, True).run(circuit))[0]] if measure else [])))
    if feedforward and not scheduled:
        def usual_clock(table, alternatives):
            return search_times(circuit, target, seed, table, alternatives, measure, versions, finish, within, effort, rules, prepend_resets, check, gates, angles, parity,
                                time_order, False, accept, conditionals, critical)
        start, first = time.perf_counter(), usual_clock(table, alternatives)
        if "if_else" not in first[0].count_ops():
            return first
        out, end, report = usual_clock(*map(without_conditionals, (table, alternatives)))
        return out, end, {**report, "seconds": time.perf_counter() - start, "with_conditionals": {"time": first[1], "schedule": length(first[0], target)[0]}}
    if measure is None:
        measure = lambda c: (c, c.estimate_duration(target))      # noqa: E731
    forms_finish = 2
    if scheduled:
        usual, forms_finish = measure, FEEDFORWARD["forms"]
        finish, within = max(finish, FEEDFORWARD["finish"]), max(within, FEEDFORWARD["within"])

        def measure(c):
            return quickest_order(usual(c)[0], target)
    device = Device(target)
    pairs, pair_ps = kingston_couplings(target)
    options = dict(SEARCH, alternatives=alternatives, alt_strict=False)
    names = versions if rules else ("input",)
    results, seconds = [], {"o3": 0.0, "versions": 0.0, "routing": 0.0, "finish": 0.0, "fallback": 0.0, "critical": 0.0, "proof": 0.0}
    used = []                                        # the proofs behind each result: (function, arguments)
    origin = []                                      # those of the form that is worked on: it is the program (conversion_proof.py)

    def clock(name, start):
        seconds[name] += time.perf_counter() - start

    def finished(label, version, mapping=None, after=None, routed=None, proof=None):
        t = time.perf_counter()
        pm = _pass_manager(target, seed, mapping and UseMapping(mapping), after, mapping is None)
        out, end = measure(pm.run(version))
        clock("o3" if mapping is None else "finish", t)
        refused = accept is not None and not accept(out)
        results.append((refused, end, len(results), out, {**label, "time": end, "routed": routed, **({"refused": True} if refused else {})}))
        used.append(([] if mapping is None else list(origin)) + (proof or []) + (after.proofs if after else []))

    def candidates(form, source, keep, limit=None):
        """Steps 1 to 3 for one input. limit: only pairs that are routed this fast (ns) are finished. Returns the time of the fastest pair, None if there is none."""
        t, proofs = time.perf_counter(), {}
        found = [(name, version, [(check_proof, proofs[name])] if name in proofs else [])
                 for name, version in circuit_versions(source, table, alternatives, names, check, angles, proofs)]

        def quick(problem, share):
            return min(search(problem, device, seed, 1, 1, share=share), default=(float("inf"),))[0] if problem.known else float("inf")
        fewer = []                                   # the input's rewrites by parities, ranked by a very short search
        bar = BEHIND * quick(Problem(_prepared(source, target, seed)), FORM_EFFORT) if parity else 0
        for part in (range(min(2, parity)), range(2, parity)):
            for k, one in zip(part, _side_by_side(lambda k: rewrite(source, work=PARITY_WORK, seed=8 * seed + k), part)):
                if one and not any(one[0] == f[1][0] for f in fewer):
                    fewer.append((k, one))
            ends = _side_by_side(lambda f: quick(f[2], FORM_EFFORT), [(*f, Problem(_prepared(f[1][0], target, seed))) for f in fewer])
            if not fewer or min(ends) > bar:         # rewriting does not suit this circuit (a QFT, for example)
                break
        fewer = [(end, *f) for end, f in zip(ends, fewer) if end <= bar]
        for _, k, (version, proof) in sorted(fewer, key=lambda f: f[:2])[:PARITY_KEEP]:
            proofs, first = {}, (check_parity, proof)
            for name, version in circuit_versions(version, table, alternatives, names, check, angles, proofs):
                if not any(version == v for _, v, _ in found):
                    found.append((f"parity{k} {name}", version, [first] + ([(check_proof, proofs[name])] if name in proofs else [])))
        clock("versions", t)
        t, pool = time.perf_counter(), []
        problems = [(name, version, proof, Problem(_prepared(version, target, seed))) for name, version, proof in found]
        problems = [p for p in problems if p[3].known]
        if len(problems) > len(names):               # a short search first, then the usual one for the best
            ends = _side_by_side(lambda p: quick(p[3], QUICK), problems)
            order = sorted(range(len(problems)), key=lambda i: (ends[i], i))[:len(names)]
            problems = [problems[i] for i in sorted(order) if ends[i] <= BEHIND * ends[order[0]]]
        routings = _side_by_side(lambda p: search(p[3], device, seed, effort), problems)
        for i, ((name, version, proof, problem), found) in enumerate(zip(problems, routings)):
            pool += [(f[0], i, k, name, version, problem, f, proof) for k, f in enumerate(found)]
        pool.sort(key=lambda p: p[:3])
        clock("routing", t)
        for n, (ns, _, k, name, version, problem, f, proof) in enumerate(pool[:keep]):
            if ns > (limit or within * pool[0][0]):
                break
            t = time.perf_counter()
            routed = Routed(problem, device, f)
            if check:
                routed.check()
            mapping = routed.mapping(target)
            clock("routing", t)
            label = {"form": form, "version": name, "rank": k}
            if n == 0:
                finished({**label, "rules_after_routing": False}, version, mapping, None, ns, proof)
            for again in (True, False) if parity and rules else (False,) if rules else ():
                after = PhysicalSearchPass(table, pairs, pair_ps, options, prepend_resets, False, angles, parity=again)
                finished({**label, "rules_after_routing": True, "parity_after_routing": again}, version, mapping, after, ns, proof)
                if again and not after.rewritten:                # nothing found, so the rules alone would give the same
                    break
        return pool[0][0] if pool else None

    def compete(form, source, keep):
        """The candidates of an input and, with critical=True, those of its shallower rewrite, if that looks promising."""
        fastest = candidates(form, source, keep)
        if not critical or fastest is None:
            return
        t = time.perf_counter()
        found = critical_path.shorten(source, target, seed, routed=False)
        problems = [Problem(_prepared(c, target, seed)) for c in (source, found[0])] if found else []
        ends = _side_by_side(lambda p: search(p, device, seed, 1, 1, share=QUICK) if p.known else None, problems)
        clock("versions", t)
        if found and all(ends) and ends[1][0][0] <= PROMISING * ends[0][0][0]:
            origin.append((critical_path.check, found[1]))
            candidates("shallower" if form is None else f"{form}, shallower", found[0], keep, PROMISING * fastest)
            origin.pop()

    def shorten_all():
        """The step on the slowest path, for every finished circuit that is close to the fastest, and with more effort for the best of all."""
        def step(some, seed, **options):
            for (_, before, number, _, label), found in zip(some, _side_by_side(lambda r: critical_path.shorten(r[3], target, seed, **options), some)):
                out, end = measure(found[0]) if found else (None, before)
                if end < before:
                    refused = accept is not None and not accept(out)
                    label = {**{k: v for k, v in label.items() if k != "refused"}, "time": end, "critical": True, **({"refused": True} if refused else {})}
                    results.append((refused, end, len(results), out, label))
                    used.append(used[number] + [(critical_path.check, found[1])])
        bar = CLOSE * min(r[1] for r in results)
        step([r for r in results if r[1] <= bar], seed)
        step(sorted(results, key=lambda r: r[:3])[:BEST], seed + 1, **AGAIN)

    start = time.perf_counter()
    split = one_qubit_conditionals(circuit)          # the router only takes conditionals on one qubit
    easy_splits, gate_proofs, new_proofs = {}, {}, {}
    easy = split_conditionals.simple(circuit, easy_splits) if conditionals and "if_else" in circuit.count_ops() else None
    if easy is not None and (easy == split or not Problem(_prepared(easy, target, seed)).known):
        easy = None
    new_forms = [v for v in split_conditionals.versions(circuit, target.num_qubits, new_proofs) if Problem(_prepared(v[1], target, seed)).known] if conditionals and gates else []
    known = Problem(_prepared(split, target, seed)).known
    def fallback():
        return search_mappings(circuit, target, seed, table, alternatives, measure, versions, finish=finish, within=within,
                               physical=rules, prepend_resets=prepend_resets, check=check, gates=gates, fast=True, angles=angles)
    if not known and easy is None and not new_forms:
        out, end, report = fallback()
        if accept is not None and not accept(out):
            finished({"form": None, "version": "input", "rank": "qiskit", "rules_after_routing": False}, circuit)
            _, end, _, out, best = results[0]
            report = {**report, "best": best}
        found = critical_path.shorten(out, target, seed) if critical else None
        shorter, sooner = measure(found[0]) if found else (None, end)
        if sooner < end and (accept is None or accept(shorter)):
            try:
                if check:
                    critical_path.check(*found[1])
                out, end, report = shorter, sooner, {**report, "critical": True}
            except NotProved:
                pass
        return _ordered(out, target) if time_order else out, end, report
    finished({"form": None, "version": "input", "rank": "qiskit", "rules_after_routing": False}, circuit)
    separate = [(check_separate, (circuit, split))]
    if known:
        origin[:] = separate
        compete(None, split, finish)
    if easy is not None:
        origin[:] = [(check_conversion, (circuit, easy, None, easy_splits, True))]
        compete("simple", easy, finish)
    if gates:
        tried = []
        # the new rules' forms compete apart: nothing is lost
        for group, clock_of, proofs, first in ((gate_versions(split, target.num_qubits, gate_proofs), None, gate_proofs, separate), (new_forms, waiting, new_proofs, [])):
            t, forms = time.perf_counter(), []
            for i, (name, form) in enumerate(group):
                if any(form == f for f in tried):
                    continue
                problem = Problem(_prepared(form, target, seed))
                found = problem.known and search(problem, device, seed, FORM_EFFORT, 1)
                if found:
                    forms.append((found[0][0] + (clock_of(form) if clock_of else 0), i, name, form))
            forms.sort(key=lambda f: f[:2])
            clock("routing", t)
            for ns, _, name, form in forms[:gates]:
                if ns <= FORM_WITHIN * forms[0][0]:
                    tried.append(form)
                    origin[:] = first + [(check_conversion, proofs[name])]
                    compete(name, form, forms_finish)
    if not known:                                    # the program itself, which the router cannot take, competes with its converted forms
        t = time.perf_counter()
        out, end, report = fallback()                # proved in there
        refused = accept is not None and not accept(out)
        results.append((refused, end, len(results), out, {"form": None, "fallback": True, **min(report["candidates"], key=lambda c: c["time"]), **({"refused": True} if refused else {})}))
        used.append([])
        clock("fallback", t)
    if critical:
        t = time.perf_counter()
        shorten_all()
        clock("critical", t)
    t, unproved = time.perf_counter(), 0
    for _, end, number, best, label in sorted(results, key=lambda r: r[:3]):      # level 3's own circuit is one of them and needs no proof
        try:
            for prove, proof in used[number] if check else ():       # the output's conversion and rewrites; the other candidates are dropped
                prove(*proof)
            break
        except NotProved:                            # a conversion without a proof is not used
            unproved += 1
    clock("proof", t)
    if time_order:
        best = _ordered(best, target)
    return best, end, {"candidates": [r[4] for r in results], "best": label, "unproved": unproved, "seconds": time.perf_counter() - start,
                       "seconds_by_step": {k: round(v, 3) for k, v in seconds.items()}}
