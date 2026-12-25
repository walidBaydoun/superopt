"""The search that decides, circuit by circuit, where its compile time goes: more routings, or more rules.

It takes the steps of time_search.search_times and gives the same guarantees, but it does not treat every candidate alike:

1. Versions: the input and its proved rewrites (mapping_search.circuit_versions), as before.
2. Race: every version gets a short routing search (smart_router.Search). Then the work that is left is spent in rounds, and
   before every round the versions that have fallen behind (WITHIN) are dropped. The rules thus get more of the time where their
   version routes better, and more SWAP placements where it does not. How much work there is in all depends on the
   circuit: a circuit with few two-qubit gates needs more tries, but each of them is cheap (PASSES).
3. Screen: the fastest routings of the race get one pass of the rules after routing, and are ranked by the time that leaves
   (PhysicalSearchPass.estimate). The rules so have a say in which SWAPs are used.
4. Finish: only the first of them goes through the rest of Qiskit's level 3 with the full search after routing.

Level 3 on the input is still a candidate, so the output is never slower than it. Its own search for a perfect layout is cut off
after VF2_CALLS steps, which only wide circuits reach.

With `gates` > 0, the forms of a dynamic circuit with quantum gates in place of feed-forward (feedforward.py) run in the same race.

The race runs on all cores (smart_router.together; the variable SUPEROPT_THREADS sets another number). The result does not
depend on how many there are, and no clock is read: a seed always gives the same output.

Proof: as in time_search. The routing that is finished is proved equal to its version by time_router.Routed.check.
"""
import time

from .feedforward import gate_versions, one_qubit_conditionals
from .mapping_search import SEARCH, VERSIONS, UseMapping, _pass_manager, check_proof, circuit_versions, search_mappings
from .physical_search import PhysicalSearchPass, kingston_couplings
from .smart_router import Search, begin, together
from .time_router import Device, Problem, Routed
from .time_search import _prepared

PASSES = (300_000, 100, 4000)                    # passes over a circuit: this many per two-qubit gate, at least, at most
STARTS = 0.4                                     # the share of the work for step 2's short search
WITHIN = (1.3, 1.08, 1.02)                       # before each round: a version slower than this times the best is dropped
SCREEN, SCREEN_WITHIN = 4, 1.02                  # routings that get one pass of the rules, and how close to the fastest they must be
VF2_CALLS = 50_000
LAST = {"max_passes": 6, "idle": 2}              # the search after routing (search_rewrite): fewer passes than its default
FORM_PASSES = 60                                 # passes for the routing that ranks the forms with gates
FORM_WITHIN = 1.3                                # a form routed slower than this times the best form is dropped


class Runner:
    """A version of the circuit in the race."""

    def __init__(self, form, name, version, proof, target, device, seed):
        self.form, self.name, self.version, self.proof = form, name, version, proof
        self.problem = Problem(_prepared(version, target, seed))
        self.search = Search(self.problem, device, seed) if self.problem.known else None

    def work(self):
        """The work of the whole search if this version were the only one."""
        each, least, most = PASSES
        return min(max(each / self.problem.two, least), most) * self.search.work

def _race(runners, effort):
    """The rounds of step 2. Returns the runners left, the best first."""
    for within in WITHIN:
        runners.sort(key=lambda r: r.search.best)
        runners = [r for r in runners if r.search.best <= within * runners[0].search.best]
        together([part for r in runners for part in r.search.improves(effort * r.work() * (1 - STARTS) / len(WITHIN) / len(runners))])
    return sorted(runners, key=lambda r: r.search.best)


def search_smart(circuit, target, seed, table, alternatives=None, measure=None, versions=VERSIONS, finish=1, effort=1.0, rules=True,
                 prepend_resets="ancillas", check=True, gates=0, angles=True, screen=SCREEN):
    """(circuit, time, report), like time_search.search_times; see the module docstring.

    effort: scales the work of the race, and with it the compile time.
    finish, screen: how many routings go through steps 4 and 3.
    rules=False: no rule at all, neither before nor after routing (to measure what they add)."""
    if measure is None:
        measure = lambda c: (c, c.estimate_duration(target))      # noqa: E731
    device = Device(target)
    pairs, pair_ps = kingston_couplings(target)
    options = dict(SEARCH, alternatives=alternatives, alt_strict=False, **LAST)
    results, seconds = [], {"o3": 0.0, "versions": 0.0, "routing": 0.0, "finish": 0.0, "proof": 0.0}
    used = []                                        # the proofs behind each result
    start = time.perf_counter()

    def clock(name, since):
        seconds[name] += time.perf_counter() - since

    def after_routing():
        return PhysicalSearchPass(table, pairs, pair_ps, options, prepend_resets, False, angles)

    def finished(label, version, mapping=None, after=None, routed=None, proof=None):
        t = time.perf_counter()
        pm = _pass_manager(target, seed, mapping and UseMapping(mapping), after, vf2_calls=VF2_CALLS)
        out, end = measure(pm.run(version))
        clock("o3" if mapping is None else "finish", t)
        results.append((end, len(results), out, {**label, "time": end, "routed": routed}))
        used.append([p for p in (proof, getattr(after, "proof", None)) if p])

    def runner(form, name, version, proof=None):
        r = Runner(form, name, version, proof, target, device, seed)
        return [r] if r.search else []

    def rewritten(form, source):
        proofs = {}
        found = circuit_versions(source, table, alternatives, versions, check, angles, proofs) if rules else ()
        return [r for name, version in found if name != "input" for r in runner(form, name, version, proofs[name])]

    t = time.perf_counter()
    split = one_qubit_conditionals(circuit)          # the router only takes conditionals on one qubit
    race = runner(None, "input", split)
    if not race:
        return search_mappings(circuit, target, seed, table, alternatives, measure, versions, physical=rules, prepend_resets=prepend_resets,
                               check=check, gates=gates, quick=True, angles=angles)

    def short(runners):
        """The parts of the short searches of step 2. Its starts(1), one pass or a few per lane, measure the work of a pass."""
        together([part for r in runners for part in r.search.starts(1)])
        share = effort * STARTS / (len(versions) if rules else 1)
        return [part for r in runners for part in r.search.starts(share * r.work())]

    wait = begin(short(race))                        # the compiled search runs beside the Python steps
    clock("routing", t)

    t = time.perf_counter()
    race += rewritten(None, split)
    clock("versions", t)
    if gates:
        t = time.perf_counter()
        forms = [r for name, form in gate_versions(split, target.num_qubits) for r in runner(name, "input", form)]
        together([part for r in forms for part in r.search.starts(1)])
        together([part for r in forms for part in r.search.starts(FORM_PASSES * r.search.work)])
        forms.sort(key=lambda r: r.search.best)
        forms = [r for r in forms[:gates] if r.search.best <= FORM_WITHIN * forms[0].search.best]
        clock("routing", t)
        t = time.perf_counter()
        race += forms + [r for f in forms for r in rewritten(f.form, f.version)]
        clock("versions", t)
    others = begin(short(race[1:]))
    finished({"form": None, "version": "input", "rank": "qiskit", "rules_after_routing": False}, circuit)
    t = time.perf_counter()
    wait()
    others()
    entered = race
    race = _race(list(race), effort)
    pool = sorted(((f[0], i, k, f, r) for i, r in enumerate(race) for k, f in enumerate(r.search.found(8))), key=lambda p: p[:3])
    clock("routing", t)

    if rules and screen > finish:
        t, screened, seen = time.perf_counter(), [], set()
        for ns, i, k, found, r in pool:
            if len(screened) == screen or ns > SCREEN_WITHIN * pool[0][0]:
                break
            if (i, ns) not in seen:                  # two routings of a version with one time are mostly the same but for the names
                seen.add((i, ns))
                routed, once = Routed(r.problem, device, found), after_routing()
                once.property_set["layout"] = routed.mapping(target).properties["layout"]
                screened.append((once.estimate(routed.circuit), len(screened), k, found, r))
        pool = sorted(screened, key=lambda p: p[:2])
        clock("finish", t)
    for _, _, k, found, r in pool[:finish]:
        t = time.perf_counter()
        routed = Routed(r.problem, device, found)
        if check:
            routed.check()
        mapping = routed.mapping(target)
        clock("routing", t)
        finished({"form": r.form, "version": r.name, "rank": k, "rules_after_routing": rules}, r.version, mapping,
                 after_routing() if rules else None, found[0], r.proof)

    end, number, best, label = min(results, key=lambda r: r[:2])
    t = time.perf_counter()
    if check:                                        # the output's rewrites; the other candidates are dropped
        for proof in used[number]:
            check_proof(*proof)
    clock("proof", t)
    return best, end, {"candidates": [r[3] for r in results], "best": label, "seconds": time.perf_counter() - start,
                       "seconds_by_step": {k: round(v, 3) for k, v in seconds.items()}, "work": sum(r.search.spent for r in entered),
                       "race": [{"form": r.form, "version": r.name, "routed": r.search.best, "kept": r in race} for r in entered]}
