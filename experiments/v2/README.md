# superopt 2.0: experiments

Three extensions of the published system (report in `report/final/`), each with the
code that produced its numbers. Everything here runs on a laptop (results below are
from a 24-thread Windows machine with 16 GB of memory, Python 3.12). Nothing in the
published pipeline changed behaviour: the window matcher is still the default, and the
published 100-benchmark numbers are reproduced exactly (Section 4).

| Extension | What it adds | Main modules |
|---|---|---|
| 1. T and T† | Clifford+T gate set with exact verification over Z[ω], ω = e^{iπ/4} | `zeta8.py`, `space.py`, `verifier.py` |
| 2. Complete coverage | every enumerated circuit put in its exact class; complete rule tables | `classes.py`, `complete.py` |
| 3. Beyond 3 qubits | rules at 4 qubits with T; proofs that do not depend on the enumeration width; outputs proved equal at any width; a matcher that finds rules the window misses | `modular.py`, `kraus.py`, `certify.py`, `graph_rewrite.py` |
| Checks | independent whole-circuit check of benchmark outputs | `modcheck.py` |

## 1. Exactness: what is proved and how

Channels of dynamic Clifford+T circuits, with the Hadamard left unnormalized, have
entries in Z[ω]. Every "equal" in this directory means equal as channels on every
classical-quantum input (the same notion as the report), and is decided with exact
integer arithmetic:

* **space.py** (and verifier.py): exact sparse channel matrices over Z[ω] in pair form
  α + βω with α, β Gaussian integers. Used for the 3-qubit universes.
* **kraus.py**: an independent second implementation that never forms the channel. Each
  circuit is run branch by branch in Z[ω]; two Kraus families agree exactly when
  G D G = 0, with G the Gram matrix of the Kraus operators (entries Tr(K_i† L_j)) and
  D = diag(2^{h2}, …, −2^{h1}, …). The cost is 4^k for a rule on k qubits, whatever the
  width of the universe it came from. By locality (a channel identity on some wires holds
  on any register that contains them) a rule proved on its own wires holds everywhere.
  Agrees with space.py on 3,000 random pairs and re-proves 20,000 table entries;
  an 8-qubit proof takes 0.2 s, a 10-qubit one 4 s.
* **modular.py**: grouping by fingerprints computed modulo a prime p ≡ 1 (mod 8),
  where ω maps to an 8th root of unity mod p (a ring homomorphism, so equal channels
  never get different fingerprints). Different channels collide with probability at
  most 2/p per probe (Schwartz–Zippel); 4 probes with p = 23,068,673. Grouping only
  proposes: every rule taken from it is proved with kraus.py.
* **certify.py**: the rewrite pass emits a record of its rewrites (positions, the moved
  instructions, the right side, the discarded bit). An independent checker replays it:
  the reordering may only exchange commuting instructions (same order on every qubit,
  same writes on every bit, every read between the same two writes), the right side may
  only use the window's wires, the window and the right side must be proved equal with
  kraus.py, a discarded bit must be overwritten by a measurement before it is read, and
  the replay must give exactly the output. This proves the output equal to the input at
  any width, T included, in time linear in the number of rewrites. Rewritten bodies of
  `if_else` blocks carry nested records.

## 2. Extension 1: T and T†

The alphabet with T and T† has 44 operations at 3 qubits and 2 bits (38 without). The
3-qubit universe of length ≤ 4 has 3,835,261 circuits in 285,853 distinct channels
(244,261 when either bit is discarded). Inside it, 443,946 circuits with T have a
cheaper-in-T equivalent and 365,514 can drop T entirely; 114,870 classes need T.

The Qiskit census (`census_full.py`) runs every canonical reducible circuit through
Qiskit's optimizer: Qiskit misses 127,372 of 162,488 (78.4%) with T, and 77,394 of
88,558 (87.4%) without; restricted to the published sizes 2–3 it reproduces the
published 479/538.

Cost models: in the error-weight model T is charged like S (one single-qubit gate, as
the repository charges S); in the Kingston duration model T and T† are virtual rz
gates, 0 ps. A fault-tolerant model (T-count first, then weight) is added in Section 6.

## 3. Extension 2: complete coverage (`complete_coverage.py`)

| Universe (length ≤ 4, 2 bits) | circuits | classes | discard c0 / c1 | grouping |
|---|---:|---:|---:|---|
| 3 qubits, Clifford | 2,141,491 | 170,983 | 139,197 | exact |
| 3 qubits, Clifford+T | 3,835,261 | 285,853 | 244,261 | exact |
| 4 qubits, Clifford+T | 15,018,571 | 1,159,387 | 1,024,705 | modular, every table entry proved |

* Every one of the 149,254 published rules joins two circuits of one exact class, and
  every one of the 144,521 published best rewrites is the optimum of its exact class.
* `independent_check.py` rebuilds every op from Qiskit's own matrices (no shared code)
  and fingerprints all circuits in floating point: no false merge and no false split in
  either universe and any context.
* Complete runtime tables (best strictly improving member of the complete class that
  uses only the left side's wires): Clifford ECC-W equals the published table minus 43
  redundant entries; Clifford ECC-K is strictly better on 1,791 entries and has 5,855
  new left sides. Clifford+T: 246,852 (ECC-W), 207,312 (ECC-K) and 246,979
  (fault-tolerant) entries.
* Every entry of every table is proved exactly by kraus.py: 151,301 distinct rewrites
  (Clifford), 257,612 (Clifford+T, 3 qubits), 273,474 (Clifford+T, 4 qubits); 0 failures.
* `audit_published.py`: the regenerated rule database is byte-identical to the
  published one; 58 published rules do not lower the exact integer weight (they trade a
  measurement for a reset, equal after rounding to 4 decimals). They are not in the
  ECC tables, and the graph matcher never applies them (it needs a strict integer gain).

## 4. The dependency-graph matcher (`graph_rewrite.py`)

The published pass grows windows forward in list order. Of the 10,167 distinct
non-redundant plain left sides, it can form 2,726 (26.8%); a matcher on the circuit's
dependency graph (instructions conflict when they share a qubit, or a bit that at
least one of them writes) forms 4,590 (45.1%; the rest are disconnected), and lets the
pass reach the optimum alone on 10,149 (99.8%) against 7,829 (77.0%) (`matcher_reach.py`).
Candidates are connected, convex sets of 2–4 instructions within 3 (or 4) qubits and 2
bits; the instructions between them are moved after the rewrite when they commute;
each rewrite must lower the table's objective strictly; a worklist and a final sweep
run to a fixpoint. The 18 left sides it cannot finish are disconnected ones whose
optimum couples the pieces.

**100 benchmarks** (`rerun_100.py`, `analyze_rerun.py`; same suite, preprocessing,
Kingston mapping and output check as the report). The five pipelines that exist in the
published evaluation are reproduced on all 100 benchmarks (identical within 1e-6 ns).
Modeled duration summed over the 100 benchmarks (matched O3: 1268.972 µs, logical
T-count 41):

| Table | window matcher | graph matcher | graph vs window (better / tie / worse) | T-count (window / graph) |
|---|---:|---:|---|---:|
| ECC-W, published | 1157.164 µs (−8.81%) | 1041.124 µs (−17.96%) | 47 / 32 / 21 | 41 / 41 |
| ECC-K, published | 1155.252 µs (−8.96%) | 1033.272 µs (−18.57%) | 49 / 32 / 19 | 41 / 41 |
| ECC-K, complete | 1155.252 µs (−8.96%) | 1042.040 µs (−17.88%) | 49 / 34 / 17 | 41 / 41 |
| ECC-W, complete, Clifford+T | 1156.152 µs (−8.89%) | 1036.752 µs (−18.30%) | 47 / 32 / 21 | 28 / 19 |
| ECC-K, complete, Clifford+T | 1154.240 µs (−9.04%) | 1039.388 µs (−18.09%) | 49 / 34 / 17 | 39 / 39 |
| Fault-tolerant, complete, Clifford+T | 1156.152 µs (−8.89%) | 1036.752 µs (−18.30%) | 47 / 32 / 21 | 28 / 18 |
| ECC-K published + whole-program | 775.852 µs (−38.86%) | 728.120 µs (−42.62%) | 26 / 59 / 15 | 41 / 41 |

Keeping, per benchmark, the shorter of the matched circuit and the candidate (as the
report does) gives −9.32% for ECC-K with the window matcher and −18.80% with the graph
matcher. Every rule output's rewrite record was replayed and proved (certify.py), every
applied window re-proved exactly, and every mapped output's distribution matches the ideal
(atol 1e-9). Durations only; no noise simulation was redone.

![100 benchmarks, window vs graph matcher](figures/matcher_benchmarks.png)

## 5. Extension 3: beyond 3 qubits

**Why width needs length.** A connected rule of L operations touches at most L + 1
wires (each operation touches at most two, and connecting them is a spanning tree), so
with L ≤ 4 a rule needs at most 5 wires. A rule that holds on its own wires holds at any
width (locality). So a width-n search only adds rules whose left side uses all n qubits.

**4 qubits with T, L ≤ 4** (`complete_coverage.py --n-qubits 4`; 7 min, 2.4 GB). The
15,018,571 circuits fall into 1,159,387 classes (modular grouping, 2 min). The complete
4-qubit tables reproduce the 3-qubit tables exactly on every left side that uses at most
3 qubits (same left sides and same optimal cost, all 246,852 / 207,312 / 246,979
entries), as locality predicts, and add the rules that need all 4 qubits:

| 4-qubit table | entries | use all 4 qubits | connected | with T | connected with T | lower the T-count |
|---|---:|---:|---:|---:|---:|---:|
| ECC-W | 262,350 | 15,498 | 857 | 4,672 | 0 | 1,816 |
| ECC-K | 220,446 | 13,134 | 857 | 2,552 | 0 | 48 |
| fault-tolerant | 262,477 | 15,498 | 857 | 4,672 | 0 | 1,816 |

All 273,474 distinct rewrites are proved exactly. A typical new connected rule is
`reset 0; cx 0 1; cx 0 2; cx 0 3 → reset 0` (a CX fan-out from a freshly reset qubit).
No connected T rule needs 4 qubits at L ≤ 4: such a rule would be three two-qubit
operations plus a T, and the complete table has none. New T rules at 4 qubits
and beyond start at L = 5, which was not run (Section 10).

**How far do 3-qubit rules get on 4-qubit circuits?** (`scaling.py --part rules4`.)
Of the 11,531 canonical circuits of length ≤ 4 that touch all 4 qubits and have a
cheaper equivalent (plain context, weight), the 3-qubit Clifford+T table reaches the
4-qubit optimum on 11,007 (95.5%) with the window matcher and 11,487 (99.6%) with the
graph matcher; every optimum used here was proved equal to its circuit exactly. The 44
the graph matcher leaves need a 4-qubit rule, for example
`cx 0 1; cx 0 2; cx 0 3; cx 0 1 → cx 0 2; cx 0 3`: the dependency graph orders any two
gates on a common qubit, so it does not see that CX gates with a common control commute.

**Cost of grouping by width** (`scaling.py --part universe`; each configuration in its
own process; the two methods give the same partition of every circuit wherever both run):

| qubits | gates | max length | circuits | classes | exact | modular | peak memory (modular) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | Clifford+T | 4 | 637,421 | 42,552 | 15.6 s | 0.6 s | 0.5 GB |
| 3 | Clifford | 4 | 2,141,491 | 170,983 | 53.0 s | 7.2 s | 0.8 GB |
| 3 | Clifford+T | 4 | 3,835,261 | 285,853 | 122.1 s | 12.4 s | 0.9 GB |
| 4 | Clifford | 4 | 8,663,491 | 722,675 | | 78.3 s | 1.8 GB |
| 4 | Clifford+T | 4 | 15,018,571 | 1,159,387 | | 129.0 s | 2.4 GB |
| 5 | Clifford | 3 | 378,505 | 91,348 | | 34.6 s | 0.9 GB |
| 5 | Clifford+T | 3 | 558,175 | 128,438 | | 51.1 s | 1.0 GB |

The exact times include verifying every merge; the modular ones do not (their rules are
proved afterwards with kraus.py). A dense exact channel at 4 qubits is 1024 × 1024 and at
5 qubits 4096 × 4096; the modular probe is 4 times larger per qubit instead of 16.

![partition cost](figures/partition_cost.png)

## 6. Two cost models

The Kingston model (modeled ASAP duration on IBM Kingston, error weight) treats T and
T† as virtual rz gates. The fault-tolerant model counts logical T and T† first, then
the error weight; its complete table (`ecc_ft_rules.json.gz`) ranks every class by
(T-count, weight, duration, length). On the 100 benchmarks (Section 4) the
fault-tolerant table with the graph matcher lowers the logical T-count from 41 to 18
and the modeled duration by 18.30%; the ECC-W table with the graph matcher gives 19 and
18.30%, the ECC-K table 39 (it keeps T gates that cost nothing on Kingston). On the large
circuits (Section 7) the T-count goes from 332 to 155 (fault-tolerant, graph).

## 7. Large circuits (`large_circuits.py --device`)

35 circuits: random dynamic Clifford+T circuits of 8 to 156 qubits (3 seeds per size,
depth 6n, plus one of 156 qubits and 3,356 instructions), teleportation chains, dynamic
GHZ, long-range CNOT and repetition-code memory up to 64 rounds; each through 10 rule
pipelines (5 tables × 2 matchers). Every one of the 350 outputs was proved equal to its
input by replaying its rewrite record (the longest check: 0.96 s, for the 3,356-
instruction circuit), every applied window re-proved exactly, 70 outputs also checked by
dense simulation and 100 by the modular check.

| | matched | ECC-W published, window | ECC-W published, graph | ECC-W complete T, graph | fault-tolerant, graph |
|---|---:|---:|---:|---:|---:|
| error weight, all 35 circuits | 100% | −8.3% | −16.9% | −17.3% | −17.2% |
| logical T-count, all 35 | 332 | 332 | 332 | 157 | 155 |
| device duration, random (15 circuits ≤ 128 qubits) | 834.9 µs | −9.9% | −24.6% | −27.3% | −25.6% |

Pass time on the 3,356-instruction 156-qubit circuit: 10.2 s with the window matcher,
2.9 to 3.5 s with the graph matcher; the window matcher's restart-after-rewrite scan grows
quadratically, the graph matcher's worklist close to linearly.

![pass time](figures/pass_time.png)

Lower weight is not always shorter scheduled duration: on teleportation chains the graph
matcher's outputs are 5.9% longer on the device than the matched circuit (the window
matcher's are 1.0% shorter), and the ECC-K table with the graph matcher makes the dynamic
GHZ circuits 31.8% longer: its rewrites lower the serial duration but lengthen the
critical path after scheduling. The 100-benchmark evaluation reports, as the report
does, the shorter of the matched circuit and the candidate (Section 4,
`keep_shorter_reduction_vs_matched_pct` in `rerun_100_summary.json`).

## 8. Gain over whole populations of circuits (`population.py`)

The benchmark numbers hold for the benchmarks. This section measures the gain over
defined populations of circuits: exactly where every circuit can be listed, and with
95% confidence intervals where they cannot. Cost: error weight (sum of the Kingston
median error rates of the operations, the ECC-W objective). Gain of a circuit:
(cost before − cost after) / cost before.

**Every circuit, exact** (`--part exhaustive`, 10 min). Every circuit of 1 to 4
operations on n qubits and 2 bits with the Clifford+T alphabet (circuits on fewer
wires included), through the optimizer alone (no Qiskit; plain rules, since every bit
is an output), compared with the cheapest equivalent circuit of at most 4 operations.
Each of the 15,018,570 four-qubit circuits counts once: every relabeling orbit runs
once, on its canonical member, weighted by its size (sizes add up to n_ops^L exactly,
and up to 20,000 randomly drawn other members per n give the same results, with 0 differences).
Every optimum used is proved equal to its circuit (kraus.py, 454,546 proofs); every
output of at most 4 operations lies in its input's class, and the longer outputs plus
2,000 random others per pipeline are proved equal (kraus.py, 377,059 proofs).

| qubits | circuits | can be improved | best 4-op equivalent: mean gain | window matcher | graph matcher | graph reaches or beats the best 4-op equivalent | T-count, graph |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 41,370 | 80.1% | 24.75% | 24.83% | 25.22% | 100.0% | −56.6% |
| 2 | 637,420 | 59.2% | 14.02% | 14.30% | 14.89% | 99.996% | −30.3% |
| 3 | 3,835,260 | 44.1% | 9.40% | 9.81% | 10.30% | 99.993% | −19.2% |
| 4 | 15,018,570 | 33.9% | 6.88% | 7.34% | 7.73% | 99.987% | −13.6% |
| 4, with the 4-qubit table | | | | 7.35% | 7.73% | 99.994% | −13.6% |

Mean gains are over all circuits, including the ones that cannot be improved; over
the circuits that can, the best 4-op equivalent saves 30.9%, 23.7%, 21.3% and 20.3% at
1 to 4 qubits. The gain falls with n because a random 4-operation circuit on more
qubits more often acts on separate qubits, with nothing to cancel; on the circuits that
touch all 4 qubits (3,336,600), the graph matcher with the 4-qubit table reaches the
best 4-op equivalent on 100.0% (to three decimals). The window matcher reaches it on 96.8% to
98.2% of all circuits. The optimizer's mean gain exceeds that of the best 4-op
equivalent because its outputs may be longer than 4 operations: on 8.8% of the
four-qubit circuits the graph matcher's output is cheaper still, for example
`if_x c0 q0; if_z c0 q0 → s q0; if_x c0 q0; tdg q0; tdg q0` (a conditional Y as S X S†,
cheaper because a conditional gate costs more than three single-qubit gates). Every
such output is proved equal to its input.

Modeled duration on the same circuits (ASAP schedule of the Kingston median gate times,
`schedule_ps`; S and T take 0 ps, so the 31,674 circuits made only of them are left out
of the mean), with the ECC-W tables above and the duration-first ECC-K table:

| qubits | ECC-W, window | ECC-W, graph | ECC-K, window | ECC-K, graph | ECC-K graph: shorter / same / longer |
|---:|---:|---:|---:|---:|---:|
| 1 | 22.16% | 22.40% | 22.35% | 22.71% | 66.8 / 33.0 / 0.2% |
| 2 | 13.21% | 13.65% | 13.40% | 13.93% | 46.3 / 52.0 / 1.7% |
| 3 | 9.41% | 9.84% | 9.55% | 10.02% | 35.8 / 62.7 / 1.5% |
| 4 | 7.30% | 7.67% | 7.40% | 7.79% | 29.2 / 69.7 / 1.1% |

The two matchers are close here because a circuit of at most 4 operations fits in one
window, so the window matcher sees every rule instance; the gap opens on larger
circuits (below). A rewrite that lowers the serial cost can lengthen the schedule: with
the ECC-K graph matcher this happens on 0.2% to 1.7% of these circuits.

**Random dynamic circuits, 2 to 156 qubits** (`--part random`, 19 min). Pool R(n):
`benchmarks.random_dynamic(n, 6n, seed, m=2)` for seeds 5000 + i (Clifford+T gates,
mid-circuit measurements into 2 bits, resets and conditional gates, 6 instructions per
qubit, a final measurement of every qubit); 9,000 circuits. Baseline: Qiskit O3 onto
Clifford+T (the report's matched logical circuit). Mean per-circuit gain ± half-width
of the 95% t-interval; every one of the 36,000 outputs is proved equal to its input by
replaying its rewrite record. Kingston duration (mapping and ASAP schedule as in the
report) for the first 200 circuits at each n ≤ 64.

| qubits | circuits | published table, window | complete T table, window | complete T table, graph | graph − window | T-count, fault-tolerant graph | Kingston duration, graph (200 circuits) | graph longer on device |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1,000 | 12.0 ± 0.7% | 12.8 ± 0.7% | 16.3 ± 0.8% | +3.5 ± 0.4 | 345 → 118 | 18.4 ± 2.9% | 7 / 200 |
| 3 | 1,000 | 10.8 ± 0.6% | 11.2 ± 0.6% | 16.4 ± 0.7% | +5.1 ± 0.4 | 569 → 192 | 20.0 ± 2.8% | 18 / 200 |
| 4 | 1,000 | 10.2 ± 0.5% | 10.8 ± 0.5% | 16.8 ± 0.7% | +5.9 ± 0.4 | 756 → 281 | 21.7 ± 2.8% | 25 / 200 |
| 6 | 1,000 | 9.7 ± 0.4% | 10.2 ± 0.4% | 17.2 ± 0.5% | +7.0 ± 0.3 | 1,194 → 477 | 22.2 ± 2.5% | 14 / 200 |
| 8 | 1,000 | 9.0 ± 0.3% | 9.5 ± 0.3% | 17.1 ± 0.5% | +7.6 ± 0.3 | 1,578 → 648 | 22.8 ± 2.5% | 18 / 200 |
| 12 | 1,000 | 8.6 ± 0.3% | 9.0 ± 0.3% | 17.7 ± 0.4% | +8.7 ± 0.3 | 2,300 → 965 | 23.6 ± 2.3% | 19 / 200 |
| 16 | 1,000 | 7.8 ± 0.2% | 8.1 ± 0.2% | 17.4 ± 0.4% | +9.2 ± 0.3 | 3,088 → 1,247 | 22.2 ± 2.3% | 19 / 200 |
| 24 | 400 | 7.6 ± 0.3% | 7.9 ± 0.3% | 17.7 ± 0.5% | +9.7 ± 0.3 | 1,892 → 794 | 22.8 ± 2.2% | 14 / 200 |
| 32 | 400 | 7.0 ± 0.2% | 7.2 ± 0.2% | 17.5 ± 0.4% | +10.2 ± 0.3 | 2,570 → 1,081 | 21.9 ± 2.1% | 16 / 200 |
| 48 | 400 | 6.4 ± 0.2% | 6.6 ± 0.2% | 17.6 ± 0.3% | +11.0 ± 0.3 | 3,727 → 1,634 | 23.1 ± 1.7% | 9 / 200 |
| 64 | 200 | 5.9 ± 0.2% | 6.1 ± 0.2% | 17.1 ± 0.4% | +11.0 ± 0.3 | 2,491 → 1,103 | 22.6 ± 1.6% | 4 / 200 |
| 96 | 200 | 5.3 ± 0.1% | 5.6 ± 0.2% | 17.1 ± 0.3% | +11.6 ± 0.3 | 3,842 → 1,665 |  |  |
| 128 | 200 | 5.1 ± 0.1% | 5.3 ± 0.1% | 17.2 ± 0.3% | +11.9 ± 0.2 | 5,153 → 2,263 |  |  |
| 156 | 200 | 5.1 ± 0.1% | 5.4 ± 0.1% | 17.2 ± 0.3% | +11.8 ± 0.2 | 6,214 → 2,704 |  |  |

The graph matcher's gain is flat at 16% to 18% of the error weight from 2 to 156 qubits
(17.2 ± 0.3% at 156), and every circuit from 8 qubits up is improved. The window
matcher's gain falls from 12–13% to 5%: it only sees rule instances whose gates are
adjacent in the instruction list, and in a wider random circuit the gates of an
instance are more often separated by unrelated instructions. The graph matcher is
better on every one of the 3,000 circuits from 16 qubits up. On Kingston, the graph
matcher shortens the modeled duration by 18% to 24% on average; 2% to 13% of circuits
come out longer, which keeping the shorter of the two circuits (as in Section 4) removes. The
fault-tolerant table removes 56% to 66% of the T gates. The aggregate gains
(`population_random.json`, bootstrap intervals) are within 1.8 points of the means.

![gain over random circuits](figures/population_gain.png)

**Longer circuits of the small spaces** (`--part uniform`, 1.5 min). Uniform random
sequences of 8, 16 and 32 operations from the n-qubit alphabet (1,000 each), through
the full pass, certificates replayed, baseline the circuit as written:

| qubits | operations | window | graph |
|---:|---:|---:|---:|
| 2 | 8 | 27.0 ± 1.1% | 29.8 ± 1.1% |
| 2 | 16 | 41.4 ± 1.0% | 48.1 ± 0.9% |
| 2 | 32 | 53.8 ± 0.9% | 65.5 ± 0.7% |
| 3 | 8 | 19.8 ± 1.0% | 22.3 ± 1.0% |
| 3 | 16 | 29.6 ± 0.9% | 37.6 ± 0.9% |
| 3 | 32 | 38.1 ± 0.9% | 53.0 ± 0.8% |
| 4 | 8 | 14.9 ± 0.9% | 17.1 ± 0.9% |
| 4 | 16 | 23.2 ± 0.9% | 30.2 ± 0.8% |
| 4 | 32 | 29.8 ± 0.8% | 44.1 ± 0.8% |

Uniform sequences contain many redundant pairs (two resets in a row, a gate next to its
inverse), so these gains are high and grow with length; the population is artificial,
but it extends the exact table above past 4 operations.

**What the numbers claim.** For the exact part: these are the means over every circuit
of the stated size. For the sampled parts: the mean over the stated pool lies in the
interval with 95% confidence. Neither is a claim about circuits outside those
populations; the benchmark families (Sections 4 and 7) remain the evidence for
realistic programs.

## 9. Independent checks of the benchmark outputs (`verify_outputs.py`)

For each of the 100 benchmarks and each of the 12 rule pipelines, the logical output is
compared with the logical input (the matched O3 Clifford+T circuit) by three methods that
share no code. 255 distinct outputs differ from their input:

| method | what it covers | confirms |
|---|---|---:|
| rewrite-record replay (certify.py + kraus.py) | all inputs, any width | 255 / 255 |
| modular random-probe check (modcheck.py) | all quantum inputs, classical register at 0 | 253 / 255 |
| same, on the input the circuits run on, \|0…0⟩ | the 2 eleven-qubit outputs (too many branches for all inputs) | 2 / 2 |
| MQT QCEC 3.12 (dynamic-circuit transformation) | all inputs | 8 / 255 |

QCEC raised errors on the other 247: it needs each measured qubit to map to one bit and
rejects bit copies (`store`) and classical expressions in conditions, which most of these
circuits use. No method found any output unequal. Feynman path sums were planned as a
second opinion where QCEC does not decide; they were not run, because the path-sum
checker handles unitary circuits only and needs a Haskell toolchain that is not
installed here; the modular check takes that role. In addition, rerun_100.py checks
every mapped output's distribution against the ideal one (atol 1e-9).

## 10. Limitations

* Rules have at most 4 operations. New T rules on 4 or more qubits need L ≥ 5; the
  5-operation sweep at 4–5 qubits is the next experiment (an estimated several
  core-hours at 5 qubits, sharded by prefix) and was not run.
* The graph matcher matches connected left sides only, and orders any two gates on a
  common qubit (no gate-level commutation): 18 disconnected left sides of the published
  database and 44 of the 4-qubit circuits above are out of its reach.
* Objectives are serial costs. Rewrites that lower them can lengthen the scheduled
  device duration (Section 7).
* Durations are modeled; the noise simulations of the report were not redone.
* The population gains (Section 8) hold for the stated populations: every circuit of
  at most 4 operations on up to 4 qubits (exact), and the random and uniform pools
  (95% intervals). Random circuits are not real algorithms.
* The modular check fixes the classical input to 0 (as the circuits run) and, for 2
  circuits, also the quantum input; record replay covers all inputs.

## 11. Reproducing

From the repository root (times on the laptop used):

| command | time | writes |
|---|---:|---|
| `python experiments/v2/complete_coverage.py --gates clifford` | 3 min | `results/coverage_clifford.json`, `rules/clifford/` |
| `python experiments/v2/complete_coverage.py --gates clifford+t` | 6 min | `results/coverage_clifford_t.json`, `rules/clifford_t/` |
| `python experiments/v2/complete_coverage.py --gates clifford+t --n-qubits 4` | 7 min | `results/coverage_clifford_t_4q.json`, `rules/clifford_t_4q/` |
| `python experiments/v2/independent_check.py --gates clifford` (and `clifford+t`) | 5 s each | `results/independent_check_*.json` |
| `python experiments/v2/census_full.py --gates clifford+t` (and `clifford`) | 7 min | `results/census_*.json`, `.csv.gz` |
| `python experiments/v2/audit_published.py` | 22 min | `results/audit_published.json` |
| `python experiments/v2/matcher_reach.py` | 1 min | `results/matcher_reach.json` |
| `python experiments/v2/rerun_100.py --workers 3` then `analyze_rerun.py` | 2 min | `results/rerun_100.csv`, `rerun_100_summary.json` |
| `python experiments/v2/verify_outputs.py --workers 3` | 2 min | `results/verify_outputs.csv`, `verify_outputs_summary.json` |
| `python experiments/v2/large_circuits.py --device --workers 3` | 6 min | `results/large_circuits.json` |
| `python experiments/v2/scaling.py --part universe` | 10 min | `results/scaling_universe.json` |
| `python experiments/v2/scaling.py --part rules4` | 3 min | `results/scaling_rules4.json` |
| `python experiments/v2/population.py --part exhaustive` | 10 min | `results/population_exhaustive.json` |
| `python experiments/v2/population.py --part random` | 19 min | `results/population_random.json`, `.csv.gz` |
| `python experiments/v2/population.py --part uniform` | 1.5 min | `results/population_uniform.json`, `.csv.gz` |
| `python experiments/v2/figures.py` | seconds | `figures/*.png` |

The rule tables are gzipped JSON in the format of `experiments/rules/copy_aware/` with
an extra `objective` field; `DynamicRulesPass(path, matcher="graph")` reads them
directly. The independent check needs the per-circuit arrays the coverage runs write to
`experiments/checkpoints/v2/` (not committed; about 50 MB).
