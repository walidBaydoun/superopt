# superopt 2.0: experiments

Three extensions of the published system (report in `report/final/`), each with the
code that produced its numbers. Everything here runs on a laptop (results below are
from a 24-thread Windows machine with 16 GB of memory, Python 3.12; Section 13 ran on a
Linux cloud machine and is compared only with its own baseline). Nothing in the
published pipeline changed behaviour: the window matcher is still the default, and the
published 100-benchmark numbers are reproduced exactly (Section 4).

| Extension | What it adds | Main modules |
|---|---|---|
| 1. T and T† | Clifford+T gate set with exact verification over Z[ω], ω = e^{iπ/4} | `zeta8.py`, `space.py`, `verifier.py` |
| 2. Complete coverage | every enumerated circuit put in its exact class; complete rule tables | `classes.py`, `complete.py` |
| 3. Beyond 3 qubits | rules at 4 qubits with T; proofs that do not depend on the enumeration width; outputs proved equal at any width; a matcher that finds rules the window misses | `modular.py`, `kraus.py`, `certify.py`, `graph_rewrite.py` |
| Checks | independent whole-circuit check of benchmark outputs | `modcheck.py` |
| Search mode | beam search over window replacements on the modeled Kingston schedule, optionally with alternative equal pieces | `search_rewrite.py`, `alternatives.py` |
| Search after routing | the search mode inside Qiskit's O3 after routing, on Kingston's couplers and per-coupler times | `physical_search.py` |
| Joint search | proved versions of the circuit times many of Qiskit's mappings, ranked and kept by device time | `mapping_search.py` |
| Time router | a router that places SWAPs by device time and rewrites while it routes, inside the joint search | `time_router.py`, `time_search.py` |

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
  most 2/p per probe (Schwartz–Zippel), provided their difference is not 0 modulo p; 4
  probes with p = 23,068,673 give (2/p)⁴, about 6·10⁻²⁹, per pair of channels. The proviso
  holds for circuits of at most 5 operations, the longest grouped here: each operation has
  at most one Hadamard, so 2⁵ times the difference of two channel entries is in Z[ω] and
  each of its four conjugates is at most 64 in size. Its norm is an integer of at most
  64⁴ = 16,777,216 < p, and p would have to divide it. The bound of 64 holds because each
  conjugate of a channel is again the channel of a real circuit, the same one with every S and T
  replaced by one fixed odd power of itself (k = 1, 3, 5 or 7), so its entries have size at most 1
  and two of them differ by at most 2. The same bound covers the contexts that discard a bit,
  since a channel followed by forgetting a bit is still a channel. (The argument follows Lemma 4 of
  Chuklanov, arXiv 2611.12049; our version has not been checked by a second person. At 6
  operations the bound exceeds p, so a larger prime is needed.) Grouping only proposes:
  every rule taken from it is proved with kraus.py, so a collision could hide a rule but
  not make a wrong one.
* **certify.py**: the rewrite pass emits a record of its rewrites (positions, the moved
  instructions, the right side, the discarded bit). An independent checker replays it:
  the reordering may only exchange commuting instructions (same order on every qubit,
  same writes on every bit, every read between the same two writes), the right side may
  only use the window's wires, the window and the right side must be proved equal with
  kraus.py, a discarded bit must be overwritten by a measurement before it is read, and
  the replay must give exactly the output. This proves the output equal to the input at
  any width, T included, in time linear in the number of rewrites. Rewritten bodies of
  `if_else` blocks carry nested records.

**Related work.** Neither finite-field evaluation nor a check attached to each output is
new. Chuklanov evaluates Clifford+T circuits in a finite field to compare circuit
generators at every size (no mid-circuit measurement, no rule discovery). Queso (arXiv
2211.09691, PLDI 2023) groups circuits by one random evaluation with the same Schwartz–Zippel
argument, over the complex numbers and for unitary circuits, and keeps the rules with that
probabilistic guarantee; here each rule is then proved. AlchemQ (arXiv 2609.19160) attaches
a recheckable certificate to each output, for unitary circuits. qlin (arXiv 2611.19618)
checks each output for dynamic circuits, with a checker proved sound in Lean, at any width
and with any gate, T included. So neither is new here. The difference is what is checked.
qlin's checker treats gates as symbols and confirms that operations were only moved into,
out of or between conditionals, or dropped because a condition is known; its outputs with
gates in place of feed-forward are checked by simulation, apart from a Lean theorem for one
control bit and one gate. The checker here replays rewrites that change gates, measurements,
resets and conditionals, and proves each replaced piece equal in exact arithmetic, but it has
no machine-checked proof itself. Others prove the optimizer instead of each output: VOQC
(arXiv 1912.02250) and Giallar (arXiv 2205.00661), both with some rewrites around
measurement, and QPPM (arXiv 2610.31694) for Pauli measurements with feedback.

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

"Complete" means every circuit over the gate set up to the stated number of operations,
qubits and bits. Where the grouping is modular, it also means up to the collision chance in
Section 1.

**Related work.** Taking rewrite rules from an exhaustive enumeration is not new. Quartz
(PLDI 2022, doi 10.1145/3519939.3523433) generates every circuit up to a size, up to
redundancy, and proves its rules with an SMT solver; Queso does it faster and adds rules with
unknown gates between their parts; tzap (arXiv 2612.08014) builds exact Clifford+T tables.
All three are for unitary circuits. To our knowledge, these are the first rewrite rules taken
from a complete enumeration of short circuits that include measurement, reset, feed-forward
and T. Quartz and Queso have rules for arbitrary rotation angles, which we do not.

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
and beyond start at L = 5: Section 9 finds 3,458 of them.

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

## 9. Rules with five operations, and duration-only runs (`five_ops.py`)

Everything in this section measures time only: the modeled Kingston duration (serial or
ASAP-scheduled, with the median gate times of `ecc_dual.D`, T and S being virtual).

**The search.** Every circuit of up to 5 operations, 168,751,485 at 3 qubits and
931,151,403 at 4, is grouped into classes by the modular fingerprints of Section 5.
Holding the probe states of the 1.1 million 4-qubit classes first reached at length 4
would take 18 GB, so `superopt/deep.py` stops `ModularPartition` one level early,
recomputes each length-4 state from its parent, and fingerprints its 62 children in
12 processes: 68,428,160 fingerprints (11 min) instead of 931 million, giving 19,812,988
new classes. Nothing is stored per circuit of length 5; every later pass streams over
the length-4 prefixes. A new rule has a left side of exactly 5 operations that is
canonical (one per relabeling orbit), connected (the graph matcher only matches
connected sets), minimal (neither its first 4 nor its last 4 operations can be
shortened by a circuit of at most 4 operations on their wires, so no 4-operation rule
applies to either window), and strictly shortened in serial duration by the top-ranked equivalent
circuit of at most 5 operations on its wires (in a context where a bit is discarded
afterwards, strictly shorter than the best without discarding, since the pass tries
plain rules first). An optimum has no improvable window, so only
the length-5 circuits whose first and last 4 operations are each top-ranked need to be
considered as right sides (0.8 million at 4 qubits in the plain context). On small spaces the search
returns exactly what a brute-force evaluation of the same definition over every
circuit returns (`tests/test_deep.py`).

| qubits | circuits ≤ 5 ops | classes | new rules (plain / discard c0 / c1) | table entries | time |
|---:|---:|---:|---:|---:|---:|
| 3 | 168,751,485 | 3,578,505 | 458,508 (273,022 / 73,709 / 111,777) | 665,820 | 3 min |
| 4 | 931,151,403 | 20,972,375 | 506,879 (304,779 / 79,375 / 122,725) | 727,325 | 19 min |

Every new rule is proved exactly with a Kraus-Gram certificate (965,387 proofs, 3 min
in all). At 4 qubits, the new rules on at most 3 qubits are exactly the 3-qubit new
rules, with the same optimal durations (Lemma 1); 48,371 use all 4 qubits, 3,458 of
them with T, e.g. `t 0; cx 0 1; measure 0 0; if_z c0 2; if_z c0 3 → cx 0 1; cx 2 3;
measure 0 0; if_z c0 3; cx 2 3` (3.61 → 3.28 µs). A new rule saves 0.74 µs of serial
duration on average. The tables are `rules/clifford_t{,_4q}/ecc_kingston5_rules.json.gz`
(the complete 4-operation ECC-K table plus the new rules). `superopt/packed_table.py`
holds a table of this size with integer keys; the matchers give identical outputs with
it.

**The 100 benchmarks** (`--part benchmarks`, 36 s). Same suite, preprocessing, Kingston
mapping and checks as `rerun_100.py` (every output's distribution, every rewrite window,
every record replayed). Duration reduction against matched O3:

| pipeline | mean | median | shorter / same / longer |
|---|---:|---:|---:|
| published ECC-K table, window | 7.2% | 2.3% | 72 / 22 / 6 |
| complete 3-qubit table (≤ 4 ops), graph | 15.0% | 9.2% | 76 / 18 / 6 |
| + 5-operation rules, graph | 14.8% | 12.0% | 78 / 16 / 6 |
| complete 4-qubit table (≤ 4 ops), graph | 15.2% | 8.1% | 81 / 12 / 7 |
| + 5-operation rules, graph | 15.2% | 12.0% | 85 / 10 / 5 |

With the 4-qubit tables, the 5-operation rules make 20 benchmarks shorter, 68 the same
and 12 longer than the 4-operation table, and the 100 durations add up to 1.1% less.
The gain on realistic programs is small: most of what a rule pass can remove there is
found by rules of 4 operations.

**Every circuit of up to 5 operations** (`--part census`, 1 h). One circuit per
relabeling orbit (23,096,163 orbits at 4 qubits), weighted by the orbit's size, so the
means are over every circuit; scheduled duration before and after the rule pass alone
(plain rules), circuits of zero duration excluded:

| qubits | circuits | 4-op table, window | 4-op table, graph | 5-op table, graph | reaches the ≤ 5-op serial optimum (4-op → 5-op graph) |
|---:|---:|---:|---:|---:|---:|
| 1 | 579,194 | 27.47% | 28.32% | 28.80% | 97.73% → 99.60% |
| 2 | 17,847,788 | 16.85% | 17.96% | 18.16% | 98.58% → 99.65% |
| 3 | 168,751,484 | 12.15% | 13.09% | 13.18% | 99.37% → 99.84% |
| 4 | 931,151,402 | 9.51% | 10.28% | 10.34% | 99.68% → 99.91% |

The 5-operation rules close most of the gap to the optimum of serial duration among
circuits of at most 5 operations; the duration gain itself grows by only 0.48 points
at 1 qubit and 0.06 at 4, because 4-operation rules already find most of it. 10% to 12%
of circuits at 3 and 4 qubits end below that optimum, through outputs longer than 5
operations. Checks: every output of at most 5 operations is in its input's class
(115,723,796 outputs), outputs longer than 5 are proved with Kraus-Gram certificates
(all at 1 and 2 qubits, a 5% random sample at 3 and 4: 1,609,662 proofs), a random
sample of 20,000 optima per space is proved, and 20,000 random circuits per space give
the same result as their orbit's representative for every pipeline.

**Random circuits up to 156 qubits** (`population.py --part time`, 2.2 h). 1,000
`random_dynamic(n, 6n)` circuits at each of the 14 sizes (seeds 7000 onward, a pool
apart from part `random`), Qiskit O3 onto Clifford+T, each pipeline, then every output
mapped to Kingston (best of 3 seeds); all 42,000 rule-pass outputs certified. Mean
reduction of the device duration against matched O3, 95% interval:

| qubits | published table, window | 4-qubit table (≤ 4 ops), graph | + 5-op rules, graph | 5-op minus 4-op |
|---:|---:|---:|---:|---:|
| 2 | 13.9 ± 1.1% | 17.5 ± 1.3% | 18.4 ± 1.3% | +0.9 ± 0.4 |
| 4 | 13.6 ± 1.0% | 20.1 ± 1.2% | 21.3 ± 1.2% | +1.2 ± 0.4 |
| 8 | 12.3 ± 0.9% | 21.3 ± 1.1% | 22.1 ± 1.1% | +0.8 ± 0.5 |
| 16 | 9.9 ± 0.7% | 23.9 ± 1.0% | 24.6 ± 1.0% | +0.7 ± 0.4 |
| 32 | 6.3 ± 0.6% | 24.9 ± 0.8% | 25.7 ± 0.8% | +0.8 ± 0.4 |
| 64 | 2.6 ± 0.6% | 23.7 ± 0.7% | 24.2 ± 0.7% | +0.5 ± 0.5 |
| 128 | −1.9 ± 0.5% | 21.8 ± 0.6% | 22.9 ± 0.6% | +1.1 ± 0.4 |
| 156 | −3.3 ± 0.5% | 21.4 ± 0.5% | 21.9 ± 0.6% | +0.5 ± 0.4 |

(All 14 sizes are in `results/population_time.json`.) With the graph matcher, the device
duration drops by 17.5% to 24.9% at every size (18.4% to 25.7% with the 5-operation
rules); the 5-operation rules add 0.5 to 1.3 points, with a 95% interval above zero at
every size. The published window pass makes
circuits from 128 qubits up longer on the device. The 5-operation table costs time:
the pass takes 5.4 s instead of 1.8 s at 156 qubits.

![duration, five-operation rules](figures/five_ops_time.png)

**The census of Section 8 without relabeling orbits** (`--part direct`, 13 min). All
19,532,620 circuits of 1 to 4 operations on 1 to 4 qubits are each rewritten
themselves, instead of one circuit per relabeling orbit. With the 3-qubit ECC-K table,
window and graph matchers, the mean and aggregate reductions of scheduled duration
equal those of Section 8 at every length and every qubit count, to all 3 decimals
reported (`results/population_direct.json`, `vs_orbit_census`). Over all circuits of up
to 4 operations:

| qubits | circuits | 3-qubit table, window | 3-qubit table, graph | 5-op table, graph |
|---:|---:|---:|---:|---:|
| 1 | 41,370 | 22.35% | 22.71% | 22.71% |
| 2 | 637,420 | 13.40% | 13.93% | 13.94% |
| 3 | 3,835,260 | 9.55% | 10.02% | 10.04% |
| 4 | 15,018,570 | 7.40% | 7.79% | 7.81% |

Outputs are checked as in the census above (56,766,336 class checks, 130,579 proofs).
The orbit weighting was therefore exact, not an approximation: the earlier label
sample (79,904 circuits) found no differences, and the full run finds none either.

## 10. Independent checks of the benchmark outputs (`verify_outputs.py`)

For each of the 100 benchmarks and each of the 12 rule pipelines, the logical output is
compared with the logical input (the matched O3 Clifford+T circuit) by three methods that
share no code. 255 distinct outputs differ from their input:

| method | what it covers | confirms |
|---|---|---:|
| rewrite-record replay (certify.py + kraus.py) | all inputs, any width | 255 / 255 |
| modular random-probe check (modcheck.py) | all quantum inputs, classical register at 0 | 253 / 255 |
| same, on the input the circuits run on, \|0…0⟩ | the 2 eleven-qubit outputs (too many branches for all inputs) | 2 / 2 |
| MQT QCEC 3.12 (dynamic-circuit transformation) | all inputs | 8 / 255 |
| MQT QCEC 3.12 on deferred-measurement forms (`qcec_check.py`, below) | all inputs | 203 / 314 |

QCEC raised errors on the other 247: it needs each measured qubit to map to one bit and
rejects bit copies (`store`) and classical expressions in conditions, which most of these
circuits use. No method found any output unequal. Feynman path sums were planned as a
second opinion where QCEC does not decide and were left out: Feynman's checker decides
whether two circuits are the same unitary, while these circuits measure, reset and
discard qubits, so the question is whether they are the same channel, and correct
outputs fail the unitary test (QCEC's unitary check of the lowered circuits says
"not equivalent" on 267 of the 314 benchmark outputs below, all of them equal channels).
Exact random-input simulation takes that role (below). In addition, rerun_100.py checks
every mapped output's distribution against the ideal one (atol 1e-9).

**MQT QCEC as an outside check** (`qcec_check.py`). QCEC's own transformation rejects
these circuits, so each one is first rewritten into gates only (`superopt/deferred.py`):
every bit becomes a qubit holding its value, a measurement is a CX onto a fresh qubit, a
reset gives the qubit a fresh |0⟩ one, and an if is the branch's gates controlled on the
bits it reads (a condition on more than 3 bits, such as a 31-bit parity, is first
computed onto a fresh qubit). `tests/test_deferred.py` proves, by dense computation over a
basis of inputs, that the lowered circuit with its discarded qubits traced out is the
same channel as the original, on 40 random circuits and 5 many-bit conditions.

Two lowered circuits can be different unitaries even when the dynamic circuits are the
same channel, because they discard different things (a rewrite that removes a reset or
a measurement whose bit is overwritten). So QCEC is asked a question that is equivalent
to channel equality: 4 extra input qubits per data qubit choose its input among |0⟩,
|1⟩, |+⟩, |−⟩, |+i⟩, |−i⟩ and its readout among Z, X and Y (`deferred.tomography_form`),
the discarded qubits are marked as garbage, and QCEC's partial equivalence checks that
the output probabilities agree for every computational-basis input. The inputs span all
operators on the data qubits and Z, X, Y readouts of every qubit determine each output
state, so this holds exactly when the two circuits are the same channel; a
`not_equivalent` verdict would be a counterexample. Two QCEC requirements matter: the
ancillary and garbage qubits must be the last qubits (otherwise its partial equivalence
gives wrong answers), and QCEC's time limit is cooperative, so each check runs in its own
process that is killed at the limit. On 30 random pairs (12 of them unequal channels) and
6 hand-made ones (a Z hidden behind a measurement, a reset replaced by a conditional X,
a bit measured twice), QCEC's verdict equals a dense computation of both channels.
QCEC's exact unitary check of the lowered circuits, run first, proves the pair when it
succeeds (it implies channel equality).

Every distinct rewritten output is checked: 1 min per check, then 5 min for the
benchmark outputs that ran out of time. As a control, every output QCEC proves equal is
also checked with one extra X on a data qubit at the end, which QCEC must report unequal.

| outputs | distinct changed | proved equal | not decided in time | unequal | control caught |
|---|---:|---:|---:|---:|---:|
| 100 benchmarks, 15 pipelines | 314 | 203 | 111 | 0 | 203 / 203 |
| random circuits, 5 per size, 2–156 qubits, 3 pipelines | 181 | 32 | 149 | 0 | 32 / 32 |
| large circuits (Section 7) + 5-op table, 11 pipelines | 199 | 21 | 178 | 0 | 21 / 21 |

What QCEC decides depends on the number of data qubits, not on depth. Every benchmark
output up to 5 qubits is proved (144 of 144), 41 of 51 at 6 qubits, 18 of 119 at 7 to 11;
every random output at 2 to 4 qubits (25) and 7 of 11 at 6, none from 8 qubits on; all
20 repetition-code outputs (5 qubits, up to 64 rounds, 395 qubits after lowering), and 1
other large output. Wider circuits need 4 selector qubits per data qubit and the
construction checker builds the whole function of both circuits; QCEC runs out of time
or reports no information. Undecided outputs remain proved by their rewrite certificates.

**Exact random-input simulation of what QCEC did not decide** (`random_sim_check.py`).
Each of the 438 outputs QCEC left undecided is compared with its input by the modular
check (`modcheck.py`: the channel on a random input with random read-outs, computed
exactly modulo a prime; a difference is missed with probability below 1e-6 per probe, two
probes). It tries a random operator input (all quantum inputs at once), then random
rank-one inputs, then only the input the circuits run on, |0…0⟩ (whole output state,
coherences included), and skips a mode whose single state would not fit in 1.5 GB; each
check is stopped after 5 min. As for QCEC, every pair found equal is checked again with an
extra X on a data qubit, which must come out unequal.

| outputs QCEC did not decide | all | equal, every input | equal on \|0…0⟩ | too wide | unequal | control caught |
|---|---:|---:|---:|---:|---:|---:|
| 100 benchmarks (6–11 qubits) | 111 | 108 | 3 | 0 | 0 | 111 / 111 |
| random circuits (6–156 qubits) | 149 | 19 | 22 | 108 | 0 | 41 / 41 |
| large circuits (7–156 qubits) | 178 | 22 | 26 | 130 | 0 | 48 / 48 |

Every output up to 9 qubits is decided for every input (147 of 147). Of the 56 at 11 to
16 qubits, 2 are decided for every input, 51 on |0…0⟩, and 3 (at 16 qubits) have too many
branches; none from 17 qubits on fits (too many branches, or one state past 1.5 GB). So
every distinct benchmark output is now decided by QCEC (203) or by the simulation (111),
and 238 random and large outputs, of 16 qubits and more, rest on their certificates alone.

## 11. Search mode: beam search over window replacements (`search_mode.py`)

**Why.** The greedy matcher applies, root by root, the rewrite that most lowers the
*serial* duration (the sum of gate times). What is measured is the *scheduled* duration,
where gates on different qubits overlap, and a greedy choice is never undone. With the
5-operation table, 5 of the 100 benchmarks end longer than Qiskit O3: on the dynamic GHZ
circuits the matcher turns a reset of a fresh qubit (which the mapping step removes for
free) into a measurement on the critical path, 5.5 µs → 10.0 µs.

**What** (`superopt/search_rewrite.py`, `DynamicRulesPass(table, matcher="search")`):

* Objective: the modeled Kingston schedule of the logical circuit, with the rules of
  `hardware.duration` (a measurement waits for its qubit and bit; a conditional starts
  600 ns after its bit is ready; a reset of a qubit nothing has touched yet is free,
  since the mapping step removes it), then serial duration, then error weight. Routing
  is not modeled.
* Moves: window replacements from the exact database, the same table the greedy run
  uses (complete 4-qubit Clifford+T ECC-K table plus every minimal 5-operation rule): a
  convex set of at most 5 instructions on at most 4 qubits is replaced by its fastest
  equal circuit. Optionally also by other equal circuits that suit the schedule better
  (alternative pieces, below).
* Windows: the instruction list is cut into windows of 8; each is processed together
  with up to 5 reopened instructions per wire from the circuit built so far, chosen so
  that the part stays convex (later instructions that depend on it, and do not lead back
  into it, move after it).
* Search: a beam of 4 circuits is carried from window to window; inside a window a
  local beam of 4 applies rewrites and keeps the best children even when they are longer
  than their parent, so a rewrite that lengthens the schedule can be kept when a later one
  pays it back; the 3 best local results of each circuit become successors. A pass keeps
  its best final circuit only if it is shorter than the pass's input; passes repeat over
  two window orders (list order, schedule order) and two offsets until four in a row
  change nothing.
* Proof: the chosen rewrites are replayed on the input's dependency graph, so the pass
  writes the same record as the greedy matcher; `certify.Checker` replays every record
  and every window is re-proved exactly (`reverify.check_windows`). On the benchmarks,
  every mapped output's distribution also equals the ideal one. `tests/test_search_rewrite.py`
  checks the schedule model and, on 30 random circuits, that the output is the same
  channel as the input (dense computation) and never longer in the model. If the chosen
  rewrites do not replay (a set that is convex in the search's local view is not convex
  in the whole circuit, a discarded bit is live there, or a set comes in an order in which
  its rule does not hold, below), the pass is dropped and its input kept, so nothing
  unproved is ever written; how often this happened is in the results.
* The search keeps its own instruction lists (in time order) and the replay works on the
  input's list, and the two can place a right side differently around an instruction it
  does not touch. When that right side writes a bit its left side only read, a later set
  can come in a different order in the circuit than in the search's list, and its rule need
  not hold in that order. The replay therefore compares each set's order in the circuit
  with the search's (per wire, as `certify.py` does); where they differ beyond swaps of
  commuting neighbours, the rule is proved again in the circuit's order with the
  certificate checker's own exact proof, and the pass is dropped if it does not hold.
  Before this check, such a record stopped the run at the certificate check (random
  circuit 156 qubits, seed 7034, with alternative pieces); no published output was
  affected, since every published output passed that check.
* Ties between equally good circuits are broken by the circuits themselves (their
  instruction lists), and the candidate sets of each node are enumerated in circuit order,
  so a rerun gives the same output and the same record. (A first version broke ties by the
  order moves were generated in, which follows Python's set iteration and changed between
  runs: 21 of 1,400 random circuits came out with a different modeled schedule on a rerun.
  A second still enumerated the candidate sets in set order, by object address; that left
  the search with alternatives irreproducible, with different outputs on 2 of 3 circuits
  at 64 qubits from run to run. Every number in this section, the settings runs included,
  is from the code with both fixes; on another machine (Linux, same package versions) the
  rule passes gave the same instruction counts and modeled schedules on the 100 benchmarks
  and on 58 random circuits of 156 qubits, for all four pipelines.)
* Settings were chosen on random circuits with seeds apart from every evaluation
  (`--part tune`, seeds 9000 + i). On the final code, every setting tried beats the greedy
  matcher's modeled schedule at 3, 8, 32, 64 and 128 qubits and loses at 5 (at most 24.9%
  vs 27.3%); at 16 every setting but one (window 4, 3 reopened, 27.3% vs 28.2%) beats it.
  No setting is best at every size, and settings differ by up to 4 points.

**Alternative equal pieces** (`alternatives.py`, `SearchRewriter(alternatives=...)`). The
table gives one replacement per piece: the member of its class with the lowest serial
duration. On the schedule another member can be better, one that costs as much or a
little more in total but puts its work on other wires or finishes one wire earlier.
`alternatives.py` lists such members for every canonical circuit of 2 to 4 operations on 4
qubits and 2 bits, from the complete exact partition of all 15,018,571 circuits of at most
4 operations (1,159,387 classes): for a piece on wires m, the members of its class on
wires within m that come first by makespan, by the sum of the wires' finish times, or by
the finish time of one wire (finish times with every wire ready at 0, the search's
schedule rules), kept when the piece itself does not dominate them (no wire later, no
more serial duration or weight) and no other kept member does. 248,421 of the 440,876
canonical pieces get alternatives, 317,795 in all (20 minutes, 3 GB). Members of a class
are exactly equal as channels (`classes.py` decides every merge by exact comparison);
every rewrite the search applies is proved again by the certificate, and
`tests/test_search_rewrite.py` proves 300 sampled pieces' alternatives with `kraus.py`.

A move to an alternative needs no serial gain; it is judged by the schedule. On every
fifth benchmark (20), the evaluated setting (below) made 159 moves without serial gain
(and 164 with): 92 involve a measurement, 58 only reorder the same operations, 64 trade a
CX for a conditional gate or back. Typically they let a long measurement (2.3 µs) overlap
other work: a measurement commutes with a CX on its qubit as control, and after it the CX
can become a conditional X on the bit (`measure 1 0; cx 1 0` → `cx 1 0; measure 1 0`, `measure 0 0; cx 0 1` →
`measure 0 0; if_x 0 1`). The table never proposes these, as they do not lower the sum of
gate times.

How these moves are allowed was chosen on the tuning seeds (`--part tune_alt`, 4 circuits
per size; modeled logical schedule, mean reduction against O3, and mean run time):

| qubits | search | every alternative, full beam | taken only if shorter, full beam | every alternative, depth 4 | taken only if shorter, one candidate |
|---:|---:|---:|---:|---:|---:|
| 3 | 25.5% (0.06 s) | 25.6% (0.4 s) | 25.5% (0.09 s) | 25.5% (0.2 s) | 25.5% (0.03 s) |
| 8 | 25.4% (0.09 s) | 36.6% (6.9 s) | 36.7% (3.1 s) | 36.7% (2.7 s) | 36.7% (0.3 s) |
| 16 | 31.4% (0.4 s) | 47.0% (25 s) | 41.8% (9.8 s) | 42.7% (9.0 s) | 44.8% (1.1 s) |
| 32 | 30.9% (1.0 s) | 52.6% (111 s) | 52.0% (29 s) | 52.1% (45 s) | 53.7% (4.6 s) |
| 64 | 30.5% (3.0 s) | 63.0% (287 s) | 64.5% (115 s) | 61.3% (71 s) | 61.9% (9.7 s) |

The last setting keeps most of the gain (it is the best at 8 and 32 qubits and within 2.6
points of the best elsewhere) at under a twentieth of the run time of the first
alternatives setting and under a sixth of the other two from 8 qubits up, and is the one
evaluated below (`search_alt`: alternatives taken only when they shorten the local part, beam
widths 1).
A first benchmark run with every alternative and the full beam reached 27.8% mean (median
30.4%) at 7.1 s per circuit, 72 times greedy's run time.

All pipelines run on the same circuits in the same worker, one after the other (12
workers in parallel); run time is the rule pass alone (mapping is the same final step for
all and is not included). Kingston duration after mapping, reduction against the
matched O3 circuit.

**The 100 benchmarks** (`--part benchmarks`, 33 s). The greedy rows equal Section 9's
run of the same pipeline on all 100 benchmarks.

| pipeline | mean | median | total | shorter / same / longer than O3 | run time, mean (median) |
|---|---:|---:|---:|---:|---:|
| greedy, 5-operation table, graph matcher | 15.1% | 12.0% | 19.4% | 85 / 10 / 5 | 0.05 s (0.03 s) |
| search | 20.1% | 19.4% | 23.5% | 88 / 12 / 0 | 0.20 s (0.05 s) |
| search without beam (widths 1) | 19.7% | 19.3% | 22.9% | 86 / 13 / 1 | 0.05 s (0.03 s) |
| search with alternative pieces (one candidate, strict) | 25.3% | 27.8% | 29.1% | 93 / 6 / 1 | 0.29 s (0.18 s) |

Against greedy, the search is shorter on 30 benchmarks, the same on 55 and longer on 15
(mean +5.0 ± 3.3 points; total duration 5.1% lower). In its own model it is longer than
greedy on only 3 of those 15; the other 12 are mapping effects (the model has no
routing: an output whose interactions the heavy-hex lattice cannot host directly gets
SWAPs; in a first version, teleport_chain_2's output coupled three qubits in a triangle
and routing gave it 10 CZ against greedy's 6). Taking the shorter of the two outputs on the device costs one more
mapping and gives 20.8% (90 / 10 / 0).
With alternative pieces the search is shorter than without on 63 benchmarks, the same on
28 and longer on 9 (mean +5.2 ± 1.9 points, total duration 7.4% lower), and shorter than
greedy on 62 and longer on 12 (3 of them longer in the model; mean +10.2 ± 3.6 points over
greedy, total duration 12.1% lower, at 6.0 times greedy's run time); 1 benchmark ends
longer than O3 (random_n4_d24_s105; greedy: 5, search: 0).

**Random circuits from 2 to 156 qubits** (`--part random --per-size 100`, 40 min): the
first 100 circuits of each size of `population.py --part time`; the greedy rows equal that
run on 1400 / 1400. Mean reduction against O3; the differences are against greedy, with
95% t-intervals; run times in seconds per circuit (greedy / search / search with alternatives).

| qubits | greedy | search | difference | with alternatives | difference | alternatives vs search: shorter / same / longer | run time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 16.7% | 18.7% | +2.0 ± 1.7 | 21.8% | +5.1 ± 2.6 | 27 / 70 / 3 | 0.01 / 0.01 / 0.01 |
| 3 | 16.0% | 18.4% | +2.4 ± 1.6 | 23.4% | +7.4 ± 2.7 | 48 / 46 / 6 | 0.01 / 0.03 / 0.04 |
| 4 | 18.4% | 21.6% | +3.2 ± 1.4 | 25.6% | +7.2 ± 2.5 | 56 / 33 / 11 | 0.02 / 0.06 / 0.11 |
| 6 | 21.7% | 26.0% | +4.3 ± 2.0 | 32.3% | +10.6 ± 3.0 | 63 / 20 / 17 | 0.04 / 0.13 / 0.25 |
| 8 | 21.9% | 26.7% | +4.8 ± 2.2 | 33.8% | +11.9 ± 2.5 | 72 / 8 / 20 | 0.06 / 0.20 / 0.48 |
| 12 | 23.3% | 27.3% | +4.1 ± 1.9 | 36.7% | +13.4 ± 2.7 | 79 / 3 / 18 | 0.09 / 0.28 / 0.86 |
| 16 | 23.9% | 26.7% | +2.9 ± 1.6 | 39.7% | +15.8 ± 2.7 | 86 / 1 / 13 | 0.14 / 0.49 / 1.51 |
| 24 | 25.3% | 29.8% | +4.5 ± 1.9 | 44.6% | +19.4 ± 2.5 | 89 / 0 / 11 | 0.27 / 0.83 / 3.13 |
| 32 | 25.4% | 28.9% | +3.4 ± 1.7 | 46.3% | +20.8 ± 2.4 | 92 / 0 / 8 | 0.30 / 0.91 / 3.57 |
| 48 | 26.7% | 29.4% | +2.7 ± 1.7 | 50.7% | +24.1 ± 2.0 | 100 / 0 / 0 | 0.54 / 1.57 / 6.86 |
| 64 | 23.9% | 26.9% | +3.0 ± 1.7 | 51.1% | +27.2 ± 1.8 | 100 / 0 / 0 | 1.43 / 4.21 / 17.06 |
| 96 | 25.4% | 27.7% | +2.3 ± 1.6 | 53.3% | +27.9 ± 1.8 | 100 / 0 / 0 | 1.90 / 5.68 / 21.37 |
| 128 | 23.7% | 25.4% | +1.6 ± 1.4 | 54.5% | +30.8 ± 1.8 | 100 / 0 / 0 | 2.77 / 8.23 / 32.02 |
| 156 | 23.1% | 24.4% | +1.3 ± 1.3 | 56.0% | +32.8 ± 1.7 | 100 / 0 / 0 | 3.65 / 10.95 / 37.39 |

Over all 1,400 circuits: greedy 22.5%, search 25.6% (+3.0 ± 0.5 points over greedy,
2.99 times its run time), search with alternatives 40.7% (+18.2 ± 0.8 points over
greedy, +15.1 ± 0.7 over the search, 11.1 times greedy's run time). Longer than O3: greedy
82, search 33, with alternatives 25 circuits. Without the beam the search gets 25.4% at
0.95 times greedy's run time. The search's difference over greedy is above zero at every
size up to 128 qubits; at 156 the interval includes zero, and per circuit the search loses
to greedy often on wide circuits (36 of 100 at 156 qubits), where mapping adds most and
the model, which has no routing, is furthest from the device. With alternatives the
difference over the search is above zero at every size, and from 48 qubits up it is
shorter on every circuit. Passes dropped because their rewrites did not replay on the
whole circuit: 7, one each on 7 circuits with alternatives (at 48, 96, 128, 128, 156, 156
and 156 qubits): 4 because a set came in an order in which its rule does not hold, 2
because a set was not convex and 1 because a discarded bit was live; none without
alternatives and none on the benchmarks.

**What the gain comes from.** Without the beam (one circuit, one local candidate) the
search keeps most of its gain: 25.4% on the random circuits and 19.7% on the benchmarks,
at 0.95 and 1.05 times greedy's run time. The gain comes mainly from optimizing the
schedule instead of the serial sum, with repeated window passes; the beam adds 0.2 to 0.5
points on average. The alternative pieces add the most, and more on wider circuits (from
+3.1 points over the search at 2 qubits to +31.5 at 156): a moved measurement or a
conditional gate in place of a CX lets a long measurement overlap work on other wires, and
wider circuits have more such work. Their run time grows with width as well, to
37 s per circuit at 156 qubits.

**Every circuit of up to 4 operations** (`census_search.py`, 11 min, 4 workers at low
priority). The census of Section 9 (all 19,532,620 circuits of 1 to 4 operations on 1 to
4 qubits and 2 bits), one circuit per relabeling orbit (991,245) counted with the
orbit's size, each circuit rewritten alone by greedy, the search and the search with
alternatives, all three with the same table (4-qubit ECC-K with the 5-operation rules).
Durations under the device's rules (`search_rewrite.schedule`, the rules of
`hardware.duration`: a conditional starts T_FF after its bit is ready and leaves the bit
free), mean reduction per circuit and the share of circuits made longer:

| qubits | circuits | greedy | search | search with alternatives | longer: greedy / search / alternatives |
|---:|---:|---:|---:|---:|---:|
| 1 | 41,370 | 26.82% | 27.03% | 29.70% | 0.37% / 0 / 0 |
| 2 | 637,420 | 14.92% | 15.85% | 19.54% | 4.12% / 0 / 0 |
| 3 | 3,835,260 | 9.82% | 10.90% | 14.49% | 5.09% / 0 / 0 |
| 4 | 15,018,570 | 7.04% | 8.12% | 11.46% | 5.21% / 0 / 0 |

At 4 qubits the search with alternatives is shorter than greedy on 21.6% of circuits
and longer on 0.07%; the search alone is shorter on 5.9% and longer on 0.001%. Greedy
lowers the serial sum, which lengthens the schedule of up to 5% of circuits; the search
lowers the schedule and lengthens none. Run time per circuit: greedy 0.11 to 0.14 ms,
search 0.47 to 0.58 ms, with alternatives 0.51 to 1.05 ms.

Under the census's own model of Section 9 (`population.schedule_ps`, in which a
conditional holds its bit until it ends) greedy gives exactly the published 22.71%,
13.94%, 10.04%, 7.81%, and the search is not better: 22.75%, 13.56%, 9.38%, 7.02%, and
with alternatives 22.70%, 12.12%, 7.04%, 4.28% (longer on 1.4% to 6.2% of circuits). The
two models differ only in classical bits and resets: on the device a conditional gate
starts its feed-forward delay when its bit is ready (not when its qubit is) and leaves
the bit free, a copy sets only its target, and a reset of an untouched qubit is free. Greedy's gain is about the same under both (7.0% and 7.8% at 4 qubits);
the alternatives', which often put a conditional gate in place of a CX, depends on these
rules (11.5% against 4.3%). The device's rules are the ones every mapped result in this
README uses.

Checks: 3,117,345 outputs of at most 5 operations lie in their input's exact class (step
table of the 5-operation partition); of 96,102 longer outputs, 20,120 are proved with
`kraus.py` (all at 1 and 2 qubits, 5% at 3 and 4). The orbit shortcut needs the result to
be independent of the labels: on 79,904 relabeled circuits the device-rule duration equals
its orbit's representative for greedy and the search in every case and for the search
with alternatives in all but 1; under the census model the search's outputs differ on up
to 189 of 20,000 (equal device-rule duration, different census duration), so the
census-model numbers of the search are close but not exact (`label_mismatches` in
`results/census_search.json`).

## 12. Standard suites: MQT Bench and QASMBench (`standard_suites.py`)

The benchmarks and random circuits above are our own. This section runs the same three
pipelines on two standard suites. **MQT Bench 2.4.0** (`suites_generate.py`, run in its
own environment because it needs mqt-core 4): 28 families at the algorithm level
(textbook and state preparation: GHZ, graph state, W state, Bernstein-Vazirani,
Deutsch-Jozsa; Fourier: QFT, entangled QFT, exact and inexact phase estimation,
amplitude estimation; variational: QAOA, three VQE ansätze, QNN; arithmetic: CDKM, Draper
and VBE adders, modular adder, three multipliers; Grover, quantum walk, random circuits;
dynamic: dynamic GHZ, dynamic QFT, iterative phase estimation) at sizes 4, 8, 16, 32, 64
and 128 (or the next size a family accepts), parameters from a fixed seed per circuit.
**QASMBench** (github.com/pnnl/QASMBench at 357b942): its 59 medium and large circuits of
at most 156 qubits (Kingston's size) and 250 kB of OpenQASM, from 11 to 151 qubits
(`qasmbench_files.json`; larger files are far past the instruction cap below).

Each circuit is compiled by Qiskit O3 into the Clifford+T basis (rotations by other
angles stay `rz`, which the rules treat as opaque), then rewritten by each pipeline, then
mapped by the step every experiment here uses (`hardware.to_device`: O3 onto Kingston,
best of transpiler seeds 0-2, then Qiskit's 4 dynamic-circuit passes that O3 does not run:
RemoveResetInZeroState, RemoveFinalReset, OptimizeSwapBeforeMeasure,
ResetAfterMeasureSimplification). The baseline is the O3 circuit through the same mapping.
Every output is proved as before (windows re-proved, records replayed). Each circuit runs
in its own process, stopped above 2 GB or 30 minutes. 40 circuits whose O3 form exceeds
3,000 instructions are left out and listed in the results (QFT, phase estimation, QAOA and
Draper adders from 64 qubits, the larger multipliers, quantum walks and random circuits,
and so on); MQT Bench's Grover at 32 qubits made Qiskit's own O3 compile pass 2 GB
(34 GB when unchecked) and is listed as stopped; two quantum-walk files of MQT Bench 2.4.0
do not load in Qiskit 2.6.2. That leaves 180 circuits (125 MQT Bench, 55 QASMBench), run in
about 35 minutes with 4 workers at low priority. Kingston duration, reduction against the baseline
(shorter / same / longer than the baseline), and mean run time in seconds:

| circuits | n | greedy | search | search with alternatives | run time (s): greedy / search / alternatives |
|---|---:|---:|---:|---:|---:|
| all | 180 | 2.5% (37 / 134 / 9) | 2.1% (33 / 134 / 13) | -4.5% (66 / 61 / 53) | 0.16 / 1.09 / 4.49 |
| MQT Bench | 125 | 3.5% (31 / 90 / 4) | 3.0% (27 / 90 / 8) | -5.7% (47 / 49 / 29) | 0.16 / 1.30 / 2.88 |
| QASMBench | 55 | 0.2% (6 / 44 / 5) | 0.2% (6 / 44 / 5) | -1.6% (19 / 12 / 24) | 0.18 / 0.61 / 8.15 |
| dynamic (mid-circuit measurement, reset or feed-forward) | 22 | 0.9% (6 / 15 / 1) | 1.1% (6 / 16 / 0) | 13.8% (16 / 5 / 1) | 0.25 / 0.47 / 2.34 |
| unitary (measurements only at the end) | 158 | 2.7% (31 / 119 / 8) | 2.3% (27 / 118 / 13) | -7.0% (50 / 56 / 52) | 0.15 / 1.17 / 4.79 |
| 2-16 qubits | 90 | 2.8% (19 / 66 / 5) | 2.9% (17 / 68 / 5) | 0.5% (32 / 40 / 18) | 0.06 / 0.38 / 0.45 |
| 17-64 qubits | 63 | 2.5% (14 / 47 / 2) | 1.8% (11 / 46 / 6) | -16.6% (24 / 17 / 22) | 0.22 / 1.97 / 4.60 |
| 65-156 qubits | 27 | 1.4% (4 / 21 / 2) | 0.3% (5 / 20 / 2) | 7.4% (10 / 4 / 13) | 0.37 / 1.39 / 17.69 |

On these circuits the gains are small and uneven. The median is 0% for all three: on
most circuits nothing changes, chiefly the rotation-heavy families (QFT, phase and
amplitude estimation, QAOA, Draper adders, W state, Ising), where O3 leaves only
arbitrary-angle `rz` between few rewritable gates. Greedy and the search gain where the
Clifford+T structure has slack: the CDKM adder 7 to 15% from 8 qubits up, the modular
adder up to 8%, Deutsch-Jozsa up to 17%, iterative phase estimation up to 4%, QASMBench's square root 7 to 9%,
and VQE with full entanglement 48 to 87% (O3 keeps every CX of the ladders
`cx 0 1; cx 0 2; cx 1 2`, which the rules turn into two CX: 84 CX become 21 at 8 qubits).

**The alternative pieces hurt structured unitary circuits on the device.** In the
search's own model (all-to-all, no routing) they shorten the schedule by 18.8% on average
and lengthen no circuit; on Kingston they lengthen 53 of the 180, all of them circuits
whose model schedule they shortened. The alternatives trade CX chains for fan-outs: on
GHZ at 32 qubits the chain `cx 0 1; cx 1 2; ...` (every qubit talks to at most 2 others,
which the heavy-hex lattice hosts directly) becomes 55 CX on 53 pairs with a qubit talking
to 7; the model schedule drops from 6.4 to 3.5 µs, but routing turns 31 two-qubit gates
into 171 and the device duration rises from 5.4 to 7.4 µs. The same happens to the linear
VQE ansätze (up to 233% longer), QNN, cat and GHZ states, kNN and swap tests. Where the
input's couplings are not a chain the alternatives help: dynamic circuits gain 13.8% on
average (dynamic GHZ up to 80%, QASMBench's cc 7 to 57%, qec9xz 26%), Bernstein-Vazirani
13 to 65% from 19 qubits up, and the circuits of 65 to 156 qubits 7.4% on average, but with 13 of 27 longer.
On random circuits (Section 11) every coupling is random already, so routing is heavy
before and after and the model's gain carries over to the device; on algorithm circuits
it does not.

**Keeping the input's couplings is not enough.** With `keep_couplings` (pipelines
`search_kc` and `search_alt_kc`) a replacement may put a CX only on a pair of qubits that
some CX of the input already joins, so the output needs no coupling the input did not
(tests: `test_keep_couplings_*`). It removes the fan-outs of GHZ and the linear VQE
ansätze, but routing also depends on the order of the gates: QASMBench's kNN and swap
tests get longer than without it (up to 72% longer than O3), and VQE with full entanglement, where every
pair is coupled already, stays 81% longer at 32 qubits. Over the 180 circuits the
search with alternatives goes from -4.5% to -0.2% (33 longer instead of 53). On our own
circuits it costs gains: on the 100 benchmarks 20.2% instead of 25.3% for the search with
alternatives (15.3% instead of 20.1% for the search), on 280 random circuits (20 per size,
2 to 156 qubits, seeds 7000 + i, i < 20) 40.3% instead of 41.3%
(`search_mode.py --part couplings`, `results/search_mode_couplings.json`).

**Keeping the fastest after mapping.** What does work is to map the O3 circuit, greedy's
output and the search's output with alternatives onto Kingston (3 seeds each, as for
every pipeline) and keep the shortest: no circuit can be longer than with O3 or with
greedy. Because this tries 9 mappings where the baseline tries 3, the control gives the O3
circuit alone 9 mapping tries (seeds 0 to 8): more tries alone shorten it by 2.0% on
average. Kingston duration, mean reduction (shorter / same / longer), and the mean extra
compile time of the two pipelines and their mappings:

| circuits | n | search with alternatives | the same, input's pairs only | keep the fastest | O3 with 9 mapping tries | keep the fastest vs those | extra time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 180 | -4.5% (66 / 61 / 53) | -0.2% (52 / 95 / 33) | 7.3% (73 / 107 / 0) | 2.0% | 5.5% (64 / 78 / 38) | 9.1 |
| MQT Bench | 125 | -5.7% (47 / 49 / 29) | 2.9% (42 / 66 / 17) | 7.4% (53 / 72 / 0) | 2.0% | 5.7% (47 / 54 / 24) | 8.2 |
| QASMBench | 55 | -1.6% (19 / 12 / 24) | -7.3% (10 / 29 / 16) | 7.0% (20 / 35 / 0) | 1.9% | 5.1% (17 / 24 / 14) | 11.3 |
| dynamic | 22 | 13.8% (16 / 5 / 1) | 8.9% (12 / 9 / 1) | 13.8% (16 / 6 / 0) | 1.6% | 13.1% (16 / 5 / 1) | 9.9 |
| unitary | 158 | -7.0% (50 / 56 / 52) | -1.5% (40 / 86 / 32) | 6.4% (57 / 101 / 0) | 2.1% | 4.4% (48 / 73 / 37) | 9.0 |
| 2-16 qubits | 90 | 0.5% (32 / 40 / 18) | 3.0% (31 / 49 / 10) | 4.5% (38 / 52 / 0) | 1.4% | 3.4% (31 / 39 / 20) | 0.8 |
| 17-64 qubits | 63 | -16.6% (24 / 17 / 22) | -2.5% (16 / 33 / 14) | 8.0% (25 / 38 / 0) | 2.6% | 5.1% (23 / 27 / 13) | 7.2 |
| 65-156 qubits | 27 | 7.4% (10 / 4 / 13) | -5.8% (5 / 13 / 9) | 15.0% (10 / 17 / 0) | 2.6% | 13.3% (10 / 12 / 5) | 41.4 |

Kept this way, the circuits are 7.3% ± 2.4% shorter than with O3 plus the 4 passes (95%
interval; aggregate 9.5%), against greedy's 2.5%: shorter than greedy's output on 57
circuits (on 51 also shorter than the better of O3's and greedy's) and never longer.
Against O3 given the same 9 mapping tries they are 5.5% ± 2.5% shorter, so
most of the gain is the rewriting, not the extra tries; on single circuits either can
win (64 shorter, 38 longer), because routing differs from seed to seed. Adding the
search's output (12 tries) changes almost nothing (7.3%; 5.0% against 12 tries). The
price is compile time: 9.1 s per circuit on average (4.7 s of it the two rule passes,
4.5 s the two extra mappings), 41 s at 65 to 156 qubits (`keep_fastest` in
`results/standard_suites.json`). A search whose model
includes Kingston's routing would avoid both the losses and the extra mappings; it is not
built.

## 13. Search after routing (`physical_search.py`)

Sections 11 and 12 optimize the logical circuit; Kingston's time is decided after layout
and routing. This section measures where the device time goes on the 180 standard-suite
circuits of Section 12, then runs the search mode where routing has already happened.

**Machine.** Everything in this section ran in a Linux cloud container (4 cores), with the
pinned packages. Qiskit's mapping differs between that machine and the Windows laptop of
Sections 11 and 12 with the same seeds and packages: Section 12's baselines are reproduced
exactly on 80 of the 180 circuits, and the cloud's are 0.6% longer on average (at most 9.2%
apart). So every comparison here is against the baseline computed in the same run on the
same machine, never against Section 12's numbers.

**Where the time goes** (`--part timeloss`). For each circuit, the baseline (O3's circuit
mapped by `hardware.to_device`'s steps: O3 onto Kingston, seeds 0-2, the 4 passes, the
shortest kept) against the same O3 circuit mapped onto a device with a coupler between every pair of
qubits and Kingston's median gate times (CZ 68 ns, SX 32 ns, measurement 2,280 ns, reset
2,312 ns), so no routing is needed; and the baseline's critical path, split by what lies
on it.


Kingston against all-to-all, over the 180 circuits:

| circuits | n | Kingston's lattice: share of all device time | critical path of the baseline, share of its time |
|---|---:|---:|---|
| all | 180 | 43.1% (mean per circuit 28.0%; median ratio Kingston / all-to-all 1.40) | (by kind below) |
| unitary | 158 | 49.0% | CZ 57.8%, 1-qubit gates 33.3%, measurement 8.9% |
| dynamic | 22 | 24.1% | measurement 49.5%, CZ 16.0%, feed-forward wait 12.2%, reset 11.2%, 1-qubit gates 9.4%, conditional bodies 1.7% |

On unitary circuits the lattice costs about half of the device time, and two-qubit gates
are most of the critical path. The largest ratios are Bernstein-Vazirani at 128 and 140
qubits (5.5 times), QAOA at 32 (4.4) and the fully entangled VQE at 16 and 32 (3.9, 3.5),
and among dynamic circuits QASMBench's cc at 151 (4.2): fan-outs from one qubit, or
couplings between all pairs, that the lattice cannot host side by side. On
dynamic circuits measurement, reset and the feed-forward wait are 72.9% of the critical
path, and the lattice a quarter. The all-to-all reference uses median gate times, so on a
few circuits whose layout picks qubits faster than the median (dynamic GHZ) it is the
longer one. 47 of the 158 unitary circuits need no SWAP (the baseline has as many CZ as
O3's circuit has CX): GHZ and W state up to 64 qubits (QASMBench's up to 127 and 118), QNN,
the linear VQE ansätze, Ising, cat states, and a few 4- and 8-qubit circuits. Their chains
of nearest-neighbour CX sit on the heavy-hex lattice as they are.

**The method** (`superopt/physical_search.py`). `PhysicalSearchPass` runs the search mode
of Section 11 inside Qiskit's level-3 pipeline at the `post_routing` hook: after layout
and routing (SABRE), before translation into Kingston's gates and the final
optimization loop. Four things differ from the logical search:

* the qubits are physical qubits, and a rewrite may put a CX only on a pair a coupler
  joins (`keep_couplings` given Kingston's 176 coupled pairs), so the output needs no
  further routing; the pass asserts that every two-qubit gate of its output is on a
  coupler;
* every SWAP that routing inserted is written as its three CX first, so rules act on it
  like on any other CX (a SWAP next to a CX of the program, a measurement next to a SWAP);
* the schedule charges each CX its own coupler's CZ time (68 ns on 172 couplers, 80 ns on
  3, 108 ns on 1) plus two SX, instead of the median;
* each physical qubit that holds no qubit of the input circuit (Qiskit's ancillas, which
  routing moves states through) gets an explicit reset at the start. The device starts
  every qubit in |0>, so this changes nothing on the device; it lets rules see that the
  qubit is in |0> (a SWAP with a qubit in |0> needs 2 CX, not 3). The program's own qubits
  get none: the output equals the input for every state of the program's qubits, and no
  rule can use the program's all-zero input (that would be close to known-value
  propagation, which these experiments leave out). Resets still first on their qubit after
  the search are removed again.

The search uses the alternative pieces with `alt_strict` (a move to an alternative must
shorten the local part) and beam 1, the setting of `search_alt` in Sections 11 and 12. Every
output is proved like every other rule pass: each window re-proved exactly, the record replayed by
`certify.Checker` (inside the pass; it raises if either fails). What Qiskit runs before
and after the pass is the code the baseline runs; with an empty hook the staged pass manager
gives the same circuit as `transpile` (checked on seeds 0-2). Tests:
`tests/test_physical_search.py` (18: proofs, couplers only, a SWAP into an ancilla in |0>
becomes 2 CX and stays 3 without the reset, per-coupler durations reach the schedule and are
restored, the whole pipeline keeps the output distribution).

**Results** (`--part evaluate`). Three inputs (O3's circuit, greedy's output, and the
output of the search with alternatives: `greedy5` and `search_alt` of Sections 11 and 12,
both proved) are each mapped with seeds 0-2 twice: plainly, by the baseline's steps, and
with the search after routing; then the 4 passes, the shortest of the 3 seeds kept. With a
given seed, the pass sees exactly the layout and routing that the plain mapping uses (the
hook runs after them), so "with" and "without" differ only by the pass, not by extra
mapping tries. Kingston duration per named family and width, reduction against the
baseline in percent (negative: longer), each value one circuit, widths in the order
listed:



Read by family:

* **Routed circuits gain where the logical rules found little.** QFT 5.2%, 16.5% and 3.7%
  at 8, 16 and 32 qubits, phase estimation 0.8% to 5.2% (exact and inexact), amplitude
  estimation 1.6% to 3.1%, the Draper adder 5.0% to 7.6% and QAOA 3.9% to 7.4% from 8
  qubits, the VBE adder 6.5% to 11.0% from 10 qubits; QASMBench's kNN 10.9% to 27.8%, swap
  test 11.9% to 20.5%, qugan 14.6% and 17.2%, qram 11.3%, square root 35.4%. Keeping the
  fastest of the three logical pipelines (same run) gives 0% on QFT, phase and amplitude
  estimation, the Draper and VBE adders, swap test and qram, at most 6.8% on QAOA, kNN and
  qugan, and 17.3% on square root. These are rotation-heavy or controlled-SWAP circuits: the
  logical rules see little to rewrite, but routing puts SWAP gates next to the program's CX.
* **Greedy first, then the search after routing** adds up where both find something: CDKM
  adder 18.0% to 24.4% from 8 qubits (keeping the fastest without the new pass: 6.8% to
  19.4%), Deutsch-Jozsa 16.1% to 40.6% from 16 qubits, the modular adder 25.1% to 27.0%
  from 32 qubits when the fastest is kept.
* **Dynamic circuits.** Dynamic GHZ 12.8%, 25.0%, 42.1% and 32.0% at 16 to 128 qubits
  (at 128, keeping the fastest with the logical alternatives reaches 80.8%); QASMBench's
  cc 11.8% to 24.7% (61.4% at 151 qubits when the fastest is kept); iterative phase
  estimation 3.6% to 4.1% from 8 qubits.
* **Nothing to gain** on GHZ, QNN, the linear VQE ansätze, Ising and cat states, which need
  no SWAP (above), and on dynamic QFT, which is a sequence of measurements and conditional
  rotations with no two-qubit gate. The W state ends 0.3% to 1.1% longer with the pass
  alone on 7 of its 10 circuits; keeping, per seed, the shorter of with and without removes
  every such loss.
* **More mapping tries can matter more** on some circuits: O3 with 12 seeds instead of 3
  shortens QFT at 32 qubits by 21.6%, QASMBench's QFT by 14.7% and 22.4%, the Draper adder
  at 32 by 15.3%, more than the pass does with 3 seeds; the control at equal tries is below.

Over all circuits (mean reduction, then shorter / same / longer than the baseline):

| circuits | n | search after routing | per seed, the shorter of with and without | greedy | greedy, then search after routing | keep the fastest (Section 12's method) | keep the fastest, with search after routing | O3 with 9 / 12 mapping tries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 180 | 7.0% (126 / 45 / 9) | 7.0% (126 / 54 / 0) | 2.2% (32 / 137 / 11) | 9.2% (126 / 52 / 2) | 7.2% (72 / 108 / 0) | 12.1% (126 / 54 / 0) | 2.0% / 2.5% |
| MQT Bench | 125 | 5.4% (88 / 32 / 5) | 5.4% (88 / 37 / 0) | 3.3% (28 / 91 / 6) | 8.9% (88 / 36 / 1) | 7.3% (50 / 75 / 0) | 10.7% (88 / 37 / 0) | 1.9% / 2.6% |
| QASMBench | 55 | 10.6% (38 / 13 / 4) | 10.6% (38 / 17 / 0) | -0.2% (4 / 46 / 5) | 9.9% (38 / 16 / 1) | 7.2% (22 / 33 / 0) | 15.2% (38 / 17 / 0) | 2.0% / 2.4% |
| dynamic | 22 | 11.2% (17 / 5 / 0) | 11.2% (17 / 5 / 0) | 0.9% (6 / 15 / 1) | 10.1% (17 / 5 / 0) | 14.5% (16 / 6 / 0) | 16.6% (17 / 5 / 0) | 1.5% / 1.6% |
| unitary | 158 | 6.4% (109 / 40 / 9) | 6.4% (109 / 49 / 0) | 2.4% (26 / 122 / 10) | 9.1% (109 / 47 / 2) | 6.2% (56 / 102 / 0) | 11.5% (109 / 49 / 0) | 2.0% / 2.7% |
| 2-16 qubits | 90 | 4.5% (65 / 21 / 4) | 4.5% (65 / 25 / 0) | 2.8% (16 / 69 / 5) | 6.8% (65 / 23 / 2) | 4.3% (35 / 55 / 0) | 7.5% (65 / 25 / 0) | 1.3% / 1.9% |
| 17-64 qubits | 63 | 9.2% (42 / 17 / 4) | 9.3% (42 / 21 / 0) | 2.0% (12 / 47 / 4) | 11.4% (42 / 21 / 0) | 8.0% (27 / 36 / 0) | 14.6% (42 / 21 / 0) | 2.7% / 3.0% |
| 65-156 qubits | 27 | 10.1% (19 / 7 / 1) | 10.2% (19 / 8 / 0) | 1.0% (4 / 21 / 2) | 12.1% (19 / 8 / 0) | 15.1% (10 / 17 / 0) | 21.7% (19 / 8 / 0) | 2.5% / 3.4% |

The search after routing alone shortens the circuits by 7.0% ± 1.2% on average (95%
interval; median 4.2%, aggregate 10.7%), 126 of 180 shorter, at 4.2 s more compile
time per circuit (its three mappings against the baseline's three). With the per-seed check
none is longer (8.1 s more, since each seed is then mapped both ways). That is about what keeping the fastest of Section 12 gives (7.2%, with 9
mappings and two rule passes, 10.2 s more), but with 3 mappings, and spread over 126
circuits instead of 72. Kept together (all three inputs, with and without the pass: 18
mappings, 34.2 s more), the circuits are 12.1% ± 2.5% shorter (median 5.4%, aggregate 17.0%), none longer; that is
10.4% ± 2.6% shorter than O3 given 9 mapping tries, and 5.3% ± 1.0% shorter than keeping
the fastest without the pass (112 circuits shorter, none longer). The search with
alternatives on the logical circuit, which made 57 of the 180 longer, makes 40 longer once
the search after routing follows it (from -4.4% to 3.2% on average). Gains grow with width:
4.5%, 9.2% and 10.1% for the pass alone at 2-16, 17-64 and 65-156 qubits; 7.5%, 14.6% and
21.7% kept together.

By whether routing added SWAP gates (the search after routing alone):

| circuits | n | search after routing | keep the fastest, with search after routing |
|---|---:|---:|---:|
| unitary, routing added SWAPs | 111 | 9.1% (107 / 3 / 1) | 16.3% (107 / 4 / 0) |
| unitary, no SWAP | 47 | 0.0% (2 / 37 / 8) | 0.1% (2 / 45 / 0) |
| dynamic | 22 | 11.2% (17 / 5 / 0) | 16.6% (17 / 5 / 0) |

On unitary circuits the pass gains only where routing added SWAP gates: 9.1% ± 1.3% on
those 111 (median 8.7%; 107 shorter, 1 longer), which removes 20.0% of the time the lattice
adds to them (Kingston minus all-to-all, summed), and nothing on the 47 that need no SWAP
(2 shorter, 37 the same, 8 longer by at most 1.3%). Dynamic circuits gain whether routed or
not (11.2% ± 5.8% on the 22; 17 shorter, none longer).

**What each part adds** (`--part ablation`, O3's circuit, seeds 0-2, shortest kept, every
output proved; mean reduction against the baseline, shorter / same / longer):

| variant | mean (95% interval) | median | aggregate | shorter / same / longer |
|---|---:|---:|---:|---:|
| SWAP gates expanded into 3 CX, no search | 1.4% ± 0.3% | 0.6% | 1.8% | 103 / 70 / 7 |
| search, no alternatives, no ancilla resets | 3.5% ± 0.6% | 2.5% | 5.4% | 118 / 53 / 9 |
| search, no alternatives, ancilla resets | 3.7% ± 0.7% | 3.0% | 5.5% | 118 / 53 / 9 |
| search with alternatives, no ancilla resets | 6.7% ± 1.1% | 4.2% | 10.4% | 126 / 45 / 9 |
| **search with alternatives, ancilla resets (the method)** | 7.0% ± 1.2% | 4.2% | 10.7% | 126 / 45 / 9 |
| excluded: search with alternatives, every qubit reset at the start | 13.3% ± 2.2% | 8.7% | 19.5% | 138 / 41 / 1 |

Expanding the SWAP gates into three CX before Qiskit's translation, with no search at all,
already shortens 103 circuits (1.4% on average): Qiskit translates and merges an expanded
SWAP differently from its own SWAP. This is a property of Qiskit's pipeline, not of the
rules, and is reported as its own control; against it the search after routing is 5.7% ±
1.1% shorter (106 shorter, 8 longer). The rules on the routed circuit add 2.1 points, the
alternative pieces 3.2 more, and the ancilla resets 0.2 to 0.3 points. Resetting every
qubit at the start (the program's own qubits too) would give 13.3%, but that is the program
simplified on its all-|0> input, which is close to known-value propagation and is left out
of every other number: its extra gain over the method sits on the arithmetic circuits, whose
inputs the benchmarks leave in |0> (20 adder, modular adder and qram circuits carry 62% of
it; the modular adder at 8 qubits collapses from 9,632 ns to 2,280 ns, one measurement).

**Where the saved time comes from** (`--part mechanism`: for each circuit, the seed where
the pass gives the shortest circuit, mapped again with and without it; every duration
reproduced exactly). Over the 180 circuits the pass removes 574 µs of device time. On the
critical paths that is 262 µs of CZ time (46%), 236 µs of single-qubit gates (41%) and
79 µs of resets (14%, all on QASMBench's square root, where the same 60 resets leave the
critical path), less 7 µs of measurement added. Over all device circuits the CZ count drops
3.7% (68,307 to 65,796) and the SX count 9.4% (144,261 to 130,671); `rz` rises (it is free
on the device). The rules' classical copy (600 ns, an assumption, as everywhere here) appears
in the 6 dynamic GHZ outputs (once each, twice at 128 qubits), each replacing a measurement.

**At equal mapping tries** (`--part tries`): the pass with seeds 0-11 against O3's circuit
mapped plainly with the same 12 seeds.

| comparison | n | mean (95% interval) | median | aggregate | shorter / same / longer |
|---|---:|---:|---:|---:|---:|
| O3, 12 tries, against the baseline (3 tries) | 180 | 2.5% ± 0.7% | 0.0% | 3.1% | 78 / 102 / 0 |
| search after routing, 12 tries, against the baseline | 180 | 9.4% ± 1.5% | 7.3% | 13.6% | 127 / 44 / 9 |
| search after routing, 12 tries, against O3 with 12 tries | 180 | 7.1% ± 1.3% | 4.0% | 10.8% | 123 / 46 / 11 |
| the same, unitary only | 158 | 6.5% ± 1.2% | 3.8% | 9.9% | 106 / 41 / 11 |
| the same, dynamic only | 22 | 11.9% ± 6.1% | 4.4% | 13.8% | 17 / 5 / 0 |

With 12 seeds each, the pass is still 7.1% ± 1.3% shorter than O3 (median 4.0%, aggregate
10.8%; 123 shorter, 11 longer, each of those by at most 1.3%, seven of them W states): its
gain does not shrink when both sides get more mapping tries (7.0% at 3). On the circuits
where more tries helped O3 most, the pass still adds to them: QFT at 32 qubits 2.3%,
QASMBench's QFT 1.2% and 9.3%, the Draper adder at 32 qubits 5.9%, at 12 tries each.

**Related work.** Optimizing a circuit after routing is not new, and neither is running a
rule-based superoptimizer there. (We have not read the papers marked † in full.)

* *After routing.* QGo† (arXiv 2012.09835) resynthesizes blocks of the mapped circuit, Gao et
  al.† (doi 10.3390/axioms12070687) match templates that respect the couplers, and SSR (arXiv
  2503.03227) reorders SWAPs and CNOTs and replaces CNOT blocks with depth-optimal ones.
  Quartz left an optimizer for mapped circuits as future work; quspect's authors (arXiv
  2611.22315) have since run GUOQ† (arXiv 2411.04104), Queso and Quartz on Qiskit O3's routed
  output, within its couplers. They cut two-qubit gates by 12%, 7% and 8% and made the
  circuits 42% to 52% deeper. All of these are for unitary circuits and minimize gate count
  or depth.
* *During routing.* NASSC† (arXiv 2205.10596) lets later optimizations influence the choice
  of SWAPs; permutation-aware synthesis† (arXiv 2305.02939) and mirror gates (MIRAGE, arXiv
  2308.03874) fold SWAPs into two-qubit blocks.
* *Known states.* Relaxed peephole optimization† (arXiv 2012.07711) uses single-qubit states
  the compiler can determine to replace gates by cheaper ones.

What differs here is the combination: exact rules for dynamic circuits (measurement, reset,
feed-forward, classical copy), accepted by the scheduled device duration with each coupler's
own CZ time, with every rewrite replayed exactly. |0> is used only on qubits that hold no
program qubit. We did not run these tools against this pass, so nothing here says it
is better than they are (Section 16 runs MIRAGE against the joint search of Section 14). The pass changes no layout or routing decision (it rewrites
what SABRE produced), so it composes with routing improvements such as LightSABRE† (arXiv
2409.08368).

**Limits of this section.** Durations are Kingston's calibrated gate times
(qiskit-ibm-runtime 0.52.1's FakeKingston) on the ASAP schedule of `hardware.duration`, not
runs on the device. All numbers are from the Linux cloud machine (see above). The pass
cannot choose SWAPs, only rewrite them after SABRE has placed them; on the unitary circuits
that need SWAPs it removes 20% of the time the lattice adds, and a search that routes and
rewrites together might remove more (not built). Qiskit's stages after the pass
(translation, single-qubit merging) work on its output without the search's schedule model,
and 9 circuits end longer with the pass alone (by at most 1.3%); the per-seed check, or
keeping the fastest, is the form to use. Kingston
also offers `measure_2` (1,760 ns against 2,280 ns), which IBM's
ConvertToMidCircuitMeasure pass uses for mid-circuit measurements; neither the baseline nor
any pipeline here uses it, so measurement-bound dynamic circuits keep the 2,280 ns
measurement. Compile time grows with width (10.2 s at 65 to 156 qubits for the
pass alone).

## 14. Joint search over versions and mappings (`mapping_search.py`)

The search after routing (Section 13) rewrites the one routed circuit SABRE hands it. Here
the mapping is chosen too, and by the same measure as the rewrites: device time.

**The method** (`superopt/mapping_search.py`), for one seed:

1. *Versions.* The input, greedy's output and the search with alternatives' output, each
   proved equal to the input.
2. *Mappings.* For each version, 100 runs of Qiskit's own SabreLayout (one random layout
   each, 20 routing trials), scored by the scheduled time of the routed circuit with each
   coupler's own CZ time. Level 3 instead keeps the run with the fewest SWAPs.
3. *Finish.* The 3 fastest pairs of version and mapping (only those within 5% of the
   fastest) go through the rest of level 3 with the search after routing. So does the input
   on level 3's own mapping, with and without that search. The fastest finished circuit is
   the output, so for a given seed it is never longer than level 3's.

The search after routing also runs with a looser setting than in Section 13
(`alt_strict=False`): a move to an equal piece may leave the local part's time unchanged or
longer on the way to a shorter one. Proofs are as before: every rewrite is recorded and
proved exactly; the mappings are Qiskit's.

**The test.** All 180 circuits of Section 12, 6 seeds each. Every arm uses the same seeds and
the same 4 extra passes. "Time cut" is (O3 − arm) / O3 for one circuit and seed; a circuit's
value is its mean over seeds, and the intervals are 95% (over circuits here, over seeds in
the family table). The design was chosen on 60 circuits (`DEVELOP` in the script) with other
seeds (1000 and up); the other 120 were not used for it, though most are other widths of the
same families. "Mapping alone" ranks mappings by time and uses no rules. The last column
compares with the fastest of as many O3 runs as fit in the joint search's compile time (at
most 300; first 3 seeds).

| circuits | n | search after routing (Section 13) | mapping alone | joint search | median | joint, against O3 with the same compile time |
|---|---:|---:|---:|---:|---:|---:|
| all | 180 | 6.3% ± 1.1% | 7.1% ± 1.2% | **18.1% ± 2.8%** | 16.4% | 11.8% ± 2.5% |
| not used for the design | 120 | 4.8% ± 1.3% | 4.5% ± 1.2% | **12.4% ± 2.9%** | 4.2% | 7.8% ± 2.5% |
| … that need SWAPs | 62 | 8.2% ± 1.8% | 8.7% ± 1.7% | **22.6% ± 4.1%** | 20.9% | 13.8% ± 4.2% |
| … that need none | 58 | 1.2% ± 1.5% | 0.0% ± 0.0% | **1.5% ± 1.5%** | 0.0% | 1.4% ± 1.5% |
| used for the design | 60 | 9.3% ± 1.6% | 12.2% ± 2.5% | **29.5% ± 4.9%** | 27.4% | 19.9% ± 5.1% |

* **18.1% on all 180, 12.4% on the 120 not used for the design.** The design set holds only
  families that need SWAPs, plus dynamic ones; on the 62 other circuits that need SWAPs the
  cut is 22.6%. On circuits that already fit the lattice there is almost nothing to gain.
* **Steady over seeds.** The mean over the 180 circuits is between 17.8% and 18.3% for each
  seed. No run of the 1,080 is longer than O3's (by construction); 6 are longer than the
  search after routing.
* **Both parts are needed.** Choosing the mapping by time gives 7.1% without any rule; the
  rules on level 3's own mapping give 7.5%; together 18.1%.
* **Against O3 with the same compile time** it is 11.8% shorter on average, and longer on 5
  circuits: QFT-32 (3.3%), entangled QFT at 4 and 32 (5.2%, 5.3%), the 4-qubit multiplier
  (3.9%) and the 4-qubit RG multiplier (0.4%). There, many plain O3 runs beat this search.
* **Compile time**: mean 39 s per circuit and seed (median 6.5 s) against 0.8 s for O3 and 2.1 s for
  the search after routing (laptop, 5 runs in parallel; 62 rows that Windows ran on the slow
  cores are left out).

Time cut in % per family (± 95% over 6 seeds; * marks widths used for the design):

| family | widths | search after routing | joint search |
|---|---|---|---|
| mqt_ae | 4, 8*, 16*, 32 | 0.5 ± 0.4, 2.4 ± 1.3, 3.7 ± 1.4, 2.4 ± 1.9 | 4.3 ± 3.5, 13.2 ± 5.0, 31.0 ± 11.3, 21.1 ± 11.5 |
| mqt_bv | 4, 8, 16, 32*, 64, 128* | 0.0 ± 0.0, 0.0 ± 0.0, 9.6 ± 3.1, 7.6 ± 11.3, 16.1 ± 5.5, 13.9 ± 5.7 | 0.0 ± 0.0, 0.0 ± 0.0, 27.1 ± 9.6, 39.4 ± 7.6, 59.1 ± 3.4, 69.8 ± 2.0 |
| mqt_cdkm_ripple_carry_adder | 4, 8, 16*, 32, 64*, 128 | 1.6 ± 0.8, 4.5 ± 1.2, 6.0 ± 0.0, 6.4 ± 0.6, 6.4 ± 0.5, 6.2 ± 0.3 | 2.4 ± 0.9, 16.5 ± 2.6, 20.2 ± 0.0, 34.4 ± 4.2, 27.5 ± 2.4, 28.0 ± 1.7 |
| mqt_dj | 4, 8, 16, 32*, 64, 128* | 1.2 ± 0.0, 3.9 ± 1.5, 6.8 ± 1.6, 7.4 ± 0.6, 8.4 ± 0.1, 10.7 ± 1.9 | 1.2 ± 0.0, 18.1 ± 4.8, 25.8 ± 1.5, 25.0 ± 3.9, 32.4 ± 2.4, 52.7 ± 3.9 |
| mqt_draper_qft_adder | 4, 8*, 16*, 32 | 1.2 ± 2.6, 4.9 ± 2.6, 6.1 ± 1.5, 6.5 ± 1.1 | 2.2 ± 3.6, 11.6 ± 4.2, 17.5 ± 5.4, 25.9 ± 2.2 |
| mqt_ghz | 4, 8, 16, 32, 64, 128* | 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 11.2 ± 3.1 | 0.0 ± 0.0, 0.2 ± 0.5, 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 25.9 ± 7.5 |
| mqt_ghz_dynamic | 4, 8, 16, 32*, 64, 128* | 0.6 ± 0.0, 4.7 ± 0.0, 12.4 ± 0.0, 25.0 ± 0.0, 41.7 ± 0.0, 29.8 ± 2.4 | 0.6 ± 0.0, 4.7 ± 0.0, 12.4 ± 0.0, 25.5 ± 0.0, 41.7 ± 0.0, 84.2 ± 3.4 |
| mqt_graphstate | 4, 8, 16, 32*, 64, 128* | 0.2 ± 1.7, 0.0 ± 0.0, 7.7 ± 4.7, 6.7 ± 3.3, 10.7 ± 6.2, 3.8 ± 6.3 | 9.2 ± 0.7, 12.9 ± 3.3, 19.6 ± 5.3, 29.3 ± 6.5, 29.5 ± 8.2, 32.1 ± 8.0 |
| mqt_grover | 4* | 2.7 ± 0.4 | 6.0 ± 3.0 |
| mqt_hrs_cumulative_multiplier | 5, 9* | 6.3 ± 0.4, 7.7 ± 0.3 | 11.3 ± 1.4, 14.2 ± 1.1 |
| mqt_iqpe | 4, 8, 16*, 32*, 64 | 0.7 ± 0.0, 3.6 ± 0.0, 3.9 ± 0.0, 4.0 ± 0.0, 4.1 ± 0.0 | 0.7 ± 0.0, 3.6 ± 0.0, 3.9 ± 0.0, 4.0 ± 0.0, 4.1 ± 0.0 |
| mqt_modular_adder | 4, 8, 16*, 32, 64*, 128 | 10.5 ± 0.0, 8.8 ± 4.2, 11.1 ± 2.6, 12.5 ± 1.4, 12.3 ± 1.3, 11.5 ± 0.8 | 19.2 ± 0.0, 20.3 ± 2.7, 31.4 ± 2.2, 27.7 ± 4.9, 30.6 ± 4.1, 33.2 ± 1.7 |
| mqt_multiplier | 4, 8*, 16 | 0.0 ± 0.0, 6.5 ± 1.0, 8.6 ± 1.5 | 0.0 ± 0.0, 20.5 ± 3.3, 16.0 ± 1.8 |
| mqt_qaoa | 4, 8*, 16*, 32 | 0.0 ± 0.0, 4.7 ± 1.5, 7.9 ± 2.2, 7.1 ± 1.1 | 0.0 ± 0.0, 16.5 ± 2.6, 21.4 ± 5.8, 20.7 ± 4.2 |
| mqt_qft | 4, 8*, 16*, 32 | 0.5 ± 0.8, 5.9 ± 1.2, 10.0 ± 4.1, 3.8 ± 2.8 | 5.7 ± 6.1, 19.2 ± 6.4, 35.2 ± 11.3, 30.8 ± 10.7 |
| mqt_qftentangled | 4, 8*, 16*, 32 | 0.7 ± 0.0, 0.7 ± 0.6, 0.5 ± 0.9, 0.5 ± 0.9 | 4.5 ± 2.5, 32.1 ± 6.0, 35.1 ± 7.5, 17.0 ± 13.1 |
| mqt_qnn | 4, 8, 16, 32, 64, 128 | 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0 | 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 3.4 ± 3.6 |
| mqt_qpeexact | 4, 8*, 16*, 32 | 1.3 ± 2.5, 4.4 ± 1.6, 5.1 ± 2.0, 5.8 ± 1.1 | 3.3 ± 4.0, 17.0 ± 6.6, 30.6 ± 8.8, 24.1 ± 5.5 |
| mqt_qpeinexact | 4, 8*, 16*, 32 | 0.5 ± 0.4, 4.3 ± 1.4, 5.0 ± 2.0, 5.7 ± 1.1 | 5.3 ± 3.0, 16.6 ± 6.3, 31.3 ± 7.2, 23.6 ± 5.5 |
| mqt_qwalk | 4* | 3.3 ± 1.2 | 3.3 ± 0.6 |
| mqt_randomcircuit | 4, 8*, 16 | 4.1 ± 2.5, 5.6 ± 1.4, 5.8 ± 1.3 | 7.6 ± 1.2, 19.0 ± 2.9, 13.8 ± 4.2 |
| mqt_rg_qft_multiplier | 4, 8*, 16* | 1.4 ± 0.0, 4.8 ± 1.5, 8.2 ± 1.0 | 1.4 ± 0.0, 23.8 ± 4.3, 17.2 ± 4.1 |
| mqt_vbe_ripple_carry_adder | 4, 10, 16*, 34, 64*, 130 | 1.1 ± 0.4, 6.4 ± 2.7, 6.0 ± 1.3, 7.2 ± 0.8, 6.4 ± 0.7, 6.9 ± 0.7 | 2.9 ± 3.4, 10.8 ± 6.6, 15.2 ± 4.6, 16.3 ± 3.3, 16.3 ± 2.8, 15.5 ± 4.8 |
| mqt_vqe_two_local | 4, 8*, 16*, 32 | 9.5 ± 4.5, 20.0 ± 3.7, 19.2 ± 2.5, 20.3 ± 4.8 | 48.4 ± 1.7, 76.7 ± 1.2, 85.6 ± 2.8, 89.4 ± 2.6 |
| mqt_wstate | 4, 8, 16, 32, 64, 128 | 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 3.9 ± 2.8 | 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0, 20.2 ± 11.4 |
| qasmbench_adder | 28, 64*, 118 | 8.8 ± 1.0, 8.8 ± 0.9, 7.6 ± 0.8 | 23.1 ± 3.7, 30.3 ± 3.3, 26.4 ± 5.7 |
| qasmbench_bigadder | 18* | 5.6 ± 2.9 | 28.9 ± 6.0 |
| qasmbench_bv | 14, 19, 30*, 70, 140* | 21.8 ± 0.4, 25.3 ± 1.7, 17.6 ± 7.5, 21.5 ± 1.9, 17.9 ± 3.4 | 28.8 ± 2.1, 29.8 ± 1.8, 49.8 ± 5.1, 60.3 ± 1.8, 72.5 ± 1.2 |
| qasmbench_cat | 35, 65, 130* | 0.0 ± 0.0, 0.0 ± 0.0, 14.8 ± 1.9 | 0.0 ± 0.0, 1.8 ± 2.5, 44.9 ± 4.7 |
| qasmbench_cc | 12, 32, 64*, 151* | 9.2 ± 0.9, 10.9 ± 0.3, 18.2 ± 0.6, 16.3 ± 2.2 | 21.4 ± 2.0, 51.7 ± 2.4, 44.6 ± 4.1, 63.8 ± 7.8 |
| qasmbench_dnn | 16, 33*, 51 | 0.7 ± 1.5, 17.7 ± 3.2, 15.3 ± 1.8 | 11.5 ± 6.3, 29.3 ± 4.0, 33.9 ± 6.0 |
| qasmbench_gcm | 13 | 2.2 ± 0.5 | 5.4 ± 0.7 |
| qasmbench_ghz | 40, 78, 127 | 0.0 ± 0.0, 0.0 ± 0.0, 0.0 ± 0.0 | 0.0 ± 0.0, 1.8 ± 4.6, 11.2 ± 4.0 |
| qasmbench_knn | 25, 31, 41*, 67*, 129 | 11.5 ± 3.8, 19.3 ± 6.0, 18.0 ± 3.2, 16.8 ± 3.4, 16.8 ± 0.7 | 19.1 ± 5.2, 33.7 ± 4.5, 30.3 ± 4.5, 28.8 ± 6.6, 23.8 ± 1.8 |
| qasmbench_multiplier | 15* | 6.5 ± 0.8 | 17.1 ± 2.1 |
| qasmbench_multiply | 13* | 6.0 ± 4.1 | 10.4 ± 5.3 |
| qasmbench_qec9xz | 17* | 11.9 ± 2.8 | 39.4 ± 8.6 |
| qasmbench_qf21 | 15* | 5.1 ± 1.8 | 18.0 ± 7.1 |
| qasmbench_qft | 18*, 29 | 2.8 ± 1.3, 7.2 ± 2.6 | 38.1 ± 3.7, 30.5 ± 7.5 |
| qasmbench_qram | 20* | 8.8 ± 0.9 | 19.2 ± 5.4 |
| qasmbench_qugan | 39, 71 | 15.1 ± 2.2, 11.8 ± 2.0 | 30.5 ± 6.3, 23.9 ± 3.7 |
| qasmbench_sat | 11* | 5.9 ± 0.4 | 9.1 ± 2.2 |
| qasmbench_seca | 11* | 4.9 ± 0.8 | 9.3 ± 3.8 |
| qasmbench_square_root | 18 | 32.2 ± 4.2 | 43.7 ± 1.8 |
| qasmbench_swap_test | 25, 41*, 83*, 115 | 13.1 ± 3.8, 18.9 ± 3.1, 17.2 ± 2.5, 16.9 ± 1.7 | 18.5 ± 5.9, 30.6 ± 5.1, 27.3 ± 5.0, 27.1 ± 4.0 |

No gain at any width: mqt_dynamic_qft (4, 8, 16, 32, 64); mqt_vqe_real_amp (4, 8, 16, 32, 64); mqt_vqe_su2 (4, 8, 16, 32, 64); qasmbench_cat_state (22); qasmbench_ghz_state (23); qasmbench_ising (26, 34, 42, 66, 98); qasmbench_wstate (27, 36, 76, 118).

**Independent check** (`--part verify`). For the 76 circuits whose input and output fit an exact
simulation (at most 16 qubits, no mid-circuit operations), the output distribution of the joint search's
circuit was compared with the input's, from the program's start and from a random product
state on its qubits. This covers the choice of mapping and shares no code with the prover.
71 agree to 10⁻¹² or better (total variation distance). Five 16-qubit circuits with very
small rotations (QFT, entangled QFT, both phase estimations, amplitude estimation) differ by up to
1.9·10⁻⁵. Traced pass by pass on phase estimation (inexact), the difference is 3·10⁻¹⁶ after our
pass and appears in Qiskit's CommutativeCancellation; plain O3 shows the same
size of difference on QFT-16 and entangled QFT-16 (1.3·10⁻⁵ and 1.5·10⁻⁵).

**Related work.** Choosing among mappings by estimated time is not new, and neither is
mapping with gate durations. († as in Section 13.)

* *Choosing among mappings.* MIRAGE (arXiv 2308.03874) keeps the routing trial with the
  shortest weighted critical path, an estimate of duration with one cost per gate type.
  quspect's compiler (arXiv 2611.22315) ranks many routings by a cheap estimate, resynthesizes
  the best and keeps the one with the fewest two-qubit gates, which is close to the shortlist
  used here. For small inputs it also compiles a second version, resynthesized before routing.
* *Durations in the mapper.* Qmap† (doi 10.1109/TCAD.2021.3057583), CODAR† (doi
  10.1109/DAC18072.2020.9218561) and TOQM† (doi 10.1145/3445814.3446706) map with gate
  durations. SCOPE (arXiv 2611.21270) searches gate order, layout and routing together by
  execution time, for unitary circuits.
* *Dynamic circuits.* DynamiQ (arXiv 2609.08075) maps circuits with loops and conditionals,
  with a cost built from error-weighted distance and depth, and reports latency on Kingston.
  It places qubits and SWAPs and does not rewrite the program. AC/DC (arXiv 2412.07969)
  numerically synthesizes a dynamic circuit for a given unitary or state, to an error below
  1e-8; it does not take a dynamic circuit as input.
* *Rewriting and mapping together.* Quartz named this as future work.

What differs here is the combination: the choice runs over several rewritten versions, each
proved equal to the input, as well as over mappings; the measure is scheduled device time
with each coupler's own CZ time; and it handles measurement, reset and feed-forward. The
gains above are against Qiskit O3 only; Section 16 runs MIRAGE, quspect and qlin.

**Limits of this section.** Modeled device time on FakeKingston's gate times, not runs on the
device. One machine (the Windows laptop), so the numbers are compared with their own O3
baseline and not with Section 13's cloud numbers. The routing itself is Qiskit's: the search
chooses between SABRE's results and does not place SWAPs. Also tried and not used: a router
of our own with mirror gates (more CZ than SABRE on QFT-8), and a search before
routing that charges each CX for its distance (large gains on adders, large losses on QAOA
and phase estimation).

## 15. Dynamic against normal versions of known circuits (`dynamic_pairs.py`)

A dynamic version replaces two-qubit gates by mid-circuit measurements and feed-forward.
Section 14 shortens some dynamic circuits a lot (dynamic GHZ at 64 qubits: 9.65 to 5.62 µs), to
less than MQT Bench's normal GHZ (8.62 µs). This section tests whether that makes dynamic
versions worth using on Kingston.

**The test.** Seven tasks, 28 task sizes, 109 circuits: each task in several normal and dynamic
constructions (listed in the script's docstring), because how a circuit is written changes the
answer. The arms, seeds (6) and extra passes are Section 14's. All constructions of a task give the
same output distribution at small sizes (exact simulation, 3 draws of random rotations where
the task takes arbitrary data). Linux cloud, 4 cores.

Kingston time in µs of the fastest normal and the fastest dynamic construction (mean over seeds;
"O3 same time": the fastest of as many O3 runs as fit in the joint search's compile time, 3 seeds):

| task | size | normal, O3 | normal, O3 same time | normal, joint | dynamic, O3 | dynamic, O3 same time | dynamic, joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| GHZ state | 8 | 2.68 | 2.68 | 2.68 | 5.56 | 5.56 | 5.52 |
| GHZ state | 16 | 2.88 | 2.88 | 2.88 | 5.56 | 5.56 | 5.56 |
| GHZ state | 32 | 3.08 | 3.08 | 3.08 | 5.56 | 5.56 | 5.56 |
| GHZ state | 64 | 3.35 | 3.35 | 3.35 | 5.56 | 5.56 | 5.56 |
| GHZ state | 128 | 3.80 | 3.80 | 3.80 | 10.52 | 9.63 | 5.62 |
| QFT | 8 | 8.74 | 8.10 | 7.03 | 22.70 | 22.70 | 22.70 |
| QFT | 16 | 21.37 | 15.99 | 13.61 | 45.99 | 45.99 | 45.99 |
| QFT | 32 | 49.40 | 32.56 | 33.33 | 92.58 | 92.58 | 92.58 |
| phase estimation | 8 | 9.92 | 8.90 | 8.24 | 22.10 | 22.10 | 21.31 |
| phase estimation | 16 | 25.58 | 20.18 | 17.61 | 47.51 | 47.51 | 45.66 |
| phase estimation | 32 | 51.94 | 42.21 | 39.29 | 98.32 | 98.32 | 94.36 |
| Bernstein-Vazirani | 8 | 2.58 | 2.58 | 2.55 | 5.42 | 5.42 | 5.42 |
| Bernstein-Vazirani | 16 | 2.98 | 2.98 | 2.98 | 5.42 | 5.42 | 5.42 |
| Bernstein-Vazirani | 32 | 3.35 | 3.35 | 3.35 | 5.42 | 5.42 | 5.42 |
| Bernstein-Vazirani | 64 | 3.75 | 3.75 | 3.75 | 5.42 | 5.42 | 5.42 |
| Bernstein-Vazirani | 128 | 4.37 | 4.37 | 4.37 | 377.51 | 377.51 | 287.89 |
| fan-out | 8 | 3.01 | 3.01 | 3.01 | 5.56 | 5.56 | 5.56 |
| fan-out | 16 | 3.44 | 3.44 | 3.44 | 5.56 | 5.56 | 5.56 |
| fan-out | 32 | 3.81 | 3.81 | 3.81 | 5.56 | 5.56 | 5.56 |
| fan-out | 48 | 4.01 | 4.01 | 4.01 | 16.43 | 12.65 | 9.43 |
| parity rotation | 8 | 3.34 | 3.34 | 3.26 | 8.47 | 8.47 | 8.47 |
| parity rotation | 16 | 4.14 | 4.14 | 4.00 | 8.47 | 8.47 | 8.47 |
| parity rotation | 32 | 5.74 | 5.74 | 5.61 | 8.50 | 8.50 | 8.50 |
| parity rotation | 48 | 7.38 | 7.38 | 7.21 | 19.03 | 15.56 | 12.39 |
| n-controlled X | 4 | 4.84 | 4.20 | 4.13 | 10.35 | 9.60 | 9.59 |
| n-controlled X | 8 | 6.56 | 5.69 | 5.86 | 14.90 | 13.64 | 13.52 |
| n-controlled X | 16 | 9.92 | 8.07 | 8.26 | 20.54 | 18.79 | 18.16 |
| n-controlled X | 32 | 14.97 | 12.32 | 12.14 | 28.03 | 25.40 | 24.73 |

* **The best normal version is faster in all 28 cases, under every compiler.** With the joint
  search the best dynamic version is between 1.4 times (Bernstein-Vazirani, 64) and 3.4 times (QFT,
  16) as long; at 128 the constant-depth Bernstein-Vazirani does not fit on 156 qubits, and
  reusing one qubit takes 288 µs.
* **Why.** A dynamic circuit with one round of feed-forward and a final measurement needs at least
  2.28 + 0.60 + 2.28 = 5.16 µs before any gate. The normal version pays one measurement, so
  it wins whenever its gates take less than 2.88 µs. A CX tree along Kingston's couplers reaches
  128 qubits in 1.5 µs. The semiclassical QFT and iterative phase estimation pay the 2.88 µs once per bit.
* **The GHZ-64 gain comes from the order of the gates.** MQT Bench's dynamic GHZ lists its CX
  gates so that each waits for the one before. The same gates in two layers take 5.56 µs with
  plain O3. The joint search finds that by itself from MQT's version (5.56 to 5.62 µs at every size;
  at 128 qubits it is shorter than from the layered version, 6.70 µs).
* **A comparison with textbook versions only would say the opposite.** Against MQT's CX chain (8.62 µs)
  the dynamic GHZ wins at 64 qubits, against a star of CX the dynamic fan-out wins at 32 (5.56
  against 9.31 µs with O3). Grown along the couplers, the normal versions take 3.35 and 3.81 µs.
* **What the joint search gains here.** Against O3 with the same seed: 12.2% ± 5.4% on the 41
  dynamic circuits and 12.6% ± 3.8% on the 68 normal ones. Against O3 with the same compile time:
  9.3% ± 5.1% and 8.7% ± 3.4%, and longer on 7 circuits (4 dynamic and 2 normal n-controlled
  X, QFT-32). On the hand-tuned trees it finds nothing. No run is longer than O3's with the same seed.
  These sets contain deliberately badly written circuits, so the averages are not a claim
  about typical programs; Section 14's are (its 22 dynamic circuits: 19.1% ± 11.0%, and 17.5% ±
  10.1% against the same compile time).

**Independent check** (`--part verify`). For the 57 circuits small enough, mid-circuit operations included, the
exact output distribution of the joint search's circuit was compared with the input's. All
agree to 3·10⁻¹¹ or better except the normal QFT-16 (7·10⁻⁷; Section 14 found differences of this kind on
16-qubit QFT circuits with plain O3 too). 42 of the 57 outputs were changed by rules.

**Limits.** Modeled time only: a dynamic version can still be preferable for using fewer qubits or
two-qubit gates, which is not measured here. All tasks end in a measurement of every output; a
GHZ state that is used further without one was not tested. Kingston's snapshot also lists a
shorter measurement (`measure_2`, 1.76 µs), which no compiler here uses; it would save 0.52 µs per
round, not enough to change any of the one-round results (5.56 to 5.04 µs against 3.81 µs or less).
The trees are written for Kingston's lattice; the compilers were not told the layout.

## 16. Against qlin, MIRAGE and quspect (`compare_tools.py`)

Section 14 compares with Qiskit O3 only. This one runs three other compilers with public code on the
120 circuits not used for the joint search's design. **quspect gives shorter circuits than our joint
search on average; ours are shorter than MIRAGE's; against qlin it depends on the circuit.** Section 16.6 repeats the test
with the current version, which is ahead of all three on average.

| tool | version | circuits it is run on |
|---|---|---|
| quspect (arXiv 2611.22315) | PyPI 0.6.4, level 3 | the 105 ordinary ones (measured only at the end) |
| MIRAGE (arXiv 2308.03874) | `Pitt-JonesLab/mirror-gates` at 9ee8b1a, CNOT basis | the same 105; it stops with an error on 4 |
| qlin (arXiv 2611.19618) | `rylanmalarchick/qlin` at a1ab992, `opt` | the 15 dynamic ones; its search runs on 9 |

**The test.** Every output uses only Kingston's gates and couplers, gets the same 4 extra passes and is
timed by our one calculator, never by a tool's own estimate. The input is the Clifford+T
circuit that every arm of Section 14 gets. quspect and qlin also get the suite's original circuit, and
the faster of the two outputs counts, which favors them (from the shared input alone quspect's cut is
14.4% ± 3.5%). qlin has no mapping, so its programs go through O3. 6 seeds; MIRAGE 3, because one
seed took it 169.8 s per circuit on average (its published Python, on a cloud machine). Same laptop
for all timed outputs. O3 and the joint search were run again on the very input files the tools got
(files built on Linux; 12 circuits differ slightly from Section 14's, and the joint search's mean
cut is 12.35% here against 12.40% there). "Same compile time": the fastest of as many runs of the
tool as fit in the joint search's time (at most 300, first 3 seeds).

Cuts are against O3 with the same seed (mean over circuits ± 95%). The ratio is the geometric mean of our
duration over the tool's (95% interval; above 1 means ours is longer). Wins, ties and losses are ours,
per circuit, by the mean over seeds; within 0.05% is a tie.

| tool | n | tool's cut | our cut | ours / tool | win / tie / loss |
|---|---:|---:|---:|---:|---:|
| quspect | 105 | 15.6% ± 3.7% | 12.4% ± 3.1% | 1.04 (0.98 to 1.11) | 55 / 12 / 38 |
| … that need SWAPs | 59 | 28.2% ± 4.3% | 21.7% ± 4.1% | 1.09 (0.98 to 1.21) | 20 / 2 / 37 |
| … that need none | 46 | -0.5% ± 0.3% | 0.4% ± 0.5% | 0.99 (0.98 to 1.00) | 35 / 10 / 1 |
| quspect, same compile time | 105 | 17.3% ± 3.9% | 12.6% ± 3.1% | 1.07 (1.02 to 1.12) | 51 / 12 / 42 |
| MIRAGE | 101 | -5.7% ± 12.1% | 12.0% ± 3.2% | 0.86 (0.80 to 0.93) | 51 / 37 / 13 |
| … that need SWAPs | 55 | 4.5% ± 7.5% | 21.8% ± 4.4% | 0.81 (0.73 to 0.89) | 42 / 1 / 12 |
| … that need none | 46 | -17.9% ± 25.1% | 0.3% ± 0.4% | 0.93 (0.84 to 1.03) | 9 / 36 / 1 |
| qlin | 9 | 14.7% ± 20.8% | 10.6% ± 13.1% | 1.10 (0.72 to 1.68) | 6 / 0 / 3 |
| qlin, same compile time | 9 | 15.7% ± 20.6% | 10.5% ± 13.0% | 1.11 (0.73 to 1.69) | 5 / 0 / 4 |

* **quspect.** On circuits that need SWAPs it cuts 28.2% against our 21.7% and we lose 37 of 59. The
  gap is in arithmetic: on the 20 adders and multipliers it cuts 34.9% and we cut 16.8% (2 wins, 18
  losses); on the other 85 circuits the two are even, 11.1% and 11.3%. Our 55 wins are mostly
  tiny: ours is more than 3% shorter on 17 circuits, quspect's on 34. On circuits that need
  no SWAPs its outputs are 12 to 144 ns longer on 33 of 46 than O3's. With one run each, the ratio's
  interval includes 1; at the same compile time it does not, and quspect is ahead.
  It is also faster to run (mean 5.0 s per run and input against 44.2 s for ours on the same circuits) and uses fewer CZ gates.
* **MIRAGE.** Ours are shorter on 51 circuits and longer on 13, 8 of them on
  4 qubits. Its mean is pulled down by three nearly linear 127- and 128-qubit circuits (GHZ-127, QNN-128, W-state-128) where its
  output takes 2.7 to 5.1 times O3's time; without them its mean cut is 4.3% and ours 12.0%. One
  run takes it longer than our search on 93 of the 101 circuits, so there is no same-compile-time row.
* **qlin.** Nine circuits, so the averages say little. It wins on both dynamic QFTs (62%) and on iterative phase
  estimation at 4, because it turns feed-forward into quantum control (deferred measurement; all of it
  on the dynamic QFTs, one of six conditionals on IQPE-4), which the joint search of Section 14 does not do; Section 16.1 adds it. Ours wins on the other 6. Its constant-depth fast paths
  take 8.3 to 59.9 µs here: Kingston has no switch, so their case tables become nested ifs. The other 6
  dynamic circuits exceed its own limits: more than 65,536 branches (dynamic GHZ-64, dynamic
  QFT-32 and 64), too many candidates (dynamic QFT-16, IQPE-64), more than 12 qubits (square root).

CZ gates with seed 0 (totals): on quspect's 105 circuits O3 45,829, ours 47,541, quspect 35,468; on
MIRAGE's 101 O3 39,389, ours 41,968, MIRAGE 40,651; on qlin's 9 O3 136, ours 236, qlin 264. Our
search minimizes time, not gates, and uses more CZ than O3.

**Every circuit where quspect is shorter** (µs, mean over 6 seeds):

| circuit | O3 | quspect | ours | ours longer by |
|---|---:|---:|---:|---:|
| qasmbench_gcm_13 | 86.83 | 31.48 | 83.50 | 165.2% |
| mqt_multiplier_16 | 124.07 | 44.11 | 104.12 | 136.1% |
| mqt_vbe_ripple_carry_adder_130 | 180.58 | 67.71 | 152.27 | 124.9% |
| mqt_vbe_ripple_carry_adder_34 | 41.38 | 16.34 | 34.59 | 111.6% |
| mqt_randomcircuit_4 | 11.16 | 5.75 | 10.31 | 79.4% |
| qasmbench_adder_118 | 89.30 | 41.48 | 65.47 | 57.8% |
| mqt_vbe_ripple_carry_adder_10 | 10.30 | 6.05 | 9.15 | 51.3% |
| mqt_cdkm_ripple_carry_adder_128 | 197.78 | 103.74 | 142.43 | 37.3% |
| mqt_cdkm_ripple_carry_adder_32 | 45.46 | 21.88 | 29.74 | 35.9% |
| mqt_hrs_cumulative_multiplier_5 | 19.74 | 12.77 | 17.20 | 34.6% |
| mqt_qftentangled_4 | 4.82 | 3.48 | 4.60 | 32.2% |
| mqt_multiplier_4 | 4.90 | 3.94 | 4.90 | 24.2% |
| mqt_vbe_ripple_carry_adder_4 | 3.96 | 3.09 | 3.84 | 24.2% |
| mqt_cdkm_ripple_carry_adder_4 | 4.58 | 3.60 | 4.47 | 24.1% |
| mqt_graphstate_64 | 5.74 | 3.29 | 4.01 | 22.0% |
| qasmbench_adder_28 | 20.11 | 12.68 | 15.44 | 21.8% |
| mqt_cdkm_ripple_carry_adder_8 | 9.20 | 6.32 | 7.68 | 21.6% |
| qasmbench_swap_test_115 | 87.21 | 53.30 | 63.52 | 19.2% |
| qasmbench_knn_129 | 96.41 | 62.99 | 73.69 | 17.0% |
| mqt_rg_qft_multiplier_4 | 4.67 | 4.01 | 4.60 | 14.9% |
| mqt_randomcircuit_16 | 112.81 | 87.09 | 98.77 | 13.4% |
| qasmbench_qugan_71 | 49.07 | 33.38 | 37.31 | 11.8% |
| mqt_qft_4 | 4.23 | 3.56 | 3.98 | 11.6% |
| qasmbench_knn_31 | 21.68 | 13.82 | 15.24 | 10.3% |
| mqt_draper_qft_adder_4 | 3.59 | 3.20 | 3.50 | 9.3% |
| mqt_ae_4 | 4.23 | 3.69 | 4.03 | 9.2% |
| mqt_draper_qft_adder_32 | 61.22 | 41.71 | 45.35 | 8.7% |
| mqt_qpeinexact_4 | 4.06 | 3.58 | 3.84 | 7.4% |
| qasmbench_qugan_39 | 27.49 | 17.75 | 19.02 | 7.2% |
| mqt_modular_adder_32 | 62.64 | 42.38 | 45.14 | 6.5% |
| mqt_qaoa_4 | 3.27 | 3.10 | 3.27 | 5.4% |
| mqt_wstate_128 | 25.88 | 19.31 | 20.26 | 4.9% |
| mqt_qpeexact_4 | 3.22 | 2.98 | 3.11 | 4.3% |
| mqt_qftentangled_32 | 41.68 | 32.82 | 33.87 | 3.2% |
| mqt_modular_adder_8 | 9.79 | 7.57 | 7.80 | 3.1% |
| qasmbench_swap_test_25 | 14.04 | 11.11 | 11.39 | 2.6% |
| qasmbench_knn_25 | 14.00 | 11.28 | 11.30 | 0.2% |
| mqt_graphstate_16 | 3.44 | 2.76 | 2.76 | 0.1% |

**Every circuit where MIRAGE is shorter** (µs, mean over 3 seeds):

| circuit | O3 | MIRAGE | ours | ours longer by |
|---|---:|---:|---:|---:|
| mqt_qftentangled_32 | 43.39 | 28.66 | 34.49 | 20.3% |
| mqt_qftentangled_4 | 4.82 | 4.12 | 4.60 | 11.7% |
| mqt_multiplier_4 | 4.90 | 4.56 | 4.90 | 7.5% |
| mqt_vbe_ripple_carry_adder_4 | 3.96 | 3.65 | 3.84 | 5.1% |
| mqt_rg_qft_multiplier_4 | 4.67 | 4.39 | 4.60 | 4.9% |
| mqt_qft_4 | 4.23 | 3.83 | 3.98 | 3.9% |
| qasmbench_dnn_16 | 6.38 | 5.56 | 5.72 | 3.0% |
| mqt_ae_32 | 59.41 | 40.73 | 41.78 | 2.6% |
| qasmbench_gcm_13 | 86.70 | 81.26 | 83.28 | 2.5% |
| mqt_randomcircuit_4 | 11.16 | 10.09 | 10.32 | 2.3% |
| mqt_cdkm_ripple_carry_adder_4 | 4.58 | 4.39 | 4.48 | 2.0% |
| qasmbench_ising_98 | 2.89 | 2.83 | 2.89 | 1.9% |
| mqt_draper_qft_adder_4 | 3.51 | 3.45 | 3.51 | 1.7% |

**All of qlin's circuits** (µs, mean over 6 seeds; 3 in the same-time column):

| circuit | O3 | qlin | qlin, same compile time | ours | result for ours |
|---|---:|---:|---:|---:|---|
| mqt_dynamic_qft_4 | 11.05 | 4.14 | 4.07 | 11.05 | loss |
| mqt_dynamic_qft_8 | 22.70 | 8.59 | 8.56 | 22.70 | loss |
| mqt_ghz_dynamic_16 | 6.34 | 6.37 | 6.37 | 5.56 | win |
| mqt_ghz_dynamic_4 | 5.56 | 5.56 | 5.56 | 5.52 | win |
| mqt_ghz_dynamic_8 | 5.83 | 5.80 | 5.80 | 5.56 | win |
| mqt_iqpe_4 | 8.93 | 8.50 | 8.50 | 8.87 | loss |
| mqt_iqpe_8 | 22.10 | 21.47 | 21.29 | 21.31 | win |
| qasmbench_cc_12 | 8.44 | 8.44 | 8.30 | 6.63 | win |
| qasmbench_cc_32 | 17.83 | 17.83 | 16.40 | 8.61 | win |

**Changes we had to make.**

* *MIRAGE.* The published code only counts cost, and the circuits it returns do not compute the input:
  it places mirrored gates with their two qubits exchanged, deletes SWAPs at the start without correcting
  the layout, and drops the gates of qubits that have no two-qubit gate. `tools_mirage.py` corrects the three
  without changing a routing decision or a cost. The 4 circuits it stops on (CDKM adder 128,
  adder 118, knn 129, swap test 115) end in the authors' own "Unresolved bug" error with all 3 seeds.
* *quspect.* It gets each circuit without the final measurements, which are put back afterwards. With them
  in, some of its outputs are much longer (Draper adder 32, one seed: 58.9 against 43.5 µs).

**Checks.** All 329 outputs of seed 0 use only Kingston's gates and couplers. The 161 that fit an exact
simulation (at most 22 qubits) have the input's output distribution to within 4·10⁻¹² (for quspect
and MIRAGE also from a random start state). The other 168 are too large and are **not** checked for equivalence:
56 of 105 per input for quspect, 52 of 101 for MIRAGE, and dynamic GHZ-16 and cc-32 for qlin (its own checker
accepts both). Seeds 1 to 5 were not checked.

**Limits.** Modeled time on FakeKingston, one laptop. quspect aims at fewer two-qubit gates and MIRAGE at an
estimate of depth, not at Kingston's gate times. Seed 0 of quspect and qlin ran with 6 processes and the others
with 3, which changes how many tries fit in the same-compile-time arm.

### 16.1 Gates in place of feed-forward (`gates_for_feedforward.py`)

qlin's wins above come from deferred measurement: a gate conditioned on a measured bit becomes a gate
controlled by the qubit, before its measurement. `superopt/feedforward.py` gives the joint search such
forms of a dynamic circuit as further candidates (`search_mappings(gates=4)`; off by default, so
Sections 14 to 16 stand as they are). **With them the mean cut on the 15 dynamic circuits goes from
12.6% to 51.9%, and the joint search is ahead of qlin on all 9 circuits qlin's search can handle.
Most of the gain comes from the replacement itself, not from our rules.**

**The forms.** All conditionals that can be replaced, or only those inside groups of 2, 4, 8, ...
consecutive measurements, with feed-forward kept between the groups (on the measured QFT: a QFT on so many
qubits at a time). A qubit that is measured, reset and used again goes on as a new qubit, or as a
reused one of an earlier group. Conditionals on one bit, or X, Y, Z on a parity of bits, with bodies of X, Y, Z
and Z rotations are replaced; others keep their feed-forward. Every form is scored on 10 mappings, the 4 best go
through the whole joint search, and all candidates of the search without them are still finished, so for
a given seed the output is never longer than before. The setting was chosen on IQPE-16, IQPE-32 and dynamic
GHZ-32 and 128 with seeds 1000 and 1001, not on these 15; that qlin gains on the dynamic QFTs this way was
known from the test above.

6 seeds, all arms in one run on a Linux cloud machine (its O3 numbers differ slightly from the laptop's
above). Times in µs, means over the seeds. "O3 on the forms": level 3 on every form, the fastest, without our rules or
mapping search. Counts are O3 / joint / joint with gates. Compile times from the first 3 seeds.

| circuit | O3 | O3 on the forms | qlin | joint | **joint with gates** | cut | conditionals | CZ | compile s, joint / with gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mqt_dynamic_qft_4 | 11.05 | 4.14 | 4.14 | 11.05 | 3.64 | 67.0% | 6 / 6 / 0 | 0 / 0 / 13 | 0.1 / 0.9 |
| mqt_dynamic_qft_8 | 22.70 | 8.63 | 8.58 | 22.70 | 6.97 | 69.3% | 28 / 28 / 0 | 0 / 0 / 83 | 0.1 / 4.4 |
| mqt_dynamic_qft_16 | 45.99 | 21.27 | – | 45.99 | 13.34 | 71.0% | 120 / 120 / 0 | 0 / 0 / 362 | 0.4 / 55.8 |
| mqt_dynamic_qft_32 | 92.58 | 46.17 | – | 92.58 | 30.67 | 66.9% | 496 / 496 / 0 | 0 / 0 / 1499 | 1.6 / 145.7 |
| mqt_dynamic_qft_64 | 185.77 | 95.57 | – | 185.77 | 77.02 | 58.5% | 2016 / 2016 / 3 | 0 / 0 / 4194 | 8.9 / 370.2 |
| mqt_iqpe_4 | 8.93 | 3.21 | 8.50 | 8.87 | 3.05 | 65.9% | 6 / 6 / 0 | 1 / 1 / 9 | 0.1 / 1.1 |
| mqt_iqpe_8 | 22.10 | 11.05 | 21.47 | 21.31 | 9.30 | 57.9% | 28 / 28 / 11 | 13 / 7 / 54 | 0.3 / 5.9 |
| mqt_iqpe_64 | 199.96 | 126.35 | – | 191.77 | 100.90 | 49.5% | 1950 / 1950 / 1830 | 125 / 63 / 549 | 14.9 / 174.9 |
| mqt_ghz_dynamic_4 | 5.52 | 2.68 | 5.52 | 5.49 | 2.68 | 51.5% | 3 / 4 / 0 | 4 / 3 / 5 | 0.6 / 2.5 |
| mqt_ghz_dynamic_8 | 5.80 | 4.46 | 5.83 | 5.56 | 3.25 | 43.9% | 7 / 8 / 0 | 10 / 9 / 24 | 1.3 / 9.3 |
| mqt_ghz_dynamic_16 | 6.37 | 6.34 | 6.44 | 5.56 | 5.56 | 12.8% | 15 / 16 / 16 | 22 / 21 / 21 | 2.3 / 18.9 |
| mqt_ghz_dynamic_64 | 9.71 | 9.71 | – | 5.62 | 5.57 | 42.6% | 63 / 64 / 47 | 94 / 93 / 94 | 9.5 / 140.2 |
| qasmbench_cc_12 | 8.64 | – | 8.64 | 6.63 | 6.63 | 23.2% | 25 / 25 / 25 | 25 / 30 / 30 | 10.2 / 10.2 |
| qasmbench_cc_32 | 18.70 | – | 18.70 | 8.60 | 8.60 | 54.0% | 65 / 65 / 65 | 62 / 137 / 137 | 32.4 / 32.4 |
| qasmbench_square_root_18 | 315.42 | – | – | 175.28 | 175.28 | 44.4% | 0 / 0 / 0 | 2264 / 2042 / 2042 | 226.3 / 226.3 |

* **Where the gain comes from.** On the 12 circuits with a form, the joint search alone cuts 5.7%, O3 on the
  forms 41.9%, and the two together 54.7%. The paper should credit the QFT and IQPE gains to removing
  feed-forward (a known method), and our search with choosing how much to remove and with the rest.
* **It is not free.** The circuits use many more CZ gates (dynamic QFT-64: 4,194 against 0), and IQPE
  and small GHZ more qubits: 50 instead of 2 for IQPE-64, 8 instead of 2 for IQPE-8, 12 instead of 8 for GHZ-8. That gives up what the dynamic versions are
  for. In effect the measured QFT turns back into the ordinary QFT, which Section 15 already found faster.
* **Partial replacement matters.** On IQPE-64 groups of 4 win. On dynamic GHZ-16 no form
  helps, and on GHZ-64 one gains 1%. The cc circuits' conditionals read whole registers and
  square root has none, so nothing changes there.
* **Same compile time.** The search takes longer (table). O3 with as many tries as fit in that time (at
  most 300, first 3 seeds) gains nothing on the 12 circuits with a form. qlin's programs with as many tries reach
  3.97 and 7.94 µs on dynamic QFT-4 and 8, against 3.64 and 6.80 for ours on the same seeds.
* **The feed-forward time matters.** All of this is at 0.6 µs per feed-forward; a longer one favors the forms
  more.

**Checks.** The replacement is exact by the argument in `feedforward.py`; it has no rewrite record that a checker
replays, unlike the rules. `tests/test_feedforward.py` compares the full channels (all bits and qubits) on 150 random
dynamic circuits, for 8 settings each where the result has at most 6 qubits. For dynamic QFT, IQPE and dynamic GHZ at 4 and 8, every form and the final mapped circuit
have the input's output distribution from random start states, 6 seeds each, to within 9·10⁻¹⁵. The
larger outputs with gates (dynamic QFT-16 and up, GHZ-64, IQPE-64) are too large to simulate and were **not** checked
independently. No run is longer than the joint search or O3 with the same seed.

### 16.2 Rule lengths and a slower feed-forward (`rule_length.py`)

**Rule length.** The joint search of Section 14 (no gates in place of feed-forward) with smaller tables, on the 180
suite circuits. Mean cut against O3 with the same seed; brackets are 95% intervals from resampling whole
families. 3 seeds on 153 circuits and 1 seed on the 27 slowest, on a Linux cloud machine, so the full search
gives 18.3% here and not the 18.1% of Section 14.

| rules | all 180 | the 120 not used for the design | the 22 dynamic |
|---|---:|---:|---:|
| no rules, mapping by time only | 7.0% [5.1, 9.0] | 4.5% | 2.5% |
| up to 2 operations | 11.6% [8.7, 14.5] | 7.6% | 13.3% |
| up to 3 | 16.1% [11.8, 21.0] | 10.7% | 17.7% |
| up to 4 | 17.3% [12.8, 22.2] | 11.7% | 18.8% |
| up to 5 (everything) | 18.3% [13.7, 23.2] | 12.5% | 19.0% |
| up to 5, no alternatives | 11.7% [8.5, 15.9] | 7.9% | 5.3% |

Five-operation rules add 0.95 points over four on all circuits and 0.19 on the dynamic ones. The alternative equal
pieces add 6.5 points, more than the four- and five-operation rules together. In the rows with shorter rules
the alternatives are cut to the same length; they have at most 4 operations.

**Slower feed-forward.** The outputs for the 22 dynamic circuits, scheduled again with a longer delay and not optimized
again. Mean cut (median).

| feed-forward (µs) | joint, 22 | with gates, 22 | joint, 15 not used for the design | with gates, 15 |
|---:|---:|---:|---:|---:|
| 0.6 | 19.0% (4.1%) | 50.2% (53.0%) | 12.4% | 51.7% |
| 1.0 | 18.5% (3.8%) | 51.8% (54.8%) | 12.0% | 53.8% |
| 2.0 | 17.7% (3.1%) | 54.4% (59.7%) | 11.2% | 57.4% |
| 3.45 | 16.7% (2.5%) | 56.5% (63.1%) | 10.3% | 60.4% |

No circuit becomes longer than O3's on average over its seeds. A cost per conditional block is not modeled. qlin's
authors measured 3.45 µs per block on ibm_kingston (95% interval 0.32 to 6.58). The joint search's dynamic GHZ
outputs have one block more than O3's, and at 4 to 32 qubits their gain (0.03 to 1.90 µs) is smaller than
that.

### 16.3 Rotations by any angle, and compile time (`any_angle.py`)

**One seed (0).** These numbers are the summary printed on the laptop; the raw rows are not in the repository. Section 16.6 runs the current version, which includes these rules, with 10 seeds.

**The rules** (`superopt/angles.py`, `search_mappings(..., angles=True)`, off by default). Until now `rz`, `sdg` and `z`
were opaque to the rules: 26% of the suite's instructions, and 92% of the feed-forward blocks hold a conditional `rz`.
Now such a rotation takes part in the table's rules with its angle as a symbol. Two rotations add up, two conditional
rotations on the same bit and qubit add up, and a conditional rotation right after its measurement can become two CX and
two half-angle rotations before the measurement. The last one is the known deferral of a measurement, found here
locally by the search. Every rule that is applied is proved for all angles: an entry of the channel is a
Laurent polynomial in e^(iθ) of bounded degree, so the exact prover at finitely many eighth roots of unity decides
it. This finite check is known for unitary circuits (arXiv 2506.20985). The rewrite records carry the rule, and
`certify.Checker` replays and proves them.

**Speed.** The search's local part works on bit masks, shares its table lookups and skips repeated searches that
changed nothing. `fast=True` (off by default) also leaves out work that seldom wins, which can change the output.

**Device time**, 180 suite circuits, laptop, mean cut against O3 with the same seed, ± the 95% interval over circuits
(not over seeds):

| circuits | joint | with any-angle rules | gain in points |
|---|---:|---:|---:|
| all 180 | 17.8% ± 2.8 | 21.7% ± 3.1 | 3.9 ± 1.8 |
| 160 without conditionals | 17.8% ± 2.9 | 19.9% ± 3.0 | 2.1 ± 0.7 |
| 20 with conditionals | 17.6% ± 11.3 | 35.8% ± 13.6 | 18.2 ± 14.3 |
| the 120 not used for the joint search's design | 12.4% ± 3.0 | 16.7% ± 3.7 | 4.2 ± 2.6 |

Compared with the joint search without them, 66 circuits are shorter, 15 longer (at most 9.7%, `qasmbench_dnn_51`) and 99 the same;
none is longer than O3. On the 20 circuits with conditionals, gates in place of feed-forward (Section 16.1) give 51.8%, and
55.0% together with the any-angle rules. Some of the 120 circuits were among the 24 looked at while the rules were built.

**Compile time** per circuit, each arm starting without cached lookups. "Before" is the code at 1eb83ee, run next to the
others:

| | mean | median | total against before | mean cut |
|---|---:|---:|---:|---:|
| before | 51.6 s | 8.8 s | | 17.8% |
| joint | 20.3 s | 4.0 s | 2.55x faster | 17.8% |
| any-angle rules | 33.0 s | 7.1 s | 1.57x faster | 21.7% |
| fast | 17.1 s | 3.6 s | 3.02x faster | 17.7% |
| any-angle rules, fast | 27.2 s | 5.9 s | 1.90x faster | 21.5% |

`joint` gives the same device time as "before" for every candidate of all 180 circuits. With gates in place of feed-forward the
20 circuits take 60.6 s on average, and 121.0 s with the any-angle rules. The laptop's memory was nearly full during part of the run, so a few
compile times may be slightly high.

**Checks.** 146 outputs of 69 circuits with at most 16 qubits (compiled on the Linux cloud machine, seed 0) have the input's exact output distribution
from a random product state, to within 4·10⁻¹⁴, except one of QFT-16 at 1.3·10⁻⁵. Plain O3 shows the same difference there:
it drops rotations of about 5·10⁻⁵ rad. Larger outputs were not simulated.

### 16.4 Compiled search and the quick mode (`compile_time.py`)

Any-angle rules on, seed 0, Linux cloud machine (4 cores, 4 circuits at once, one thread each), CPU time per
circuit. "Before" is c3c378c. These times are not comparable with Section 16.3's, which are the laptop's.

| circuits | | mean | median | total time | typical circuit | mean cut against O3 |
|---|---|---:|---:|---:|---:|---:|
| all 180 | before | 76.7 s | 15.9 s |  |  | 22.0% ± 3.1 |
|  | now, default settings | 31.9 s | 6.7 s | 2.4x | 2.4x | 22.0% ± 3.1 |
|  | now, quick mode | 5.2 s | 1.4 s | 14.7x | 8.9x | 22.8% ± 3.2 |
| the 120 held-out | before | 83.7 s | 8.0 s |  |  | 16.9% ± 3.7 |
|  | now, default settings | 29.2 s | 4.3 s | 2.9x | 2.4x | 16.9% ± 3.7 |
|  | now, quick mode | 5.7 s | 1.0 s | 14.7x | 8.2x | 17.3% ± 3.9 |

"Total time" is the ratio of the sums, "typical" the geometric mean of the circuits' ratios. The default settings gave the same
device time as before on all 180 circuits. With quick mode 62 circuits are shorter than before, 78 longer (at most
24%, `qasmbench_qft_29`) and 40 the same; on average they are 1.1% ± 1.2 shorter. CPU times on this machine
move by some 25%: 36 circuits of "before", run again, took 24% longer in total than the first time, and an earlier full run of quick mode
took 5.7 s on average. Plain level 3 alone takes 3.9 s on average (median 0.27 s), nearly all of it Qiskit's VF2
layout searches on a few circuits of about 128 qubits. The iterative phase estimation circuits gain least, 2x to 3x.

**Default settings: meant to give the same circuits, faster.** The search passes and the rule lookups run in C++
(`superopt/native/`), compiled on first use with the machine's C++ compiler, or with `pip install ziglang`
(tried on Windows with version 0.17.1). Without either, the Python search gives the same circuits. Only the output is proved now, not the candidates
that lose. The proofs themselves are as before; the window check works on the window's own wires, and the check of moved
instructions compares only pairs that change places. Both were compared with the versions they replace on random cases.

**Quick mode (`quick=True`, off by default): other circuits.** On top of `fast=True`:

* *Own mapper* (`superopt/mapper.py`): SABRE's search in C++, 100 random layouts, with the time at which a SWAP can start in the
  score, and the best routing by scheduled time. Undoing the SWAPs of every mapping used must give back the input; this is
  checked in Python.
* *Estimate instead of finishing*: the six best pairs of version and mapping are compared by the modeled end after one search
  pass, and one is finished.
* *Fewer passes after routing*: at most six, and two without a change end the search.
* *Limits on Qiskit's VF2 layout searches*, which take one to two minutes on some 128-qubit circuits. This also shortens the level 3
  run that quick mode compares with, so its output can be slower than the full level 3: 19 circuits are, by at most 2.0%.

The choices were made on the 60 design circuits. The mapper's weights are the exception: chosen from six settings on 24 circuits, some
of them held-out. One seed, so single circuits can move by several percent from the mapper's random choices alone.

**Checks.** The 87 quick-mode outputs small enough to simulate (at most 16 qubits) have the input's output distribution from a
random product state, to within 2·10⁻¹³, except QFT-16 (1.3·10⁻⁵) and AE-16 (2.9·10⁻⁵). For QFT-16 plain O3 shows the same difference.
For AE-16 the circuit is exact until Qiskit's CommutativeCancellation, which drops a tiny rotation. Two circuits, IQPE-32 and IQPE-64, were
left out because their simulation did not finish. On the Windows laptop the library was built and 21 of its tests pass; nothing was timed there yet.

### 16.5 Routing by device time (`time_search.py`)

**One seed (0), Linux cloud, all arms on the same machine and inputs.**

**The method** (`superopt/time_router.py`, driver `superopt/time_search.py`, function `search_times`). The joint search of
Section 14 lets Qiskit's SABRE place the SWAPs and keeps the fastest of 100 tries. SABRE counts SWAPs and keeps commuting
gates in the order they were written. The new router works on the device's clock and changes the circuit while it routes:

1. *Commuting gates have no order.* Consecutive gates that are diagonal on a qubit, or functions of X there, run in whatever
   order is fastest, and `cx a b; phases on b; cx a b` moves as one gate.
2. *A SWAP after a gate on the same pair is cheap*: one CZ more, or none after a block of three. The router prices this, and
   from a line start it also tries a SWAP after every gate, and a swap network, which is how a QFT is best routed.
3. *Gathering.* `cx x t; cx y t = cx x y; cx y t; cx x y` lets a parity travel through a neighbour, so many CX with a common
   target (or control) become a tree on the lattice.

The search tries many start layouts and weights, then improves the best routings locally, with fixed counts of steps, so a
seed gives the same circuit on every run. The proved versions of the circuit, the rules after routing and O3 itself as a candidate stay as in
Section 14, with the any-angle rules of Section 16.3. The parts are known:
routing by gate durations (CODAR, arXiv 2002.10915; SlackQ, 2009.02346), SWAPs priced by what later optimization saves (2205.10596), and
CX trees on a lattice (Steiner trees, 1904.00633, 1904.01972). What is measured here is all of them in one search by scheduled time, together with the rules.

**Proof.** The compiled router is not trusted. Every routing that is finished is read back and proved equal to its input at any
width (`Routed.check`): SWAPs are undone by tracking qubits, each gathering pair is removed by moving its first CX through the gates between,
and what is left must be the input up to exchanges of commuting gates. During development the check stopped one circuit of the
suite, where a gathered qubit was changed too early. The router was fixed and `test_overlapping_gatherings` covers it.

**Device time**, 180 suite circuits, mean cut against O3 with the same seed, ± the 95% interval over circuits (not over seeds).
"Joint" is the search of Section 14 with the any-angle rules and `fast=True`; "router alone" uses no rule:

| circuits | n | joint | router alone | router and rules | gain in points |
|---|---:|---:|---:|---:|---:|
| all | 180 | 21.9% ± 3.1 | 26.6% ± 3.7 | **33.8% ± 3.8** | 11.9 ± 1.8 |
| without conditionals | 160 | 20.0% ± 3.0 | 27.4% ± 3.9 | **32.8% ± 3.9** | 12.7 ± 1.9 |
| with conditionals | 20 | 36.5% ± 13.7 | 20.6% ± 14.2 | **41.7% ± 15.7** | 5.2 ± 4.2 |
| … with gates in place of feed-forward (Section 16.1) | 20 | 55.4% ± 8.6 | | **62.8% ± 9.4** | 7.4 |
| not used for the joint search's design | 120 | 16.8% ± 3.7 | 18.6% ± 4.2 | **26.5% ± 4.6** | 9.7 ± 2.1 |
| used for the design | 60 | 32.0% ± 4.7 | 42.6% ± 5.5 | **48.2% ± 5.3** | 16.2 ± 3.2 |

* Against joint, 129 circuits are shorter, 7 longer and 44 the same. None is longer than O3 (by construction).
* **Where it is longer than joint:** dynamic GHZ-128 (20.3%), exact QPE-32 (15.3%), W-128 (2.6%), and 4 more by at most 0.9%. Taking the
  faster of the two searches per circuit would give 33.9%.
* **The swap network** (point 2) is why large QFTs are now fast. In a QFT on a line, every pair of qubits meets once if neighbours swap after
  each gate. Level 3 deletes the smallest rotations, so some pairs have no gate, and a router that only swaps after gates loses the pattern there.
  With the network, neighbours that have no gate left with each other swap anyway. Against the router without it (one seed each, the first
  version of this section): dynamic QFT-64 is 48.9% shorter, entangled QFT-32 36.0%, dynamic QFT-32 35.5%, QFT-32 26.1%; the mean over the 180 went from 33.0%
  to 33.8%. Single circuits moved both ways by up to 17% from the changed random choices.
* The router's settings were chosen on design circuits and on QFT circuits made for that purpose. Results of the 120 others were seen while
  bugs were fixed, and the QFT pattern was added, and later the swap network, because the large QFT circuits among them did badly in earlier runs. So the 120 are not a blind test.

**How much is left, and is 10x possible?** Not on average. An output that measures cannot take less than one measurement, 2.28 µs.
O3's circuit is at least 10 times that long for only 57 of the 180, and 5 times for 89. If every gate took no time at all, the mean cut
would be 72.5%. If every pair of qubits had a coupler, so that no SWAP was needed, the same versions of the circuits would give about 43%
(an estimate, not a bound: other rewrites may exist). Circuits by how many times faster than O3 they became:

| | ≥1.5x | ≥2x | ≥3x | ≥5x | ≥10x |
|---|---:|---:|---:|---:|---:|
| circuits (of 180) | 85 | 48 | 24 | 6 | 1 |

The largest are the 32-qubit two-local VQE (11.3x, which joint reaches too), Bernstein-Vazirani 140 (9.7x), counterfeit coin 151 (9.4x) and
Bernstein-Vazirani 128 (8.9x). Mean cuts of some families, with the two references above:

| family | joint | router and rules | no SWAPs needed | gates take no time |
|---|---:|---:|---:|---:|
| swap test (4) | 29.2% | 69.2% | 82.8% | 92.9% |
| KNN (5) | 28.7% | 67.7% | 81.8% | 92.2% |
| dynamic QFT (5) | 69.9% | 75.6% | 80.4% | 92.1% |
| counterfeit coin (4) | 45.3% | 64.9% | 66.1% | 86.9% |
| Bernstein-Vazirani (QASMBench) (5) | 48.5% | 63.1% | 67.4% | 75.0% |
| modular adder (6) | 27.9% | 47.9% | 55.7% | 85.3% |
| Deutsch-Jozsa (6) | 23.6% | 46.5% | 49.2% | 59.4% |
| inexact QPE (4) | 27.7% | 42.5% | 50.9% | 77.3% |
| QAOA (4) | 20.0% | 41.8% | 53.0% | 74.0% |
| QFT (4) | 34.0% | 40.9% | 49.5% | 76.9% |
| entangled QFT (4) | 35.8% | 40.7% | 49.4% | 78.9% |
| CDKM adder (6) | 23.0% | 37.6% | 41.9% | 84.3% |
| exact QPE (4) | 24.4% | 23.9% | 46.8% | 74.0% |
| GHZ (6) | 3.4% | 15.5% | 33.8% | 49.4% |
| W state (MQT) (6) | 2.1% | 1.7% | 2.6% | 56.1% |
| VQE SU2 (5) | 0.0% | 0.0% | 10.9% | 49.5% |
| Ising (5) | 0.2% | 0.4% | 0.9% | 19.5% |

**Compile time.** CPU time per circuit on the code with Section 16.4's compiled search, 4 circuits at once on the 4-core cloud machine; the
rows for the joint search are Section 16.4's, from another run on the same kind of machine:

| | mean | median | mean cut against O3 |
|---|---:|---:|---:|
| joint, default settings | 31.9 s | 6.7 s | 22.0% |
| joint, quick mode | 5.2 s | 1.4 s | 22.8% |
| router and rules | 12.4 s | 3.8 s | 33.8% |

Of the router's 12.4 s, 7.8 are the routing, 2.1 the search after routing, 0.8 the versions and 1.8 O3 itself. With gates in place of
feed-forward the 20 circuits with conditionals take 52 s on average. In the published rows the `joint` seconds are from before the
speed-up of Section 16.4. The first use after installation also compiles the router once (numba, a
new dependency).

**Checks.** 176 outputs of the three arms with the router, from 84 circuits with at most 16 qubits, were simulated from a random product
state. They have the input's exact output distribution to within 10⁻⁹. Three exceptions, one each of QFT-16, entangled QFT-16 and AE-16, differ by at
most 2.9·10⁻⁵. On QFT-16 plain O3 differs by 1.3·10⁻⁵ too, because it drops tiny rotations. On
AE-16 the circuit is right to 3·10⁻¹⁴ after the router and the rules, and Qiskit's `CommutativeCancellation`, which runs after them, brings the
difference in. Larger outputs, and IQPE-32, IQPE-64, QAOA-16 and random circuit 16 (too heavy to simulate), were not simulated; their routing and rewrites are proved, Qiskit's own passes are not.

### 16.6 The best version against O3, quspect, MIRAGE and qlin (`final_compare.py`)

**Correction, 2026-12-30:** 29 of the 1,800 runs of ours (4 circuits) were timed too short (Section 16.25). With the mistake fixed the numbers below change by at most 0.1 points.

Section 16 compared the older joint search. This is the same test with the current best version, `search_times` (Section 16.5: router by
device time, any-angle rules) at its default settings, on all 180 circuits. **Its circuits are shorter on average than those of all four; on adders and
multipliers it is only even with quspect, which wins 11 of 20.**

**The test.** As in Section 16: same input files, only Kingston's gates and couplers, the same 4 extra passes, one calculator for every arm, and
for quspect and qlin the faster of two inputs. 10 seeds for every arm; MIRAGE 6 (its routing runs only on Linux, so it was done on the cloud machine,
and its circuits were timed on the laptop). Everything else ran in one night on the laptop, 4 circuits at once. "Same compile time" is the
fastest of as many runs of the tool as fit in our time (at least 1, at most 300; first 5 seeds). Per circuit the mean over seeds, per group the mean over circuits ± the 95%
interval over circuits.

**Against O3 with the same seed:**

| circuits | n | our cut |
|---|---:|---:|
| all | 180 | 33.5% ± 3.8 |
| not used for the joint search's design | 120 | 26.0% ± 4.5 |
| used for the design | 60 | 48.5% ± 5.2 |
| with conditionals | 20 | 41.8% ± 15.7 |
| … with gates in place of feed-forward (Section 16.1) | 20 | 63.3% ± 9.1 |

The mean over the 180 circuits lies between 33.3% and 33.7% for each of the 10 seeds, so the seed hardly matters; the choice of circuits does. No output is longer than O3's (O3 is a
candidate, so by construction), and 24 circuits gain nothing.

**Against each tool** (the tools ran only on the 120 circuits not used for the design; cuts are against O3; a ratio below 1 means ours is shorter; wins are ours):

| against | n | its cut | our cut | medians, its / ours | ours / its | win / tie / loss |
|---|---:|---:|---:|---:|---:|---:|
| O3, same compile time | 180 | 6.8% ± 1.1 | 33.5% ± 3.8 | 5.3% / 29.6% | 0.64 (0.60 to 0.69) | 156 / 24 / 0 |
| quspect | 105 | 15.5% ± 3.7 | 24.0% ± 4.5 | 9.8% / 19.2% | 0.87 (0.81 to 0.93) | 73 / 11 / 21 |
| … adders and multipliers | 20 | 34.6% ± 7.9 | 33.9% ± 7.9 | 31.6% / 31.2% | 1.01 (0.88 to 1.16) | 9 / 0 / 11 |
| … the others | 85 | 11.0% ± 3.6 | 21.6% ± 5.2 | 0.0% / 15.9% | 0.83 (0.77 to 0.91) | 64 / 11 / 10 |
| quspect, same compile time | 105 | 15.4% ± 3.7 | 24.1% ± 4.5 | 9.7% / 18.2% | 0.86 (0.81 to 0.93) | 76 / 11 / 18 |
| MIRAGE | 103 | -5.9% ± 11.5 | 23.1% ± 4.4 | 0.0% / 18.1% | 0.72 (0.66 to 0.79) | 82 / 20 / 1 |
| … adders and multipliers | 20 | 4.6% ± 3.2 | 34.0% ± 7.9 | 4.6% / 31.5% | 0.67 (0.59 to 0.76) | 20 / 0 / 0 |
| qlin | 9 | 14.6% ± 20.6 | 30.2% ± 24.4 | 0.6% / 12.4% | 0.77 (0.59 to 1.00) | 8 / 0 / 1 |
| qlin, same compile time | 9 | 16.0% ± 21.2 | 30.0% ± 24.4 | 4.0% / 12.4% | 0.79 (0.61 to 1.01) | 8 / 0 / 1 |
| qlin, ours with gates in place of feed-forward | 9 | 14.6% ± 20.6 | 56.4% ± 14.4 | 0.6% / 65.4% | 0.50 (0.37 to 0.68) | 9 / 0 / 0 |

* **quspect.** The older joint search was behind it (ratio 1.04, 38 losses); the new version is ahead (0.87, 21 losses). On the 20 adders and multipliers the two
  are even in the mean. Ours is more than 3% shorter on 50 circuits, quspect's on 15. Its outputs use fewer CZ gates: 341 on average, against 598 for ours and 430 for O3.
* **MIRAGE.** Its mean is pulled down by three circuits (GHZ-127, QNN-128, W-state-128) that come out 2.7 to 5 times as long as O3's. Without them its cut is 3.6% and
  ours 23.2%, so the conclusion does not depend on them. Our one loss is Ising-98, by 0.1%. Its own code stops with an error on 2 of the 105 circuits for every seed and on 3 more for some seeds.
* **qlin.** Its search handles 9 circuits, so the averages say little. It wins on IQPE-4; with gates in place of feed-forward ours is shorter on all 9.
* **Compile time**, mean per circuit: ours 8.9 s (median 2.7) and O3 1.0 s on the 180; quspect 9.8 s for both inputs against our 7.8 s on its 105;
  qlin 0.3 s against 1.1 s on its 9; MIRAGE's published Python 178 s for the routing alone, on the cloud machine. The laptop was running 4 circuits at once, so single times are rough.

**Every circuit where quspect is shorter** (µs, mean over 10 seeds):

| circuit | O3 | quspect | ours | ours longer by |
|---|---:|---:|---:|---:|
| qasmbench_gcm_13 | 86.60 | 31.48 | 72.98 | 131.9% |
| mqt_multiplier_16 | 125.10 | 43.58 | 67.60 | 55.1% |
| mqt_randomcircuit_4 | 11.11 | 5.75 | 8.70 | 51.4% |
| mqt_vbe_ripple_carry_adder_34 | 40.65 | 16.29 | 24.10 | 47.9% |
| mqt_vbe_ripple_carry_adder_130 | 178.96 | 67.22 | 97.51 | 45.1% |
| mqt_vbe_ripple_carry_adder_10 | 10.15 | 6.01 | 7.53 | 25.3% |
| mqt_hrs_cumulative_multiplier_5 | 19.79 | 12.66 | 15.01 | 18.5% |
| mqt_vbe_ripple_carry_adder_4 | 3.98 | 3.10 | 3.61 | 16.4% |
| mqt_cdkm_ripple_carry_adder_32 | 45.55 | 22.02 | 24.53 | 11.4% |
| mqt_cdkm_ripple_carry_adder_8 | 9.24 | 6.32 | 6.94 | 9.8% |
| mqt_ae_4 | 4.26 | 3.66 | 3.94 | 7.7% |
| mqt_cdkm_ripple_carry_adder_4 | 4.58 | 3.60 | 3.84 | 6.5% |
| mqt_wstate_128 | 25.63 | 19.31 | 20.36 | 5.4% |
| qasmbench_adder_28 | 19.95 | 12.77 | 13.29 | 4.1% |
| mqt_qftentangled_4 | 4.74 | 3.48 | 3.60 | 3.6% |
| mqt_multiplier_4 | 4.90 | 3.94 | 4.04 | 2.5% |
| mqt_qpeinexact_4 | 4.09 | 3.55 | 3.61 | 1.6% |
| mqt_qpeexact_4 | 3.23 | 2.98 | 3.02 | 1.5% |
| mqt_qpeexact_32 | 52.73 | 41.74 | 42.25 | 1.2% |
| mqt_qft_4 | 4.27 | 3.56 | 3.58 | 0.6% |
| mqt_qaoa_4 | 3.27 | 3.10 | 3.12 | 0.5% |

**All of qlin's circuits** (µs, mean over 10 seeds):

| circuit | O3 | qlin | ours | ours with gates in place of feed-forward |
|---|---:|---:|---:|---:|
| mqt_dynamic_qft_4 | 11.05 | 4.18 | 3.29 | 3.29 |
| mqt_dynamic_qft_8 | 22.70 | 8.77 | 5.43 | 5.43 |
| mqt_ghz_dynamic_16 | 6.34 | 6.37 | 5.56 | 4.76 |
| mqt_ghz_dynamic_4 | 5.56 | 5.56 | 5.50 | 2.71 |
| mqt_ghz_dynamic_8 | 5.83 | 5.80 | 5.55 | 3.19 |
| mqt_iqpe_4 | 8.93 | 8.50 | 8.74 | 2.97 |
| mqt_iqpe_8 | 22.10 | 21.47 | 20.52 | 5.50 |
| qasmbench_cc_12 | 8.74 | 8.74 | 5.86 | 5.86 |
| qasmbench_cc_32 | 17.74 | 17.74 | 6.12 | 6.12 |

**Checks.** All 2,000 of our outputs use only Kingston's gates and couplers. The 600 small enough (at most 10 qubits and 12 bits) were simulated from a random product state and have the
input's exact output distribution to within 7·10⁻¹⁴. The larger ones were not simulated; their routing and rewrites are proved, Qiskit's own passes are not. The tools' outputs were not
checked again here (Section 16 did, for seed 0). The device check first stopped 24 jobs on dynamic GHZ circuits because it did not know the classical copy of a bit; it was corrected and
those jobs were run again.

**Limits.** Modeled time on FakeKingston, one laptop. The 120 circuits are not a blind test for this version: their results were seen while the router was built (Section 16.5).

### 16.7 A blind test on 97 new circuits (`blind_test.py`)

The 120 circuits of Section 16.6 had been seen while the router was built. This test runs the same version, with no change to the search, on circuits
that were never used in this project. **It beats O3 clearly (27.7% ± 3.5 shorter) and qlin on average, but not quspect: quspect's circuits are shorter
on 48 of 72, by about 5% on average. Its lead comes from the small reversible circuits of RevLib, where it wins all 25; on the other 47 the two are close.** So
"shorter than quspect" holds for the suite of Section 16.6 and not in general.

**The circuits.** The list was fixed by a rule and committed (15871c3) before any compiler ran on it: four public sources, at most 25 circuits each in the order of a hash,
leaving out every algorithm that is in the 180-circuit suite, and at most 156 qubits and 3,000 operations. Feynman (reversible and arithmetic, 25), RevLib (25), VeriQBench (25,
3 of them dynamic) and qlin's own benchmarks (22, all dynamic). quspect got the 72 ordinary circuits, qlin the 25 dynamic ones. MIRAGE was not run.

**The test.** As in Section 16.6, 10 seeds. 93 circuits ran on the laptop and 4 (`qec_repetition9_0`, `9_1`, `11_0`, `11_1`) on the cloud machine; all arms of a circuit ran on the same machine.

**Against O3 with the same seed:**

| circuits | n | our cut |
|---|---:|---:|
| all | 97 | 27.7% ± 3.5 |
| Feynman | 25 | 31.6% ± 4.1 |
| RevLib | 25 | 40.0% ± 4.7 |
| VeriQBench | 25 | 15.0% ± 7.3 |
| qlin's benchmarks | 22 | 23.6% ± 8.1 |
| ordinary | 72 | 30.1% ± 3.8 |
| dynamic | 25 | 20.8% ± 7.8 |
| … with gates in place of feed-forward | 25 | 27.1% ± 7.3 |

The mean over the 97 lies between 27.2% and 28.2% for each seed. No output is longer than O3's (by construction).

**Against each tool** (cuts are against O3; a ratio below 1 means ours is shorter; wins are ours):

| against | n | its cut | our cut | medians, its / ours | ours / its | win / tie / loss |
|---|---:|---:|---:|---:|---:|---:|
| O3, same compile time | 97 | 7.2% ± 1.6 | 27.8% ± 3.5 | 5.2% / 28.8% | 0.76 (0.73 to 0.79) | 85 / 12 / 0 |
| quspect | 72 | 32.8% ± 4.3 | 30.1% ± 3.8 | 30.5% / 33.1% | 1.05 (1.01 to 1.10) | 20 / 4 / 48 |
| … RevLib | 25 | 51.3% ± 4.4 | 40.0% ± 4.7 | 55.9% / 43.1% | 1.24 (1.19 to 1.29) | 0 / 0 / 25 |
| … Feynman | 25 | 30.1% ± 3.2 | 31.6% ± 4.1 | 29.5% / 32.0% | 0.97 (0.92 to 1.03) | 11 / 0 / 14 |
| … VeriQBench | 22 | 14.9% ± 6.0 | 17.0% ± 7.9 | 13.2% / 13.0% | 0.96 (0.89 to 1.05) | 9 / 4 / 9 |
| quspect, same compile time | 72 | 32.1% ± 4.3 | 30.3% ± 3.8 | 31.4% / 34.2% | 1.04 (0.99 to 1.09) | 20 / 5 / 47 |
| qlin | 25 | 10.8% ± 8.6 | 20.8% ± 7.8 | 0.0% / 17.9% | 0.90 (0.73 to 1.09) | 18 / 2 / 5 |
| … without the 11 circuits below | 14 | 17.1% ± 14.7 | 16.9% ± 12.3 | 3.7% / 10.0% | 1.03 (0.74 to 1.42) | 8 / 2 / 4 |
| qlin, same compile time | 25 | 16.6% ± 8.4 | 20.5% ± 7.6 | 9.5% / 17.5% | 0.96 (0.81 to 1.16) | 18 / 2 / 5 |
| qlin, ours with gates in place of feed-forward | 25 | 10.8% ± 8.6 | 27.1% ± 7.3 | 0.0% / 19.9% | 0.82 (0.69 to 0.98) | 23 / 0 / 2 |

* **quspect.** On Feynman and VeriQBench the intervals of the ratio include 1, so neither is clearly ahead; our medians are higher on all 72 together, but it wins more circuits. Its outputs use
  fewer CZ gates: 271 on average, against 423 for ours and 452 for O3. Ours does best on GF(2^n) multipliers, the supremacy circuits and quantum volume.
* **qlin.** The interval of the ratio includes 1, although ours wins 18 of 25: on 5 circuits, mostly fan-outs and `mbqc_chain4`, its replacement of feed-forward by gates is much better. With our
  option that does the same, ours is ahead (23 of 25). These are qlin's own benchmark circuits.
* **Compile time**, mean per circuit: ours 8.1 s against quspect's 27.2 s for both inputs; ours 51.4 s against qlin's 2.1 s. Machines were loaded, so single times are rough.

**A check of ours was corrected during the test.** On 11 dynamic circuits (`qec_repetition7`, `9`, `11`, `qec_surface3` and `dynamarq_repetition5`, both versions of each, and `dynamarq_fanout4`) the last
device check stopped every run: it took a conditional block with one-qubit gates on two distant qubits for a two-qubit gate. The check now looks at the gates inside the block (72ca22f); the search
was not changed. Those 11 were then run again, all arms. Without them the cut against O3 is 27.9% ± 3.8, and against qlin the two are about even (table).

**Checks.** All 1,220 of our outputs use only Kingston's gates and couplers. 520 were small enough to simulate exactly; all agree with the input to within 10⁻⁹ except
`veriq_HFVQE_hf_10_2_5` (at most 1.7·10⁻⁶), where O3 alone also differs (2.2·10⁻⁷ for seed 0) because Qiskit drops very small rotations. The tools' outputs for seed 0 were
checked too (`blind_test_verify.py`): all use only Kingston's gates and couplers, and 86 of the 97 circuits
were small enough to simulate (61 of quspect's 72, all 25 of RevLib among them, and all 25 of qlin's). They are right, with the same exception (6.8·10⁻⁸). So quspect's lead is real.

**Every circuit where quspect is shorter** (µs, mean over 10 seeds):

| circuit | O3 | quspect | ours | ours against quspect's |
|---|---:|---:|---:|---:|
| revlib_miller_11 | 7.22 | 3.28 | 5.30 | +61.8% |
| revlib_sf_274 | 83.19 | 30.12 | 46.99 | +56.0% |
| revlib_mod8_10_177 | 47.75 | 20.58 | 28.30 | +37.5% |
| revlib_4gt12_v0_86 | 27.10 | 11.27 | 14.96 | +32.7% |
| revlib_ex3_229 | 43.09 | 18.61 | 24.47 | +31.5% |
| revlib_hwb4_49 | 24.92 | 11.59 | 15.04 | +29.8% |
| revlib_3_17_13 | 5.42 | 3.30 | 4.29 | +29.7% |
| revlib_sym6_316 | 27.12 | 11.68 | 15.01 | +28.4% |
| revlib_4gt11_82 | 4.87 | 3.08 | 3.86 | +25.6% |
| veriq_QCNN_qcnn_16 | 15.19 | 9.55 | 11.96 | +25.3% |
| revlib_4gt4_v0_72 | 27.91 | 11.63 | 14.44 | +24.2% |
| revlib_alu_v4_36 | 12.98 | 6.70 | 8.30 | +23.8% |
| veriq_QCNN_qcnn_4 | 5.66 | 4.12 | 5.06 | +22.9% |
| feynman_mod5_4 | 7.49 | 4.12 | 5.05 | +22.4% |
| revlib_rd53_311 | 27.51 | 11.73 | 14.32 | +22.0% |
| revlib_decod24_v2_43 | 7.03 | 4.20 | 5.09 | +21.1% |
| revlib_cnt3_5_180 | 41.49 | 19.96 | 24.15 | +21.0% |
| revlib_dc1_220 | 200.86 | 78.55 | 94.94 | +20.9% |
| revlib_4_49_16 | 24.05 | 11.21 | 13.50 | +20.4% |
| feynman_barenco_tof_10 | 34.26 | 18.32 | 22.00 | +20.1% |
| revlib_pm1_249 | 188.68 | 75.10 | 89.43 | +19.1% |
| revlib_cm152a_212 | 130.81 | 52.95 | 62.24 | +17.6% |
| revlib_con1_216 | 101.44 | 41.02 | 48.20 | +17.5% |
| revlib_mini_alu_305 | 15.62 | 7.64 | 8.97 | +17.4% |
| feynman_ham15_med | 97.46 | 54.89 | 64.15 | +16.9% |
| revlib_majority_239 | 64.80 | 27.10 | 31.28 | +15.4% |
| veriq_HFVQE_hf_12_1_3 | 4.99 | 4.42 | 4.99 | +13.1% |
| veriq_HFVQE_hf_10_1_3 | 4.26 | 3.77 | 4.26 | +13.0% |
| veriq_qubit_mapping_Tokyo_20QBT_16CYC_32GN_1_0P2_0 | 3.24 | 2.76 | 3.09 | +12.0% |
| veriq_HFVQE_hf_8_1_3 | 4.00 | 3.58 | 4.00 | +11.9% |
| revlib_z4_268 | 329.47 | 145.34 | 161.84 | +11.3% |
| veriq_HFVQE_hf_10_2_5 | 4.26 | 3.88 | 4.25 | +9.4% |
| feynman_hwb6 | 21.08 | 14.40 | 15.74 | +9.4% |
| revlib_4mod5_v1_22 | 4.15 | 3.04 | 3.32 | +9.3% |
| feynman_barenco_tof_5 | 12.82 | 8.80 | 9.47 | +7.6% |
| feynman_barenco_tof_4 | 9.38 | 6.91 | 7.39 | +7.1% |
| revlib_ham3_102 | 4.02 | 3.04 | 3.26 | +7.0% |
| feynman_qcla_com_7 | 14.41 | 9.00 | 9.54 | +6.0% |
| feynman_tof_5 | 8.37 | 6.11 | 6.43 | +5.3% |
| revlib_one_two_three_v2_100 | 8.99 | 5.35 | 5.62 | +5.0% |
| feynman_mod_mult_55 | 7.87 | 6.36 | 6.68 | +4.9% |
| veriq_QCNN_qcnn_8 | 9.25 | 7.39 | 7.74 | +4.8% |
| feynman_barenco_tof_3 | 5.99 | 4.73 | 4.88 | +3.2% |
| feynman_tof_4 | 6.73 | 5.16 | 5.30 | +2.9% |
| veriq_qubit_mapping_Rochester_53QBT_8CYC_16GN_1_0P2_0 | 2.58 | 2.51 | 2.58 | +2.7% |
| feynman_tof_3 | 4.92 | 4.14 | 4.24 | +2.3% |
| feynman_qcla_mod_7 | 34.13 | 22.82 | 23.10 | +1.3% |
| feynman_tof_10 | 18.91 | 12.32 | 12.37 | +0.4% |

**Every circuit where ours is shorter:**

| circuit | O3 | quspect | ours | ours against quspect's |
|---|---:|---:|---:|---:|
| veriq_qv_quantum_volume_n10_d15_i0 | 22.33 | 23.58 | 12.88 | -45.4% |
| feynman_gf2_5_mult | 24.08 | 17.84 | 12.91 | -27.7% |
| veriq_supre_circuit_inst_7x7_10_0 | 11.05 | 8.93 | 6.58 | -26.3% |
| veriq_supre_circuit_inst_10x10_10_0 | 12.33 | 9.20 | 6.86 | -25.4% |
| veriq_supre_circuit_inst_12x12_10_0 | 16.77 | 11.71 | 8.81 | -24.8% |
| feynman_gf2_8_mult | 55.22 | 39.86 | 30.84 | -22.6% |
| feynman_gf2_7_mult | 42.16 | 28.52 | 22.62 | -20.7% |
| feynman_gf2_6_mult | 33.53 | 21.31 | 17.06 | -19.9% |
| feynman_gf2_9_mult | 58.02 | 41.74 | 34.35 | -17.7% |
| feynman_gf2_10_mult | 69.95 | 49.66 | 41.00 | -17.4% |
| feynman_ham15_low | 48.51 | 31.08 | 27.07 | -12.9% |
| veriq_rand_cliff_rand_cliff_13_GD | 20.47 | 14.52 | 13.16 | -9.4% |
| veriq_qv_quantum_volume_n13_d5_i0 | 7.58 | 6.29 | 5.71 | -9.1% |
| feynman_qcla_adder_10 | 14.73 | 11.89 | 10.83 | -9.0% |
| veriq_qv_quantum_volume_n7_d5_i0 | 6.52 | 5.80 | 5.32 | -8.4% |
| veriq_rand_cliff_rand_cliff_9_GD | 9.40 | 6.81 | 6.38 | -6.3% |
| feynman_csla_mux_3 | 11.09 | 7.99 | 7.73 | -3.2% |
| veriq_rand_cliff_rand_cliff_10_AG | 18.94 | 10.80 | 10.46 | -3.2% |
| feynman_csum_mux_9 | 14.31 | 10.03 | 9.98 | -0.5% |
| feynman_mod_red_21 | 18.56 | 13.04 | 13.01 | -0.2% |

**All of qlin's circuits** (µs, mean over 10 seeds):

| circuit | O3 | qlin | ours | ours with gates in place of feed-forward |
|---|---:|---:|---:|---:|
| qlin_dynamarq_cnot_ladder4 | 5.42 | 3.00 | 5.42 | 2.80 |
| qlin_dynamarq_fanout4 | 5.76 | 4.03 | 5.67 | 5.66 |
| qlin_dynamarq_five_qubit_code | 20.51 | 18.41 | 9.01 | 8.54 |
| qlin_dynamarq_long_range_cnot3 | 5.46 | 2.83 | 5.39 | 2.51 |
| qlin_dynamarq_repetition3_0 | 6.03 | 6.03 | 5.32 | 5.32 |
| qlin_dynamarq_repetition3_1 | 6.68 | 6.68 | 5.56 | 5.56 |
| qlin_dynamarq_repetition5_0 | 6.88 | 6.88 | 5.55 | 5.55 |
| qlin_dynamarq_repetition5_1 | 8.69 | 8.69 | 5.98 | 5.98 |
| qlin_dynamarq_steane | 22.32 | 22.25 | 10.37 | 10.37 |
| qlin_hand_decode_reset | 8.31 | 8.31 | 7.62 | 7.62 |
| qlin_hand_mbqc_chain4 | 15.74 | 3.68 | 15.74 | 15.74 |
| qlin_hand_repetition3 | 3.75 | 3.75 | 3.04 | 3.04 |
| qlin_hand_teleportation | 3.14 | 2.92 | 2.58 | 2.58 |
| qlin_jeff_teleportation | 5.46 | 2.95 | 2.58 | 2.58 |
| qlin_qec_repetition11_0 | 36.22 | 36.22 | 30.74 | 30.74 |
| qlin_qec_repetition11_1 | 39.64 | 39.64 | 33.38 | 33.38 |
| qlin_qec_repetition7_0 | 8.80 | 8.80 | 6.93 | 6.93 |
| qlin_qec_repetition7_1 | 12.00 | 12.00 | 7.78 | 7.78 |
| qlin_qec_repetition9_0 | 14.36 | 14.36 | 11.59 | 11.59 |
| qlin_qec_repetition9_1 | 18.02 | 18.02 | 12.88 | 12.88 |
| qlin_qec_surface3_0 | 16.41 | 16.40 | 7.50 | 7.50 |
| qlin_qec_surface3_1 | 17.78 | 17.78 | 10.03 | 10.03 |
| veriq_dqc_state_injection_S | 3.01 | 3.01 | 3.01 | 2.41 |
| veriq_dqc_state_injection_T | 3.01 | 3.01 | 3.01 | 2.41 |
| veriq_dqc_teleportation | 3.14 | 2.91 | 3.11 | 2.68 |

**Limits.** Modeled time on FakeKingston. The average depends on which circuits are chosen: about two thirds of the 72 ordinary ones are small reversible or arithmetic circuits. The larger outputs
were not simulated. Any later change made because of these results means that these circuits are no longer blind.

### 16.8 When ours is shorter than quspect's (`quspect_when.py`)

Sections 16.6 and 16.7 split by number of qubits and by kind of circuit; nothing was run again. **Both splits were made after the results
were seen, so they describe these circuits and predict nothing.** Cuts are against O3, wins are ours, and the interval of the ratio resamples whole
families (given from three families on).

| circuits | n | quspect's cut | our cut | ours / quspect's | win / tie / loss |
|---|---:|---:|---:|---:|---:|
| suite, 17 or more qubits | 58 | 16.3% | 32.3% | 0.76 (0.66 to 0.86) | 51 / 1 / 6 |
| suite, fewer | 47 | 14.4% | 13.7% | 1.02 (0.97 to 1.08) | 22 / 10 / 15 |
| blind test, 17 or more qubits | 18 | 28.7% | 34.5% | 0.91 (0.84 to 1.05) | 11 / 0 / 7 |
| blind test, fewer | 54 | 34.2% | 28.6% | 1.11 (1.05 to 1.17) | 9 / 4 / 41 |
| … RevLib | 25 | 51.3% | 40.0% | 1.24 (1.19 to 1.29) | 0 / 0 / 25 |
| … others | 29 | 19.5% | 18.7% | 1.01 (0.93 to 1.08) | 9 / 4 / 16 |

* **We win on wide circuits**, on 62 of 76. On the suite this holds for every limit tried between 8 and 50 qubits. In the blind test it
  starts at 17, because all RevLib files are written on 16 qubits (they use 3 to 16), and its interval includes 1.
* **quspect wins on small reversible circuits.** Outside RevLib the narrow circuits of the blind test are level.

Every circuit of both tests, each in one kind:

| circuits | n | quspect's cut | our cut | ours / quspect's | win / tie / loss |
|---|---:|---:|---:|---:|---:|
| SWAP test and kNN | 5 | 28.9% | 61.8% | 0.51 | 5 / 0 / 0 |
| Bernstein-Vazirani, Deutsch-Jozsa | 11 | 19.8% | 37.8% | 0.70 (0.63 to 0.80) | 8 / 3 / 0 |
| Modular and Draper adders | 6 | 21.9% | 37.7% | 0.76 | 6 / 0 / 0 |
| GF(2^n) multipliers | 6 | 29.5% | 44.4% | 0.79 | 6 / 0 / 0 |
| GHZ and cat states | 12 | -0.6% | 15.3% | 0.84 (0.78 to 0.89) | 11 / 1 / 0 |
| QFT, phase and amplitude estimation | 11 | 20.0% | 28.9% | 0.86 (0.77 to 0.95) | 5 / 0 / 6 |
| Variational and learning | 31 | 8.3% | 15.6% | 0.87 (0.70 to 1.00) | 19 / 4 / 8 |
| Random, supremacy, quantum volume | 13 | 19.5% | 28.5% | 0.89 (0.80 to 1.05) | 10 / 2 / 1 |
| Other Feynman arithmetic | 11 | 31.9% | 30.2% | 1.03 (0.97 to 1.09) | 5 / 0 / 6 |
| Ising, W and graph states, others | 24 | 7.3% | 5.6% | 1.03 (0.98 to 1.16) | 15 / 5 / 4 |
| Toffoli chains | 8 | 28.1% | 24.1% | 1.06 | 0 / 0 / 8 |
| Ripple-carry adders | 10 | 42.5% | 34.6% | 1.14 (1.00 to 1.33) | 2 / 0 / 8 |
| Integer multipliers | 4 | 33.7% | 26.1% | 1.16 (0.97 to 1.26) | 1 / 0 / 3 |
| RevLib | 25 | 51.3% | 40.0% | 1.24 (1.19 to 1.29) | 0 / 0 / 25 |

* Width alone does not decide on ripple-carry adders: ours is shorter on the CDKM adder with 128 qubits and QASMBench's with 118, but 45% longer on
  the VBE adder with 130.
* Keeping the shorter output per circuit would cut 26.0% on the suite and 36.2% in the blind test.
* Why the pattern looks like this was not measured. A likely reason is that quspect rebuilds small blocks numerically, and that our router gains where many
  SWAPs have to be placed.


### 16.9 A test of the claim about wide circuits (`wide_test.py`)

**Correction, 2026-12-30:** 376 of our 1,000 runs were timed too short, because our rules had put a conditional into them (Section 16.25). For the same circuits with the right time R is 0.859 (0.788 to 0.929), with 63 wins, 1 tie and 36 losses:
the claim still holds, but on reversible logic quspect is ahead (1.066, 1.009 to 1.126). With the mistake fixed and those runs repeated R is 0.824 (0.755 to 0.891), 71 / 1 / 28, and the halves are 0.993 and 0.683. The text below is as it was written.

**The claim holds: on 100 new wide circuits ours are 18% shorter than quspect's on average (R = 0.823, 0.754 to 0.890), with 72 wins, 1 tie and 27 losses. The lead
comes from one half of them. On reversible logic the two are level.** Section 16.8 had found after the fact that ours wins on wide circuits, so this test was written
down first: claim, verdict and circuits were committed before any compiler ran on them (the plan below is as committed), and the search was not changed.

| ours against | circuits | R (95% interval) | win / tie / loss |
|---|---|---:|---:|
| **quspect (the claim)** | all 100 | **0.823 (0.754 to 0.890)** | 72 / 1 / 27 |
| | logic, 50 | 0.991 (0.936 to 1.050) | 28 / 0 / 22 |
| | other, 50 | 0.683 (0.580 to 0.787) | 44 / 1 / 5 |
| quspect, our compile time | all 100 | 0.819 (0.750 to 0.886) | 73 / 1 / 26 |
| O3 | all 100 | 0.569 (0.504 to 0.633) | 92 / 8 / 0 |
| O3, our compile time | all 100 | 0.627 (0.555 to 0.696) | 92 / 8 / 0 |

* Mean cut against O3: ours 37.3% ± 4.5, quspect 27.3% ± 4.3. 1,000 runs, no error, every output on Kingston's gates and couplers.
* **Worst losses:** `multiplier_qft_r17_20` (ours 49% longer), `adder_ripple_v95` with 20 and 50 (48% and 44%), Qualtran's adders and subtractors (up to 28%).
* **Largest wins:** `iqp_embedding_50` (88% shorter), TKET's Pauli-gadget circuits (71 to 79%). They pull the mean ratio, so it should be quoted with the wins.
* **Checked by simulation** (`wide_test_verify.py`, seed 0, compiled again on the cloud machine): the 45 circuits with up to 22 qubits, from |0> and from a random product state.
  All 90 quspect outputs and 42 of our 45 were simulated; three of ours use too many wires. 40 of our 42 agree with the input to better than 1e-12 (total variation). `copula_20` differs
  by 2.5e-5 and `hhl_20` by 2.2e-5 from a random state (1e-8 from |0>); one quspect output of `hhl_20` differs by 1.2e-5. Our part is exact there: the circuits before and after our
  rules agree to 1e-14. The difference comes in with Qiskit's level 3 passes that run after them, which round off rotations of about 1e-4 and less. The 55 wider circuits were not
  simulated.

**The plan, as committed before the run:**

* **Claim.** On circuits that use 17 to 156 qubits, ours is shorter on Kingston than quspect's.
* **Verdict.** R is the geometric mean of ours / quspect's over the circuits, with a 95% interval over whole families. The claim *holds* if the whole interval is
  below 1 and ours wins more than half of the circuits. It *fails* if R is 1 or more or quspect wins more circuits. Otherwise it is *not shown*.
* **Circuits.** 100 with 17 to 128 used qubits, from 74 families: 50 reversible Boolean ones (adders, multipliers, comparators, Toffoli chains, hwb, table
  lookup), where quspect is strong, and 50 others. Families of the earlier tests are left out unless quspect was the better one there. The rule is in the
  head of `wide_test.py`; the circuits that were left out, with the reason, are in `results/wide_test_circuits.json`.
* **Enlarged before the run.** The first list had 50 circuits from 44 families (804ee3c). It was enlarged for a clearer answer, before any compiler had run on
  any of them; all 50 are still in. More sizes of the same families hardly help, so two more public libraries were added for new families: Qualtran
  (its circuits were checked against its own classical functions at small sizes) and PennyLane. Claim and verdict are the same.
* **Size of the test.** 10 seeds. On made-up results that spread about as much as those of the blind test (0.2 between families, 0.1 within them, in ln of the ratio), the
  claim comes out as holding in about 98% of tests if ours is truly 10% shorter (87% with the first list), 78% if 7% (58%), 51% if 5% (35%), and 2 to 3% if there is
  no difference. The suite's wide circuits spread more, and then the chances are lower.
* **Known limits.** 15 of the 50 reversible circuits are Toffoli chains, and many of the others are adders or comparators built on ripple carries. No circuit has more than
  3,000 operations. MIRAGE and qlin are not part of it.

| half | circuits (qubits used) |
|---|---|
| logic | qiskit_adder_ripple_v95_50 (51), qualtran_qrom_20 (20), qiskit_mcx_n_clean_m15_20 (20), veriq_permanent3x3p3 (20), qiskit_mcmt_vchain_20 (20), qualtran_multi_and_20 (21), qiskit_adder_ripple_c04_50 (50), veriq_hwb14ps (18), qualtran_less_than_constant_20 (20), qualtran_controlled_greater_than_20 (21), qiskit_mcx_2_dirty_kg24_50 (50), veriq_mod1024adder (20), qiskit_mcx_1_clean_kg24_20 (20), veriq_adder_n70 (70), qualtran_add_50 (50), qiskit_multiplier_cumulative_h18_20 (20), qualtran_comparator_20 (20), qualtran_hamming_weight_100 (100), qiskit_mcx_1_dirty_kg24_20 (20), qiskit_mcx_n_dirty_i15_50 (51), qualtran_subtract_from_100 (101), qiskit_integer_comparator_2s_100 (99), qiskit_multiplier_qft_r17_20 (20), mqt_half_adder_50 (51), qiskit_adder_ripple_r25_20 (21), mqt_full_adder_100 (100), qualtran_greater_than_100 (102), qualtran_subtract_50 (50), qualtran_controlled_add_100 (100), qualtran_less_than_equal_50 (50), qiskit_mcx_2_clean_kg24_20 (20), qualtran_out_of_place_adder_50 (52), qiskit_mcx_1_clean_b95_50 (50), qiskit_weighted_sum_carry_20 (21), qualtran_add_constant_50 (50), qiskit_mcx_n_dirty_m15_20 (20), qiskit_adder_ripple_v95_20 (21), qiskit_mcx_n_clean_m15_100 (101), qiskit_mcmt_vchain_100 (100), qualtran_multi_and_50 (51), qiskit_adder_ripple_c04_20 (20), veriq_hwb13ps (17), qualtran_less_than_constant_100 (100), qualtran_controlled_greater_than_50 (51), qiskit_mcx_2_dirty_kg24_20 (20), qiskit_mcx_1_clean_kg24_50 (50), veriq_adder_n79 (79), qualtran_add_100 (101), qualtran_comparator_100 (100), qualtran_hamming_weight_50 (51) |
| other | pennylane_mera_20 (32), pennylane_simplified_two_design_50 (50), qiskit_pauli_two_design_20 (20), qiskit_heisenberg_2d_20 (20), mqt_bmw_quark_copula_20 (20), pennylane_random_layers_20 (20), qiskit_fermi_hubbard_50 (50), mqt_hhl_20 (20), qiskit_cz_depth_line_20 (20), qiskit_unitary_overlap_100 (100), pennylane_particle_conserving_u2_20 (20), benchpress_square_heisenberg_N36 (36), qiskit_random_iqp_20 (20), tket_pf1_20_before (20), qiskit_cnot_pmh_20 (20), qiskit_ising_2d_100 (100), pennylane_qdrift_50 (50), pennylane_qaoa_embedding_20 (20), pennylane_fermionic_single_100 (101), pennylane_basis_rotation_20 (24), pennylane_fermionic_double_20 (20), qiskit_hidden_linear_function_20 (20), qiskit_cnot_kms_20 (20), pennylane_iqp_embedding_50 (50), qiskit_cnot_phase_aam_50 (50), pennylane_swap_network_20 (20), pennylane_mps_50 (50), mqt_simon_50 (49), mqt_bmw_quark_cardinality_20 (20), qiskit_random_pauli_strings_50 (49), pennylane_ttn_50 (64), tket_pf2_30_before (30), pennylane_particle_conserving_u1_20 (20), qiskit_excitation_preserving_50 (50), qiskit_pauli_feature_map_20 (20), pennylane_strongly_entangling_20 (20), pennylane_basic_entangler_100 (100), qiskit_zz_feature_map_20 (20), pennylane_mera_100 (128), pennylane_simplified_two_design_20 (20), qiskit_pauli_two_design_100 (100), qiskit_heisenberg_2d_50 (50), pennylane_random_layers_50 (50), qiskit_fermi_hubbard_20 (20), qiskit_unitary_overlap_20 (20), pennylane_particle_conserving_u2_100 (100), benchpress_square_heisenberg_N25 (25), tket_pf1_30_before (30), qiskit_cnot_pmh_50 (50), qiskit_ising_2d_50 (50) |


### 16.10 Ours against qlin on new dynamic circuits (`dynamic_test.py`)

**The claim holds: with the gates option ours are 23% shorter than qlin's on average (R = 0.772, 0.705 to 0.829), with 41 wins, 5 ties and 4 losses. The normal version,
without gates in place of feed-forward, is not ahead: R = 1.016 (0.908 to 1.098), 29 wins, 5 ties and 16 losses.** Had the normal version carried the claim, as
first planned (see "Changed before anything ran" below), the verdict would have been "fails". The lead over qlin therefore rests on the gates option.

| group | circuits | with the gates option / qlin | win / tie / loss | normal version / qlin | win / tie / loss |
|---|---:|---:|---:|---:|---:|
| all | 50 | 0.772 (0.705 to 0.829) | 41 / 5 / 4 | 1.016 (0.908 to 1.098) | 29 / 5 / 16 |
| gates | 11 | 0.690 (0.538 to 0.887) | 10 / 0 / 1 | 1.032 (0.847 to 1.254) | 6 / 0 / 5 |
| codes | 4 | 0.556 (0.370 to 0.637) | 4 / 0 / 0 | 0.556 (0.370 to 0.637) | 4 / 0 / 0 |
| patterns | 10 | 0.621 (0.550 to 0.679) | 10 / 0 / 0 | 1.580 (1.050 to 1.984) | 2 / 0 / 8 |
| arithmetic | 11 | 0.829 (0.783 to 0.874) | 11 / 0 / 0 | 0.829 (0.783 to 0.874) | 11 / 0 / 0 |
| algorithms | 11 | 1.076 (0.893 to 1.296) | 3 / 5 / 3 | 1.076 (0.893 to 1.296) | 3 / 5 / 3 |
| random | 3 | 0.844 (0.844 to 0.844) | 3 / 0 / 0 | 0.844 (0.844 to 0.844) | 3 / 0 / 0 |
| all, qlin with our compile time | 50 | 0.840 (0.770 to 0.900) | 39 / 6 / 5 | 1.106 (0.989 to 1.194) | 25 / 6 / 19 |

* Mean cut against O3: 33.9% ± 8.1 with the gates option, 19.7% ± 5.5 for the normal version, 18.7% ± 7.5 for qlin. 500 runs, no error left, every output on Kingston's gates and
  couplers.
* **Rerun:** `random_dynamic_4` and `_8` first ended in an error of the simulation that checks our outputs, which did not know a bitwise NOT in a condition. It was fixed
  (the search was not touched) and their 20 runs repeated. The 48 circuits before that gave the same verdicts (R = 0.770 and 1.026).
* **Checked by simulation:** ours on the 32 circuits with up to 10 qubits, all seeds, from a random product state: equal to 1e-13 except on `wire_cut_4`, `_6`, `_8` and `random_dynamic_8`. There
  one of our passes drops a reset that comes first on its qubit, which is right only from |0>, where the device starts. From |0> their outputs are equal as well, to 1e-13 (3 to 4 seeds each).
* **Why the four losses** (`dynamic_test_losses.py`, looked at afterwards). TFIM and `fanout_5` have one `if` that acts on several qubits. `feedforward.py` only replaces an `if` on one
  qubit, so the gates option left them alone, while qlin replaced them. Written as one `if` per qubit, which is the same program, the unchanged search gives (µs, 3 seeds):

  | circuit | qlin | ours, as in the test | ours, one `if` per qubit |
  |---|---:|---:|---:|
  | `tfim_3_2` | 5.53 | 8.63 | 5.43 |
  | `tfim_3_5` | 13.47 | 18.06 | 13.39 |
  | `tfim_5_2` | 5.60 | 8.66 | 5.46 |
  | `fanout_5` | 4.40 | 5.65 | 3.17 |

  This is a diagnosis and does not change the result above. The gap was closed afterwards and tested on circuits that had not been looked at (Section 16.13).

**The plan, as committed before the run.** No compiler result on these circuits had been looked at. qlin was only asked whether it can compile them, and what it returned was thrown away. In the blind test
(Section 16.7) ours was ahead of qlin on average, but the whole lead came from error correction: on the other circuits both were level. This test asks the
question again on circuits of many kinds.

* **Claim.** On dynamic circuits that qlin can compile, ours is shorter on Kingston than qlin's. Ours is the version that may put gates in place of feed-forward
  (Section 16.1). That replacement is a textbook method, neither ours nor qlin's, and qlin uses it too, so this compares the full tools. The normal version without it is
  reported right beside it, whatever comes out, and decides nothing. If the claim holds, it says that our optimizer beats qlin's, not that our rules do: what the
  rules add is the question of Section 16.11.
* **Verdict.** As in Section 16.9: the claim *holds* if the whole 95% interval of R is below 1 and ours wins more than half of the circuits, it *fails* if R is 1
  or more or qlin wins more circuits, and otherwise it is *not shown*. The interval is over whole families, within each group.
* **Circuits.** 50 with 3 to 25 qubits, from 30 families in 6 groups, at most 12 of one group and 3 of one family. No circuit of the suite or of the blind test is in. Families of the
  earlier tests are left out unless qlin was the better one there (fan-out, long-range CNOT, CNOT ladder, teleportation, measurement patterns). Those are in at new
  sizes, which works against us. Sources: DynamarQ, MQT Bench, QASMBench, OpenQASM's examples, Stim, graphix, Qualtran, PennyLane, qiskit-addon-cutting and the
  random dynamic circuits of BQCP (`dynamic_test_export.py`). The full rule is in the head of `dynamic_test.py`, the circuits left out are in
  `results/dynamic_test_circuits.json`.
* **Checks of the circuits.** The arithmetic circuits and the measurement patterns with up to 13 qubits were simulated: for several random measurement outcomes each
  gives the same final state, and the arithmetic ones turn classical inputs into classical outputs.
* **Known limits.** qlin simulates every program, so the circuits have at most 12 qubits or are Clifford circuits. 10 of the 50 have mid-circuit measurements or
  resets but no conditional gate, and there qlin has little to work on. No circuit has a measurement inside a conditional block.
* **What to expect.** 21 of the 50 circuits are long-range gates, teleportation and measurement patterns. In the blind test the normal version took 1.4 to 4.3 times as
  long as qlin's on four such circuits (fan-out, CNOT ladder, long-range CNOT, an MBQC chain), so it may well lose here. With the gates option ours won 23 of
  the 25 circuits there and lost on the fan-out and the MBQC chain. The six groups are reported one by one to show where each tool is ahead.
* **Changed before anything ran.** At first the normal version carried the claim (2c95c9f). It was changed to the version with the gates option because qlin has that method
  too. The choice was made after seeing the option do well in the blind test, but none of those circuits is in this list. The circuits, the measure and the verdict rule
  are the same. Before that, a second claim about ours on top of qlin's programs was planned here for a short time, and it became the test of Section 16.11.
* **Order of the night, changed just before the start.** This test runs first, then the one of Section 16.9, then the one of Section 16.11. At first Section 16.9 was to go
  first. Only the order changed. The result of this test is read while the other two still run, and nothing in them is changed after that.

| group | circuits (qubits) |
|---|---|
| gates | fanout_5 (11), cnot_ladder_8 (15), long_range_cnot_12 (14), long_range_cnot_sparse_12 (25), chain_teleport_2 (5), teleportation_12 (12), fanout_8 (17), cnot_ladder_5 (9), long_range_cnot_6 (8), long_range_cnot_sparse_6 (13), chain_teleport_3 (7) |
| codes | color_code_3_4 (10), shors_nine_qubit_code_17 (17), color_code_3_2 (10), color_code_3_3 (10) |
| patterns | mbqc_ising_2_2_ahead (10), mbqc_toffoli_1_ahead (11), mbqc_rotation_3_ahead (5), mbqc_fourier_2_ahead (6), mbqc_ansatz_3_ahead (12), mbqc_ising_2_1_ahead (7), mbqc_rotation_3 (7), mbqc_ansatz_2_ahead (8), mbqc_ising_2_1 (12), mbqc_rotation_7_ahead (9) |
| arithmetic | pennylane_select_8 (8), qualtran_add_4 (11), qualtran_controlled_add_3 (12), pennylane_semi_adder_2 (5), qualtran_add_constant_4 (11), qualtran_less_than_constant_3 (8), qualtran_out_of_place_adder_3 (10), qualtran_multi_and_5 (9), qualtran_subtract_4 (11), pennylane_controlled_semi_adder_3 (9), qualtran_qrom_6 (8) |
| algorithms | tfim_5_2 (9), wire_cut_4 (5), mlqae_3 (3), shor_n5_5 (5), gate_cut_10 (10), tfim_3_5 (5), wire_cut_6 (7), gate_cut_8 (8), tfim_3_2 (5), wire_cut_8 (9), gate_cut_4 (4) |
| random | random_dynamic_3 (3), random_dynamic_4 (4), random_dynamic_8 (8) |

### 16.11 Do the rules help whichever tool you start from? (`rules_test.py`)

**Not shown. Only one of the three claims holds, so "the rules help whichever tool you start from" cannot be said.** On circuits that quspect has finished, our optimizer with its
rules is 4.8% shorter than the same optimizer without them at the same compile time. From O3's circuits the claim fails, and from qlin's it is not shown.

| start | circuits | rules on / control (the claim) | win / tie / loss | verdict | rules on / off, one run each | win / tie / loss |
|---|---:|---:|---:|---|---:|---:|
| O3 | 150 | 0.965 (0.929 to 0.996) | 55 / 21 / 74 | fails | 0.942 (0.906 to 0.971) | 99 / 32 / 19 |
| quspect | 100 | 0.952 (0.902 to 0.990) | 56 / 9 / 35 | holds | 0.920 (0.873 to 0.957) | 81 / 17 / 2 |
| qlin | 50 | 0.989 (0.981 to 1.001) | 28 / 9 / 13 | not shown | 0.976 (0.969 to 0.982) | 38 / 9 / 3 |

The control is "rules off" with other seeds for the compile time that "rules on" took, on average 4 to 10 runs. "Rules on / off" has no such control and gives the rules more tries.

* **A few circuits carry the means** (looked at afterwards). Without the five best circuits the ratios are 0.996, 0.993 and 0.997, and the medians are 1.000, 0.996 and 0.991. The best
  ones are teleportation, TKET's Pauli-gadget circuits (`tket_pf*`) and `qaoa_embedding_20`, 42 to 70% shorter.
* **From O3 it depends on the kind of circuit** (looked at afterwards). On reversible logic the rules cost: 1.035, with 5 wins and 45 losses. There the time is better spent on more routings. On the
  dynamic circuits they help: teleportation and long-range gates 0.756, measurement patterns 0.834, arithmetic 0.973 (10 of 11 won).
* **The whole optimizer on finished circuits**, rules on against the circuit it started from: O3 0.846 (0.805 to 0.880), qlin 0.920 (0.899 to 0.934), quspect 1.011 (0.950 to 1.062, 42 wins and 56
  losses). It maps the circuit again and does not keep the one it was given. So after quspect it should not replace the circuit; the shorter one should be kept (Section 16.12).
* 900 runs, no error, every output on Kingston's gates and couplers. The outputs of the 64 starts with up to 10 qubits were simulated: equal, except `random_dynamic_8` in 5 of 6 runs from a random
  state, for the reason in Section 16.10. From |0> they are equal to 1e-13.

**The plan, as committed before the run.** Written down before any result of Sections 16.9 to 16.11 existed. The finished circuits of O3, quspect and qlin from those two tests go through our optimizer with the
rules on and with the rules off.

* **Claims.** Three, one for each start: O3 (all 150 circuits), quspect (the 100 wide ones), qlin (the 50 dynamic ones). On the circuits that this tool has finished, our
  optimizer with its rules is shorter than the same optimizer without them. "The rules help whichever tool you start from" is said only if all three hold.
* **Only the rules differ.** Both arms get the same circuit and use the same router. With the rules off neither the rules before routing nor those after it run, and
  the any-angle rules are off too. One thing is not equal by itself: with the rules on three versions of the circuit are routed, not one, so there are more
  tries. The control therefore repeats "rules off" with other seeds for the compile time that "rules on" took, and the fastest one counts. The claims are
  about "rules on" against this control.
* **Verdict.** For each claim as in Section 16.9.
* **Size.** 3 seeds. MIRAGE is not part of it, because our router would redo its work, and no tools are stacked.


### 16.12 Two tools together: keep the shorter circuit (`best_of_both.py`)

**Computed after the results, from the saved rows. No claim about it was fixed in advance.** Each tool wins on some circuits, so both can be run and the shorter circuit kept. That can
never be longer than either one, by construction, and it costs both compile times. The question is therefore whether it is more than extra tries: in the control each tool alone gets
at least the compile time of both (ours: the mean shortest of k of the ten seeds; the other tool: its run and its reruns for our compile time, five seeds).

| test, other tool | circuits | cut: ours | cut: the tool | cut: both | cut: ours, more tries | both / ours with more tries | both / the tool with more tries |
|---|---:|---:|---:|---:|---:|---:|---:|
| suite, quspect (Section 16.6) | 105 | 24.0% | 15.5% | 26.0% | 24.8% | 0.978 (0.956 to 0.997) | 0.851 (0.797 to 0.898) |
| blind test, quspect (16.7) | 72 | 30.1% | 32.8% | 36.3% | 32.1% | 0.932 (0.908 to 0.955) | 0.964 (0.941 to 0.985) |
| wide test, quspect (16.9) | 100 | 37.2% | 27.3% | 39.3% | 38.5% | 0.986 (0.965 to 1.004) | 0.814 (0.744 to 0.879) |
| suite, qlin, gates option | 9 | 56.4% | 14.6% | 56.4% | 57.0% | 1.010 (1.002 to 1.022) | 0.520 (0.402 to 0.660) |
| blind test, qlin, gates option | 25 | 27.1% | 10.8% | 31.3% | 27.5% | 0.937 (0.822 to 1.010) | 0.827 (0.774 to 0.879) |
| dynamic test, qlin, gates option (16.10) | 50 | 33.9% | 18.7% | 36.2% | 34.2% | 0.980 (0.932 to 1.011) | 0.816 (0.754 to 0.877) |
| dynamic test, qlin, normal version | 50 | 19.7% | 18.7% | 29.5% | 20.1% | 0.861 (0.769 to 0.955) | 0.945 (0.889 to 0.995) |

* **With quspect** both together are shorter than ours with more tries on the suite and on the blind test. On the wide test the interval just includes 1.
* **With qlin** this is not shown once ours has its gates option: no interval lies below 1. The normal version of ours does gain from qlin.
* Against the other tool alone, both together are clearly shorter in every test.


### 16.13 One conditional on several qubits (`conditionals_test.py`)

**Both claims hold: on 27 new circuits with a conditional on several qubits, the new version is 36% shorter than the old one (R = 0.638, 0.585 to 0.691) and 32% shorter than qlin
(R = 0.685, 0.565 to 0.829), and it wins all 27 both times.** This measures the change where it applies. It says nothing about dynamic circuits in general, and all
results of the sections above are from the old version.

**The change.** Section 16.10 lost to qlin on TFIM and one fan-out because an `if` that acts on several qubits was neither replaced by gates nor known to the time router, so such a
circuit also went to the older router. `feedforward.one_qubit_conditionals` now writes it as one `if` per qubit. This is the same program: gates on different
qubits commute, and the block changes no bit. Blocks with a two-qubit gate, a reset, a measurement or an else part stay as they are. The proved rules, which see
an `if` on one qubit, apply to them now too, which is why the normal version gains as well.

| new version with the gates option against | circuits | R | win / tie / loss |
|---|---:|---:|---:|
| **the old version (claim 1)** | 27 | 0.638 (0.585 to 0.691) | 27 / 0 / 0 |
| fan-out and TFIM (DynamarQ) | 10 | 0.751 (0.678 to 0.804) | 10 / 0 / 0 |
| five families written here | 17 | 0.579 (0.525 to 0.650) | 17 / 0 / 0 |
| **qlin (claim 2)** | 27 | 0.685 (0.565 to 0.829) | 27 / 0 / 0 |
| fan-out and TFIM (DynamarQ) | 10 | 0.789 (0.679 to 0.988) | 10 / 0 / 0 |
| five families written here | 17 | 0.630 (0.481 to 0.778) | 17 / 0 / 0 |
| qlin with our compile time | 27 | 0.751 (0.635 to 0.859) | 27 / 0 / 0 |

| for information, on the same 27 | R | win / tie / loss |
|---|---:|---:|
| old version, gates option / qlin | 1.073 (0.918 to 1.310) | 9 / 0 / 18 |
| new normal version / old normal version | 0.811 (0.731 to 0.907) | 21 / 0 / 6 |
| new normal version / qlin | 0.875 (0.753 to 1.095) | 19 / 0 / 8 |

* Mean cut against O3: 38.4% ± 6.6 with the gates option (old version 6.5% ± 3.2), 21.6% ± 7.7 for the normal version (old 5.9% ± 3.2), 10.0% ± 9.9 for qlin.
* **On TFIM the lead over qlin is small,** 0.8 to 1.9%: both make the same replacement, and little is left after it. The largest leads are on the circuits written here.
* **What it costs.** Without the gates option the new version loses to the old one on 6 circuits, by at most 2.0% (the four TFIM circuits, `fanout_7`, `logical_teleport_3`): the two versions use
  different routers there. The mean compile time with the gates option goes from 2.5 s to 4.1 s, without it from 1.6 s to 1.3 s (4-core cloud machine).
* **Fan-out to 11 and 12 targets** gains only 1% over the old version: there the search kept the conditionals.
* **Checked by simulation** (`conditionals_test_verify.py`, seed 0, normal version and gates option): all 54 outputs, up to 25 program qubits, give the input's distribution to
  1.3e-14, from |0...0> and from a random product state.
* On the 11 circuits of Sections 16.7 and 16.10 that have such blocks and showed the gap (6 seeds, looked at while the change was made, so no test) the new version is shorter on average on all 11.

**The plan, as committed before the run** (4ada589; the change itself is 3d4729f). Claims, measure and verdict rule are in the head of `conditionals_test.py`, the list is in
`results/conditionals_test_circuits.json`. Ten seeds; old version = 71bba5e; one cloud machine, one version after the other. No compiler result on these circuits had been looked at.

* **Circuits.** Fan-out to 6, 7, 9, 10, 11, 12 and TFIM at sizes 3_3, 3_4, 4_2, 4_3 from DynamarQ, all new sizes. Five families from known constructions, written in `conditionals_export.py`: Pauli rotations
  through a measured helper, GHZ blocks joined by parity measurements, teleportation of a repetition-code qubit, a parity removed by a measurement, and random circuits. The first four were
  simulated at one or two small sizes and give the state they should. `tfim_5_3`, `tfim_6_2` and `logical_teleport_5` were left out because qlin cannot compile them.
* **Limits.** Fan-out and TFIM are the families in which the gap was found. The other five were written by us, knowing the change, so they show that it works on such blocks, not how often such
  blocks occur. There are 7 families, so the intervals are rough. The time model lets conditionals on different qubits run at the same time. If a control system
  runs them one after the other, splitting a block costs time where the conditionals stay. In 194 of the 270 outputs with the gates option none is left.

### 16.14 Rewrites by parities, from quspect's method (`parity_test.py`)

**Correction, 2026-12-30:** 53 outputs of 11 circuits were timed too short (Section 16.25). With those runs repeated all three claims hold and no R of a claim changes by more than 0.001.

**All three claims hold: on 93 new circuits the new version is 12% shorter than the old one (R = 0.876, 0.857 to 0.895) and 13% shorter than quspect (R = 0.868, 0.826 to 0.906).** Given the same
processor time, the old version stays 11% behind (R = 0.893, 0.875 to 0.910). On small reversible circuits, where the old version lost to quspect on 36 of 40, the new one wins 39 of 40.
Compile time doubles. All results of the sections above are from the old version.

**Why quspect was ahead there.** Its lead comes from what it does before it places the circuit, not from its routing: it merges rotations of the same parity and builds small regions of CNOTs and rotations again
with fewer CNOTs. Without these steps and its numerical blocks its circuits were 9% longer than ours on 51 circuits it had won (one seed, the circuits used for tuning; `results/quspect_steps.json`).

**The change** (`superopt/parity.py`, `superopt/native/parity.cpp`, `superopt/time_search.py`). Our own code for both steps. It also moves between equally good networks to leave local optima, makes eight rewrites
of which a short routing search picks one (or none), and runs again after routing, where a SWAP can be absorbed. Every step is returned as a pair of circuits and proved in Python (`parity.check`).
Folding and regions are known ideas (arXiv 1303.2042, 1710.07345); the search for regions is taken from quspect (arXiv 2611.22315). What is ours is the proof of every step, the random walk and the use after routing.

| new version against | circuits | R | win / tie / loss |
|---|---:|---:|---:|
| **the old version (claim 1)** | 93 | 0.876 (0.857 to 0.895) | 73 / 17 / 3 |
| RevLib | 40 | 0.789 (0.761 to 0.819) | 39 / 1 / 0 |
| families of the wide-circuit test, other widths | 33 | 0.943 (0.907 to 0.973) | 22 / 9 / 2 |
| further families of Qiskit's library | 20 | 0.955 (0.915 to 0.987) | 12 / 7 / 1 |
| dynamic circuits, for information | 10 | 0.999 (0.996 to 1.003) | 3 / 6 / 1 |
| **the old version with the same processor time (claim 2, seed 0)** | 93 | 0.893 (0.875 to 0.910) | 59 / 21 / 13 |
| RevLib | 40 | 0.807 (0.783 to 0.834) | 38 / 1 / 1 |
| families of the wide-circuit test | 33 | 0.957 (0.923 to 0.986) | 15 / 12 / 6 |
| further families | 20 | 0.974 (0.930 to 1.008) | 6 / 8 / 6 |
| **quspect (claim 3)** | 93 | 0.868 (0.826 to 0.906) | 82 / 1 / 10 |
| RevLib | 40 | 0.904 (0.880 to 0.924) | 39 / 0 / 1 |
| families of the wide-circuit test | 33 | 0.864 (0.794 to 0.924) | 27 / 0 / 6 |
| further families | 20 | 0.809 (0.671 to 0.929) | 16 / 1 / 3 |

* **Merging beats choosing** (`--part both`, computed after the results were seen). Running the old version and quspect and keeping the shorter circuit cuts 36.6% against O3; the new version cuts 39.4%. Over the shorter of the two
  R = 0.946 (0.932 to 0.959), 65 / 15 / 13, with 12.2 s of processor time per circuit instead of 19.9 s.
* The old version against quspect on the same circuits: R = 0.992 (0.939 to 1.039), 41 / 1 / 51; on RevLib 1.145 (1.086 to 1.195), 4 / 0 / 36.
* Mean cut against O3: 39.4% (old 32.3%, quspect 31.7%).
* **Compile time.** Mean processor time per circuit 11.8 s, old version 5.3 s, typically 2.07 times as much; quspect 14.9 s, for its two inputs together. Waiting time on 4 idle cores, 30 circuits: 12.4 s
  against 8.2 s, typically 1.89 times.
* **Where it does not help.** The largest loss to the old version is 2.9% (`mcx_2_dirty_kg24_48`). quspect stays ahead on `excitation_preserving_48` (15%), `4gt11_83` (10%) and `state_preparation_6` (6%): it also rebuilds
  blocks of two qubits with arbitrary angles, which this change does not. Dynamic circuits gain nothing.
* **Checked by simulation** (`--part verify`, seed 0): 88 of the 89 outputs with up to 22 qubits give the input's distribution to 1e-13, from |0...0> and from a random state. `dicke_exchange_18` was too wide for the simulator, and
  the 14 circuits above 22 qubits were not simulated. The rewrites and the routing of every output are proved.
* **Limits.** Many RevLib circuits have relatives among those the change was tuned on, and all of them are small Toffoli networks, so the 21% there says nothing about other circuits. Without RevLib the gain over the old version is 5 to 6%.
  Three seeds; one cloud machine; Kingston's time model, no hardware run.

**The plan, as committed before the run** (57a8eaa, with the code as tested). Claims, measure and verdict rule are in the head of `parity_test.py`, the list is in `results/parity_test_circuits.json`. Old version = 1d2ee96.

### 16.15 The merged version on the circuits of the main tests (`merged_test.py`)

The tables of Sections 16.6 and 16.7 are for the version before the parity rewrites of Section 16.14. Here that version (95b217b) and the merged one ran on the same 180 suite circuits and 97 blind-test circuits, side by side
on one Linux cloud machine, seeds 0 to 2, with the gates option as well on circuits with conditionals (1,662 runs, no error left, every output on Kingston's gates and couplers).

**This is no new evidence.** The parity rewrites were tuned on circuits of these two tests, those that quspect had won among them. For the merged version the blind test is not blind. The evidence is Section 16.14, on 93 new circuits.
This section shows that the gain there is not special to that list.

| Circuits | Number | Cut against O3, before | Cut, merged | Merged / before (95%) | Shorter / same / longer |
|---|---:|---:|---:|---:|---:|
| Suite, all | 180 | 33.8% | 36.4% | 0.956 (0.927 to 0.978) | 84 / 92 / 4 |
| Suite, not used to design the joint search | 120 | 26.4% | 28.5% | 0.966 (0.939 to 0.986) | 49 / 69 / 2 |
| Blind test, all | 97 | 28.2% | 35.3% | 0.880 (0.847 to 0.913) | 69 / 24 / 4 |
| Blind test, RevLib | 25 | 40.4% | 53.8% | 0.761 (0.725 to 0.797) | 25 / 0 / 0 |
| Blind test, others | 72 | 24.0% | 28.9% | 0.926 (0.890 to 0.966) | 44 / 24 / 4 |
| Suite, dynamic, gates option | 20 | 63.2% | 63.3% | 0.997 (0.995 to 0.999) | 6 / 13 / 1 |
| Blind test, dynamic, gates option | 25 | 26.9% | 34.9% | 0.884 (0.824 to 0.985) | 13 / 12 / 0 |

* **Against the tools' stored runs** (10 seeds; the time of a finished circuit does not depend on the machine). Shorter / same / longer, and the ratio with its 95% interval:

| Tool | Circuits | Before | Merged |
|---|---:|---:|---:|
| quspect, suite | 105 | 74 / 11 / 20, 0.868 (0.793 to 0.940) | 88 / 11 / 6, 0.835 (0.769 to 0.894) |
| quspect, blind test | 72 | 19 / 4 / 49, 1.051 (0.983 to 1.130) | 53 / 4 / 15, 0.915 (0.873 to 0.962) |
| qlin, suite | 9 | 8 / 0 / 1, 0.766 (0.577 to 0.959) | 8 / 0 / 1, 0.766 (0.577 to 0.959) |
| qlin, blind test | 25 | 18 / 2 / 5, 0.900 (0.750 to 1.303) | 18 / 2 / 5, 0.817 (0.668 to 1.283) |
| qlin, gates option, suite | 9 | 9 / 0 / 0, 0.502 (0.371 to 0.636) | 9 / 0 / 0, 0.500 (0.369 to 0.632) |
| qlin, gates option, blind test | 25 | 23 / 0 / 2, 0.828 (0.696 to 1.098) | 24 / 0 / 1, 0.732 (0.621 to 1.021) |

* **Largest losses.** To the version before: `veriq_supre_circuit_inst_7x7_10_0` 6.9%, `feynman_ham15_low` 2.3%, `swap_test_83` 1.7%, `veriq_supre_circuit_inst_12x12_10_0` 1.5%, `qf21_15` 1.1%, `veriq_qv_quantum_volume_n13_d5_i0` 1.0%, `ising_42` 0.6%, `modular_adder_8` 0.3%. To quspect: `gcm_13` (90% longer), `miller_11` (32%), `qcnn_4` (21%), `qcnn_16` (18%) and four Hartree-Fock circuits (10 to 13%).
* **Dynamic circuits.** The 13 changed circuits of the blind test gain mainly from the fix for conditionals of Section 16.13, which the merged version also has: run alone (commit 1d2ee96, `--part fix`, seed 0, added after the results), the fix gives 83% of their gain (in logarithms, gates option). The parity rewrites add most on `dynamarq_steane` (17%) and `qec_surface3_0` (24% over the version with the fix alone). The suite's dynamic circuits gain nothing worth mentioning.
* **Does the machine matter?** The version before the merge gives the same times here as in the stored rows: ratio 0.9997 (0.998 to 1.001) over all 277 circuits, although single circuits differ. O3 is 0.7% slower here (1.007, 1.004 to 1.010).
* **Compile time.** Processor time per circuit without the gates option, mean 16.0 s before and 20.4 s merged, median 3.4 s and 6.2 s. The means hang on a few large circuits.
* **Checked by simulation** (`--part verify`, seed 0, up to 22 qubits): 194 of 220 outputs could be simulated, from |0...0> and from a random state. All but three agree with the input to within 4e-12. `ae_16` differs by 2.9e-5, `qft_18` by 5.9e-6 and `HFVQE_hf_10_2_5` by 2.2e-7. All three have very small
  rotations. On the last two plain O3 differs as well. On `ae_16` it does not, but our search without the parity rewrites gives the same circuit with the same difference; its input has rotations of 1e-4, and the size fits one of them being dropped, as Qiskit's
  passes after ours did on two circuits of Section 16.9. The other 26 outputs were not simulated: 20 have a condition that the simulator cannot rewrite (`cc_12`, Steane, repetition and surface codes), and 6 are too large (`iqpe_32`, `iqpe_64`, `ghz_dynamic_16`, `square_root_18`). They rest on the proofs.
* **Limits.** Three seeds here against ten in Sections 16.6 and 16.7. MIRAGE was not compared again. Modeled time, no hardware run. Four runs were repeated: two ended when the machine ran out of memory, and two outputs
  could not be saved in Qiskit's file format because their conditions compare more than 63 bits. The repeats used the same seeds and settings.

### 16.16 A test on the real chip (`kingston_test.py`, `kingston_run.py`)

**Result: both claims, fixed before the run, hold on `ibm_kingston` (2026-12-25), and again in a repeat (2026-12-27, below).** On IBM's own schedule ours is shorter on 12 of 12 circuits, by 38% on average. The answers are better by 0.077 on average (95% interval 0.022 to 0.148), but only on 8 of 12 circuits,
and a large part comes from one circuit. The claims, the circuits and the scripts were committed before any run. All results in the sections above are from the model.

**Questions.** Does the real chip's schedule agree with the model's times? And are the answers of our shorter circuits closer to the exact ones? The second question is about errors, which the other tests leave out.

**Plan.** 12 circuits that played no part in building the optimizer, each compiled by O3 (with the four passes) and by ours with seeds 0, 1 and 2: 72 compiled circuits, 4,000 shots each, ours next to O3's in the order A B ... B A.
Both go through the same step that puts a finished circuit on the best qubits of the day's calibration. No error mitigation. Claims, measure, selection rule and limits are in the head of `kingston_test.py`; the list and the reason why each other
candidate was dropped are in `results/kingston_test_circuits.json`. By IBM's formula the run takes about 105 s of the 600 s that the free plan gives in 28 days, and a pilot job before it a few seconds.

| Circuit | Kind | Time, O3 / ours (us) | CZ gates, O3 / ours |
|---|---|---:|---:|
| `textbook_logical_teleport_2` | dynamic | 5.81 / 2.87 | 9.0 / 12.3 |
| `random_blocks_10_2` | dynamic | 9.35 / 4.33 | 61.7 / 61.7 |
| `textbook_ghz_fusion_3_2` | dynamic | 5.52 / 2.99 | 7.0 / 13.7 |
| `dynamarq_tfim_3_4` | dynamic | 15.26 / 10.70 | 16.0 / 34.7 |
| `mcx_n_dirty_m15_6` | ordinary | 5.92 / 4.97 | 34.3 / 38.0 |
| `mcmt_vchain_10` | ordinary | 8.70 / 4.61 | 62.3 / 33.7 |
| `integer_comparator_2s_6` | ordinary | 5.06 / 4.08 | 26.0 / 17.7 |
| `revlib_alu_v3_34` | ordinary | 7.48 / 4.36 | 56.0 / 24.7 |
| `adder_qft_d00_6` | ordinary | 8.48 / 5.28 | 73.3 / 45.7 |
| `mcx_n_dirty_i15_6` | ordinary | 6.34 / 5.60 | 37.7 / 30.0 |
| `cnot_pmh_10` | ordinary | 12.11 / 5.65 | 161.7 / 129.3 |
| `fermi_hubbard_6` | ordinary | 3.69 / 2.83 | 23.0 / 8.0 |

(Means over the seeds, model times before placement.)

* **More CZ gates.** On four circuits (three dynamic ones and `mcx_n_dirty_m15_6`) ours is faster but has more CZ gates. The plan asked for three such ordinary circuits; only one passed the rules. Shown apart, without a claim.
* **Feed-forward.** On the dynamic circuits the gates option may replace measurement and feed-forward by CZ gates, so there the test compares waiting with extra gates, not two dynamic circuits.
* **IBM's rules** (documentation read on 2026-12-25): no nested `if`, no measurement or reset inside one, no arithmetic. It does not say whether a copy of one bit into another or a condition on the parity of several bits is accepted, so circuits with these are left out.
  Our optimizer does produce copies: that is why `random_blocks_8_3` was dropped.
* **Checked before the run.** All 72 compiled circuits give the exact answer of their program in an exact simulation, before and after placement on the stored calibration (largest distance 4e-15, `--part verify`).
* **Rehearsal, a simulation and not a result** (`--part rehearse`: IBM's Sampler interface on Qiskit Aer, 1,000 shots per compiled circuit, noise from the calibration of 2026-04-15, with decay while waiting). Mean gain in answer quality +0.041 (0.016 to 0.068), 10 of 12 circuits better;
  on the four circuits with more CZ gates 0.000, 2 of 4 better. So with this noise model the better answers come from fewer CZ gates, and a shorter time alone hardly helps. The real chip has errors that the simulation lacks, such as crosstalk and drift.
* **The pilot** (2026-12-25, 8 runs of 100 shots, 3 s of chip time; not part of the test). IBM accepted the dynamic circuits. It showed a mistake in how the script read IBM's schedules: it counted the preparation and the end of every shot, about 9 us
  that IBM adds to each circuit. The program's length now goes from the end of the one to the start of the other. **This was fixed after the pilot's schedules were seen and before the full test; the claims, the circuits and the measure of the answers did not change.**

| Pilot, seed 0 | O3, model / IBM (us) | ours, model / IBM (us) |
|---|---:|---:|
| `textbook_logical_teleport_2` | 5.59 / 5.68 | 2.75 / 2.74 |
| `dynamarq_tfim_3_4` | 14.76 / 24.83 | 10.29 / 10.28 |
| `textbook_ghz_fusion_3_2` | 5.32 / 5.30 | 2.94 / 2.94 |
| `random_blocks_10_2` | 8.50 / 8.80 | 4.22 / 4.78 |

* On `tfim_3_4` O3's circuit takes 68% longer on IBM's schedule than on the model, which lets conditionals on different qubits run at the same time and charges 600 ns for each hop. The full test shows why, below.

**Results** (`--part summary`; 144 runs of 2,000 shots in two jobs, 82 s of chip time by IBM's count). Means over the three seeds. Answer quality is the Hellinger fidelity to the exact answer, rescaled so that a uniformly random answer gives 0 and the exact one 1.

| Circuit | IBM's schedule, O3 / ours (us) | Model, O3 / ours (us) | Answer quality, O3 / ours | Gain |
|---|---:|---:|---:|---:|
| `tfim_3_4` (dynamic) * | 24.84 / 10.30 | 14.76 / 10.30 | 0.336 / 0.719 | +0.383 |
| `cnot_pmh_10` | 12.01 / 5.55 | 12.01 / 5.55 | 0.373 / 0.549 | +0.176 |
| `mcmt_vchain_10` | 8.60 / 4.51 | 8.60 / 4.51 | 0.489 / 0.643 | +0.155 |
| `revlib_alu_v3_34` | 7.38 / 4.26 | 7.38 / 4.26 | 0.735 / 0.849 | +0.113 |
| `adder_qft_d00_6` | 8.39 / 5.18 | 8.38 / 5.18 | 0.741 / 0.804 | +0.064 |
| `random_blocks_10_2` (dynamic) | 9.49 / 4.79 | 9.12 / 4.23 | 0.753 / 0.805 | +0.052 |
| `integer_comparator_2s_6` | 4.97 / 3.94 | 4.96 / 3.94 | 0.854 / 0.873 | +0.019 |
| `mcx_n_dirty_i15_6` | 6.24 / 5.50 | 6.24 / 5.50 | 0.822 / 0.830 | +0.008 |
| `ghz_fusion_3_2` (dynamic) * | 5.30 / 2.89 | 5.32 / 2.89 | 0.861 / 0.857 | -0.004 |
| `mcx_n_dirty_m15_6` * | 5.83 / 4.87 | 5.82 / 4.87 | 0.811 / 0.804 | -0.006 |
| `logical_teleport_2` (dynamic) * | 5.67 / 2.77 | 5.60 / 2.77 | 0.898 / 0.880 | -0.018 |
| `fermi_hubbard_6` | 3.60 / 2.71 | 3.59 / 2.71 | 0.844 / 0.826 | -0.018 |

(* ours has more CZ gates.)

* **Claim 1, time: holds.** Shorter on 12 of 12 (12% to 59%); the ratio of ours to O3 is within 0.04% of the model's for the median circuit. On the 57 compiled circuits without a conditional, model and IBM agree within 0.12%.
  That is partly expected: both use the gate times of the same chip. IBM's schedule is the compiled length of the program, not a time measured with a clock.
* **Claim 2, answers: holds on average.** +0.077 (0.022 to 0.148), better on 8 of 12, median gain +0.035. Each of the two passes alone gives the same picture (+0.079 and +0.075). Without `tfim_3_4` (looked at after the results) +0.049 (0.012 to 0.091).
* **Shorter is not shown to mean more accurate.** Of the four circuits where ours has more CZ gates, only `tfim_3_4` gains; the other three, shorter by 16% to 51%, lose 0.009 on average.
* **Three of our four dynamic circuits have no feed-forward left**: the gates option replaced all of it by CZ gates. Only `random_blocks_10_2` still has a conditional.
* **Where the model is wrong: repeated feed-forward.** O3's `tfim_3_4` takes 24.84 us, not 14.76. IBM's schedule runs its seven rounds of readout, broadcast and conditional strictly one after another, about 3.2 us each. The model lets the rounds on the two measured qubits overlap.
  With one or two rounds the model is off by at most 0.6 us. So the model's times for circuits with many rounds of feed-forward are too short, for every tool that keeps the feed-forward, ours included. Section 16.17 looked for a better rule, which a later check did not confirm.
* **A repeat on a second day, fixed before it runs** (written on 2026-12-25 for 2026-12-26; moved to 2026-12-27 on the 27th, before any result of a repeat was seen). The same 72 compiled circuits, shots, order and script, once, with that day's calibration and choice of qubits. The two claims are judged on that day alone, by the same rules,
  and reported next to the first day whatever they show. Two days and the same circuits: it tests whether the result depends on the day, not whether it holds for other circuits.
* **The repeat (2026-12-27): both claims hold again**, judged on that day alone. 82 s of chip time.

| Circuit | Answer quality 2026-12-25, O3 / ours | Gain | Answer quality 2026-12-27, O3 / ours | Gain |
|---|---:|---:|---:|---:|
| `cnot_pmh_10` | 0.373 / 0.549 | +0.176 | 0.410 / 0.595 | +0.185 |
| `tfim_3_4` * | 0.336 / 0.719 | +0.383 | 0.570 / 0.714 | +0.144 |
| `mcmt_vchain_10` | 0.489 / 0.643 | +0.155 | 0.555 / 0.694 | +0.139 |
| `fermi_hubbard_6` | 0.844 / 0.826 | -0.018 | 0.798 / 0.883 | +0.086 |
| `integer_comparator_2s_6` | 0.854 / 0.873 | +0.019 | 0.788 / 0.870 | +0.082 |
| `random_blocks_10_2` | 0.753 / 0.805 | +0.052 | 0.705 / 0.786 | +0.081 |
| `ghz_fusion_3_2` * | 0.861 / 0.857 | -0.004 | 0.784 / 0.856 | +0.072 |
| `revlib_alu_v3_34` | 0.735 / 0.849 | +0.113 | 0.781 / 0.845 | +0.065 |
| `logical_teleport_2` * | 0.898 / 0.880 | -0.018 | 0.838 / 0.888 | +0.050 |
| `adder_qft_d00_6` | 0.741 / 0.804 | +0.064 | 0.724 / 0.759 | +0.035 |
| `mcx_n_dirty_m15_6` * | 0.811 / 0.804 | -0.006 | 0.786 / 0.763 | -0.023 |
| `mcx_n_dirty_i15_6` | 0.822 / 0.830 | +0.008 | 0.813 / 0.782 | -0.031 |

  * Time: shorter on 12 of 12, 38% on average, as on the first day. This is no new evidence: the same compiled circuits get nearly the same schedule every day.
  * Answers: +0.074 on average (0.039 to 0.108), better on 10 of 12; without `tfim_3_4` +0.067 (0.033 to 0.103). The gain of `tfim_3_4` fell from 0.383 to 0.144, so the first day's average leaned on it and the second day's does not.
  * Single circuits change with the day: five of the twelve changed sign or stayed negative (`fermi_hubbard_6`, `logical_teleport_2` and `ghz_fusion_3_2` from loss to gain, `mcx_n_dirty_i15_6` from gain to loss, `mcx_n_dirty_m15_6` a loss on both). Only the average is a claim.
  * On the four circuits where ours has more CZ gates: +0.089, 1 of 4 better, then +0.061, 3 of 4 better. Whether a shorter time alone gives better answers stays open.
* **Limits.** One chip, two days, 12 circuits of at most 10 qubits, chosen among those where the model already had ours clearly shorter; no error mitigation or dynamical decoupling.

### 16.17 Conditionals start in the order in which they are written (`time_order.py`, `order_test.py`): not confirmed

**Correction, 2026-12-27: a check on the chip did not confirm the rule of this section. Do not use its `written` and `sorted` numbers.** The rule was read off the schedules of one circuit, O3's `tfim_3_4`. Three circuits with 16 to 18 conditionals then ran on `ibm_kingston`, as written and sorted (the plan is in Section 16.18).
The predicted length was right for `tfim_3_4` only. For the other two it was wrong, and sorting did not make them shorter.

* IBM's schedules show something else: readouts are merged into groups, and no conditional starts between a group's broadcast and about 2.7 us after its readouts begin. The number of groups sets the time. Which readouts are merged is not understood yet, so there is no corrected model to replace this one.
* The usual model of the earlier sections has no such groups either, so **its times for circuits with many conditionals are not reliable**, for any tool; the repetition codes are the extreme case. Circuits without conditionals are not affected (Section 16.16).
* `search_times` no longer sorts its output unless `time_order=True` is given.

The rest of the section is kept as it was written before the check.

---

**What IBM's schedules show** (the compiled circuits of Section 16.16, both days). Two things are missing in the time model of all earlier sections:

* A conditional does not start before one that is written earlier, even if it acts on other qubits and its bit was ready long ago. A circuit has many equal written orders, and Qiskit does not choose among them by time, so the order can cost whole rounds of feed-forward.
* At least 28 ns pass between a conditional's gate and the next gate on that qubit, and at least 56 ns between the gates of two conditionals.

`time_order.written_duration` adds both. Error against IBM's schedule on the 15 compiled circuits with a conditional, two days (`--part chip`):

| time model | largest error | mean error | O3's `tfim_3_4` (IBM: 24.84 us) |
|---|---:|---:|---:|
| usual | 40.8% | 11.6% | 14.72 us |
| corrected | 12.0% | 4.7% | 23.41 us |

This is a fit, not a test: the two rules were read off the same schedules, and the large improvement comes from one circuit, `tfim_3_4`. The remaining 12% is ours of `random_blocks_10_2`, where IBM starts the final readouts together with an earlier one.

**The pass.** `time_order.in_time_order` sorts the instructions by when they could start. Only instructions that share no qubit, and no bit that one of them writes, change places, and `same_circuit` checks this on every output.
`search_times` now does it as its last step (`time_order=False` turns it off). The time that the optimizer reports does not change, because it never contained the waiting.

**The earlier comparisons with the corrected time.** All dynamic circuits of Sections 12, 16.7, 16.10 and 16.13, seeds 0 to 2, today's optimizer. `written` is the tool's own order, `sorted` the order after the pass, which every tool could use. The numbers under `usual` differ from those sections because the optimizer has improved since.
The circuits were all used before, so this corrects results and is no new evidence. Two of the 124 circuits have a measurement or a reset inside a conditional, which IBM's chips do not run, and are left out.

Ratio of ours to qlin's length (95% interval), wins / ties / losses, verdict by the rule of Section 16.10:

| circuits | ours | usual | written | sorted |
|---|---|---:|---:|---:|
| dynamic test, 50 | with gates | 0.726 (0.673 to 0.766), 45/5/0, holds | 0.733 (0.676 to 0.775), 45/5/0, holds | 0.727 (0.673 to 0.766), 45/5/0, holds |
| | normal | 1.007 (0.893 to 1.094), 29/5/16, fails | 1.030 (0.903 to 1.126), 29/5/16, fails | 1.011 (0.896 to 1.099), 29/5/16, fails |
| conditionals test, 27 | with gates | 0.677 (0.561 to 0.813), 27/0/0, holds | 0.680 (0.566 to 0.812), 27/0/0, holds | 0.677 (0.560 to 0.812), 27/0/0, holds |
| | normal | 0.875 (0.752 to 1.086), 19/0/8, not shown | 0.898 (0.757 to 1.149), 19/0/8, not shown | 0.878 (0.753 to 1.094), 19/0/8, not shown |
| blind test, 23 dynamic | with gates | 0.670 (0.579 to 0.787), 23/0/0, holds | **1.046 (0.615 to 1.372), 17/0/6, fails** | 0.666 (0.583 to 0.788), 23/0/0, holds |
| | normal | 0.755 (0.632 to 1.093), 17/2/4, not shown | **1.180 (0.723 to 1.478), 11/2/10, fails** | 0.752 (0.631 to 1.100), 17/2/4, not shown |

Mean cut against O3, both sides timed the same way:

| circuits | with gates: usual / written / sorted | normal: usual / written / sorted |
|---|---:|---:|
| dynamic test, 50 | 38.1 / 37.9 / 38.2% | 20.3 / 19.5 / 20.3% |
| conditionals test, 27 | 39.5 / 39.6 / 39.8% | 22.2 / 19.6 / 22.2% |
| blind test, 23 dynamic | 37.6 / **-27.8** / 38.2% | 28.7 / **-36.8** / 29.2% |
| suite, 22 dynamic | 61.4 / 62.4 / 62.5% | 42.1 / 41.6 / 41.8% |

* **The loss is in the repetition codes.** For `qec_repetition11_0` ours takes 18.2 us by the usual time, 378.6 us as written and 39.8 us sorted; O3's takes 37.0, 81.9 and 81.5 us. Our optimizer writes one conditional per qubit (4,246 where O3 has 1,023), so a bad order costs it more.
  On the 12 other circuits of the blind test ours with gates cuts 41.6% (usual), 40.5% (written) and 41.7% (sorted).
* **Even sorted, circuits with very many conditionals take longer than we said**, for every tool: up to 2.2 times on the largest repetition codes, because of the 28 ns.

**What was changed after seeing results.** A first run was stopped after 134 of its rows had been looked at. The pass then kept the order of two reads of one bit, so it could not help repetition codes, and the time lacked the 28 ns. Both were changed, the optimizer was not, and all rows were computed again. The questions about `written` were fixed before any run; the comparisons under `sorted` were added then.

**Limits.** (1) Whether IBM's compiler keeps the order of a sorted circuit is not known; a chip job of a few seconds can show it. If it does not, the time of a circuit with many conditionals is not ours to choose, and `written` is the better guess. (2) The rules come from circuits with at most 16 conditionals; using them for thousands is an extrapolation.
(3) The report's dynamic numbers use the usual time and were not changed.

### 16.18 Is a shorter time alone worth it? (`kingston_wait.py`)

**Status: the jobs ran on 2026-12-27, after this plan was pushed. The check of the order is used in Section 16.17.** The claim held: a shorter time alone gives answers that are better by 0.127 (0.057 to 0.210), on 11 of 11 circuits (`results/ibm_schedules.json`). O3's Ising circuit had one bit inverted in all runs on its placement, so this circuit counts too much.

**The plan, written on 2026-12-27 before anything of this ran on the chip.** The tests of Section 16.16 compared circuits that differ in time and in gates. Here our circuit runs twice on the same qubits with the same gates in the same order: `fast`, as it is, and `slow`,
with waiting added until it takes as long as O3's circuit took on IBM's schedule. Every start time is multiplied by one factor, so the waiting is spread evenly. O3's circuit runs next to them.

* **Circuits:** 11 of the 12 of Section 16.16 (`random_blocks_10_2` has a conditional left, around which waiting is not under our control), seeds 0 to 2, 2 x 1,000 shots, in the order o3 fast slow, slow fast o3.
* **Claim:** a shorter time alone gives better answers. It holds if the mean of `fast - slow` over the circuits is above 0 with its 95% interval and `fast` is better on more than half of them. It is invalid if one of IBM's schedules is more than 5% off the planned length.
* **Without a claim:** `slow - o3`, what is left at equal time, and the share of time in our lead.
* **The order of conditionals** (open in Section 16.17): three circuits with 16 to 18 conditionals, as written and in time order, 100 shots, for IBM's schedule only. The rule is in the docstring. The repetition codes cannot be tested: ours condition on an XOR of bits, which we took IBM's documentation not to allow for.

| predicted length (us) | conditionals | as written | in time order |
|---|---:|---:|---:|
| `dynamarq_tfim_3_4`, O3's | 16 | 24.3 | 15.4 |
| `stim_color_code_3_3`, ours | 18 | 16.7 | 10.1 |
| `textbook_random_blocks_10_4`, ours | 18 | 16.5 | 14.1 |

A rehearsal on a simulator with the stored calibration's noise (`results/kingston_wait_rehearsal.json`; **not a hardware result**) gives +0.055 (0.030 to 0.085) for `fast - slow`, better on 11 of 11, and -0.017 (-0.034 to 0.001) for `slow - o3`. So a positive sign is expected, because qubits do decay;
the open questions are how large the effect is on the chip and how much of our lead it explains. The estimate is about 75 s of chip time.

### 16.19 A model of IBM's schedule with groups of readouts, and its test (`feedforward_time.py`, `timing_test.py`)

**Status: ran on 2026-12-27, and the claim failed.** Too few circuits were within 5%. The model was corrected afterwards, so `feedforward_time.py` is no longer the version
that was tested (that one is in 8253b63), and these 61 circuits are no test of the new one. The schedules are in `results/ibm_schedules`.

`superopt/feedforward_time.py` replaces the wrong rule of Section 16.17. IBM's schedules show that readouts are merged into groups that start together,
that such a group is a boundary for all qubits, and that the number of groups decides the time. The model's rules and constants were read from the schedules
of six families of circuits, and it fits those within 2%. That proves nothing, and two of its rules rest on one circuit each.

The test: 61 compiled circuits that the model was not built from, with the predictions stored in `results/timing_test_circuits.json` before the job is sent.
Dynamic circuits of our earlier comparisons, as O3 and as our optimizer compile them, 10 shots each, IBM's schedule only. The claim holds if the mean error is at most
5%, at least 90% of the circuits are within 5%, and the model is nearer than the usual one on at least 90% of the 27 circuits where the two differ by more than 5%.
Six circuits with 120 or 496 conditionals go in a second job, because IBM may refuse them, and do not count.

**Limit.** Our circuits for repetition codes condition on an XOR of bits. We took IBM's documentation not to allow this, so their times stayed unchecked. Its guide on control flow does show a condition on a parity (read on 2026-12-31), and IBM ran 44 pairs of circuits with such conditions or a `store` in Section 16.28.

### 16.20 The second and last test of the timing model (`timing_export.py`, `timing_test_2.py`)

**Status: ran on 2026-12-27, and the claim held.** The schedules are in `results/ibm_schedules`. In every circuit that was more than 5% off, the model had merged the wrong readouts.

The correction replaced several rules by one: a CZ gate, alone or inside a conditional, cannot start until about 450 ns after the bits of a readout group are known or after a conditional,
while everything else starts within about 80 ns. The corrected model fits the schedules it was read from, which again proves nothing.

The test: 114 compiled circuits from 67 new inputs, chosen and compiled before the corrected model was written (2e294f1): 24 random dynamic circuits, 16 known constructions
at new sizes, and arithmetic of Qualtran and PennyLane at sizes that no chip test had. Claim as in 16.19: mean error at most 5%, at least 90% of the circuits within 5%, and nearer than the usual
model on at least 90% of the 91 circuits where the two differ by more than 5%. The predictions are in `results/timing_test_2_circuits.json`. If the claim fails, the model does not go into the optimizer.

### 16.21 Version 2.1: choosing by IBM's time (`feedforward_test.py`)

**Status: ran on 2026-12-27, and the claim held** on IBM's schedule. The timing model passed its second test (Section 16.20), so `search_times(feedforward=True)` now chooses with it. For a circuit with a conditional it finishes up to 10
pairs of version and routing instead of 3 and takes the fastest by `feedforward_time.py`. A circuit without a conditional takes the same path as before. Built on the inputs of Section 16.20 only.
There, writing the output in another order did not shorten it, and nearly all outputs already have as few readout rounds as their longest chain of readouts, so neither is used.

The test: 51 new circuits, the 50 of the qlin comparison and the 27 of Section 16.13. By the model's own clock 2.1 wins almost by construction, so the claim, that 2.1 is shorter than 2.0,
is decided by IBM's schedule only. The script's docstring has the rule. The qlin comparison is repeated with the new times and reported whichever way it goes.

**The claim, on IBM's schedule** (one job, seed 0, 81 circuits; raw schedules in `results/ibm_schedules`): R = 0.972, 95% interval 0.958 to 0.985. 2.1 is shorter on 33 circuits and longer on 3;
on 44 both compile to the same circuit and 1 is a tie. The model had predicted 0.969. Without the gates option (no claim): 0.966 (0.949 to 0.979), 61 circuits, 29 shorter, 1 longer.

**By the model**, 3 seeds, 384 runs without an error (`results/feedforward_test.json`; R is the first length over the second, below 1 is shorter):

| | circuits | R of 2.1 over 2.0 | 95% interval | shorter / same / longer |
|---|---:|---:|---|---:|
| new circuits | 51 | 0.947 | 0.927 to 0.964 | 42 / 9 / 0 |
| circuits of the qlin comparison | 50 | 0.984 | 0.975 to 0.991 | 27 / 23 / 0 |
| circuits of Section 16.13 | 27 | 0.864 | 0.698 to 0.994 | 15 / 12 / 0 |

2.1 picks by this same model, so it can hardly lose here: these rows show a size and are no evidence. Compile time grows by about a quarter to a half.

**Against qlin**, by the model and not on the chip (the 50 circuits of Section 16.10, 3 seeds, today's versions):

| | R by the usual model | R by the new model | shorter / same / longer (new model) |
|---|---:|---:|---:|
| 2.0, main version (gates option) | 0.726 | 0.743 (0.667 to 0.823) | 45 / 5 / 0 |
| 2.1, main version | 0.729 | 0.731 (0.656 to 0.809) | 45 / 5 / 0 |
| 2.0 without the gates option | 1.007 | 1.168 (0.962 to 1.406) | 25 / 5 / 20 |
| 2.1 without the gates option | 1.015 | 1.127 (0.934 to 1.353) | 26 / 5 / 19 |

So the claim of Section 16.10 stands for the main version. Without the gates option ours is not shown to be shorter than qlin's.

**Repeated in time order on 2026-12-31** (`--part sorted`, `results/feedforward_test_sorted.json`), after all results had been seen, because the time of a circuit with feed-forward depends on the order
of independent instructions and both chip checks of the order failed (Sections 16.28 and 16.29). Every compiler's circuit is written and timed in time order, by the corrected clock. As in the first run, 2.1 is without the step on
the slowest path. The main version takes 0.732 (0.656 to 0.812) times as long as qlin's, 45 / 5 / 0, so the verdict stays. Without the gates option 1.035 (0.883 to 1.208), 29 / 5 / 16. The mean cuts against O3 are 37.9% for the main
version, 19.8% without the gates option and 20.0% for qlin. No run of the 150 failed. The claim on IBM's own schedules above is not touched by this.

* **Simulation:** of 422 outputs of seed 0 (inputs with up to 11 qubits), 418 give the exact answers of their input from a random start state. The other 4 are `random_dynamic_8`, which is right only from |0>,
  where the device starts (Section 16.10).
* **Circuits without a conditional:** 10 of 10 come out the same with and without the option.
* **A bug found here:** a copy of a bit (`store`) has no `clbits` in Qiskit, so `parity.py`, its proof included, could move it before the readout that it copies. Fixed here, not in superopt2.0. In the 732 stored
  outputs of `order_test.py`, 12 have such a copy, all after the readout. Other earlier results were not checked.
* **Limits:** the length of a schedule, not the quality of the answers; one chip, one job, one seed. 20 of the 101 circuits could not go to the chip, because our output copies a bit or uses a condition that
  is not one bit. Where the model was more than 5% off, it had merged the wrong readouts.

### 16.22 Better answers on circuits that nobody picked? (`kingston_random.py`)

**Status: ran on 2026-12-28 and 2026-12-29, and both claims held.** With feed-forward alone, a gain is not shown. The rules were pushed first (79b882e). Of 51 circuits drawn, 40 were kept; every compiled circuit gives the exact answers of its program in
simulation, before and after placement. Two of the 20 with feed-forward come out the same as O3's and count as no gain. Estimated chip time: about 87 s a day. After the draw only the rehearsal's
number of shots was changed (100 instead of 1,000, it took too long); its result is a simulation, not a hardware result (`results/kingston_random_rehearsal.json`).

The chip tests of Section 16.16 used 12 circuits chosen because ours were shorter. Here a fixed rule draws 40 random circuits, 20 with feed-forward, and looks only at the program and at
O3's circuit, so our output cannot keep one out. 2.1 runs against O3 on two days, 2 x 1,000 shots for each circuit and version a day. The circuits without feed-forward run once more with
dynamical decoupling in both versions; IBM does not allow it with conditionals. The claim: the mean gain in answer quality over the 40 circuits is above 0 with its whole 95% interval.
The script's docstring has all rules.

For this 2.1 has a new option, `search_times(accept=...)`: a function that says which finished circuits the device takes. Before, 9 of 20 trial circuits with feed-forward came out with a copy of a
bit or a condition on several bits, which IBM does not document. The rules that write such copies are left out with `PackedTable.without("copy")` and `Alternatives.without("copy")`.
In a trial with 5 other random circuits with feed-forward this left no candidate refused, where filtering alone had returned O3's circuit for two of the five.

**Results**, answer quality of ours minus O3's, mean of both days (`results/kingston_random_summary.json` has every circuit; IBM's raw results are in `results/ibm_schedules`):

| | circuits | mean gain | 95% interval | better / worse |
|---|---:|---:|---|---:|
| **claim 1: all, no error suppression** | 40 | **+0.037** | 0.007 to 0.067 | 29 / 9 |
| of these, without feed-forward | 20 | +0.030 | 0.018 to 0.042 | 17 / 3 |
| of these, with feed-forward | 20 | +0.044 | -0.015 to 0.104 | 12 / 6 |
| **claim 2: without feed-forward, decoupling in both** | 20 | **+0.033** | 0.018 to 0.046 | 16 / 4 |

Two circuits are the same in both versions and count as no gain. On IBM's own schedule ours are shorter on all 38 circuits that ran: 30% on average without feed-forward, 26% with it.

* **By day**, all 40: +0.027 (0.002 to 0.060), then +0.047 (-0.001 to 0.095). Without feed-forward the two days agree: +0.032 and +0.029.
* **Claim 1 leans on a bad spot of the chip.** On the second day six circuits with feed-forward, five of O3's and one of ours, lost more than 0.2 against the first day, and all six were placed on qubit 79. The
  calibration did not show it, and that this qubit is the cause is not proved. Two checks made after the data were seen, which do not change the verdict: without the 8 circuits that touched
  qubit 79 the gain is +0.026 (0.004 to 0.052); with only the first day for those 8 it is +0.020 (-0.001 to 0.043), which includes 0.
* **Single circuits repeat poorly** (correlation of the gains between the days 0.19). The largest gain of the first day, 0.51 on `feedback_14`, was 0.14 on the second, when O3's circuit was on other qubits.
  `feedback_6` loses about 0.095 on both days; ours has 79 CZ gates there, O3's 31.
* **Decoupling** did not raise the mean quality of either version on either day.
* So the supported statement is: better answers than O3's on random circuits without feed-forward, with and without decoupling; with feed-forward shorter, but no better answers shown. One chip, two days, at most
  10 qubits.

### 16.23 The option for conditionals against 2.1 and qlin (`if_option_test.py`)

**Status: done, by the timing model of Section 16.19, not on the chip.** The rules, the 58 circuits and what counts as "clearly better" were committed before any of our versions compiled one of them
(76d63c6). The script's docstring has all rules.

`search_times(..., conditionals=True)` (experiments/v3) against plain 2.1 and against qlin on 58 fresh dynamic circuits, 3 seeds. Every conditional comes from a public library, generator or collection.

| | circuits | ratio of lengths (95% interval) | shorter / same / longer | rule fixed before |
|---|---:|---:|---:|---|
| **Claim 1: option / 2.1 at the same compile time** | 58 | **0.783 (0.727 to 0.835)** | 28 / 10 / 20 | **clearly better** |
| arithmetic (Qualtran, PennyLane) | 15 | 0.556 (0.500 to 0.614) | 15 / 0 / 0 | |
| programs (Fourier, phase estimation, codes, patterns) | 15 | 0.821 (0.666 to 0.963) | 7 / 3 / 5 | |
| random, Qiskit's generator | 15 | 0.946 (0.848 to 1.009) | 2 / 6 / 7 | |
| random, bqcp's generator | 13 | 0.883 (0.755 to 1.018) | 4 / 1 / 8 | |
| **Claim 2: option / qlin** | 58 | **0.574 (0.527 to 0.623)** | 55 / 2 / 1 | **holds** |
| option / qlin at the same compile time | 58 | 0.617 (0.563 to 0.674) | 52 / 2 / 4 | |
| plain 2.1 / qlin | 58 | 0.743 (0.679 to 0.816) | 53 / 2 / 3 | |

| | Qiskit O3 | 2.1 | option | qlin |
|---|---:|---:|---:|---:|
| mean cut against O3 | 0 | 27.0% | 42.7% | 7.1% |
| CZ gates, mean | 54.7 | 53.5 | 58.6 | 60.0 |
| circuits whose output breaks IBM's documented rules (seed 0, of 58) | 40 | 31 | 23 | 30 |
| compile time, mean | 0.05 s | 3.8 s | 9.8 s | 0.1 s, qlin's own search not counted |

**What the average hides.**
* The gain is uneven. The median circuit gains nothing (ratio 1.00). Without the arithmetic circuits the ratio is 0.882 (0.805 to 0.956). On the 28 random circuits it is 0.916 (0.838 to 0.993): on 19 of
  them the option gives the same circuit as 2.1.
* The option costs CZ gates where it helps: 45.5 instead of 36.9 on the 32 circuits that it makes shorter than 2.1 with the same seed.
* **It can be longer than 2.1**, against what was written before: `bqcp_random_5_3` (31.8 us instead of 25.2) and, by 0.2%, `bqcp_random_4_1`. The time router cannot read these programs. 2.1 then falls back to
  `search_mappings`; with the option there are converted forms to try, so the fallback is skipped. Not fixed here.
* The 20 losses in claim 1 are mostly the other way round: the option gives the same circuit as one run of 2.1, and 2.1 gets at least as much compile time for more runs.

**IBM's rules.** The programs themselves are often outside them (conditions on registers or on XORs). Where O3's circuit is allowed (18 circuits), so is every other one. When both versions may only return allowed circuits
(`accept=`), both find one on 27 circuits, and there the option's is shorter, 0.702 (0.661 to 0.740), 22 / 5 / 0, with 46.0 CZ gates instead of 43.8. On 11 more only the option finds one, but
`accept=` takes the shortest allowed circuit however long it is: 180 us with 2,313 CZ gates for `bqcp_random_5_3`.

**Correct outputs.** 827 of the 870 outputs were small enough for a second simulator that shares no code with the optimizer (`if_option_verify.py`); none differs from its program (largest distance 1.2e-9).
The converted circuits are also proved as in experiments/v3.

**Limits.**
* The clock is our model of IBM's schedule. Our versions search with it and qlin does not. By the usual clock (`hardware.duration`) the option is still shorter than qlin, 0.601 (0.560 to 0.644), and than
  2.1 with the same seed, 0.796 (0.744 to 0.844).
* Only circuits with a conditional that qlin can compile: at most 12 qubits, or Clifford. 16 others were left out for that.
* A shorter time with more CZ gates need not mean better answers. This test does not measure that.

**Changed after the first run.** 13 of 174 runs had stopped, all in plain 2.1. 12 (four random circuits) because of an `if` with nothing in it, which is now dropped (`qiskit_fixes.py`); no other circuit of
the list has one. One extra run of 2.1 refused its own result, because the search had used a coupler that the chip does not have: inside a conditional block it compares the block's own qubit numbers with the
chip's couplers. That is not fixed; the run counts as one without a circuit. On the 161 runs of the first go alone both verdicts are the same (0.781 and 0.568).

The numbers under "What the average hides", IBM's rules where both are allowed, and the usual clock were looked at after the verdict (`if_option_extra.py`).

**After the test: both open bugs are fixed.** A conditional block is now searched on its own couplers (`search_rewrite.rewrite_block`), and with the option a program that the time router cannot read also competes as it
is, through the same fallback as in 2.1. The text above describes the test as it was run. The 36 circuits that the fixes can touch (a two-qubit gate inside a conditional, or not readable for the router) were
run again with all seeds (`if_option_fixed.py`, 108 runs, no error, no refused run). Three circuits change: `bqcp_random_5_3` (31.8 to 25.2 us with the option), `bqcp_random_4_1` (0.2% shorter) and one seed of
`bqcp_random_8_0` (4 ns, in both versions). The option is no longer slower than 2.1 with the same seed on any circuit. The verdicts stay: option / 2.1 0.781 (0.727 to 0.832), option / qlin 0.571 (0.525 to 0.620).
Of the earlier tests' stored inputs, 15 circuits have a two-qubit gate inside a conditional (14 of Section 16.10, 1 of the blind test). Compiled before and after the fixes with seeds 0 to 2 (the blind test's circuit with seed 0 only), only `random_dynamic_8`
changes, by 0.6% in one seed of three. `feedforward_time.length` still cannot time a conditional inside a conditional, so `feedforward=True` stops on such a program (`qlin_hand_decode_reset`).

**Repeated in time order on 2026-12-31 and 2027-01-01** (`--part run --sorted`, `results/if_option_test_sorted.json`), after all results had been seen, because the time of a circuit with feed-forward depends on the
order of independent instructions and both chip checks of the order failed (Sections 16.28 and 16.29). Every arm was compiled again with the present code and timed in time order by the corrected clock. By the same rules both verdicts stay:
option / 2.1 at the same compile time 0.776 (0.722 to 0.825), 28 / 16 / 14, without the family that helps most 0.789, **clearly better**; option / qlin 0.583 (0.543 to 0.625), 57 / 1 / 0, **holds**. At the same compile time as qlin 0.623
(0.577 to 0.670), and plain 2.1 / qlin 0.759 (0.701 to 0.824), 53 / 2 / 3. On the 15 arithmetic circuits option / 2.1 is 0.547 (0.493 to 0.603). The mean cuts against O3 are 26.7% for 2.1, 43.1% with the option and 7.1% for qlin, with
50.6, 54.6 and 60.0 CZ gates against O3's 54.7. None of the 174 runs failed, all outputs are legal, and the 521 that were simulated agree with their programs to 1.3e-9. The compile times were taken on a machine that ran other jobs beside.

### 16.24 The slowest path, built again (`critical_test.py`)

**Correction, 2026-12-30:** 137 outputs of 63 circuits were timed too short (Section 16.25). With those runs repeated all three claims hold: 0.931 (0.920 to 0.942), 0.937 (0.911 to 0.959) and 0.938 (0.926 to 0.948).

**Status: ran on 2026-12-29. All three claims hold, and by the rule fixed before, the step is worth adding.** On 350 known circuits that were not used to build it the outputs are 6.8% shorter than those of 2.1 with the same compile time, by
Kingston's model. It is an option, off by default, so that every earlier result of 2.1 can be repeated.

**The idea.** A circuit takes as long as its slowest chain of gates. The rules and the parity rewrites replace pieces by cheaper ones, and count every gate. But a gate beside the slowest chain costs no
time. So a piece of the slowest chain may be built with more gates if they run side by side, and nothing else needs to change.

**The change** (`superopt/critical_path.py`, `superopt/native/critical.cpp`, `search_times(..., critical=True)`, off by default). The step takes a circuit in the device's gates and
1. picks a group of neighbouring CZs, at most 10 of them on at most 4 wires, that holds a piece of the slowest chain. The group may have Hadamards inside as long as every CZ in it can be read as a CNOT or a CZ, and rotations about Z;
2. searches for another network of CNOTs and CZs on the same couplers that moves the same parities and turns the same phases, for the earliest end of the whole circuit. The clock is the device's: each coupler's
   own CZ time, 32 ns for a pulse, measurements, resets and conditionals. Up to 3 more CZs than before are allowed;
3. goes on until 1,000 groups in a row bring nothing. With more effort it then writes commuting CZs in another order and starts again, 12 times.

In the joint search the step is used twice. *At the end*: every finished circuit within 10% of the fastest gets it, and the best two get it again with more effort. *At the start*: it makes a shallower version of the input, as if every
pair of qubits had a coupler. If a short routing search finds that promising, it is routed and finished beside the input, in places of its own. All candidates of 2.1 stay in the race.

**Proof.** The compiled search is not trusted. It returns every step, and `critical_path.check` proves in Python that each new group does the same as the old one and that the steps join up, for any width and with measurements and conditionals
in the circuit. An output without that proof is not used. The tests compare the proof's normal form with exact matrices on all 19,607 lists of up to 5 gates from a small set, and 60 random circuits with conditionals, resets and copied bits by
simulation.

**What is known.** Building groups of CNOTs and rotations again is known (Section 16.14), also after routing and for depth: SSR (arXiv 2503.03227) does it with SAT for blocks of CNOTs only, HOPPS (arXiv 2511.18770) for the number or the
depth of CNOTs. quspect (arXiv 2611.22315) keeps a new region only if it has fewer two-qubit gates. Picking groups on the slowest path by the time that the whole circuit saves is known too: PAQOC (Chen et al., HPCA 2023) does it, but merges
each group into one pulse from optimal control instead of building it from the device's gates again. We found no earlier work that rebuilds the groups on the slowest path with the device's own gates by their times, with measurements and
feed-forward in the clock and a proof for every output. A second, longer search on 2026-12-30 (HOPPS in full, the method sections of SSR, a summary of PAQOC's text, about a dozen web searches) found none either. It did find that SSR
picks its blocks by the expected drop in the depth of the whole circuit, and that Dubal et al. (arXiv 2503.14448), who rebuild blocks with rotations after routing by reinforcement learning, name picking blocks on the critical path as future work.
So the parts are known, and only the combination is ours.

**While building it**, on 43 circuits of the suite with seed 0, the outputs became 8.8% shorter than 2.1's (34 shorter, 9 the same) with as many CZ gates, in 1.9 times the processor time. On 13 dynamic circuits (Fourier transform, GHZ, phase estimation; `gates=4, feedforward=True`) they became 5.4% shorter
(9 shorter, 4 the same) in 1.5 times the processor time. These circuits were used for tuning, so this is no evidence.
No gain on Deutsch-Jozsa, Bernstein-Vazirani, W states, VQE's ansatz circuits and graph states: their chains of CZs are already as short as the coupling map lets them be. Tried and dropped: the rule pass once more after the step, random kicks, leaving out phases of qubits
that are measured next, and an exact pulse count in the router (three times the compile time for a small gain).

**The test.** The claims, the rule, the circuits and the code were pushed (f3ca53a) before any circuit of the list was compiled with the step. With the same seed the new version cannot lose, because every candidate of 2.1 stays in the race, so
that comparison is no evidence. Therefore 2.1 also got further seeds until it had used at least the processor time of the new version, and its fastest result counts. The known circuits are 114 of MQT Bench and QASMBench (seeds 0 and 1) and 236 of
Sections 16.7, 16.9, 16.10 and 16.14 (seed 0). Circuits with conditionals (`gates=4, feedforward=True`) and random circuits ran beside them, without a claim.

| Circuits | Number (families) | New / 2.1, same compile time (95%) | Shorter / same / longer | New / 2.1, same seed | Cut against O3: 2.1, 2.1 with the compile time, new | CZ gates: 2.1, new |
|---|---:|---:|---:|---:|---:|---:|
| Known circuits (claim 1) | 350 (148) | 0.932 (0.921 to 0.942) | 264 / 63 / 23 | 0.917, 290 / 60 / 0 | 38.9%, 39.8%, 43.3% | 596.8, 591.8 |
| of these, suite (claim 2) | 114 (25) | 0.937 (0.911 to 0.959) | 81 / 29 / 4 | 0.927, 88 / 26 / 0 | 34.1%, 34.7%, 38.0% | 670.4, 668.1 |
| of these, library | 236 (130) | 0.930 (0.918 to 0.941) | 183 / 34 / 19 | 0.912, 202 / 34 / 0 | 41.2%, 42.2%, 45.8% | 561.2, 555.0 |
| library, algorithms not used to build it (claim 3) | 185 (101) | 0.939 (0.928 to 0.950) | 141 / 29 / 15 | 0.923, 158 / 27 / 0 | 41.1%, 42.0%, 45.2% | 455.1, 446.3 |
| library, algorithms used to build it, other circuits | 51 (29) | 0.897 (0.868 to 0.927) | 42 / 5 / 4 | 0.873, 44 / 7 / 0 | 41.4%, 42.9%, 48.3% | 946.0, 949.1 |
| Known circuits with a conditional | 126 (63) | 0.980 (0.972 to 0.986) | 77 / 39 / 10 | 0.971, 89 / 37 / 0 | 45.1%, 45.6%, 46.4% | 38.2, 38.6 |
| Random circuits | 90 (35) | 0.950 (0.931 to 0.967) | 66 / 19 / 5 | 0.934, 71 / 19 / 0 | 27.3%, 28.3%, 31.1% | 634.9, 621.2 |

* **Where it helps.** Cut at the same compile time: amplitude estimation 20% (3 circuits), Grover 17% (2), Cuccaro's adder 15% (12), Draper's 11% (5), the ripple-carry adder of Vedral, Barenco and Ekert 10% (7), phase estimation 11% (6), swap test 10% (7), QFT 7% (6),
  QAOA 7% (2), GHZ 6% (12). The most is 31% on `draper_qft_adder_32`. The gain grows with the circuit: 2% up to 5 qubits, 5% for 6 to 9, 7% for 10 to 16, 8% from 17 on.
* **Where it does not.** Bernstein-Vazirani, Deutsch-Jozsa, W states, VQE's ansatz circuits and the examples of wire and gate cutting stay as they are, within 0.5% on average. Circuits with conditionals gain 2%. They have few CZ gates, 38 on average.
* **Longer circuits.** None with the same seed. Against 2.1 with more seeds 23 of 350, where one of those seeds did better: `mcmt_vchain_20` 12.6%, `n_local_sca_60` 12.3%, `rd32_270` 4.8%, `barenco_tof_4` 4.1%, `qaoa_embedding_20` 3.9% and 18 by at most 3.2%.
* **What does the work.** In 289 of the 464 runs on known circuits the fastest circuit came from the usual input with the step at the end, in 75 from the shallower input (68 of them with the step at the end as well), and in 100 the step found nothing better.
* **Against the stored runs of quspect**, on the 306 known circuits that have some: 0.768 (0.735 to 0.799), 276 / 12 / 18. For 2.1 it is 0.839 (0.803 to 0.872), 256 / 12 / 38.
* **CZ gates.** As many as before.
* **Compile time.** 1.84 times that of 2.1 on a typical known circuit, by processor time: median 17.6 s against 9.9 s, mean 37 s against 24 s. In the comparison at the same compile time 2.1 used 52 s on average, because its last seed was always finished.
* **Checked.** All outputs use only Kingston's gates and couplers, and every step in them is proved. Besides that, `--part verify` compared the exact distributions of the measured bits of program and output for seed 0 and up to 22 qubits, from |0...0> and from a random product
  state: 398 of 413 outputs could be simulated, and 391 of them agree to 6.2e-13. In the other seven the difference does not come from the step. Three random circuits with resets agree from |0...0>, where the device starts, to 1e-14, and only from there (Section 16.10); 2.1's own
  outputs do the same. `HFVQE_hf_10_2_5`, `HFVQE_hf_12_2_5`, `quantum_volume_n16_d5_i0` and `hhl_20` are off by 2e-6 to 2e-5. There the circuit was off by as much before the step, and plain O3's outputs are off as well: Qiskit's passes drop tiny rotations (on `hhl_20`
  those by 2.4e-5 and less). Not simulated: 11 with a condition that is no parity, 3 that are too wide for the simulator once all measurements are last, and the first one below.
* **Not run.** `qlin_hand_decode_reset` has a conditional inside a conditional, which `feedforward_time.length` cannot time (Section 16.23), so 2.1 stops on it as well. `qlin_qec_repetition11_0` ran out of memory beside three other runs and was repeated alone,
  with the same settings.
* **Limits.** Modeled time, no run on the chip, and time only: whether the answers get better was not measured. A typical known circuit gets 0.5 us shorter per run (2.2 us on average), so the longer compile time can only pay off through less decoherence, not through time saved. All circuits were in
  earlier tests of this project, so 2.1 is not blind to them; the step is. One seed for most circuits.

### 16.25 The final version on all circuits of the paper (`final_21.py`)

**Status: ran on 2026-12-29 and 2026-12-30 with three seeds. This is no new evidence.** The claims were decided in Sections 16.9, 16.10, 16.14, 16.21, 16.23 and 16.24, and parts of 2.1 were tuned on circuits of the suite and the blind test. This section gives one
set of numbers for one version: 2.1 with the step on the slowest path (`critical=True`), and for programs with a conditional also `gates=4, feedforward=True`. On the 615 circuits of all tests its outputs are 41.2% shorter than O3's on average, and on the
370 circuits that quspect ran they take 0.765 times as long as quspect's. All times are modeled.

**Repeated in time order.** Everything about the 184 circuits that are timed by IBM's schedule was compiled and timed again on 2026-12-31 and 2027-01-01, for every compiler, after all results had been seen: the time of such a circuit
depends on the order in which independent instructions are written, the model of IBM's schedule was corrected (Section 16.28), and both of its chip checks on circuits in other orders failed (Section 16.29). So every compiler's circuit is now written and timed in time order
(`--part order`). The new numbers count, better or worse, and the tables below have them. The mean cut goes from 42.8% to 41.2%, on the circuits with a conditional from 44.2% to 39.0%; against qlin the ratio goes from 0.675 to 0.689. O3 gains more from the sorting
than ours, because its circuits with many conditionals were written in unfavorable orders. These runs were made in the cloud and not on the laptop, and the ones that ran out of memory were repeated alone. The other 431 circuits are as before. One error was a false
alarm of our own check for a changed circuit (`time_order.same_circuit`, conditionals with nothing in them, `iqpe_64`); it was fixed and the run repeated.

**The chip tests do not cover this version.** On both days of Section 16.22 the chip ran 2.1 without the option for conditionals (Section 16.23) and without the step on the slowest path (Section 16.24). Whether these two give better answers was not measured. The final version, with the step and without the option, ran later (Section 16.27).

**A mistake in the clock, found during this run.** Some rules turn a CNOT whose control is measured next into a measurement and an X that depends on the bit. So a program without a conditional can come out with one. The usual clock lets such conditionals overlap
freely, but IBM's schedule does not (Section 16.17), so the times of these outputs were too short, and the search chose by them. Now `search_times(feedforward=True)` compiles such a program again without these rules. In four programs of the dynamic test (`color_code_3_2`, `3_3`,
`3_4`, `mlqae_3`) O3's own passes make conditionals from resets; there every arm is timed by IBM's schedule. The mistake was found after the first 25 heavy circuits. All affected runs of this test were repeated, better or worse. `clock_check.py` repeats the affected
runs of the earlier tests, with the claims and rules of those tests. **All claims still hold**:

| Test | Our affected outputs | IBM's schedule / the time given | As published | The same outputs, right time | Repeated with the fix |
|---|---:|---:|---:|---:|---:|
| Wide test (16.9), ours / quspect, all 100 | 376 of 1,000 runs, 57 circuits | 1.12, at most 2.35 | 0.823 (0.754 to 0.890), 72 / 1 / 27 | 0.859 (0.788 to 0.929), 63 / 1 / 36 | 0.824 (0.755 to 0.891), 71 / 1 / 28 |
| of these, logic, 50 |  |  | 0.991 (0.936 to 1.050), 28 / 0 / 22 | 1.066 (1.009 to 1.126), 19 / 0 / 31 | 0.993 (0.938 to 1.051), 27 / 0 / 23 |
| of these, others, 50 |  |  | 0.683 (0.580 to 0.787), 44 / 1 / 5 | 0.693 (0.587 to 0.797), 44 / 1 / 5 | 0.683 (0.580 to 0.787), 44 / 1 / 5 |
| Final comparison (16.6), cut against O3; ours / quspect | 29 of 1,800 runs, 4 circuits | 1.13, at most 1.72 | 33.5%; 0.867 | 33.4%; 0.869 | 33.5%; 0.867 |
| Parity test (16.14), new / old | 53 outputs, 11 circuits | 1.06, at most 1.66 | 0.876 (0.857 to 0.895) |  | 0.875 (0.857 to 0.894) |
| new / old, same processor time |  |  | 0.893 (0.875 to 0.910) |  | 0.892 (0.875 to 0.910) |
| new / quspect |  |  | 0.868 (0.826 to 0.906) |  | 0.869 (0.826 to 0.906) |
| Slowest path (16.24), claim 1 | 137 outputs, 63 circuits | 1.16, at most 2.75 | 0.932 (0.921 to 0.942) |  | 0.931 (0.920 to 0.942) |
| claim 2 |  |  | 0.937 (0.911 to 0.959) |  | 0.937 (0.911 to 0.959) |
| claim 3 |  |  | 0.939 (0.928 to 0.950) |  | 0.938 (0.926 to 0.948) |

Not affected: the blind test (16.7, none of 720 runs), the comparisons with qlin by IBM's schedule (16.21 and 16.23), 2.1 against 2.0 (16.21) and the chip tests. The other compilers never make such a conditional. The tests of Sections 16.5 (3 of 160
runs) and 16.15 (14 runs) have a few such outputs and were not repeated.

**Against O3 with the same seed**, cut in % (mean over the circuits ± 95%, with whole families of programs as units; until 2026-12-31 single circuits were, which gave narrower intervals):

| Circuits | Number | 2.1 without the step | **Final** | Final / without the step | Shorter / same / longer than O3 | CZ gates: O3, final |
|---|---:|---:|---:|---:|---:|---:|
| Suite (16.6) | 180 | 38.8 ± 7.1 | **42.7 ± 7.2** | 0.925 (0.911 to 0.938) | 159 / 21 / 0 | 393, 585 |
| of these, not used for the design | 120 | 30.9 ± 8.4 | **34.5 ± 8.7** | 0.935 (0.916 to 0.952) | 99 / 21 / 0 | 404, 652 |
| of these, without conditionals | 160 | 35.6 ± 7.1 | **39.9 ± 7.3** | 0.922 (0.906 to 0.936) | 139 / 21 / 0 | 430, 547 |
| of these, with conditionals | 20 | 64.3 ± 24.2 | **65.6 ± 25.0** | 0.951 (0.924 to 0.979) | 20 / 0 / 0 | 95, 889 |
| Blind test (16.7) | 97 | 36.6 ± 6.0 | **40.2 ± 6.4** | 0.933 (0.919 to 0.946) | 92 / 5 / 0 | 348, 273 |
| Wide test (16.9) | 100 | 40.8 ± 5.8 | **46.8 ± 5.9** | 0.885 (0.871 to 0.900) | 93 / 7 / 0 | 1096, 1191 |
| of these, logic | 50 | 44.8 ± 5.5 | **52.8 ± 5.2** | 0.851 (0.832 to 0.870) | 50 / 0 / 0 | 1225, 1443 |
| of these, others | 50 | 36.7 ± 10.3 | **40.9 ± 10.4** | 0.921 (0.897 to 0.943) | 43 / 7 / 0 | 967, 940 |
| Parity test (16.14) | 93 | 39.2 ± 5.0 | **43.8 ± 4.9** | 0.917 (0.905 to 0.928) | 92 / 1 / 0 | 490, 396 |
| Dynamic test (16.10) | 50 | 37.9 ± 12.2 | **39.2 ± 12.3** | 0.970 (0.957 to 0.978) | 45 / 5 / 0 | 44, 37 |
| Conditionals test (16.13) | 27 | 39.4 ± 15.7 | **41.2 ± 15.4** | 0.968 (0.957 to 0.978) | 27 / 0 / 0 | 27, 38 |
| Option test (16.23) | 58 | 26.7 ± 6.4 | **27.9 ± 6.5** | 0.980 (0.975 to 0.985) | 57 / 1 / 0 | 55, 50 |
| All without conditionals | 435 | 37.4 ± 3.5 | **42.2 ± 3.6** | 0.912 (0.904 to 0.919) | 397 / 38 / 0 | 591, 620 |
| All with conditionals | 180 | 37.7 ± 5.6 | **39.0 ± 5.6** | 0.973 (0.968 to 0.977) | 178 / 2 / 0 | 50, 135 |
| **All** | 615 | 37.5 ± 2.9 | **41.2 ± 3.0** | 0.929 (0.924 to 0.935) | 575 / 40 / 0 | 433, 478 |

**Against the other compilers** (their stored runs; cuts are against O3; below 1 ours is shorter; intervals over whole families):

| Compiler | Circuits | Its cut | Our cut | Ours / its time | Shorter / same / longer | CZ gates: ours, its |
|---|---|---:|---:|---:|---:|---:|
| O3, same compile time | suite, 180 | 7.7 ± 1.9 | 42.7 ± 7.2 | 0.549 (0.492 to 0.606) | 159 / 21 / 0 | |
| O3, same compile time | blind test, 97 | 7.5 ± 2.5 | 40.2 ± 6.4 | 0.611 (0.571 to 0.640) | 92 / 5 / 0 | |
| quspect | suite, 105 | 15.5 ± 5.9 | 30.5 ± 8.2 | 0.779 (0.715 to 0.839) | 92 / 11 / 2 | 574, 341 |
| quspect | blind test, 72 | 32.8 ± 6.3 | 42.5 ± 7.5 | 0.837 (0.794 to 0.882) | 55 / 5 / 12 | 359, 271 |
| quspect | wide test, 100 | 27.3 ± 5.0 | 46.8 ± 5.9 | 0.677 (0.616 to 0.736) | 98 / 0 / 2 | 1191, 842 |
| quspect | of these, logic, 50 | 38.1 ± 5.9 | 52.8 ± 5.2 | 0.756 (0.719 to 0.792) | 50 / 0 / 0 | 1443, 826 |
| quspect | of these, others, 50 | 16.5 ± 6.3 | 40.9 ± 10.4 | 0.605 (0.505 to 0.710) | 48 / 0 / 2 | 940, 858 |
| quspect | parity test, 93 | 31.7 ± 4.8 | 43.8 ± 4.9 | 0.796 (0.757 to 0.832) | 89 / 0 / 4 | 396, 376 |
| quspect | RevLib, all tests, 65 | 46.9 ± 5.1 | 54.6 ± 4.9 | 0.843 (0.822 to 0.865) | 59 / 0 / 6 | 203, 184 |
| quspect | **together**, 370 | 26.1 ± 3.2 | 40.6 ± 3.8 | 0.765 (0.736 to 0.792) | 334 / 16 / 20 | 654, 472 |
| MIRAGE | suite, 103 | -5.9 ± 11.5 | 29.5 ± 8.0 | 0.652 (0.580 to 0.724) | 86 / 17 / 0 |  |
| qlin | suite, 9 | 13.6 ± 45.2 | 59.6 ± 24.2 | 0.460 (0.317 to 0.612) | 9 / 0 / 0 | 52, 44 |
| qlin | dynamic test, 50 | 20.0 ± 11.5 | 39.2 ± 12.3 | 0.710 (0.655 to 0.750) | 45 / 5 / 0 | 37, 67 |
| qlin | conditionals test, 27 | 12.4 ± 20.9 | 41.2 ± 15.4 | 0.664 (0.537 to 0.815) | 27 / 0 / 0 | 38, 65 |
| qlin | option test, 58 | 7.1 ± 5.2 | 27.9 ± 6.5 | 0.743 (0.684 to 0.810) | 54 / 1 / 3 | 50, 60 |
| qlin | blind, 25 | 8.7 ± 11.4 | 33.4 ± 10.1 | 0.707 (0.594 to 0.840) | 24 / 0 / 1 | 27, 47 |
| qlin | **together**, 159 | 13.1 ± 5.7 | 37.2 ± 5.2 | 0.689 (0.650 to 0.731) | 154 / 1 / 4 | 41, 60 |

* **quspect by size:** 1 to 8 qubits 0.901 (80 / 14 / 4); 9 to 16 qubits 0.830 (63 / 0 / 10); 17 to 32 qubits 0.702 (95 / 0 / 2); 33 to 64 qubits 0.676 (60 / 1 / 1); 65 to 156 qubits 0.654 (36 / 1 / 3). It is still shorter on 20 circuits, most on `qasmbench_gcm_13` (41%), `revlib_miller_11` (29%), `veriq_QCNN_qcnn_4` (20%), `excitation_preserving_48` (15%). It uses fewer CZ gates, 472 against our 654.
* **Against version 2.0**, on its 425 stored circuits without a conditional: 0.833 (0.816 to 0.847), 370 / 51 / 4. A few of those runs have the mistake in the clock, which makes 2.0 look faster than it is.
* **2.1 without the step against quspect** on the same 370 circuits: 0.838 (0.808 to 0.866), 315 / 16 / 39.

**Programs with a conditional.** The main version puts gates in place of feed-forward where that is faster. *Normal* is without that, *option* is with the option for conditionals of Section 16.23 (`conditionals=True`), both with the step. Cuts against O3 in %:

| Circuits | Number | Normal | **Main version** | Option | Option / main version | Shorter / same / longer | Option / qlin | CZ gates: O3, normal, main, option, qlin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| suite | 20 | 41.4 ± 50.6 | **65.6 ± 25.0** | 66.2 ± 24.9 | 0.992 (0.959 to 1.008) | 6 / 11 / 3 | 0.449 (0.316 to 0.604), 9 circuits | 95, 449, 889, 894, 44 |
| dynamic test | 40 | 22.4 ± 8.9 | **45.4 ± 12.1** | 59.5 ± 8.8 | 0.783 (0.715 to 0.826) | 20 / 19 / 1 | 0.535 (0.473 to 0.581), 40 circuits | 42, 29, 37, 42, 70 |
| conditionals test | 27 | 21.6 ± 19.6 | **41.2 ± 15.4** | 44.2 ± 11.7 | 0.963 (0.939 to 0.997) | 10 / 16 / 1 | 0.640 (0.513 to 0.806), 27 circuits | 27, 30, 38, 48, 65 |
| option test | 58 | 18.1 ± 4.1 | **27.9 ± 6.5** | 45.1 ± 7.2 | 0.749 (0.693 to 0.805) | 31 / 27 / 0 | 0.557 (0.515 to 0.601), 58 circuits | 55, 45, 50, 55, 60 |
| blind | 25 | 25.2 ± 11.9 | **33.4 ± 10.1** | 36.1 ± 8.8 | 0.965 (0.945 to 0.998) | 5 / 20 / 0 | 0.682 (0.589 to 0.838), 25 circuits | 44, 27, 27, 28, 47 |
| parity | 10 | 26.1 ± 16.7 | **32.0 ± 19.7** | 33.0 ± 19.7 | 0.987 (0.976 to 0.998) | 6 / 4 / 0 |  | 36, 41, 44, 44, – |
| **together** | 180 | 23.6 ± 5.5 | **39.0 ± 5.6** | 48.6 ± 5.0 | 0.853 (0.825 to 0.877) | 78 / 97 / 5 | 0.576 (0.540 to 0.613), 159 circuits | 50, 82, 135, 140, 60 |

* **It costs CZ gates.** On the suite's 20 programs with a conditional the main version uses 889 CZ gates on average, O3 95. The time is shorter, but the errors of the CZs are not in this measure.

**Where the saving comes from** (seed 0, cut in %):

| Circuits | Number | Our routing alone | With the rules | With the rewrites by parities | With the step (final) |
|---|---:|---:|---:|---:|---:|
| suite | 180 | 31.2 ± 7.3 | 36.0 ± 7.1 | 38.7 ± 7.2 | 42.6 ± 7.2 |
| suite, outside the design set | 120 | 24.2 ± 8.4 | 28.9 ± 8.3 | 31.1 ± 8.5 | 34.5 ± 8.8 |
| suite, with conditionals | 20 | 61.9 ± 25.9 | 63.7 ± 25.5 | 63.6 ± 25.4 | 65.0 ± 26.2 |
| blind | 97 | 25.4 ± 4.2 | 30.7 ± 5.0 | 37.0 ± 6.0 | 40.5 ± 6.4 |
| blind, revlib | 25 | 29.7 ± 3.4 | 40.1 ± 4.9 | 53.7 ± 5.7 | 57.3 ± 5.8 |

* **Compile time**, mean processor time per circuit with seed 0: 36 s (median 12), without the step 24 s (median 7). The runs shared the machine with others.
* **The seed hardly matters:** the mean cut is 41.2%, 41.2%, 41.2% for the three seeds.
* **A fix made after all results were seen: wide GHZ programs with feed-forward.** (All times and cuts in this point are as first computed, in the written order.) 2.1 uses a circuit with gates in place of feed-forward only with a proof, and the proof gave up on a condition that reads more than 10 bits. So faster circuits were found and thrown away, and the
  results jumped between seeds. Now `conversion_proof.py` reads a condition that is one XOR of any number of bits. Every arm of a program with a conditional that had dropped a candidate without a proof, 15 runs of 7 circuits, was compiled again (`--part proof`), and the new times count, better or worse.
  The final version in us, seeds 0, 1 and 2: `ghz_dynamic_32` 8.2, 42.3, 8.2 before, 6.6, 6.2, 6.9 now; `ghz_dynamic_64` 8.2, 8.2, 8.2 before, 7.1, 7.1, 6.4 now; `ghz_dynamic_128` 24.4, 158.1, 160.6 before, 8.0, 79.2, 6.8 now. The mean cut over all circuits was 42.6% before and is 42.8% now, on the suite 43.4% and 43.9%, on the suite's programs with a conditional 72.1% and 75.9%. No
  comparison with quspect, MIRAGE or qlin has one of these circuits. The new outputs with seed 0 were compared with their programs in a stabilizer simulator: the measured bits have the same distribution (at 128 qubits after the ten free angles, which come in five pairs, were set to multiples of 90 degrees at random, six times). Nearly all
  of the gain comes from `ghz_dynamic_32` and `128`, which belong to the design set. On the suite's circuits outside the design set, where `ghz_dynamic_64` is, the mean cut stays 35.7%. So this is no evidence for new circuits. `ghz_dynamic_128` still depends on the seed. The other runs hardly change, because their proofs fail for other reasons: `dynamic_qft_32`, `dynamic_qft_64` and `iqpe_64` not
  at all, and `iqpe_32` with seed 2 from 18.9 to 18.7 us, where the main version had dropped nothing and only the machine is another one. On `iqpe_64` with seed 0 the option is still longer than the main version, 88.5 instead of 75.2 us. In time order `ghz_dynamic_128` takes 9.2, 8.6 and 8.5 us, so it no longer depends on the seed as much, and `iqpe_64` with seed 0 77.2 us, with the option 94.2 us.
* **No circuit is longer than O3's.** In the written order one was, `qiskit_random_7_0`: O3's circuit keeps an `if` with nothing in it, and in the model of IBM's schedule this splits the readouts into other groups and shortened it from 25.4 to 14.5 us. In time
  order it does not help O3.
* **Checked.** All 2,925 outputs of the main version, the normal version and the option use only Kingston's gates and couplers. Programs with at most 10 qubits and 12 bits were simulated for every seed, and with seed 0 all up to 22 qubits (`--part verify`, run again on the
  new outputs): 741 of 787 outputs could be simulated, from |0...0> and from a random product state. 725 agree with the program to 1e-9. The other 16 belong to 8 circuits: three random circuits with resets agree from |0...0>, where the device starts, to 1e-13, and only
  from there (Section 16.10; the first reset of a qubit that starts in |0> is dropped). `bqcp_random_7_1` differs by 1.2e-9. `HFVQE_hf_10_2_5` (6e-7), `qft_18` (6e-6), `hhl_20` (2e-5) and `copula_20` (2.5e-5) have tiny rotations that Qiskit's level 3 passes round off
  (Section 16.9). The present simulator refuses a measurement or a conditional inside a conditional, so `hand_mbqc_chain4` and `hand_decode_reset` were checked with the one before it. The output of `randomcircuit_16` is only on the laptop and was not compiled again, so its check is the old one.
* **The path without a proof was not used** (`fallback_check.py`, checked on 2026-12-30). The time router cannot read 17 of the 615 programs. They go through `search_mappings`, whose forms with gates in place of feed-forward are only tested, not proved. None of the 51 circuits
  that the main version returned for them comes from such a form.
* **Limits.** Kingston's time model, no chip. Three seeds. The laptop compiled 588 light circuits and a cloud machine the 27 heavy ones, each circuit on one machine for all seeds, except seed 2 of `iqpe_32`, repeated in the cloud. The other compilers' runs are the stored ones. `qlin_hand_decode_reset` has a conditional inside a
  conditional; IBM's schedule cannot time it, so all its arms use the usual clock.

### 16.26 The rules and the search alone, and with our own router and slowest-path step (`rules_search.py`)

**Status: ran on 2026-12-30 with one seed on the 615 circuits of Section 16.25. All arms of the 184 circuits that are timed by IBM's schedule were compiled and timed again on 2026-12-31 in time order, after all results had been seen and because both chip checks of the order failed (Sections 16.28 and 16.29); the new numbers count, better or worse. This is no new evidence for a claim:** the circuits were used before, and the first search was designed on 60 circuits of the suite. The paper's first part needs numbers without anything
taken from another compiler, and no stored run had them on all circuits by the right clock. The plan is in the script's docstring; the last two columns were added while the first arms were running, before any summary was made.

* *Mapping*: no rule, the fastest of 100 of Qiskit's own SABRE mappings by scheduled time. *Rules and search*: `search_mappings(angles=True, fast=True)`, the rules and the search before and after routing over such mappings. *Router*: `search_times(parity=0, gates=0)`, our router in place of SABRE. *Own steps*: the same with the step on the slowest path.
* No arm has rewrites by parities (from quspect) or gates in place of feed-forward (from qlin). The rules do have one rule for deferred measurement that was added by hand (Section 16.3), and it can also turn a conditional into gates.

Cut against O3 with the same seed in %, mean over the circuits ± 95%, with whole families of programs as units (`family_interval.py`). The suite's 20 programs with a conditional come from so few families that their mean says almost nothing about other programs:

| Circuits | Number | Mapping | Rules and search | Shorter / same / longer than O3 | Router | Own steps | Shorter / same / longer | CZ gates: O3, rules, own steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** | 615 | 6.3 ± 1.0 | **19.2 ± 2.3** | 505 / 110 / 0 | 29.7 ± 2.9 | **34.9 ± 3.1** | 558 / 57 / 0 | 432, 439, 485 |
| without conditionals | 435 | 7.1 ± 1.2 | **20.4 ± 2.5** | 353 / 82 / 0 | 32.9 ± 3.3 | **39.9 ± 3.5** | 395 / 40 / 0 | 591, 586, 651 |
| with conditionals | 180 | 4.4 ± 1.7 | **16.4 ± 4.8** | 152 / 28 / 0 | 21.9 ± 5.4 | **23.0 ± 5.4** | 163 / 17 / 0 | 49, 81, 83 |
| Suite | 180 | 6.8 ± 2.1 | **21.5 ± 5.6** | 137 / 43 / 0 | 33.6 ± 6.9 | **38.4 ± 7.0** | 158 / 22 / 0 | 392, 449, 562 |
| of these, not used for the design | 120 | 4.7 ± 2.0 | **16.4 ± 6.5** | 77 / 43 / 0 | 26.4 ± 7.9 | **30.6 ± 8.3** | 98 / 22 / 0 | 405, 467, 617 |
| of these, with conditionals | 20 | 2.2 ± 4.1 | **33.0 ± 43.5** | 19 / 1 / 0 | 40.6 ± 49.8 | **41.0 ± 50.5** | 19 / 1 / 0 | 90, 440, 452 |
| Blind test | 97 | 6.4 ± 2.4 | **17.2 ± 3.9** | 79 / 18 / 0 | 29.0 ± 5.2 | **36.0 ± 6.1** | 87 / 10 / 0 | 351, 310, 307 |
| of these, RevLib | 25 | 2.8 ± 1.2 | **20.6 ± 2.9** | 25 / 0 / 0 | 40.4 ± 5.0 | **53.3 ± 5.5** | 25 / 0 / 0 | 632, 530, 384 |
| Wide test | 100 | 7.9 ± 1.8 | **24.3 ± 4.7** | 87 / 13 / 0 | 37.2 ± 5.5 | **44.5 ± 5.8** | 92 / 8 / 0 | 1096, 1083, 1218 |
| of these, logic | 50 | 7.6 ± 2.0 | **21.5 ± 3.4** | 50 / 0 / 0 | 40.1 ± 4.5 | **49.1 ± 4.7** | 50 / 0 / 0 | 1225, 1138, 1484 |
| of these, others | 50 | 8.1 ± 3.1 | **27.0 ± 8.8** | 37 / 13 / 0 | 34.3 ± 10.3 | **39.9 ± 10.4** | 42 / 8 / 0 | 966, 1027, 951 |
| Parity test, without conditionals | 93 | 6.0 ± 1.7 | **20.3 ± 3.5** | 83 / 10 / 0 | 32.0 ± 4.2 | **40.5 ± 4.7** | 91 / 2 / 0 | 486, 485, 431 |
| Three dynamic sets (16.10, 16.13, 16.23) | 135 | 4.3 ± 1.8 | **13.5 ± 3.8** | 110 / 25 / 0 | 17.9 ± 4.7 | **19.3 ± 4.8** | 120 / 15 / 0 | 46, 38, 38 |

* **The rules and the search against the mapping alone:** 14.0 ± 2.1% shorter, 490 / 111 / 14.
* **Against O3 with the same compile time as the rules and the search:** on the suite O3 cuts 6.1 ± 1.9% and the rules and the search 21.5 ± 5.6% (134 / 44 / 2), on the blind test 6.8 ± 2.4% and 17.2 ± 3.9% (74 / 19 / 4). This does not separate the rules from the rest of the search; Section 16.11 does, and there the claim after O3 failed.
* **What the time order changed**, against the circuits as written and the clock before its correction: all circuits 19.1 to 19.2% for the rules and the search and 35.9 to 34.9% with our own steps; programs with a conditional 16.0 to 16.4% and 26.3 to 23.0%. So our router and the step lose there, and the rules and the search do not.
* **Compile time**, mean processor time per circuit: rules and search 13 s (median 2.4), router 14 s (3.5), own steps 22 s (6.9). The runs shared the machines with others, and the repeated ones ran in the cloud.
* **Longer than O3:** none. Before the time order `qiskit_random_7_0` and `7_1` were, where O3 keeps an `if` with nothing in it (Section 16.25).
* **Checked.** All outputs of the three arms with our steps use only Kingston's gates and couplers. 263 outputs of *rules and search* and 263 of *own steps*, all with at most 10 qubits and 12 bits, were simulated. 10 of them, from 5 circuits, differ from the program by more than 1e-9: `bqcp_random_3_2`, `random_dynamic_8` and `qiskit_random_3_3` begin with a reset and agree from |0...0>, where the device starts (Section 16.25); `HFVQE_hf_10_2_5` (2e-6) has tiny rotations that Qiskit's passes round off; `bqcp_random_7_1` differs by 1.2e-9.
* **Limits.** Kingston's time model, no chip, one seed.

### 16.27 The final version on known algorithms, on the real chip (`kingston_known.py`)

**Status: ran on 2026-12-30 and 2026-12-31, and both claims held.** The step on the slowest path alone shows no better answers. The rules were pushed before the circuits were chosen (9cfc67d; a line was added before any was chosen, so that a program with 1,950 conditionals does not block the choice), and the circuits before the first run (410de9e).

No earlier chip run has the step on the slowest path, and the 40 circuits that nobody picked (Section 16.22) were random. Here a fixed rule takes 40 known algorithms with at most 12 qubits
from the 615 circuits of Section 16.25, 20 with feed-forward, and looks only at the program and at level 3's circuit. Level 3, 2.1 without the step and the final version run next to each other on two days,
2 x 750 shots each. The second pass of a circuit uses none of the qubits of its first, so one bad spot of the chip cannot spoil both. Claim 1: the mean gain in answer quality of the final version over
level 3 is above 0 with its whole 95% interval. Claim 2, judged only if 1 holds: the same for the 20 with feed-forward, where Section 16.22 did not show a gain. The script's docstring has all rules.

Of 256 circuits screened 88 fit, and the rule took 40. All 120 compiled circuits give the exact answers of their programs in simulation, before and after both placements. By the model the final
version is 44% shorter than level 3 without feed-forward and 37% with it (mean over the circuits). The step itself takes off 7% and 2%, and by the stored calibration it changes the chance of no
error by only 0.01 and 0.001. That is too little for this test, so its effect on the answers has no claim. Estimated chip time: 64 s a day. In the rehearsal
(`results/kingston_known_rehearsal.json`), a simulation of one day with 100 shots and not a hardware result, the gain is +0.070 (0.042 to 0.102), +0.107 without feed-forward and +0.034 (0.009 to 0.060) with it;
the 10 circuits where ours has more CZ gates lose 0.025.

**Results**, answer quality of the final version minus level 3's, mean of both days (`results/kingston_known_summary.json` has every circuit; IBM's raw results are in `results/ibm_schedules`):

| | circuits | mean gain | 95% interval | better / worse |
|---|---:|---:|---|---:|
| **claim 1: all** | 40 | **+0.118** | 0.084 to 0.154 | 35 / 5 |
| **claim 2: with feed-forward** | 20 | **+0.088** | 0.042 to 0.133 | 16 / 4 |
| without feed-forward | 20 | +0.149 | 0.102 to 0.200 | 19 / 1 |
| ours has more CZ gates than level 3 | 10 | +0.094 | 0.056 to 0.142 | 10 / 0 |
| the step on the slowest path alone (final minus 2.1 without it), circuits that it changed | 35 | -0.010 | -0.055 to 0.024 | 21 / 14 |

The mean quality is 0.489 for level 3, 0.616 for 2.1 without the step and 0.607 for the final version. On IBM's own schedule the final version is shorter than level 3 on all 40, by 43% on average (ratio 0.568, 0.514 to 0.626), and
the step shortens the 35 circuits that it changed by 5.4% (0.946, 0.931 to 0.960; 34 shorter, 1 longer).

* **By day**: +0.104 (0.069 to 0.141), then +0.132 (0.095 to 0.171). By pass: +0.134 (0.093 to 0.178) on the best qubits, +0.102 (0.065 to 0.141) on the second-best. The gains of single circuits agree between the days (correlation 0.77; 0.19 in Section 16.22).
* **The step does not give better answers here.** It loses most on `tfim_3_5`, by 0.58, in all four passes. Without this circuit, a choice made after the data were seen, it is at +0.006 (-0.019 to 0.030). So the gain over level 3 is
  that of 2.1 as a whole, and the step is a gain in time only.
* **Checks made after the data were seen.** Without the three largest gains: +0.100 (0.070 to 0.130) for all and +0.058 (0.019 to 0.097) with feed-forward. Runs on physical qubit 149 fell further below the calibration's chance of no error than the others on
  both days (0.24 against 0.14, then 0.26 against 0.16). Without every pass in which level 3's or the final version's circuit touches qubits 148 to 153: +0.097 (0.065 to 0.131) for the 38 circuits left and +0.055 (0.017 to 0.096) for the 18 with feed-forward.
* **Day 1 alone, with feed-forward**: +0.107 in the first pass and +0.015 (-0.026 to 0.057) in the second. Day 2: +0.099 and +0.129. So the size of this gain is uncertain.
* So the supported statement is: better answers than level 3's on small known algorithms, with and without feed-forward. One chip, two days in a row, at most 12 qubits, one compiler seed, and only outputs within IBM's documented rules (`accept`).

**All results from the chip can be recomputed.** `results/ibm_schedules` has what every job of Sections 16.18 to 16.22 and 16.27 returned: IBM's schedule of each circuit, and the counts where answers were asked
for. `ibm_schedules.py` computes the verdicts from them again (`results/ibm_schedules.json`). It also compares the present model with IBM's schedules of the 120 circuits of this section, which the model was
not built from: the mean error is 0.4% for the 60 without feed-forward and 0.9% for the 60 with it, at most 4.3%.

### 16.28 Does the time order shorten circuits on IBM's own schedule too? (`order_check.py`)

**Status: run on ibm_kingston on 2026-12-31. Both claims fail. The rules, the circuits and the predictions were pushed before the job.**

An outside reader noticed that the model of IBM's schedule gives a circuit with feed-forward a different time when independent instructions are written in another order. Every compiler
then got the quicker of two orders, as written and in time order (`feedforward_time.quickest_order`; since Section 16.29 it is the time order alone). On the chip only three circuits have been run in both orders (Section 16.17): one became
much shorter and two did not, and the model was built with those three. This job tested the rest.

It takes the seed-0 circuits of level 3 and of the final version from Section 16.25 that keep a conditional, in both orders: all 58 for which the model says that the time order is at least 5%
shorter (42 of level 3, 16 of ours; predicted cut 37% on average), and all 13 others that IBM accepts and that the order changes. 10 shots each, about 5 s of chip time, for IBM's schedule only.

* **Claim 1**: at least 90% of the 58 are shorter in time order on IBM's schedule, and their mean cut is within 5 points of the prediction.
* **Claim 2**: over all circuits the mean error of the model is at most 5%, and at least 90% are within 5%.

39 of the 58 have a condition on an XOR or another expression of several bits. IBM's documentation allows these (up to 32 bits), but we never ran one, so they are a second job; if IBM refuses it, the
claims are judged on the first. The docstring has all rules. If claim 1 fails, the numbers with the time order are not the paper's main numbers.

**This last rule was not kept.** Claim 1 failed, and the paper's main numbers are in time order all the same. After this result, and before the next job, a new rule replaced it (Section 16.29): time order only, should that
test fail as well. The reasons are that the model was wrong mostly on circuits as written and that the times as written favour us. But the switch was made with this result known, and the paper says so.

**Result.** IBM refused none of the 142 circuits. (`results/ibm_schedules/sorted_*`, summary under `order_check` in `results/ibm_schedules.json`.)

| | pairs | shorter on IBM's schedule | cut on IBM's schedule | cut predicted |
|---|---|---|---|---|
| time order at least 5% shorter by the model | 58 | 35 | 14.1% | 37.3% |
| of these level 3 | 42 | 29 | 16.5% | 41.2% |
| of these ours | 16 | 6 | 7.6% | 27.0% |
| all others that change | 13 | 1 | -2.4% | -2.7% |

* **Claim 1 fails**: 35 of 58 (60%, 90% needed), and the mean cut is 23 points from the prediction.
* **Claim 2 fails**: the mean error of the model is 24.8%, and 59% of the circuits are within 5%.
* **Where the model is wrong.** As written the mean error is 46%, in time order 3.3% (80% within 5%, largest 21%). `feedforward_time.groups` merges too few readouts when conditionals on other
  bits are written between them, and IBM merges most of these: it runs level 3's fanout on 12 qubits in 8.4 us as written, the model says 34.1. The 58 circuits were picked because the model says that
  their order matters, so its errors as written collect here. In the earlier tests (Sections 16.19 and 16.20) few circuits were like this.
* **What it does to the comparison** (`order_effect.py`, 173 circuits, seed 0; IBM's time where the circuit ran, the model's elsewhere): our cut against level 3 is 39.9% as written, where the model
  says 42.9%, and 38.3% with the quicker of two orders, where the model says 38.1%. So the published times as written favoured us, and the times with two orders agree with the chip. (With the model
  before its second correction; Section 16.29 has these numbers with the present one.)
* **Not known**: whether IBM's compiler changed between the earlier tests and this one. The circuits of the earlier jobs were not run again.

### 16.29 The corrected model of IBM's schedule, on circuits it was not corrected with (`clock_test.py`)

**Status: run on ibm_kingston on 2026-12-31. Both claims fail. The rules, the circuits and the predictions were pushed before the job (8cecd90).**

The failed test of Section 16.28 left 142 schedules on which the model was wrong. They show two mistakes, and `superopt/feedforward_time.py` now corrects both. `earlier()` gives the old model back, for
the stored predictions of the earlier tests.

* **Groups.** A conditional that is written between two readouts does not keep them apart by itself. IBM's schedule still starts them together, unless the later one depends on the earlier one or on a
  conditional written after it. One exception is seen but not understood: the last readout that a conditional needs, written right after a readout that ends its qubit, mostly stays on its own (GHZ,
  fan-out and Ising circuits).
* **Conditions on several bits start later.** On the schedules with one group, a conditional on an XOR of n bits starts about 28 + 32 n ns later than one on a single bit, and every further readout of a
  group delays all its conditionals by about 8 ns. Our own circuits have many such conditions, so this correction mostly counts against us.

| model against IBM's schedule | circuits | mean error before | mean error now | within 5% before | within 5% now |
|---|---|---|---|---|---|
| Section 16.28, as written | 64 | 48% | 5.5% | 41% | 78% |
| Section 16.28, in time order | 64 | 3.3% | 1.9% | 80% | 92% |
| Section 16.28, the quicker order by the model | 64 | | 1.8% | | 92% |
| all earlier jobs | 513 | 1.3% | 1.2% | 96% | 96% |

This is a fit, not a test: the rules were found with these schedules. (Different circuits only, without those of more than 600 instructions.) With IBM's own groups put in, the mean error is 0.7 to 1.4%, so what is
left is again mostly `groups`.

The new job has 146 compiled circuits of programs that were in no chip job of this project: 50 of the paper's own circuits and 96 of 53 fresh programs, as written and in time order. On 39 of them the two versions
of the model differ by more than 2%. 10 shots each, about 5 s of chip time, for IBM's schedule only. The docstring has all rules.

* **Claim 1**: for the quicker of the two orders by the model, which is the time that the paper uses, the mean error is at most 5% and at least 90% of the circuits are within 5%.
* **Claim 2**: IBM's time of the order that the model picks is on average at most 1% longer than that of the better order.

If claim 1 holds, the paper's circuits with feed-forward are timed by this model in the quicker order. If it fails, they are timed in time order only, and the paper states both failed tests.

**Result.** IBM took all 146 circuits. For one (`iqft_5` of level 3) its schedule lacks the preparation steps from which the length is counted, so the summary has 145 and lists it as refused. Counted
from where all others begin it takes 13.96 us, against 13.84 by the model; with it 87.7% are within 5%, and the verdict stays. (`results/ibm_schedules/clock_*`, summary under `clock_test` in `results/ibm_schedules.json`.)

| 145 circuits | mean error | within 5% | largest | mean error of the earlier model |
|---|---|---|---|---|
| the quicker order by the model (the claims) | 3.3% | 87.6% | 31% | |
| as written | 4.3% | 82.8% | 31% | 48% |
| in time order | 1.7% | 93.1% | 9.8% | 2.9% |

* **Claim 1 fails**: the mean error is within its limit, but 87.6% of the circuits are within 5%, not 90%.
* **Claim 2 fails**: IBM's time of the order that the model picks is 2.4% longer than that of the better order, not at most 1%.
* **Where the model is wrong.** The eight largest errors are fan-out circuits as written: IBM needs 8.0 to 9.1 us, the model says 5.5 to 6.3, so it is now too short there, where the earlier one
  was far too long. The likely cause is again `groups`, now with too many readouts merged; this was not examined.
* **What is used now**: every compiler's circuit is written and timed in time order (`feedforward_time.sorted_order`), also where that is longer. On IBM's schedule the time order is 2.1% shorter on average
  than the written one (16 of 145 more than 0.5% shorter, 37 longer, by up to 23%). That the model is accurate there was no claim of this test, only its result.
* **The comparison**: for the 59 programs with both versions, ours are 12.5% shorter than level 3's on IBM's schedule in the order that the model picks (the model says 13.3%), and 10.8% in time order
  (the model says 11.0%). With whole families as units the 10.8% is ± 4.4; the median is 4.6%, and 56 of the 59 are shorter. 43 of the 59 are the fresh programs, where ours ran without gates in place of feed-forward
  (9.9%); on the 16 programs of the paper, with the final version, it is 13.3%. No claim was planned for this.
* **The final comparison of Section 16.25 before the change** (`order_effect.py`, 173 circuits, seed 0; IBM's time where the circuit ran in one of the two jobs, the model's elsewhere): our cut against
  level 3 is 40.0% as written and 36.8% in time order; by the model alone 39.9% and 36.8%. The search had not chosen these outputs for the time order. It costs ours 2.0% on average and saves level 3 3.3%.
* **IBM's compiler did not change**: the two circuits of an earlier day that were run again have the same length to within 0.01 us.

### 16.30 Which families of rules save the most time (`rule_families.py`)

**Status: done on 2027-01-01 (`results/rule_families.json`). The families, the circuits and the measures were pushed before the run. Two of the 11 families are shown to matter: rules that remove a CX, and equal pieces that remove nothing but rearrange it.
No family about measurements, resets or feed-forward is shown to matter on average.**

Every rule and every alternative piece is put in one of 11 families by what it takes away (measurements, resets, conditionals, CX gates, copies, one-qubit gates, or nothing that takes time). The
arm `rules` of Section 16.26 is then run with each family alone and with each family left out, on one circuit from each of the 264 families of programs in the paper, seed 0, with circuits with a
conditional timed in time order. What a family gains alone and what is lost without it are both reported, since rules of different families can replace each other. A family is said to matter if the
99.55% interval of either is above 0. Afterwards the best two, three and four families are run together. The docstring has all rules.

Cut against O3 in %, mean ± 95%:

| Rules | All 264 | 77 with conditionals | 187 without |
|---|---:|---:|---:|
| every rule | 19.2 ± 2.2 | 14.6 ± 4.4 | 21.1 ± 2.5 |
| every rule, rotations by multiples of pi/4 only | 15.8 ± 1.8 | 12.6 ± 3.9 | 17.1 ± 2.0 |
| best two families: rearranged + CX removed | 18.3 ± 2.2 | 11.7 ± 3.9 | 21.0 ± 2.5 |
| best three: and feed-forward to CX | 19.1 ± 2.2 | 14.6 ± 4.3 | 21.0 ± 2.5 |
| best four: and conditional removed | 19.1 ± 2.2 | 14.6 ± 4.3 | 21.0 ± 2.5 |
| no rule, the same search | 7.8 ± 1.1 | 3.9 ± 1.5 | 9.3 ± 1.3 |

Points of the cut that a family gains alone, over no rule, and that are lost without it:

| Family | Alone, all | Lost without, all | Matters? | Circuits changed, alone and without | Alone, with conditionals | Lost without, with conditionals |
|---|---:|---:|---|---:|---:|---:|
| rearranged | 6.7 ± 1.6 | 5.2 ± 1.2 | **yes** | 198 and 195 | 5.8 ± 3.0 | 2.1 ± 1.3 |
| CX removed | 5.1 ± 1.3 | 3.7 ± 0.8 | **yes** | 179 and 183 | 4.7 ± 2.8 | 1.6 ± 1.1 |
| feed-forward to CX | 1.2 ± 0.9 | 0.5 ± 0.6 | not shown | 10 and 34 | 4.1 ± 3.1 | 1.9 ± 2.1 |
| conditional removed | 0.6 ± 0.7 | 0.0 ± 0.1 | not shown | 6 and 5 | 1.9 ± 2.4 | 0.1 ± 0.5 |
| CX to feed-forward | 0.6 ± 0.7 | 0.0 ± 0.1 | not shown | 18 and 28 | 2.1 ± 2.4 | -0.1 ± 0.5 |
| one-qubit gates | 0.6 ± 0.7 | 0.1 ± 0.2 | not shown | 37 and 81 | 2.0 ± 2.4 | 0.1 ± 0.7 |
| measurement to copy | 0.5 ± 0.7 | 0.0 ± 0.0 | not shown | 3 and 0 | 1.8 ± 2.4 | 0.0 ± 0.0 |
| reset removed | 0.5 ± 0.7 | 0.0 ± 0.1 | not shown | 4 and 1 | 1.8 ± 2.4 | -0.1 ± 0.3 |
| measurement removed | 0.5 ± 0.7 | 0.0 ± 0.0 | not shown | 2 and 0 | 1.7 ± 2.4 | 0.0 ± 0.0 |
| copy removed | 0.5 ± 0.7 | 0.0 ± 0.0 | not shown | 2 and 0 | 1.7 ± 2.4 | 0.0 ± 0.0 |
| reset to conditional | 0.5 ± 0.7 | -0.1 ± 0.1 | not shown | 16 and 18 | 1.7 ± 2.4 | -0.2 ± 0.4 |

* **Two families are nearly all of it.** Together they cut 18.3%, every rule 19.2% and the search without rules 7.8%. So the rules add 11.4 points to the search, and these two families give 10.5 of them. With *feed-forward to CX* as a third they reach 19.1%; a fourth adds nothing.
* **The rules for dynamic circuits help on few circuits.** *Feed-forward to CX* is the best of them, 4.1 ± 3.1 points on the circuits with conditionals, but it changes only 10 of them when it is alone. It gains 20 to 60 points on a teleportation chain and some
  measurement patterns. At the wider interval this is not shown to hold on average. Leaving it out changes 34 circuits, some for the better.
* **About 0.5 points of every "alone" number belong to no family.** The one rule for deferred measurement that was added by hand (Section 16.3) is on whenever the rules are. It shortens `dynamic_qft_16` and `fourier_7` by 65 to 68 points in every arm with a family, so each family that does nothing else still shows 0.5 (1.7 with conditionals).
* **Nothing here rests on the unmeasured copy time.** The rules that turn a measurement into a copy of a bit save time only if such a copy is as fast as the model assumes, and nobody has measured that. But none of the 264 outputs with every rule has a copy, and leaving those rules out changes none of them.
* **Checked.** All 7,656 outputs use only Kingston's gates and couplers. 3,163 were simulated from |0...0> and a random start; those over 1e-9 are all of `bqcp_random_7_1` (1.2e-9). None of the runs failed.
* **Limits.** The modeled clock, one seed, one circuit per family of programs. Our router, the step on the slowest path, parities and gates in place of feed-forward were off. A family is defined by what the rule removes; other ways to sort the rules would give other tables.

### 16.31 Two checks after the second review: O3 without the limit of 300 runs, and copies in the final circuits

**The limit (`cap_check.py`, `results/cap_check.json`).** In the comparison at the same compile time O3 gets at most 300 runs. 139 of the 831 runs, on 63 circuits, reached this. All of them now got the rest of our compile
time: 38,344 more runs of O3, by its median compile time on that circuit, 14,547 s of processor time. No claim was planned. The extra runs were made in the cloud, while the laptop made the first 300 for most circuits. An earlier check on 12 of these circuits, with the times as written, is replaced by this one.

| Circuits | O3 with our compile time against one run of O3, limit / no limit | Ours against it, limit / no limit |
|---|---:|---:|
| Suite, 180 | 7.70% / 7.76% | 38.81% / 38.79% |
| Blind test, 97 | 7.54% / 7.61% | 35.50% / 35.44% |
| the 63 circuits at the limit | 7.83% / 8.10% | 51.25% / 51.08% |

O3 found a faster circuit in 31 of the 139 runs, at most 7.0% faster (`blind_veriq_supre_circuit_inst_10x10_10_0`). Ours is still never longer than it.

**Copies (`copies.py`, `results/copies.json`).** IBM publishes no time for a copy of a bit, and the model assumes 600 ns. Of the 596 circuits of the final version with seed 0 that could be read, 4 copy a bit: three dynamic GHZ programs, whose
length does not depend on the copy, and `random_blocks_8_3` (5.8 us; 7.4 us if a copy took as long as a measurement; O3 12.7 us). The mean cut with seed 0 would go from 41.18% to 41.16%; with the option for conditionals from
48.37% to 48.30%. The circuits were not compiled again for another copy time. The 19 that could not be read are wide programs without a conditional, compiled on the laptop.

## 17. Limitations

* Rules have at most 5 operations, and those of 5 are the minimal ones (Section 9),
  for the duration objective only, on at most 4 qubits. The 5-operation sweep at 5
  qubits was not run.
* The graph matcher matches connected left sides only, and orders any two gates on a
  common qubit (no gate-level commutation): 18 disconnected left sides of the published
  database and 44 of the 4-qubit circuits above are out of its reach.
* The greedy matchers' objectives are serial costs; rewrites that lower them can
  lengthen the scheduled device duration (Section 7). The search mode (Section 11)
  optimizes the modeled schedule of the logical circuit, without routing, so on the
  device it is longer than greedy on some circuits.
* The search reasons about a window with a local dependency graph; on some wide circuits
  it accepts a set that is not convex in the whole circuit (in the case examined, a path
  through a measurement outside the window into the bit an alternative's conditional
  reads), or keeps its lists in an order in which a later set's rule does not hold in
  the circuit (Section 11). The replay checks catch both and the pass is dropped, which
  can cost gain but never correctness (7 passes on 1,400 random circuits).
* Alternative pieces cover circuits of up to 4 operations on 4 qubits; the 5-operation
  rules have none.
* The search's model has no routing. On standard algorithm circuits (Section 12) the
  alternative pieces make 53 of 180 longer on Kingston by turning hardware-friendly CX
  chains into fan-outs. Allowing only the input's couplings does not fix it (routing also
  depends on gate order); mapping each candidate and keeping the fastest does, at the cost
  of the extra mappings (9 s per circuit on average). Rotations by angles other than
  multiples of π/4 are opaque to the rules unless `angles=True` (Section 16.3). The search after routing (Section 13) works on
  the routed circuit but does not choose the SWAPs; its numbers are from the Linux cloud
  machine, whose Qiskit mapping differs from the laptop's on 100 of the 180 circuits.
* The time model lets conditionals on different qubits overlap. IBM merges readouts into groups and lets no conditional run
  while a group is processed, so the model's times for circuits with many conditionals are not reliable (Section 16.17).
* Until 2026-12-28 the bits of an instruction were read from its list of bits, which a
  `store` never fills in and an `if_else` or `switch` built by hand need not. A measurement
  could then pass an instruction that reads its bit, and the replay accepted it, since it
  took the bits from the same record. In quick mode the mapper could do the same with a copy
  of a bit. Now `qiskit_fixes.instruction_bits` finds the bits in the instruction, and
  `certify.check_circuits` finds them again by its own code and compares the record with the
  input and output circuits (`tests/test_missing_bits.py`). None of the stored circuits that
  were scanned has such an `if_else`, or a `store` of an expression. A program with a `store`
  of an expression still stops at the time estimate of the full compilers.
* The rules may give a program without a conditional one (a CNOT's control is measured first). The usual clock is too short for such outputs. Only
  `search_times(feedforward=True)` leaves these rules out; the default and the older searches do not (Section 16.25).
* Durations are modeled; the noise simulations of the report were not redone.
* The population gains (Section 8) hold for the stated populations: every circuit of
  at most 4 operations on up to 4 qubits (exact), and the random and uniform pools
  (95% intervals). Random circuits are not real algorithms.
* The modular check fixes the classical input to 0 (as the circuits run) and, for 2
  circuits, also the quantum input; record replay covers all inputs.

## 18. Reproducing

From the repository root (times on the laptop used):

| command | time | writes |
|---|---:|---|
| `python experiments/v2/complete_coverage.py --gates clifford` | 3 min | `results/coverage_clifford.json`, `rules/clifford/` |
| `python experiments/v2/complete_coverage.py --gates clifford+t` | 6 min | `results/coverage_clifford_t.json`, `rules/clifford_t/` |
| `python experiments/v2/complete_coverage.py --gates clifford+t --n-qubits 4` | 7 min | `results/coverage_clifford_t_4q.json`, `rules/clifford_t_4q/` |
| `python experiments/v2/independent_check.py --gates clifford` (and `clifford+t`) | 5 s each | `results/independent_check_*.json` |
| `python experiments/v2/verify_tables.py --workers 8` (proves the 3-qubit tables of up to 4 operations again with the exact verifier) | not timed | `results/verify_tables.json` (not in the repository) |
| `python experiments/v2/census_full.py --gates clifford+t` (and `clifford`) | 7 min | `results/census_*.json`, `.csv.gz` |
| `python experiments/v2/audit_published.py` | 22 min | `results/audit_published.json` |
| `python experiments/v2/matcher_reach.py` | 1 min | `results/matcher_reach.json` |
| `python experiments/v2/rerun_100.py --workers 3` then `analyze_rerun.py` | 2 min | `results/rerun_100.csv`, `rerun_100_summary.json` |
| `python experiments/v2/verify_outputs.py --workers 3` | 2 min | `results/verify_outputs.csv`, `verify_outputs_summary.json` |
| `python experiments/v2/qcec_check.py --part benchmarks --timeout 60`, then `--timeout 300` | 21 min + 67 min | `results/qcec_benchmarks.json`, `.csv.gz` |
| `python experiments/v2/qcec_check.py --part random --per-size 5 --timeout 60` | 36 min | `results/qcec_random.json`, `.csv.gz` |
| `python experiments/v2/qcec_check.py --part large --timeout 60` | 40 min | `results/qcec_large.json`, `.csv.gz` |
| `python experiments/v2/random_sim_check.py --workers 5` (after the three QCEC parts) | 40 min | `results/random_sim_check.json`, `.csv` |
| `mqtbench_env/Scripts/python experiments/v2/suites_generate.py` (an environment with `mqt.bench==2.4.0`), then the same with `--qasmbench` | 10 min | `checkpoints/v2/suites/` |
| `python experiments/v2/standard_suites.py --workers 4 --max-ops 3000` | 35 min | `results/standard_suites.json`, `.csv.gz` |
| `python experiments/v2/search_mode.py --part couplings --per-size 20 --workers 4` (after `--part benchmarks` and `--part random`) | 9 min | `results/search_mode_couplings.json`, `.csv.gz` |
| `python experiments/v2/census_search.py --qubits 1 2 3 4 --workers 4` (after `five_ops.py --part census`, for the step tables) | 11 min | `results/census_search.json` |
| `python experiments/v2/physical_search.py --part timeloss --workers 3` (Linux cloud, 4 cores; needs the suites, the packed 5-operation table and `alternatives.py`'s index) | 5 min | `checkpoints/v2/physical_timeloss.jsonl`, `checkpoints/v2/physical/pre/` |
| `python experiments/v2/physical_search.py --part evaluate --workers 3` | 57 min | `checkpoints/v2/physical_evaluate.jsonl` |
| `python experiments/v2/physical_search.py --part ablation --workers 3` | 41 min | `checkpoints/v2/physical_ablation.jsonl` |
| `python experiments/v2/physical_search.py --part mechanism --workers 3` (after `evaluate`) | 5 min | `checkpoints/v2/physical_mechanism.jsonl` |
| `python experiments/v2/physical_search.py --part tries --workers 3` (after `evaluate`) | 25 min | `checkpoints/v2/physical_tries.jsonl` |
| `python experiments/v2/physical_search.py --part summary` | seconds | `results/physical_search.json`, `.csv.gz`, `physical_search_rows.jsonl.gz` |
| `python experiments/v2/mapping_search.py --part develop --workers 2` (laptop) | 23 min | `checkpoints/v2/mapping_develop.jsonl` |
| `python experiments/v2/mapping_search.py --part seeds --seeds 6 --workers 5` (laptop) | about 3.5 h | `checkpoints/v2/mapping_seeds.jsonl` |
| `python experiments/v2/mapping_search.py --part verify --workers 4` (Linux cloud, 4 cores) | 7 min | `checkpoints/v2/mapping_verify.jsonl` |
| `python experiments/v2/mapping_search.py --part summary` | seconds | `results/mapping_search.json`, `mapping_search_rows.jsonl.gz` |
| `python experiments/v2/dynamic_pairs.py --part check` | seconds | nothing (fails if constructions differ) |
| `python experiments/v2/dynamic_pairs.py --part seeds --seeds 6 --workers 4` (Linux cloud, 4 cores; needs the same inputs as `mapping_search.py`) | about 2 h | `checkpoints/v2/dynamic_pairs_seeds.jsonl` |
| `python experiments/v2/dynamic_pairs.py --part verify --workers 3` | 2 min | `checkpoints/v2/dynamic_pairs_verify.jsonl` |
| `python experiments/v2/dynamic_pairs.py --part summary` | seconds | `results/dynamic_pairs.json`, `dynamic_pairs_rows.jsonl.gz` |
| `python experiments/v2/tools_qlin.py --qlin CLONE` (Linux cloud, needs cargo) | 6 min | `results/compare_qlin_programs.json`, `checkpoints/v2/tools/qlin/` |
| `tools_mirage.py --write`, then `--route` per circuit and seed (Linux cloud, 4 cores; see its docstring) | about 4 h | `results/compare_mirage_routes.tgz` |
| `python experiments/v2/compare_tools.py --part check`, `joint`, `tools` (laptop, `--seeds 6 --workers 3` to 6; needs `quspect==0.6.4`) | 16 min, 71 min, 100 min | `checkpoints/v2/compare_*.jsonl` |
| `python experiments/v2/compare_tools.py --part mirage --seeds 3`, `--part verify`, `--part summary` | under 1 h | `results/compare_tools.json`, `compare_tools_rows.jsonl.gz` |
| `python experiments/v2/large_circuits.py --device --workers 3` | 6 min | `results/large_circuits.json` |
| `python experiments/v2/scaling.py --part universe` | 10 min | `results/scaling_universe.json` |
| `python experiments/v2/scaling.py --part rules4` | 3 min | `results/scaling_rules4.json` |
| `python experiments/v2/population.py --part exhaustive` | 10 min | `results/population_exhaustive.json` |
| `python experiments/v2/population.py --part random` | 19 min | `results/population_random.json`, `.csv.gz` |
| `python experiments/v2/population.py --part uniform` | 1.5 min | `results/population_uniform.json`, `.csv.gz` |
| `python experiments/v2/five_ops.py --qubits 3 4 --workers 12` | 22 min | `results/five_ops_rules_*.json`, `rules/*/ecc_kingston5_rules.json.gz` |
| `python experiments/v2/five_ops.py --part benchmarks --workers 10` | 1 min | `results/five_ops_benchmarks.csv`, `_summary.json` |
| `python experiments/v2/five_ops.py --part census --qubits 1 2 3 4 --workers 12` | 1 h | `results/five_ops_census.json` |
| `python experiments/v2/five_ops.py --part direct --qubits 1 2 3 4 --workers 12` | 13 min | `results/population_direct.json` |
| `python experiments/v2/population.py --part time --workers 12` | 2.2 h | `results/population_time.json`, `.csv.gz` |
| `python experiments/v2/search_mode.py --part tune --workers 12` | 1 min | `results/search_mode_tune.json` |
| `python experiments/v2/alternatives.py` | 20 min | `results/alternatives.json`, `checkpoints/v2/alternatives_clifford_t_4q.npz` |
| `python experiments/v2/search_mode.py --part tune_alt --workers 12` (needs `alternatives.py`) | 10 min | `results/search_mode_tune_alt.json` |
| `python experiments/v2/search_mode.py --part benchmarks --workers 12` | 1 min | `results/search_mode_benchmarks.csv`, `.json` |
| `python experiments/v2/search_mode.py --part random --per-size 100 --workers 12` | 40 min | `results/search_mode_random.json`, `.csv.gz` |
| `python experiments/v2/figures.py` | seconds | `figures/*.png` |
| `python experiments/v2/gates_for_feedforward.py --part run --seeds 6 --workers 4`, then `--part verify`, `--part summary` | 80 min (4-core cloud machine) | `results/gates_for_feedforward*.json`, `gates_for_feedforward_rows.jsonl.gz` |
| `python experiments/v2/rule_length.py --part run --seeds 3 --workers 4` (Linux cloud, 4 cores), then `--part summary` | several hours | `results/rule_length.json`, `rule_length_rows.jsonl.gz` |
| `python experiments/v2/any_angle.py --part run --seeds 1 --workers 7 --before DIR` (laptop; DIR a checkout of 1eb83ee) | about 1.6 h | `checkpoints/v2/any_angle.jsonl` |
| `python experiments/v2/any_angle.py --part verify --workers 4`, then `--part summary` | not timed whole | `results/any_angle.json`, `any_angle_rows.jsonl.gz` (not in the repository, see Section 16.3) |
| `python experiments/v2/time_search.py --part run --seeds 1 --workers 3` (Linux cloud, 4 cores; needs the same inputs as `mapping_search.py`) | about 2.5 h | `checkpoints/v2/time_search.jsonl` |
| `python experiments/v2/time_search.py --part room --workers 2`, `--part verify`, then `--part summary` | about 15 min + verify | `results/time_search.json`, `time_search_rows.jsonl.gz` |
| `python experiments/v2/final_compare.py --part run --seeds 10 --workers 4`, `--part mirage` (laptop; needs `quspect==0.6.4`, qlin's programs, MIRAGE's routes in `results/compare_mirage_routes*.tgz`), then `final_compare_summary.py` | about 4 h | `results/final_compare.json`, `final_compare_rows.jsonl.gz` |
| `python experiments/v2/blind_test.py --part unpack`, then `--part run --seeds 10 --workers 4` (laptop; needs `quspect==0.6.4`), then `blind_test_summary.py`, `blind_test_verify.py` | about 3 h | `results/blind_test.json`, `blind_test_rows.jsonl.gz`, `blind_test_verify.json` |
| `python experiments/v2/wide_test.py --part unpack`, `--part run --seeds 10 --workers 4`, then `--part summary` (laptop; needs `quspect==0.6.4`) | 3.5 h | `results/wide_test.json`, `wide_test_rows.jsonl.gz` |
| `python experiments/v2/dynamic_test.py --part unpack`, `--part run --seeds 10 --workers 4`, then `--part summary` (laptop) | 8 min | `results/dynamic_test.json`, `dynamic_test_rows.jsonl.gz` |
| `python experiments/v2/rules_test.py --part run --seeds 3 --workers 4`, then `--part summary` (laptop; needs the circuits that the two tests above keep) | 2.4 h | `results/rules_test.json`, `rules_test_rows.jsonl.gz` |
| `python experiments/v2/overnight.py --order dynamic,wide,rules --workers 4` (the three tests above, one after the other) | the sum | all of them |
| `python experiments/v2/wide_test_verify.py --workers 3`, `dynamic_test_losses.py --seeds 3 --workers 3` (cloud, 4 cores) | see the sections | `results/wide_test_verify.json`, `dynamic_test_losses.json` |
| `python experiments/v2/best_of_both.py` | seconds | `results/best_of_both.json` |
| `python experiments/v2/conditionals_test.py --part unpack`, `--part run --version new`, `--version old` in a checkout of 71bba5e, then `--part summary`, `conditionals_test_verify.py` (cloud, 4 cores) | 20 min, 5 min | `results/conditionals_test.json`, `conditionals_test_rows.jsonl.gz`, `conditionals_test_verify.json` |
| `python experiments/v2/parity_test.py --part unpack`, `--part run --old DIR` and `--part time --old DIR` with a checkout of 1d2ee96 in DIR, then `--part verify`, `--part summary` (cloud, 4 cores; needs `quspect==0.6.4`) | 60 min, 10 min, 2 min | `results/parity_test.json`, `parity_test_both.json` (`--part both`), `parity_test_rows.jsonl.gz`, `parity_test_verify.json` |
| `python experiments/v2/kingston_test.py --part compile`, `--part select`, `--part verify` (cloud, 4 cores; needs `alternatives.py`'s index and the inputs of `parity_test.py` and `conditionals_test.py`), then `kingston_run.py --part rehearse` | 5 min, 2 min | `results/kingston_test_circuits.json`, `kingston_test_circuits.qpy.gz`, `kingston_test_verify.json`, `kingston_test_rehearsal.json` |
| `python experiments/v2/kingston_run.py --part check`, `pilot --submit`, `run --submit`, `fetch`, `summary` (needs an IBM account saved on the computer; **uses real chip time**) | 167 s of chip time | `checkpoints/v2/kingston/`; the raw results are in `results/kingston_run_results.json.gz` (first day), `kingston_run_2_results.json.gz` (repeat) and `kingston_pilot_results.json.gz` (whose stored IBM times are from before the fix) |
| `python experiments/v2/kingston_wait.py --part order`, `rehearse` (cloud, 4 cores), `check`, `wait --submit`, `fetch`, `summary` (IBM account; **uses real chip time**) | 3 min; about 75 s of chip time | `results/kingston_wait_order.json`, `kingston_wait_order.qpy.gz`, `kingston_wait_rehearsal.json`, `checkpoints/v2/kingston/` |
| `timing_export.py --library qualtran`, `pennylane`, `own` (one environment each), then `python experiments/v2/timing_test_2.py --part compile --inputs DIR`, `choose`, `predict`, `check`, `timing2 --submit`, `fetch`, `summary` (IBM account; **uses real chip time**) | 3 min; about 5 s of chip time | `results/timing_test_2_circuits.json`, `timing_test_2_circuits.qpy.gz`, `checkpoints/v2/kingston/` |
| `python experiments/v2/timing_test.py --part circuits` (cloud, needs the outputs of `order_test.py --part run`), `check`, `timing --submit`, `fetch`, `summary` (IBM account; **uses real chip time**) | 1 min; about 5 s of chip time | `results/timing_test_circuits.json`, `timing_test_circuits.qpy.gz`, `checkpoints/v2/kingston/` |
| `python experiments/v2/critical_test.py --part run`, then `--part verify`, `--part summary` (cloud, 4 cores; needs the inputs of Sections 12, 16.7, 16.9, 16.10, 16.13, 16.14 and 16.23 in `checkpoints/v2/physical/pre/`) | about 4 h | `results/critical_test.json`, `critical_test_rows.jsonl.gz`, `critical_test_verify.json` |
| `python experiments/v2/final_21.py --part run --workers 6 --share light --full-speed` (laptop), `--part run --workers 4 --share heavy` (cloud, 4 cores, 16 GB; the largest circuits run alone), then `--part without`, `clock`, `schedule`, `proof`, `qlin`, `verify`, `summary` | about 5 h and 11 h | `results/final_21.json`, `final_21_rows.jsonl.gz`, `final_21_verify.json` |
| `python experiments/v2/rules_search.py --part run --seeds 1 --workers 4`, then `--part own`, `--part summary` (cloud, 4 cores; needs the inputs of `final_21.py`) | about 2.6 h | `results/rules_search.json`, `rules_search_rows.jsonl.gz` |
| `python experiments/v2/fallback_check.py` (needs the inputs of `final_21.py`) | 30 s | `results/fallback_check.json` |
| `python experiments/v2/clock_check.py --part run --workers 4`, then `--part summary` (needs the raw rows of `final_21.py`) | about 4 h on two machines | `results/clock_check.json`, `clock_check_rows.jsonl.gz` |
| `python experiments/v2/order_test.py --part chip`, `--part unpack`, `--part run --workers 2`, then `--part summary` (cloud, 4 cores; 4 workers run out of 16 GB on the largest circuits; needs the suites) | about 100 min | `results/order_test_chip.json`, `order_test.json`, `order_test_rows.jsonl.gz` |
| `python experiments/v2/compile_time.py --part run --arm quick --workers 4` (also `--arm default`, and `--arm before --root DIR` with a checkout of c3c378c), then `--part verify`, `--part summary` (Linux cloud, 4 cores) | 4 min, 25 min, 80 min, 8 min | `results/compile_time.json`, `compile_time_rows.jsonl.gz` |

The rule tables are gzipped JSON in the format of `experiments/rules/copy_aware/` with
an extra `objective` field; `DynamicRulesPass(path, matcher="graph")` reads them
directly. The independent check needs the per-circuit arrays the coverage runs write to
`experiments/checkpoints/v2/` (not committed; about 50 MB). The five-operation runs keep their
partitions there too (`deep5_*.npz`, about 1 GB at 4 qubits); the rules run makes them, the
census and direct runs reuse them. The 4-qubit rules run peaks at about 10 GB of memory.
