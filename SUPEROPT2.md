# superopt 2.0: summary for review

Branch `superopt2.0`, off `main` at `6f186e8`. `main` is untouched. This page is the
entry point for reviewing the branch; the methods and every number are in
[`experiments/v2/README.md`](experiments/v2/README.md), each with the script that
produced it.

## What was asked, and what the branch does

| Request (Prof. Chehimi) | Done |
|---|---|
| Add T and T†, as the report's Clifford+T claim says, keeping the verifier exact | T and T† are in the gate set; channels are computed exactly over Z[ω] (ω = e^{iπ/4}) in integer arithmetic; no floating point on any exact path |
| Cover all ~2M enumerated circuits, not ~100 | every circuit of length ≤ 4 is placed in its exact class (2,141,491 Clifford, 3,835,261 Clifford+T at 3 qubits; 15,018,571 Clifford+T at 4 qubits); complete rule tables are built from the complete classes |
| Go beyond 3 qubits; show scaling and whether it works on bigger circuits | rules at 4 qubits with T; exact proofs that depend only on a rule's own wires; a rewrite certificate that proves an output equal to its input at any width; a commutation-aware matcher; runs on circuits up to 156 qubits |

## Headline results

* **Published results reproduced exactly.** The regenerated rule database is
  byte-identical to the published one, and the five published pipelines give the same
  modeled duration on all 100 benchmarks.
* **Coverage.** All 149,254 published rules are within one exact class, and all
  144,521 published best rewrites are optimal in their complete class. An independent
  check built from Qiskit's own matrices finds no false merge and no false split.
* **Matcher.** The dependency-graph matcher roughly doubles what the rules gain on the
  100 benchmarks: −18.6% modeled duration against −9.0% for the published window
  matcher (ECC-K table), and −42.6% against −38.9% when followed by the whole-program
  methods, an optional extra that is not part of the main results.
* **T.** With the complete Clifford+T fault-tolerant table and the graph matcher, the
  logical T-count of the 100 benchmarks drops from 41 to 18, at an 18.3% shorter
  modeled duration.
* **Width.** At 4 qubits with T, 15,018,571 circuits fall into 1,159,387 classes
  (2 minutes, 2.4 GB). The 4-qubit tables contain the 3-qubit tables exactly (same
  left sides, same optimal costs) plus 15,498 rules that need all 4 qubits; 857 of
  those are connected, and none of the connected ones involves T.
* **Proofs.** Every entry of every table is proved exactly by a second implementation
  (Kraus–Gram certificates): 682,387 rewrites, 0 failures. Every output of every rule
  pass is proved equal to its input by replaying its rewrite record.
* **Independent checks of benchmark outputs.** Of the 255 distinct outputs the passes
  changed: 255 proved by record replay; 253 confirmed on all inputs by an exact
  randomized check in arithmetic mod a prime, and the 2 eleven-qubit ones on the input
  they run on; MQT QCEC 3.12 decides 8 (it rejects most of these circuits); no method
  found any output unequal.
* **MQT QCEC as an outside check.** Each circuit is rewritten into gates only (deferred
  measurement, proved to be the same channel), and selector qubits make QCEC's partial
  equivalence hold exactly when two circuits are the same channel (checked against dense
  computation on 36 pairs). QCEC proves 203 of the 314 distinct rewritten benchmark
  outputs (all up to 5 qubits), 32 of 181 random outputs (all at 2 to 4 qubits) and 21 of
  199 large ones (all repetition-code outputs, up to 64 rounds); the rest are beyond it in
  1 to 5 min. It finds no output unequal, and catches every deliberately broken copy.
  Exact random-input simulation (`random_sim_check.py`) then decides 200 of the 438 outputs
  QCEC left open (all 147 up to 9 qubits and 2 at 12 qubits for every input, 51 at 11 to
  16 qubits on the input they run on), none unequal, every broken copy caught; with QCEC, every
  distinct benchmark output is decided. The 238 left, of 16 qubits and more, rest on their
  certificates.
* **Bigger circuits.** On 35 circuits of up to 156 qubits and 3,356 instructions, every
  one of the 350 rule-pass outputs is proved equal to its input by record replay (under
  1 s each). The graph matcher doubles the window matcher's error-weight reduction
  (−16.9% against −8.3%) and is faster on large circuits (3 s against 10 s at
  3,356 instructions). Lower serial cost is not always a shorter schedule: on
  teleportation chains and dynamic GHZ some graph-matcher outputs are longer on the
  device (the report's evaluation keeps the shorter of the two per circuit).
* **Gain over whole populations.** Over every circuit of up to 4 operations on 4 qubits
  (15,018,570 circuits, exact), the graph matcher lowers the error weight by 7.7% on
  average and reaches or beats the cheapest equivalent of at most 4 operations on
  99.99% of them (1 to 3 qubits: 25.2%, 14.9%, 10.3%); scheduled duration drops by
  22.7%, 13.9%, 10.0% and 7.8% at 1 to 4 qubits with the duration-first table. On 9,000 random dynamic
  Clifford+T circuits of 2 to 156 qubits it lowers the error weight of Qiskit O3's
  output by 16% to 18% at every size (17.2 ± 0.3% at 156 qubits, 95% interval), while
  the published window matcher falls from 12% to 5%; modeled Kingston duration drops
  18% to 24% (up to 64 qubits). All 36,000 outputs are proved equal to their inputs.
* **Rules with five operations (time only).** Every circuit of up to 5 operations on 4
  qubits (931,151,403) is grouped into classes; 506,879 minimal 5-operation rules that
  shorten the Kingston duration are added to the complete table, every one proved
  exactly (458,508 at 3 qubits, the same ones as the 4-qubit rules on 3 qubits). Over
  every circuit of up to 5 operations, the graph matcher's duration cut goes from
  28.3%, 18.0%, 13.1%, 10.3% to 28.8%, 18.2%, 13.2%, 10.3% at 1 to 4 qubits, and it
  reaches the best equivalent of at most 5 operations on 99.6% to 99.9% of circuits
  (97.7% to 99.7% before). On 14,000 random circuits from 2 to 156 qubits mapped to
  Kingston, the duration drops 18.4% to 25.7% at every size, 0.5 to 1.3 points more than
  with 4-operation rules (95% intervals above zero); the published table makes circuits
  from 128 qubits up 2% to 3% slower. On the 100 benchmarks the gain is small: 20
  shorter, 68 the same, 12 longer, 1.1% less total duration. Running all 19.5 million
  circuits of up to 4 operations one by one reproduces the orbit-weighted census
  exactly.

* **Search mode (time only).** A new opt-in matcher (`matcher="search"`) searches
  instead of choosing greedily: windows slide over the circuit, each window's part is
  rewritten with the exact database's fastest equal circuits, and a beam keeps the 4
  best circuits by the modeled Kingston *schedule* (the greedy matcher lowers the serial
  sum, which can lengthen the schedule). Every output is proved like the greedy ones. On
  the 100 benchmarks the Kingston duration drops 20.1% on average (greedy with the same
  table: 15.1%), and no benchmark ends longer than Qiskit O3 (greedy: 5), at 4.1 times
  greedy's run time (0.20 s against 0.05 s). On 1,400 random circuits from 2 to 156
  qubits: 25.6% against 22.5% (+3.0 ± 0.5 points, above zero at every size up to 128
  qubits), at 3.0 times the run time. Without the beam it keeps most of the gain (25.4%)
  and runs about as fast as greedy: the gain comes mainly from optimizing the schedule.
  The search gives the same output on every run and on both machines tried (Windows and
  Linux): candidate sets are enumerated in circuit order, not in Python's set order.
* **Alternative equal pieces in the search.** The exact partition of all 15 million
  circuits of up to 4 operations on 4 qubits gives, for 248,421 pieces, members of their
  class besides the fastest one the table holds: members that finish some wires earlier
  or the whole piece sooner (317,795 alternatives; `alternatives.py`). The search may take
  one when it shortens the local schedule; typically a measurement moves past a CX, or a CX
  after a measurement becomes a conditional X, so the 2.3 µs measurement overlaps other
  work. With them the benchmarks drop 25.3% (median 27.8%; 1 longer than O3) at 0.29 s
  per circuit, and the random circuits 40.7% (+15.1 ± 0.7 points over the search, above
  zero at every size, growing with width to 56.0% at 156 qubits), at 11 times greedy's
  run time (37 s per circuit at 156 qubits). Every output is proved like the others; the
  replay now also re-proves a rewritten set whose order in the circuit differs from the
  search's, and drops the pass if its rule does not hold there (4 passes on the 1,400
  circuits; before this check such a record stopped the run at the certificate check).
* **The search on every circuit of up to 4 operations.** Over all 19.5 million circuits
  of 1 to 4 operations on 1 to 4 qubits (one per relabeling orbit, 991,245, weighted by
  orbit size), under the device's scheduling rules: at 4 qubits greedy 7.0%, the search
  8.1%, with alternatives 11.5% (1 qubit: 26.8%, 27.0%, 29.7%). Greedy makes up to 5% of
  circuits longer; the search none. Under the older census model (a conditional holds its
  bit) greedy reproduces the published 7.81% exactly and the search is not better (7.0%,
  with alternatives 4.3%): the alternatives' gain relies on the device's rules for
  conditional gates and bits. Every output is class-checked or proved (11 min, 4 workers).
* **Standard suites (MQT Bench, QASMBench).** On 180 circuits of 28 MQT Bench families and
  QASMBench (2 to 151 qubits, up to 3,000 instructions after O3; baseline O3 plus Qiskit's
  4 dynamic-circuit passes), the gains are small and uneven: greedy 2.5% on average,
  search 2.1%, median 0% for both (rotation-heavy circuits such as QFT and QAOA leave little
  to rewrite). Real gains on adders (CDKM 7 to 15%), Deutsch-Jozsa, and fully entangled VQE
  (48 to 87%). The alternative pieces help dynamic circuits (13.8%, dynamic GHZ up to 80%)
  but make 53 of the 180 longer on Kingston: they turn CX chains, which the heavy-hex
  lattice hosts directly, into fan-outs that routing has to repair (GHZ at 32 qubits:
  31 two-qubit gates on the device become 171). The search's model has no routing.
  Allowing only the input's qubit pairs (`keep_couplings`) is not enough (-0.2%, 33
  longer). Mapping O3's circuit, greedy's and the search-with-alternatives' outputs and
  keeping the fastest is: 7.3% ± 2.4% shorter than O3 plus the 4 passes, none longer,
  5.5% shorter than O3 given the same 9 mapping tries, for 9 s more compile time per
  circuit. Section 12 of the experiments README.
* **Search after routing (Kingston time only).** On the 180 standard-suite circuits,
  Kingston's heavy-hex lattice costs 43% of all device time against an all-to-all device
  with the same gate times (49% on unitary circuits), and the search's model had no
  routing. A new pass (`superopt/physical_search.py`) runs the search inside Qiskit's O3
  right after routing, on physical qubits: SWAPs written as 3 CX, CX only on Kingston's
  couplers, each coupler's own CZ time, |0> used only on routing ancillas (never on the
  program's qubits), every output proved as before. With the baseline's 3 mapping seeds
  (same layout and routing), it shortens the circuits by 7.0% ± 1.2% on average, 126 of
  180 shorter, for 4.2 s more compile time per circuit; keeping per seed the shorter of
  with and without, none is longer. It gains 9.1% on the 111 unitary circuits where
  routing added SWAPs (removing 20% of the time the lattice adds to them), nothing on the
  47 that need none, and 11.2% on dynamic circuits. It gains where the logical pipelines
  found little: QFT up to 16.5%, phase estimation up to 5.2%, the Draper and VBE adders up
  to 7.6% and 11.0%, swap tests 12% to 21% (all 0% when keeping the fastest logical
  pipeline), kNN 11% to 28%. At equal mapping tries (12 seeds each) it is 7.1% ± 1.3%
  shorter than O3. Kept together with greedy's and the logical search's outputs, the
  circuits are 12.1% ± 2.5% shorter (none longer; 21.7% on average at 65 to 156 qubits),
  against 7.2% without the pass. The ablation separates a Qiskit artifact (expanding
  SWAPs before translation, with no search, gives 1.4%). Run on the Linux cloud machine,
  whose Qiskit mapping differs from the laptop's on 100 of the 180 circuits, so it is
  compared only with its own baseline. Section 13 of the experiments README.
* **Joint search over versions and mappings (Kingston time only).** Qiskit keeps the mapping
  with the fewest SWAPs; `superopt/mapping_search.py` ranks many of Qiskit's mappings of
  several proved versions of the circuit by device time, finishes the best with the search
  after routing, and keeps the fastest. On the 180 standard-suite circuits with 6 seeds
  each it cuts time by 18.1% ± 2.8% against O3, 12.4% ± 2.9% on the 120 circuits not used to
  design it (22.6% on the 62 of those that need SWAPs), against 6.3% for the search
  after routing alone. No run is longer than O3 with the same seed. Against O3 given the
  same compile time it is 11.8% shorter on average and longer on 5 circuits. It costs 39 s of
  compile time per circuit on average, against 0.8 s for O3. Section 14 of the experiments README.
* **Against other compilers (Kingston time only).** On the 120 circuits not used for the design
  (Section 16): quspect beats the joint search on the 105 ordinary circuits, 15.6% against 12.4%
  shorter than O3 (17.3% against 12.6% at the same compile time), mostly on adders and
  multipliers. The joint search beats MIRAGE (12.0% against 5.7% longer than O3, 101 circuits).
  qlin's search runs on 9 of the 15 dynamic circuits; the joint search wins 6 and loses 3.
* **Gates in place of feed-forward (Kingston time only).** An option of the joint search
  (`superopt/feedforward.py`, `gates=4`, off by default) also tries versions of a dynamic circuit whose
  feed-forward is replaced, fully or in part, by quantum gates (deferred measurement). On the 15 held-out dynamic
  circuits the mean cut against O3 goes from 12.6% to 51.9%, and it is ahead of qlin on all 9 circuits
  qlin's search handles. O3 on the replaced circuits alone gets most of it, and it costs CZ gates and, on
  IQPE, qubits. Section 16.1 of the experiments README.
* **Rule lengths and a slower feed-forward (Kingston time only).** With rules of up to 2, 3, 4 and 5 operations
  the joint search cuts 11.6%, 16.1%, 17.3% and 18.3% on the 180 suite circuits (7.0% with no rules, 11.7%
  without alternative pieces). With a feed-forward of 3.45 µs in place of 0.6 µs its cut on the 22 dynamic circuits
  goes from 19.0% to 16.7%, and with gates in place of feed-forward from 50.2% to 56.5%. Section 16.2 of the
  experiments README.
* **The best version against O3 and the other compilers (Kingston time only).** The router by device time with the any-angle
  rules, 10 seeds (MIRAGE 6): 33.5% shorter than O3 on the 180 suite circuits, 26.0% on the 120 not used for the design.
  On the circuits each tool handles: quspect 15.5% against our 24.0% (105 circuits; even on adders and multipliers), MIRAGE 5.9%
  longer than O3 against our 23.1% shorter (103), qlin 14.6% against 30.2% (9). Section 16.6 of the experiments README.
* **A blind test on 97 circuits never used before (Kingston time only).** The same version, unchanged, 10 seeds: 27.7% shorter than O3.
  quspect is slightly ahead on the 72 ordinary circuits (32.8% against our 30.1%; we win 20, tie 4, lose 48), because of RevLib's small reversible
  circuits, where it wins all 25; on the other 47 the two are close. qlin 10.8% against our 20.8% on its 25 dynamic circuits. So being ahead of
  quspect depends on the circuits. Section 16.7 of the experiments README; Section 16.8 says on which ones.
* **Dynamic against normal versions (Kingston time only).** Seven known tasks (GHZ, QFT, phase
  estimation, Bernstein-Vazirani, fan-out, parity rotation, n-controlled X) in several normal and
  dynamic constructions. The best normal version is faster in all 28 cases, with O3, with O3 at equal
  compile time and with the joint search: one round of measurement and feed-forward costs
  2.88 µs, more than the gates it replaces. Section 15 of the experiments README.

## How to review

1. Read `experiments/v2/README.md` (methods, numbers, limitations).
2. New modules, each with a module docstring that states what it proves:
   `zeta8.py`, `space.py` (exact Z[ω] channels), `classes.py` (exact partition),
   `complete.py` (complete tables), `graph_rewrite.py` (matcher), `modular.py`
   (fingerprints mod p), `kraus.py` (exact certificates), `certify.py` (record checker),
   `modcheck.py` (whole-circuit check), `deferred.py` (deferred-measurement lowering for
   MQT QCEC), `search_rewrite.py` (search mode, with optional alternative pieces),
   `physical_search.py` (the search after routing, on the device's couplers),
   `mapping_search.py` (the joint search over versions and mappings).
3. Changed modules: `circuit.py`, `semantics.py`, `verifier.py`, `enumerate.py`,
   `rules.py`, `ecc_dual.py`, `qiskit_io.py`, `rewrite_pass.py`, `reverify.py`. With
   the default arguments they behave as before (same 38-op alphabet in the same order,
   same rules, same window matcher).
4. Tests: `python -m pytest -q` runs 1,052 tests (270 existing, 782 new); about 6 minutes
   with `-n 4` (pytest-xdist) on a 4-core machine.
   **One existing assertion changed**, in `tests/test_circuit.py`:
   `assert not is_valid_op(("t", 0))` became `assert not is_valid_op(("rz", 0))`,
   because T is now a valid op; the test still checks that an op outside the gate set
   is rejected.

## Design decisions worth a second opinion

* T is charged like S in the error-weight model (as the repository charges S) and as a
  0 ps virtual rz in the Kingston duration model; a third, fault-tolerant objective
  (T-count first, then weight) has its own table.
* Exact arithmetic everywhere a result is claimed: fingerprints and digests only
  propose groupings; equality is decided by exact comparison (space.py) or exact
  certificates (kraus.py).
* The window matcher stays the default (`DynamicRulesPass(..., matcher="window")`), so
  the published behaviour is unchanged; the graph matcher is opt-in
  (`matcher="graph"`). Its known limit: it only matches connected left sides, so 18 of
  10,167 left sides (disconnected ones whose optimum couples the pieces) are not
  finished by it.
* The search mode is opt-in too (`matcher="search"`, duration tables only). Its
  objective is the modeled schedule of the logical circuit; routing is not modeled, so
  on the device it is longer than greedy on 15 of the 100 benchmarks, 12 of them by
  mapping effects (Section 11 of the experiments README). The alternative pieces cover
  pieces of up to 4 operations on 4 qubits, and without a routing model they lengthen
  chain-structured unitary circuits on the device unless the fastest mapped candidate is
  kept (Section 12).
* The 58 published rules that do not lower the exact integer weight are left in the
  published database (they come from rounding the float weights); they are not in any
  ECC table and the graph matcher never applies them.
* MQT QCEC proves the outputs of up to about 6 data qubits; wider outputs are not
  decided by it in 5 min (the selector construction makes it check the whole channel).
* Feynman path sums were planned as a second opinion where QCEC does not decide, and were
  left out: Feynman checks whether two circuits are the same unitary, while these circuits
  measure, reset and discard qubits, so the question is channel equality and correct
  outputs fail the unitary test (QCEC's unitary check says "not equivalent" on 267 of the
  314 benchmark outputs, all equal channels). Exact random-input simulation takes that role.

## Reproducing

All commands from the repository root; times on the laptop used (24 threads, 16 GB).

```bash
python experiments/v2/complete_coverage.py --gates clifford                 # 3 min
python experiments/v2/complete_coverage.py --gates clifford+t               # 6 min
python experiments/v2/complete_coverage.py --gates clifford+t --n-qubits 4  # 7 min
python experiments/v2/independent_check.py --gates clifford+t               # seconds (needs the coverage run)
python experiments/v2/census_full.py --gates clifford+t                     # 7 min
python experiments/v2/audit_published.py                                    # 22 min
python experiments/v2/matcher_reach.py
python experiments/v2/rerun_100.py --workers 3 && python experiments/v2/analyze_rerun.py   # 2 min
python experiments/v2/verify_outputs.py --workers 3                         # 2 min
python experiments/v2/qcec_check.py --part benchmarks --timeout 60          # 21 min, then --timeout 300 (67 min)
python experiments/v2/qcec_check.py --part random --per-size 5 --timeout 60  # 36 min
python experiments/v2/qcec_check.py --part large --timeout 60               # 40 min
python experiments/v2/random_sim_check.py --workers 5                        # 40 min
mqtbench_env/Scripts/python experiments/v2/suites_generate.py [--qasmbench]  # 10 min, mqt.bench 2.4.0
python experiments/v2/standard_suites.py --workers 4 --max-ops 3000         # 35 min
python experiments/v2/search_mode.py --part couplings --per-size 20 --workers 4  # 9 min
python experiments/v2/census_search.py --qubits 1 2 3 4 --workers 4           # 11 min
python experiments/v2/physical_search.py --part timeloss --workers 3        # 5 min (Linux cloud, 4 cores)
python experiments/v2/physical_search.py --part evaluate --workers 3        # 57 min
python experiments/v2/physical_search.py --part ablation --workers 3        # 41 min
python experiments/v2/physical_search.py --part mechanism --workers 3       # 5 min
python experiments/v2/physical_search.py --part tries --workers 3           # 25 min
python experiments/v2/physical_search.py --part summary
python experiments/v2/mapping_search.py --part seeds --seeds 6 --workers 5  # about 3.5 h (laptop)
python experiments/v2/mapping_search.py --part verify --workers 4           # 7 min (Linux cloud, 4 cores)
python experiments/v2/mapping_search.py --part summary
python experiments/v2/search_mode.py --part tune --workers 12                # 1 min
python experiments/v2/alternatives.py                                       # 20 min
python experiments/v2/search_mode.py --part tune_alt --workers 12            # 10 min
python experiments/v2/search_mode.py --part benchmarks --workers 12          # 1 min
python experiments/v2/search_mode.py --part random --per-size 100 --workers 12   # 40 min
python experiments/v2/large_circuits.py --device --workers 3
python experiments/v2/scaling.py --part universe
python experiments/v2/scaling.py --part rules4
python experiments/v2/population.py --part exhaustive                         # 10 min
python experiments/v2/population.py --part random                             # 19 min
python experiments/v2/population.py --part uniform                            # 2 min
python experiments/v2/population.py --part time --workers 12                # 2.2 h
python experiments/v2/five_ops.py --qubits 3 4 --workers 12                 # 22 min, about 10 GB
python experiments/v2/five_ops.py --part benchmarks --workers 10            # 1 min
python experiments/v2/five_ops.py --part census --qubits 1 2 3 4 --workers 12   # 1 h
python experiments/v2/five_ops.py --part direct --qubits 1 2 3 4 --workers 12   # 13 min
python experiments/v2/figures.py
```
