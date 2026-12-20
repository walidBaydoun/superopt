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
  methods.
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
  the 100 benchmarks the Kingston duration drops 20.0% on average (greedy with the same
  table: 15.1%), and no benchmark ends longer than Qiskit O3 (greedy: 5), at 2.6 times
  greedy's run time (0.54 s against 0.21 s). On 1,400 random circuits from 2 to 156
  qubits: 25.8% against 22.5% (+3.3 ± 0.5 points, above zero at every size up to 128
  qubits), at 1.9 times the run time. Without the beam it keeps most of the gain (25.5%)
  and runs faster than greedy: the gain comes mainly from optimizing the schedule.

## How to review

1. Read `experiments/v2/README.md` (methods, numbers, limitations).
2. New modules, each with a module docstring that states what it proves:
   `zeta8.py`, `space.py` (exact Z[ω] channels), `classes.py` (exact partition),
   `complete.py` (complete tables), `graph_rewrite.py` (matcher), `modular.py`
   (fingerprints mod p), `kraus.py` (exact certificates), `certify.py` (record checker),
   `modcheck.py` (whole-circuit check), `deferred.py` (deferred-measurement lowering for
   MQT QCEC), `search_rewrite.py` (search mode).
3. Changed modules: `circuit.py`, `semantics.py`, `verifier.py`, `enumerate.py`,
   `rules.py`, `ecc_dual.py`, `qiskit_io.py`, `rewrite_pass.py`, `reverify.py`. With
   the default arguments they behave as before (same 38-op alphabet in the same order,
   same rules, same window matcher).
4. Tests: `python -m pytest -q` runs 640 tests (270 existing, 370 new) in about 10 minutes.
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
  on the device it is longer than greedy on 11 of the 100 benchmarks, 9 of them by
  mapping effects (Section 11 of the experiments README).
* The 58 published rules that do not lower the exact integer weight are left in the
  published database (they come from rounding the float weights); they are not in any
  ECC table and the graph matcher never applies them.
* MQT QCEC proves the outputs of up to about 6 data qubits; wider outputs are not
  decided by it in 5 min (the selector construction makes it check the whole channel).
* Feynman path sums were planned as a second opinion where QCEC does not decide. They
  were not used: the path-sum checker handles unitary circuits only (these all have
  measurement, reset and feed-forward) and needs a Haskell toolchain this machine does
  not have. The modular random-probe check takes that role.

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
python experiments/v2/search_mode.py --part tune --workers 12                # 4 min
python experiments/v2/search_mode.py --part benchmarks --workers 12          # 1 min
python experiments/v2/search_mode.py --part random --per-size 100 --workers 12   # 32 min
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
