# Rules that match every kind of conditional (`search_times(..., feedforward=True, conditionals=True, gates=4)`)

Off by default; without the option the compiler is version 2.1. A prototype.

**Why the rules did little on dynamic circuits.** The matcher knew a conditional only as "one bit is 1" with one gate. Conditions on an XOR, a register or an expression, and
blocks with several gates, an else part or a two-qubit gate were opaque.

**What is new.**
* `superopt/conditionals.py` splits such conditionals into forms that the tables' rules match, and replaces feed-forward by gates for all of them.
* `superopt/free_phases.py` searches for rules without counting phases, which take no time. It is given that a measured bit equals the value on its
  qubit's wire (deferred measurement) and finds the shortest circuit for each phase: the deferral rule that was written by hand before, and 35 more (12 conditions on
  up to 2 bits times rz, rzz, cp; 9 are different up to negating or swapping bits). Each is proved for every angle in exact arithmetic, and has the fewest CX of all
  networks of CX and phases on its own wires. The search is not where the gain comes from, see the control below.
* `superopt/conversion_proof.py` proves that a converted circuit is the program: the same channel, at any width, from any start state. It shares no code with the
  converters. `search_times` checks the conversion behind its output and does not use one without a proof. This covers 2.1's own gates option too.

**Fresh circuits** (`fresh_circuits.py`, committed before any run): 36 circuits, 2 seeds, times by `feedforward_time.py`, a model and not the chip. Mean cut against O3:

| | n | router, no rules | rules 2.1 | full 2.1 | rules, new | full, new | new / 2.1 (95% interval over families) |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 36 | 9.9% | 25.7% | 28.7% | 33.4% | **53.1%** | 0.663 (0.533 to 0.818) |
| random | 12 | 13.7% | 24.5% | 27.4% | 27.3% | 40.7% | 0.816 (0.694 to 0.935) |
| constructions | 24 | 8.1% | 26.2% | 29.4% | 36.5% | 59.3% | 0.598 (0.435 to 0.805) |

26 of 36 are shorter, none is longer. (At the time it could be: where the time router cannot read a program, the option skipped a fallback that 2.1 uses. Fixed later, see Section 16.23 of experiments/v2.) The constructions were written by the author of the rules. Compile time 13 s instead of 6 s.

**Development circuits** (seen while it was built, seed 0): 128 circuits, 42.0% to 50.8%, 60 shorter, none longer.

**Second check** (done separately, one seed, rows not in the repository). All 36 circuits gave the same times again. On 30 new random circuits, fixed before the run, the cut
is 29.0% for 2.1 and 44.8% for the new version, ratio 0.781 (0.710 to 0.855); 0.790 (0.718 to 0.862) when 2.1 gets two tries, about the same compile time.
Control: textbook circuits in place of the searched ones do equally well (ratio 1.004, 0.992 to 1.017, without the file of alternatives). So the gain comes from splitting and
deferring more kinds of conditionals, not from the search for rules.

**Checks.** 299 compiled outputs small enough to simulate give the exact answers from |0> (largest distance 2e-14); 101 were too large. Another 222 outputs of random programs with messy
conditionals: no error. 1,430 converted circuits from random start states: no error.
The proof was found for all 19,000 conversions of 1,000 random programs, and for the outputs of the 66 circuits above. It refused all 3,920 circuits that were changed on purpose and that a
separate simulator showed to be different.

**Limits.**
* More CZ gates: 53 instead of 37 on average on the fresh circuits. By a rough estimate from the stored calibration (`check_esp.py`) the chance of no error rises on 12 of the 36 and falls on 12.
  Nothing has run on the chip.
* The conversion's proof compares angles as floating-point numbers, to 1e-8. Qiskit's own passes are not proved. A circuit that the router does not know falls back to
  `search_mappings`, whose gates option is not covered. Nobody but its author, an AI, has read the proof's argument.
* 18 of 30 outputs on the new random circuits copy a bit or test several bits, which IBM does not document (2.1: 13). With `accept=` limited to allowed circuits the cut is
  20.2% for 2.1 and 31.6% for the new version (without the file of alternatives).
* Bits that nothing has written are taken as 0, as on the device.
* The `check_*.py` files are the scripts as they were run and contain paths of the machine they ran on.
