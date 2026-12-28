# Rules that match every kind of conditional (`search_times(..., feedforward=True, conditionals=True, gates=4)`)

Off by default; without the option the compiler is version 2.1. A prototype.

**Why the rules did little on dynamic circuits.** The matcher knew a conditional only as "one bit is 1" with one gate. Conditions on an XOR, a register or an expression, and
blocks with several gates, an else part or a two-qubit gate were opaque.

**What is new.**
* `superopt/conditionals.py` splits such conditionals into forms that the tables' rules match, and replaces feed-forward by gates for all of them.
* `superopt/free_phases.py` searches for rules without counting phases, which take no time. It finds the deferral rule, which was added by hand before, and 35 more (conditions on
  up to 2 bits; rz, rzz, cp). Each is proved for every angle in exact arithmetic, and has the fewest CX of all networks of CX and phases on its own wires.

**Fresh circuits** (`fresh_circuits.py`, committed before any run): 36 circuits, 2 seeds, times by `feedforward_time.py`, a model and not the chip. Mean cut against O3:

| | n | router, no rules | rules 2.1 | full 2.1 | rules, new | full, new | new / 2.1 (95% interval over families) |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 36 | 9.9% | 25.7% | 28.7% | 33.4% | **53.1%** | 0.663 (0.533 to 0.818) |
| random | 12 | 13.7% | 24.5% | 27.4% | 27.3% | 40.7% | 0.816 (0.694 to 0.935) |
| constructions | 24 | 8.1% | 26.2% | 29.4% | 36.5% | 59.3% | 0.598 (0.435 to 0.805) |

The new version tries all that 2.1 tries, so it cannot be longer; 26 of 36 are shorter. The constructions were written by the author of the rules. Compile time 13 s instead of 6 s.

**Development circuits** (seen while it was built, seed 0): 128 circuits, 42.0% to 50.8%, 60 shorter, none longer.

**Checks.** 299 compiled outputs small enough to simulate give the exact answers from |0> (largest distance 2e-14); 101 were too large. Another 222 outputs of random programs with messy
conditionals: no error. 1,430 converted circuits from random start states: no error.

**Limits.**
* More CZ gates: 53 instead of 37 on average on the fresh circuits. By a rough estimate from the stored calibration (`check_esp.py`) the chance of no error rises on 12 of the 36 and falls on 12.
  Nothing has run on the chip.
* The rules are proved, but the conversion of a whole circuit is tested and has no replayed certificate, like the gates option.
* Bits that nothing has written are taken as 0, as on the device.
* The `check_*.py` files are the scripts as they were run and contain paths of the machine they ran on.
