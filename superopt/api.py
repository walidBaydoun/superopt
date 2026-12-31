"""The two functions of the installed package.

    from superopt import optimize
    result = optimize(circuit)          # a QuantumCircuit; compiled for IBM Kingston
    result.circuit                      # ready to run on the device
    print(result)                       # 2.55 us instead of 5.76 us with Qiskit level 3 (56% shorter)

    from superopt import pass_manager
    pass_manager(backend).run(circuits)          # where a program uses Qiskit's generate_preset_pass_manager

Both run version 2.1 with the settings of README Section 16.25 (experiments/v2): search_times with the step on the slowest path, and for a circuit with
a conditional also with gates in place of feed-forward, timed by the model of IBM's schedule.
"""
import functools
import os
import threading
import warnings
from dataclasses import dataclass, field

from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import PassManager

from . import native
from .device_time import extra_passes
from .feedforward_time import fastest
from .packed_table import PackedTable
from .search_rewrite import Alternatives
from .simulate import NotSimulated, compare
from .time_search import search_times

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
GATES = 4                        # how many forms with gates in place of feed-forward are compiled in full
TOLERANCE = 1e-4                 # Qiskit rounds off rotations of about 1e-4 and less (README Section 16.9)
_LOADING = threading.Lock()


@functools.lru_cache(maxsize=1)
def _load():
    return PackedTable.from_file(os.path.join(DATA, "rules.npz"), 4), Alternatives(os.path.join(DATA, "alternatives.npz"))


def load():
    """(rule table, alternatives), read once per process. optimize calls it; a server can call it at its start, so that the first request does not wait."""
    with _LOADING:
        return _load()


@dataclass(frozen=True)
class Result:
    """What optimize returns. Times are in seconds, from a model of the device's schedule: they are estimates, not measurements on a chip."""
    program: QuantumCircuit = field(repr=False)
    circuit: QuantumCircuit = field(repr=False)              # the compiled circuit, on the device's qubits and gates
    time: float
    qiskit_circuit: QuantumCircuit = field(repr=False)       # Qiskit level 3 with the same seed, and its four extra passes for dynamic circuits
    qiskit_time: float
    report: dict = field(repr=False)                         # of time_search.search_times: all candidates, compile time by step

    @property
    def saving(self):
        """The part of Qiskit's run time that is saved, 0 to 1."""
        return 1 - self.time / self.qiskit_time if self.qiskit_time else 0.0

    @property
    def two_qubit_gates(self):
        """(ours, Qiskit's). Fewer is better for the errors, and a shorter circuit can have more of them."""
        return tuple(_two_qubit_gates(c) for c in (self.circuit, self.qiskit_circuit))

    def distance(self, limit=2**18):
        """How far the answers of the compiled circuit are from the program's, by exact simulation: the largest total variation distance from two start
        states (simulate.compare). None if it needs more than `limit` amplitudes (2^18: about 18 qubits, some seconds)
        or has an instruction that the simulator does not know."""
        try:
            return compare(self.program, self.circuit, limit=limit)
        except NotSimulated:
            return None

    def check(self, limit=2**18):
        """True if the simulation gives the program's answers (up to TOLERANCE), False if not, None if it was not possible."""
        far = self.distance(limit)
        return None if far is None else far <= TOLERANCE

    def __str__(self):
        return f"{self.time * 1e6:.2f} us instead of {self.qiskit_time * 1e6:.2f} us with Qiskit level 3 ({100 * self.saving:.0f}% shorter)"


def _two_qubit_gates(circuit):
    n = 0
    for inst in circuit.data:
        blocks = [b for b in getattr(inst.operation, "blocks", ()) if b is not None]
        n += sum(map(_two_qubit_gates, blocks)) if blocks else len(inst.qubits) == 2 and inst.operation.name != "barrier"
    return n


def _target(backend, target):
    if backend is not None and target is not None:
        raise ValueError("give a backend or a target, not both")
    if target is None:
        if backend is None:
            from .kingston import TARGET
            return TARGET
        target = backend.target
    missing = [g for g in ("cz", "sx", "rz", "x", "measure") if g not in target.operation_names]
    if missing:
        raise ValueError(f"superopt compiles for devices with the gates cz, sx, x and rz, like IBM's Heron chips; this one has no {', '.join(missing)}")
    if any(p is None or p.duration is None for g in ("cz", "sx", "measure") for p in target[g].values()):
        raise ValueError("superopt needs the duration of every gate, and this target does not have them")
    return target


def optimize(circuit, backend=None, *, target=None, seed=0, effort=1.0, replace_feedforward=True):
    """The circuit compiled to finish as early as possible on the device, as a Result. For a given seed it is never slower than Qiskit's level 3 by the
    model of the device's schedule.

    backend, target: a Qiskit backend or Target with IBM Heron's gates; default IBM Kingston's snapshot of 2026-04-15. The rules, and the model of
        feed-forward, were made for Kingston. On other devices the output is just as correct, but the gain was not measured.
    seed: the same seed gives the same circuit.
    effort: how many routings are tried; less than 1 is faster.
    replace_feedforward: circuits that act on a measured bit may compete in forms with gates in its place. That saves most of their time, but often takes more
        two-qubit gates, which have errors of their own; compare Result.two_qubit_gates.

    The search uses one thread per core; the environment variable SUPEROPT_THREADS limits it."""
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(f"optimize takes one QuantumCircuit, not {type(circuit).__name__}")
    if circuit.parameters:
        raise ValueError("give the circuit's parameters a value first (assign_parameters)")
    target = _target(backend, target)
    if circuit.num_qubits > target.num_qubits:
        raise ValueError(f"the circuit has {circuit.num_qubits} qubits, the device {target.num_qubits}")
    if native.library() is None:
        warnings.warn("superopt's compiled part is missing, so the search is slower and finds less. Install a ready-made wheel, a C++ compiler, or ziglang.",
                      RuntimeWarning, stacklevel=2)
    table, alternatives = load()

    def measure(mapped):
        out, seconds = extra_passes(mapped, target)
        out._layout = mapped._layout                 # these passes keep the qubits but drop the layout
        return out, seconds

    def by_ibm(mapped):
        out, seconds = fastest(mapped, target)
        out._layout = mapped._layout
        return out, seconds

    level_3 = transpile(circuit, target=target, optimization_level=3, seed_transpiler=seed)
    usual, usual_time = measure(level_3)
    dynamic, by_schedule = "if_else" in circuit.count_ops(), True
    if dynamic or "if_else" in usual.count_ops():
        try:
            usual, usual_time = by_ibm(level_3)
            measure = by_ibm
        except KeyError:                             # a conditional inside a conditional: the model of IBM's schedule cannot time it
            by_schedule = False
    out, seconds, report = search_times(circuit, target, seed, table, alternatives, measure=measure, effort=effort, critical=True,
                                        gates=GATES if dynamic and replace_feedforward else 0, feedforward=by_schedule)
    return Result(circuit, out, seconds, usual, usual_time, report)


class SuperoptPassManager(PassManager):
    """A pass manager whose run compiles with optimize. It is a whole compiler, from the program to the device's gates, so it does not take further passes."""

    def __init__(self, **options):
        super().__init__()
        self.options = options

    def run(self, circuits, output_name=None, callback=None, num_processes=None, *, property_set=None):
        """The compiled circuit, or a list of them for a list. callback, num_processes and property_set are there for Qiskit's signature and have no effect."""
        if isinstance(circuits, QuantumCircuit):
            out = optimize(circuits, **self.options).circuit
            out.name = output_name or circuits.name
            return out
        names = output_name if isinstance(output_name, (list, tuple)) else [output_name] * len(circuits)
        return [self.run(c, n) for c, n in zip(circuits, names, strict=True)]


def pass_manager(backend=None, *, target=None, seed=0, effort=1.0, replace_feedforward=True):
    """A Qiskit pass manager that compiles with optimize; the options are the same."""
    return SuperoptPassManager(target=_target(backend, target), seed=seed, effort=effort, replace_feedforward=replace_feedforward)
