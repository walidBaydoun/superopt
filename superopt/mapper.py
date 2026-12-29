"""Our own mapper: SABRE's search in compiled code (native/mapper.cpp), judged by the device's time.

Qiskit's SabreLayout chooses SWAPs by distance alone and keeps the result with the fewest SWAPs, and every
call builds a whole routed circuit. The joint search (mapping_search.py) wants many mappings and one
number for each, the scheduled time. This mapper follows the same method (Li, Ding, Xie, ASPLOS 2019:
swaps chosen by the distance of the front gates and of the next ones, layouts refined by routing back and
forth) with three changes: the time at which a SWAP could start counts in choosing it, the best of several
routings is the one that ends first, and only the mappings kept are built as circuits.

The routed circuit is the input's own instructions, in an order that respects every wire, with SWAPs on
couplers in between. `check` tests that on every mapping that is used, without trusting the compiled code:
undoing the SWAPs one by one must give back the input's instructions, each wire in its order.
"""
import ctypes

from qiskit.circuit import Qubit, QuantumRegister
from qiskit.circuit.library import SwapGate
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler import Layout

from .native import _doubles, _ints, _longs, library
from .qiskit_fixes import instruction_bits
from .search_rewrite import DURATION_PS, T_FF, _VIRTUAL, _body_ps, _gate_ps

PLAIN, FREE, CX, CZ, SWAP, CONDITIONAL, RESET = range(7)             # mapper.cpp's Kind
_KIND = {"cx": CX, "cz": CZ, "swap": SWAP, "reset": RESET}
ROUNDS, FINALS = 2, 4                # refinements of a layout; routings of the refined layout
# weight and number of the gates after the front ones, SABRE's decay, weight of the time (per ps), 1: random
# layouts over the whole device, 0: over a random patch of it. Chosen from six settings by routed_time on 24
# suite circuits (experiments/v2/README.md, Section 16.4).
OPTIONS = (0.5, 20, 0.001, 1e-6, 0)


class MapperError(AssertionError):
    pass


def _describe(dag):
    """The dag's instructions for the library, or None if it has some the mapper does not place: an
    instruction on three or more qubits, or run-time variables."""
    if dag.num_vars or dag.num_stretches:
        return None
    nodes, heads, wires, ps = list(dag.topological_op_nodes()), [], [], []
    qubit = {q: i for i, q in enumerate(dag.qubits)}
    bit = {c: i for i, c in enumerate(dag.clbits)}
    for node in nodes:
        op, name, n = node.op, node.op.name, len(node.qargs)
        blocks = getattr(op, "blocks", None)
        if n > 2 and name != "barrier":
            return None
        if name in _VIRTUAL and name != "barrier":
            kind, time = FREE, 0
        elif blocks:
            kind, time = CONDITIONAL, max((_body_ps(b) for b in blocks if b is not None), default=0)
        else:
            kind, time = _KIND.get(name, PLAIN), DURATION_PS["copy"] if name == "store" else _gate_ps(name, n)
        bits = instruction_bits(op, node.cargs)      # a store does not list its bits
        heads += [kind, n, len(bits), n == 2 and name != "barrier"]
        wires += [qubit[q] for q in node.qargs] + [bit[c] for c in bits]
        ps.append(time)
    return nodes, heads, wires, ps


class Routing:
    """One mapping: its scheduled time (ps, as routed_time gives), number of SWAPs, the physical qubit of
    every virtual one before and after, and the instructions in order (a node's number, or a SWAP's pair)."""

    def __init__(self, dag, nodes, time, swaps, initial, final, steps):
        self.source, self.nodes = dag, nodes
        self.time, self.swaps, self.initial, self.final, self.steps = time, swaps, initial, final, steps

    def check(self, pairs):
        """Raise unless undoing the SWAPs gives the input circuit, with every pair of qubits on a coupler."""
        at, holds = list(self.initial), {p: v for v, p in enumerate(self.initial)}
        n = len(at)
        if sorted(at) != list(range(n)):
            raise MapperError("the layout is not a permutation")
        order = []
        for x in self.steps:
            if isinstance(x, tuple):
                a, b = x
                if (min(x), max(x)) not in pairs:
                    raise MapperError("a SWAP off the couplers")
                holds[a], holds[b] = holds[b], holds[a]
                at[holds[a]], at[holds[b]] = a, b
            else:
                node = self.nodes[x]
                if len(node.qargs) == 2 and node.op.name != "barrier":
                    a, b = (at[self.source.find_bit(q).index] for q in node.qargs)
                    if (min(a, b), max(a, b)) not in pairs:
                        raise MapperError("an instruction on two qubits off the couplers")
                order.append(x)
        if at != list(self.final):
            raise MapperError("the final layout is not the SWAPs'")
        if sorted(order) != list(range(len(self.nodes))):
            raise MapperError("an instruction is missing or repeated")
        last = {}
        for x in order:                              # nodes are numbered in an order the wires allow
            for w in (*self.nodes[x].qargs, *instruction_bits(self.nodes[x].op, self.nodes[x].cargs)):
                if last.get(w, -1) > x:
                    raise MapperError("two instructions on a wire changed places")
                last[w] = x

    def build(self):
        """(routed dag, properties), as Qiskit's SabreLayout leaves them."""
        dag, n = self.source, len(self.initial)
        out = DAGCircuit()
        out.name, out.metadata, out.global_phase = dag.name, dag.metadata, dag.global_phase
        register = QuantumRegister(n, "q")
        out.add_qreg(register)
        out.add_clbits(dag.clbits)
        for creg in dag.cregs.values():
            out.add_creg(creg)
        at, holds = list(self.initial), {p: v for v, p in enumerate(self.initial)}
        index = {q: i for i, q in enumerate(dag.qubits)}
        for x in self.steps:
            if isinstance(x, tuple):
                a, b = x
                holds[a], holds[b] = holds[b], holds[a]
                at[holds[a]], at[holds[b]] = a, b
                out.apply_operation_back(SwapGate(), (register[a], register[b]), check=False)
            else:
                node = self.nodes[x]
                out.apply_operation_back(node.op, [register[at[index[q]]] for q in node.qargs], node.cargs, check=False)
        name = "ancilla"
        while name in dag.qregs:
            name += "0"
        ancillas = QuantumRegister(n - dag.num_qubits(), name)
        virtual = list(dag.qubits) + list(ancillas)
        layout = Layout({p: virtual[v] for v, p in enumerate(self.initial)})
        for r in dag.qregs.values():
            layout.add_register(r)
        if len(ancillas):
            layout.add_register(ancillas)
        return out, {"layout": layout, "original_qubit_indices": {q: i for i, q in enumerate(virtual)},
                     "final_layout": Layout({register[self.initial[v]]: p for v, p in enumerate(self.final)})}


def mappings(dag, n_qubits, pair_ps, seed, tries, keep):
    """The `keep` fastest different mappings of a dag among `tries` layouts, fastest first, or None when the
    library is not available or the dag has something the mapper does not place. pair_ps:
    physical_search.kingston_couplings' cx duration of each pair."""
    lib = library()
    found = lib and _describe(dag)
    if not found or dag.num_qubits() > n_qubits:
        return None
    nodes, heads, wires, ps = found
    sx, pairs = DURATION_PS["h"], sorted(pair_ps)
    handle = lib.mapper_new(n_qubits, _ints([x for p in pairs for x in p]), _longs([pair_ps[p] - 2 * sx for p in pairs]),
                            len(pairs), sx, T_FF)
    try:
        if not lib.mapper_circuit(handle, dag.num_qubits(), dag.num_clbits(), _ints(heads), _ints(wires), _longs(ps), len(ps)):
            return None
        out = []
        for k in range(lib.mapper_search(handle, seed, tries, ROUNDS, FINALS, keep, _doubles(OPTIONS))):
            size = (ctypes.c_int64 * 3)()
            lib.mapper_size(handle, k, size)
            initial, final, steps = (ctypes.c_int * n_qubits)(), (ctypes.c_int * n_qubits)(), (ctypes.c_int * size[2])()
            lib.mapper_result(handle, k, initial, final, steps)
            routing = Routing(dag, nodes, size[0], size[1], list(initial), list(final),
                              [x if x >= 0 else pairs[-1 - x] for x in steps])
            routing.check(pair_ps)
            out.append(routing)
        return out
    finally:
        lib.mapper_free(handle)
