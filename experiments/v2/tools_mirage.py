"""MIRAGE's routing for the test in compare_tools.py.

MIRAGE (arXiv 2308.03874, github.com/Pitt-JonesLab/mirror-gates at 9ee8b1a) needs its authors' fork of
Qiskit 0.24 (github.com/evmckinney9/qiskit-evmckinney9, branch sqisw-gate) and lrslib, so it runs on
Linux in an environment of its own (Python 3.11, numpy 1.23.5, scipy 1.10.1, qutip 4.7.3,
monodromy b0ce1f2, transpile_benchy ff71d21):

  python experiments/v2/tools_mirage.py --write DIR                         # this repo's environment
  python tools_mirage.py --route DIR/KEY.qasm --seed 0 --edges DIR/edges.json --out OUT/KEY.0    # MIRAGE's

--write saves the 105 circuits (O3's Clifford+T circuit, no final measurements) and Kingston's
couplers. --route runs the authors' Mirage(cx_basis=True) with its default numbers of trials and saves
the two-qubit blocks and SWAPs on the device, the start and end positions and the time.

The published code counts cost only, and the circuits it returns do not compute the input. Three
corrections, none of which changes a routing decision or a cost:
  - a mirrored gate was placed with its two qubits exchanged (_get_node_cns);
  - SWAPs at the start of the routed circuit were deleted without changing the start positions
    (they are saved as "leading", and compare_tools.mirage corrects the positions);
  - gates on qubits without any two-qubit gate were dropped (saved as "alone" and put back).
_successors, _obtain_extended_set, _compute_cost and _find_and_insert_best_swap give the same
results as the authors' with less Python work (same circuits on 4 circuits compared, 1.1-2.3x faster).
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")


def install():
    """The corrections and the faster versions, put into the authors' router."""
    import mirror_gates.mirage as M
    from mirror_gates.qiskit import sabre_swap as S
    from qiskit.circuit.library import SwapGate
    from qiskit.dagcircuit import DAGOpNode
    orig_init, orig_front, orig_ext = M.Mirage._initialize_variables, M.Mirage._process_front_layer, M.Mirage._obtain_extended_set
    orig_cns, orig_run = M._get_node_cns, M.Mirage.run

    def _initialize_variables(self, dag):
        self._succ, self._ext = {}, None
        orig_init(self, dag)
        self._dist = self.dist_matrix.tolist()
        mapped, self._leading = self._mapped_dag, []
        remove, where = mapped.remove_op_node, {q: i for i, q in enumerate(mapped.qubits)}

        def recorded(node):
            self._leading.append([where[q] for q in node.qargs])
            remove(node)
        mapped.remove_op_node = recorded

    def _successors(self, node, dag):
        s = self._succ.get(node)
        if s is None:
            s = self._succ[node] = tuple(v for _, v, _ in dag.edges(node) if isinstance(v, DAGOpNode))
        return s

    def _process_front_layer(self, dag):
        r = orig_front(self, dag)
        if r:
            self._ext = None
        return r

    def _obtain_extended_set(self, dag, front_layer):
        if self._ext is None:
            self._ext = orig_ext(self, dag, front_layer)
        return self._ext

    def _cost(self, layer, v2p):
        c, d = 0, self._dist
        for n in layer:
            a, b = n.qargs
            c += d[v2p[a]][v2p[b]]
        return c

    def _compute_cost(self, layer, layout):
        return _cost(self, layer, layout._v2p)

    def _find_and_insert_best_swap(self, dag):
        ext, layout = self._obtain_extended_set(dag, self._front_layer), self._current_layout
        v2p, front, scores = layout._v2p, self._front_layer, {}
        for swap in self._obtain_swaps(front, layout):
            a, b = swap
            pa, pb = v2p[a], v2p[b]
            v2p[a], v2p[b] = pb, pa
            first = _cost(self, front, v2p) / len(front)
            second = _cost(self, ext, v2p) / len(ext) if ext else 0
            scores[swap] = max(self.qubits_decay[a], self.qubits_decay[b]) * (first + S.EXTENDED_SET_WEIGHT * second)
            v2p[a], v2p[b] = pa, pb
        low = min(scores.values())
        best = [k for k, v in scores.items() if v == low]
        best.sort(key=lambda x: (self._bit_indices[x[0]], self._bit_indices[x[1]]))
        best = self.rng.choice(best)
        node = self._apply_gate(self._mapped_dag, DAGOpNode(op=SwapGate(), qargs=best), layout, self._canonical_register)
        if self.use_fast_settings:
            node.op._monodromy_coord = [0.25, 0.25, 0.25, -0.75]
        layout.swap(*best)
        self._ops_since_progress.append(node)
        self._num_search_steps += 1
        if self._num_search_steps % M.DECAY_RESET_INTERVAL == 0:
            self._reset_qubits_decay()
        else:
            self.qubits_decay[best[0]] += M.DECAY_RATE
            self.qubits_decay[best[1]] += M.DECAY_RATE
        self._required_swaps += 1

    def _get_node_cns(node, use_fast_settings=True):
        """The authors place U then SWAP after already exchanging the two qubits, so U acts with its
        qubits exchanged. Cost and routing are unaffected, the circuit is not. Order corrected here."""
        prime = orig_cns(node, use_fast_settings)
        prime.qargs = tuple(node.qargs[::-1])
        return prime

    class Subs(float):
        """accepted_subs with the deleted leading SWAPs: ParallelMirage passes this value on."""

    def run(self, dag):
        """The authors' run deletes SWAPs at the start of the routed circuit without saying so in the
        layout. They are recorded here (in order, physical pairs), so the start layout can be corrected."""
        out = orig_run(self, dag)
        out.__dict__.pop("remove_op_node", None)
        subs = self.property_set["accepted_subs"] = Subs(self.property_set["accepted_subs"])
        subs.leading = self._leading
        return out

    M._get_node_cns = _get_node_cns
    for f in (_initialize_variables, _successors, _process_front_layer, _obtain_extended_set, _compute_cost, _find_and_insert_best_swap, run):
        setattr(M.Mirage, f.__name__, f)


def route(src, out, seed, edges):
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.transpiler import CouplingMap
    import mirror_gates.pass_managers as pm
    install()
    qc = QuantumCircuit.from_qasm_file(src)
    with open(edges) as fh:
        m = pm.Mirage(CouplingMap([list(e) for e in json.load(fh)]), cx_basis=True, parallel=False)
    m.seed = seed
    paired = {qc.find_bit(q).index for i in qc.data if len(i.qubits) == 2 for q in i.qubits}
    alone = [[qc.find_bit(i.qubits[0]).index, i.operation.name, [float(p) for p in i.operation.params]]
             for i in qc.data if len(i.qubits) == 1 and qc.find_bit(i.qubits[0]).index not in paired]
    t = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        c = m.build_pre_stage().run(qc)
        main = m.build_main_stage()
        c = main.run(c)
    seconds = time.time() - t
    ps = main.property_set
    index, layout, final = ps["original_qubit_indices"], ps["layout"], ps["final_layout"]
    if layout is None:
        raise SystemExit("no layout")
    if index:                                       # routed: the circuit is on the device already
        start = {index[v]: p for v, p in layout.get_virtual_bits().items() if v in index}
    else:                                           # VF2Layout found a layout without SWAPs; not applied yet
        start = {c.find_bit(v).index: p for v, p in layout.get_virtual_bits().items() if v in c.qubits}
    res = {"seconds": seconds, "layout": [start[i] for i in range(qc.num_qubits)], "alone": alone, "embedded": bool(index),
           "final": None if final is None else {c.find_bit(q).index: p for q, p in final.get_virtual_bits().items()},
           "leading": getattr(ps["accepted_subs"], "leading", []), "score": ps["best_score"], "subs": ps["accepted_subs"]}
    res["gates"] = [[i.operation.name, [c.find_bit(q).index for q in i.qubits],
                     None if i.operation.name == "swap" else [[[z.real, z.imag] for z in row] for row in np.asarray(i.operation.to_matrix(), complex).tolist()]]
                    for i in c.data]
    with open(out + ".json", "w") as fh:
        json.dump(res, fh)


def write(out):
    ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
    import compare_tools as C
    import hardware as hw
    import physical_search as P
    from qiskit import qasm2
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "edges.json"), "w") as fh:
        json.dump(sorted(list(e) for e in hw.TARGET["cz"]), fh)
    for key, path in C.held_out():
        pre = P.o3_circuit(key, path)
        if not C.is_dynamic(pre):
            with open(os.path.join(out, key + ".qasm"), "w") as fh:
                fh.write(qasm2.dumps(C.split_measures(pre)[0]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write")
    ap.add_argument("--route")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--edges")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.write:
        write(args.write)
    else:
        route(args.route, args.out, args.seed, args.edges)
