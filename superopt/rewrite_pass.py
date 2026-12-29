"""Qiskit transpiler pass that applies the verified rules.

How it works
------------
The circuit is read as a list of instructions. Instructions in our gate set
(h, s, x, cx, measure, reset, a classical copy written as `store(bit, bit)`, and an
if_else on one clbit == 1 whose body is a single x or z) are *matchable*; everything else is an opaque barrier on the
wires it touches. With a Clifford+T rule table, t and tdg are matchable too (they stay
opaque with a Clifford-only table, so the published behavior is unchanged).

From each matchable instruction, a window grows forward: later instructions on
wires disjoint from the window are skipped (they commute with it), and matchable
instructions are added while the window stays within 4 ops, 3 qubits and
2 clbits (max_qubits=4 for a table built on 4 qubits). The window's qubits and clbits are renamed to local labels, put in the
canonical form used by rules.py, and looked up (longest window first). On a hit
the window is replaced by the rule's right side, mapped back to the circuit's
wires, at the position of the window's first instruction. This repeats until no
rule applies; every rewrite lowers the weighted cost, so it always terminates.

Rules with a discarded bit c are applied only when c is dead after the window:
the next instruction touching c overwrites it with a measurement before
anything reads it. A bit that is never touched again is treated as live,
because it is part of the circuit's output.

The bodies of other if_else blocks are rewritten recursively with plain rules
only (all bits treated as live inside a block).

Usage
-----
    from qiskit.transpiler import PassManager
    from superopt.rewrite_pass import DynamicRulesPass
    pm = PassManager([DynamicRulesPass("experiments/rules/rules.json")])
    optimized = pm.run(transpiled_circuit)
"""
import gzip
import json
from functools import lru_cache

from qiskit import QuantumCircuit
from qiskit.circuit import Clbit, IfElseOp
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.basepasses import TransformationPass

from .angles import CONSTANT, PI4, Angles
from .circuit import ANGLE_ARGS
from .enumerate import shared_alphabet
from .qiskit_fixes import bit_index, instruction_bits

MAX_OPS, MAX_QUBITS, MAX_CLBITS = 4, 3, 2
MAX_SCAN = 64   # how far a window may look ahead past unrelated instructions
_GATES = {"h", "s", "x", "cx", "measure", "reset"}
_PHASES = {k: name for name, k in CONSTANT.items()}       # multiples of pi/4 with a gate of their own
T_GATES = {"t", "tdg"}


def table_gates(table):
    """Matchable gate names for a rule table: t and tdg only if the table uses them."""
    if hasattr(table, "gate_names"):                 # packed_table.PackedTable
        return set(table.gate_names)
    uses_t = any(op[0] in T_GATES for (lhs, _), (rhs, _) in table.items() for op in lhs + rhs)
    return _GATES | T_GATES if uses_t else set(_GATES)


def table_qubits(table):
    """Largest number of distinct qubits on a rule's left side (3 for the published tables)."""
    from .circuit import OP_ARGS
    if hasattr(table, "max_lhs_qubits"):             # packed_table.PackedTable
        return max(table.max_lhs_qubits, MAX_QUBITS)
    best = 0
    for (lhs, _) in table:
        qs = {a for op in lhs for kind, a in zip(OP_ARGS[op[0]], op[1:]) if kind == "q"}
        best = max(best, len(qs))
    return max(best, MAX_QUBITS)


def _read_table(path):
    """Parsed JSON rule table at `path`, gzipped if the name ends in .gz."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return json.load(f)


def load_rules(rules, kinds=("pure", "secondary", "trade"), use_discard=True):
    """Lookup table {(canonical lhs, discard): (rhs, weighted_rhs)} keeping the cheapest rhs."""
    if isinstance(rules, str):
        rules = _read_table(rules)
    table = {}
    for r in rules:
        if r["kind"] not in kinds or (r["discard"] is not None and not use_discard):
            continue
        key = (tuple(tuple(op) for op in r["lhs"]), r["discard"])
        rhs = tuple(tuple(op) for op in r["rhs"])
        if key not in table or r["weighted_rhs"] < table[key][1]:
            table[key] = (rhs, r["weighted_rhs"])
    return table


# ---------- circuit <-> items ----------

class _Item:
    """One instruction: either a matchable op with global wire indices, or opaque."""

    __slots__ = ("op", "inst", "qubits", "reads", "writes")

    def __init__(self, op=None, inst=None, qubits=(), reads=(), writes=()):
        self.op, self.inst = op, inst
        self.qubits, self.reads, self.writes = set(qubits), set(reads), set(writes)

    @property
    def clbits(self):
        return self.reads | self.writes


def _condition_bit(op, circuit):
    cond = getattr(op, "condition", None)
    if isinstance(cond, tuple) and len(cond) == 2 and isinstance(cond[0], Clbit) and cond[1] in (1, True):
        return circuit.find_bit(cond[0]).index
    return None


def _is_bit_copy(op, circuit):
    """A `store` whose target and source are both single classical bits."""
    lv, rv = getattr(op.lvalue, "var", None), getattr(op.rvalue, "var", None)
    return isinstance(lv, Clbit) and isinstance(rv, Clbit)


def _to_item(inst, circuit, gates=_GATES, angles=None):
    """The item of a circuit instruction. angles (angles.Angles): rotations by any angle, and any phase
    conditional on a bit, are matchable too."""
    op = inst.operation
    qs = [circuit.find_bit(q).index for q in inst.qubits]
    cs = [bit_index(circuit, c) for c in instruction_bits(op, inst.clbits)]        # more than inst.clbits, which leaves out a store's
    if op.name == "store" and _is_bit_copy(op, circuit):
        src = circuit.find_bit(op.rvalue.var).index
        dst = circuit.find_bit(op.lvalue.var).index
        return _Item(("copy", src, dst), reads=[src], writes=[dst])
    if op.name in gates:
        if op.name == "measure":
            return _Item(("measure", qs[0], cs[0]), qubits=qs, writes=cs)
        return _Item((op.name, *qs), qubits=qs)
    if angles is not None and len(qs) == 1 and not cs:
        new = angles.op(op, qs)
        if new is not None:
            return _item_from_op(new)
    if isinstance(op, IfElseOp):
        c = _condition_bit(op, circuit)
        body, other = op.blocks[0], (op.blocks[1] if len(op.blocks) > 1 else None)
        if c is not None and other is None and len(body.data) == 1:
            b = body.data[0]
            if b.operation.name in ("x", "z") and len(b.qubits) == 1 and not b.clbits:
                q = qs[body.find_bit(b.qubits[0]).index]
                return _Item(("if_" + b.operation.name, c, q), qubits=[q], reads=[c])
            if angles is not None and len(b.qubits) == 1 and not b.clbits:
                new = angles.op(b.operation, [qs[body.find_bit(b.qubits[0]).index]], c)
                if new is None and b.operation.name in ("s", "t"):       # the table has these without a condition only
                    new = ("if_rz", c, qs[0], ((PI4, float(CONSTANT[b.operation.name])),))
                if new is not None:
                    return _item_from_op(new)
        return _Item(inst=inst, qubits=qs, reads=cs)          # opaque control flow: reads its bits
    return _Item(inst=inst, qubits=qs, reads=cs, writes=cs)    # opaque: treat bits as read and written


def _append(circuit, op, angles=None):
    name = op[0]
    if name in ANGLE_ARGS:
        form = op[-1]
        named = _PHASES.get(form[0][1]) if len(form) == 1 and form[0][0] == PI4 else None
        put = (lambda c: getattr(c, named)(op[-2])) if named else (lambda c: c.rz(angles.radians(form), op[-2]))
        if name == "rz":
            put(circuit)
        else:
            with circuit.if_test((circuit.clbits[op[1]], 1)):
                put(circuit)
    elif name == "measure":
        circuit.measure(op[1], op[2])
    elif name in ("if_x", "if_z"):
        with circuit.if_test((circuit.clbits[op[1]], 1)):
            getattr(circuit, name[3:])(op[2])
    elif name == "copy":
        circuit.store(circuit.clbits[op[2]], circuit.clbits[op[1]])
    else:
        getattr(circuit, name)(*op[1:])


# ---------- the rewriting ----------

class Rewriter:
    def __init__(self, table, alpha=None, max_qubits=None):
        self.table = table
        self.gates = table_gates(table)
        self.max_qubits = max_qubits or table_qubits(table)
        if alpha is None:
            # canonical forms are taken in the alphabet the table was built with
            if self.max_qubits > MAX_QUBITS:
                alpha = shared_alphabet(self.max_qubits, "clifford+t" if self.gates & T_GATES else "clifford")
            else:
                alpha = shared_alphabet(gates="clifford+t") if self.gates & T_GATES else shared_alphabet()
        self.alpha = alpha
        self.applied = 0
        self.log = []      # (local lhs, local rhs, local discarded bit or None) per rewrite
        self.records = []  # per rewrite: positions S and D, global rhs, global discarded bit (certify.py)
        self.certificate = None
        self.angles = None # angles.Angles of the current circuit when rotations by any angle take part

    def _windows(self, items, i):
        """Grow a window from item i; returns the list of item indices in it."""
        win = [i]
        qs, cs = set(items[i].qubits), set(items[i].clbits)
        sq, sc = set(), set()        # wires touched by skipped items
        j = i + 1
        while j < len(items) and len(win) < MAX_OPS and j - i <= MAX_SCAN:
            it = items[j]
            wires_overlap = (it.qubits & qs) or (it.clbits & cs)
            if not wires_overlap:
                sq |= it.qubits
                sc |= it.clbits
                j += 1
                continue
            if it.op is None:
                break
            if (it.qubits & sq) or (it.clbits & sc):
                break    # it would have to move past a skipped item on a shared wire
            nq, nc = qs | it.qubits, cs | it.clbits
            if len(nq) > self.max_qubits or len(nc) > MAX_CLBITS:
                break
            win.append(j)
            qs, cs = nq, nc
            j += 1
        return win

    def _bit_dead_after(self, items, last, bit):
        for it in items[last + 1:]:
            if bit in it.reads:
                return False
            if bit in it.writes:
                return it.op is not None and it.op[0] == "measure"
        return False   # never touched again: part of the output, so live

    def _localize(self, ops):
        qmap, cmap = {}, {}
        local = []
        for op in ops:
            name, args = op[0], list(op[1:])
            if name == "measure":
                args = [qmap.setdefault(args[0], len(qmap)), cmap.setdefault(args[1], len(cmap))]
            elif name in ("if_x", "if_z"):
                args = [cmap.setdefault(args[0], len(cmap)), qmap.setdefault(args[1], len(qmap))]
            elif name in ANGLE_ARGS:             # without its angle
                args = [(qmap if kind == "q" else cmap).setdefault(a, len(qmap if kind == "q" else cmap))
                        for kind, a in zip(ANGLE_ARGS[name], args)]
            elif name == "copy":
                args = [cmap.setdefault(a, len(cmap)) for a in args]
            else:
                args = [qmap.setdefault(a, len(qmap)) for a in args]
            local.append((name, *args))
        return local, qmap, cmap

    def _match(self, items, win, allow_discard):
        ops = [items[k].op for k in win]
        local, qmap, cmap = self._localize(ops)
        canon, _, (qp, cp) = self.alpha.canonical(local)
        hit = self.table.get((canon, None))
        dead_local = None
        if hit is None and allow_discard:
            inv_c = {v: k for k, v in cmap.items()}
            for lc, gc in inv_c.items():
                if self._bit_dead_after(items, win[-1], gc):
                    canon_d, d, (qp, cp) = self.alpha.canonical(local, lc)
                    hit = self.table.get((canon_d, d))
                    if hit is not None:
                        dead_local = lc
                        break
        if hit is None:
            return None
        self._last_dead = None if dead_local is None else {v: k for k, v in cmap.items()}[dead_local]
        rhs = hit[0]
        # canonical = relabel(local) with qp/cp; invert, then map local -> global
        qinv = {qp[k]: k for k in range(len(qp))}
        cinv = {cp[k]: k for k in range(len(cp))}
        gq = {v: k for k, v in qmap.items()}
        gc = {v: k for k, v in cmap.items()}
        out, local_rhs = [], []
        for op in rhs:
            name, args = op[0], op[1:]
            kinds = (("q", "c") if name == "measure" else ("c", "q") if name in ("if_x", "if_z")
                     else ("c", "c") if name == "copy" else ("q",) * len(args))
            mapped, loc_args = [], []
            for kind, a in zip(kinds, args):
                loc = qinv[a] if kind == "q" else cinv[a]
                table = gq if kind == "q" else gc
                if loc not in table:
                    return None      # rhs uses a wire the window doesn't have: cannot place it
                mapped.append(table[loc])
                loc_args.append(loc)
            out.append((name, *mapped))
            local_rhs.append((name, *loc_args))
        self._last = (tuple(local), tuple(local_rhs), dead_local)
        return out

    def rewrite_items(self, items, allow_discard=True):
        changed = True
        while changed:
            changed = False
            for i in range(len(items)):
                if items[i].op is None:
                    continue
                win = self._windows(items, i)
                for length in range(len(win), 1, -1):
                    new_ops = self._match(items, win[:length], allow_discard)
                    if new_ops is None:
                        continue
                    sub = win[:length]
                    new_items = [_item_from_op(op) for op in new_ops]
                    drop = set(sub)
                    # skipped items inside the window's span end up after the right side
                    self.records.append({"S": list(sub), "rhs": [list(op) for op in new_ops],
                                         "D": [k for k in range(sub[0], sub[-1]) if k not in drop],
                                         "discard": self._last_dead})
                    keep = [it for k, it in enumerate(items) if k not in drop]
                    pos = sub[0]       # no item before the window's first item is removed
                    items[:] = keep[:pos] + new_items + keep[pos:]
                    self.applied += 1
                    self.log.append(self._last)
                    changed = True
                    break
                if changed:
                    break
        return items

    def rewrite_block(self, block, qubits):
        """Rewrite the body of a conditional; its qubit k is qubit qubits[k] of the circuit around it."""
        return self.rewrite_circuit(block, allow_discard=False)

    def rewrite_circuit(self, circuit, allow_discard=True):
        """Rewrite a QuantumCircuit; self.certificate then holds the record (certify.py)."""
        items = [_to_item(inst, circuit, self.gates, self.angles) for inst in circuit.data]
        # recurse into the bodies of opaque if_else blocks (plain rules only)
        proofs = {}
        for it in items:
            if it.inst is not None and isinstance(it.inst.operation, IfElseOp):
                op = it.inst.operation
                blocks, certs = [], []
                for b in op.blocks:
                    blocks.append(None if b is None else self.rewrite_block(b, [circuit.find_bit(q).index for q in it.inst.qubits]))
                    certs.append(None if b is None else self.certificate)
                it.inst = it.inst.replace(operation=op.replace_blocks(blocks))
                proofs[id(it.inst)] = certs
        token, opaque = {}, {}
        for it in items:
            if it.op is None:
                k = token[id(it.inst)] = len(token)
                opaque[k] = {"name": it.inst.operation.name, "qubits": sorted(it.qubits),
                             "clbits": sorted(it.clbits), "blocks": proofs.get(id(it.inst))}

        def listing():
            return [list(it.op) if it.op is not None else ["@opaque", token[id(it.inst)]] for it in items]

        initial = listing()
        saved, self.records = self.records, []
        self.rewrite_items(items, allow_discard)
        records, self.records = self.records, saved
        self.certificate = {"initial": initial, "records": records, "final": listing(), "opaque": opaque}
        out = circuit.copy_empty_like()
        for it in items:
            if it.op is not None:
                _append(out, it.op, self.angles)
            else:
                out.append(it.inst.operation, it.inst.qubits, it.inst.clbits)
        return out


@lru_cache(maxsize=1 << 18)
def _item_from_op(op):
    """The item of an op. Equal ops share one: nothing changes the item of a matchable instruction."""
    name = op[0]
    if name == "measure":
        return _Item(op, qubits=[op[1]], writes=[op[2]])
    if name in ("if_x", "if_z", "if_rz"):
        return _Item(op, qubits=[op[2]], reads=[op[1]])
    if name == "copy":
        return _Item(op, reads=[op[1]], writes=[op[2]])
    if name == "rz":
        return _Item(op, qubits=[op[1]])
    return _Item(op, qubits=op[1:])


def rules_objective(rules):
    """The objective a rule list was compiled for: "duration" (ECC-K), "tcount" (fault-tolerant) or "weight"."""
    found = {r.get("objective", "weight") for r in rules} or {"weight"}
    if len(found) != 1:
        raise ValueError(f"rules mix objectives: {sorted(found)}")
    return found.pop()


class DynamicRulesPass(TransformationPass):
    """Apply verified dynamic-circuit rewrite rules (run it after the level-3 transpile).

    matcher="window" is the published left-to-right window matcher (Rewriter);
    matcher="graph" is the commutation-aware dependency-graph matcher
    (graph_rewrite.GraphRewriter), which needs the table's objective: taken from the
    rules' "objective" field when rules is a path or a list, else pass it explicitly.
    matcher="search" is the beam search over window replacements on the modeled schedule
    (search_rewrite.SearchRewriter; duration tables only); search_options go to it.
    angles=True (graph and search only): rotations by any angle, also conditional on a bit, take part
    in the rules (angles.py). property_set["dynamic_rules_angles"] then holds the angles' values.
    """

    def __init__(self, rules="experiments/rules/rules.json", kinds=("pure", "secondary", "trade"),
                 use_discard=True, matcher="window", objective=None, search_options=None, angles=False):
        super().__init__()
        # rules: a path, a list of rule dicts, or an already built lookup table (dict)
        if isinstance(rules, str):
            rules = _read_table(rules)
        if objective is None and not isinstance(rules, dict):
            objective = rules_objective(rules)
        self.table = rules if isinstance(rules, dict) or hasattr(rules, "max_ops") \
            else load_rules(rules, kinds, use_discard)
        self.use_discard = use_discard
        self.matcher = matcher
        self.angles = angles
        if angles and matcher == "window":
            raise ValueError("the window matcher has no rules for rotations by any angle")
        if matcher == "window":
            self.rewriter = Rewriter(self.table)
        elif matcher == "graph":
            from .graph_rewrite import GraphRewriter
            self.rewriter = GraphRewriter(self.table, objective=objective or "weight")
        elif matcher == "search":
            from .search_rewrite import SearchRewriter
            if (objective or "duration") != "duration":
                raise ValueError("the search mode needs a duration table")
            self.rewriter = SearchRewriter(self.table, **(search_options or {}))
        else:
            raise ValueError(matcher)

    def first_end(self, circuit, first=()):
        """SearchRewriter.first_end (matcher="search") of a routed circuit with the ops `first` before it and
        every SWAP as three cx."""
        rewriter = self.rewriter
        rewriter.angles = Angles() if self.angles else None
        items, at = [_item_from_op(op) for op in first], {q: i for i, q in enumerate(circuit.qubits)}
        for inst in circuit.data:
            name = inst.operation.name
            if name in ("cx", "swap") and not inst.clbits:
                a, b = at[inst.qubits[0]], at[inst.qubits[1]]
                there = _item_from_op(("cx", a, b))
                items += [there] if name == "cx" else [there, _item_from_op(("cx", b, a)), there]
            else:
                items.append(_to_item(inst, circuit, rewriter.gates, rewriter.angles))
        return rewriter.first_end(items)

    def run(self, dag):
        self.rewriter.applied = 0
        self.rewriter.log = []
        self.rewriter.angles = Angles() if self.angles else None
        circuit = dag_to_circuit(dag)
        new = self.rewriter.rewrite_circuit(circuit, allow_discard=self.use_discard)
        self.property_set["dynamic_rules_applied"] = self.rewriter.applied
        self.property_set["dynamic_rules_log"] = list(self.rewriter.log)
        self.property_set["dynamic_rules_certificate"] = self.rewriter.certificate
        self.property_set["dynamic_rules_circuits"] = (circuit, new, self.rewriter.angles and self.rewriter.angles.values)
        self.property_set["dynamic_rules_angles"] = self.rewriter.angles and self.rewriter.angles.values
        return circuit_to_dag(new)
