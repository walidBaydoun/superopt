"""Extension 2: the complete exact partition (classes.py) and whole-universe tables (complete.py).

Everything is checked against brute force on universes small enough to enumerate
channel by channel, and every generated rule is re-proved with the separate verifier.
"""
import itertools

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.transpiler import PassManager

from superopt.classes import Partition, _canon, canonical_bytes
from superopt.complete import Universe, ecc_table, table_entries
from superopt.ecc_dual import D, W
from superopt.enumerate import COST_KEYS, circuit_cost
from superopt.rewrite_pass import DynamicRulesPass, _to_item, load_rules
from superopt.space import Space
from superopt.verifier import equivalent

SMALL = [(1, 1, "clifford+t", 3), (2, 1, "clifford+t", 2), (2, 2, "clifford", 2), (1, 2, "clifford+t", 2)]


def brute_keys(sp, L, length, discard=None):
    """Exact canonical bytes of every circuit of a given length (scale 2**L), computed directly."""
    keys = []
    for c in itertools.product(range(len(sp.ops)), repeat=length):
        (a, b), s = sp.exact([sp.ops[i] for i in c])
        a = a * 2 ** (L - s)
        b = None if b is None else b * 2 ** (L - s)
        if discard is not None:
            dm = sp.discard_matrix(discard)
            a, b = dm @ a, (None if b is None else dm @ b)
        keys.append(canonical_bytes((_canon(a), _canon(b))))
    return keys


def same_partition(ids, keys):
    by_id, by_key = {}, {}
    for i, k in zip(ids, keys):
        by_id.setdefault(int(i), set()).add(k)
        by_key.setdefault(k, set()).add(int(i))
    return all(len(v) == 1 for v in by_id.values()) and all(len(v) == 1 for v in by_key.values())


@pytest.mark.parametrize("n, m, gates, L", SMALL)
def test_partition_equals_brute_force(n, m, gates, L):
    sp = Space(n, m, gates)
    part = Partition(sp, L, log=lambda *a: None)
    seen = set()
    for length in range(L + 1):
        ids = part.circuit_classes(length)
        assert same_partition(ids, brute_keys(sp, L, length))
        seen |= set(ids.tolist())
    assert seen == set(range(part.n_classes))            # every class is hit, none is spurious


@pytest.mark.parametrize("n, m, gates, L", SMALL[:3])
def test_discard_partition_equals_brute_force(n, m, gates, L):
    sp = Space(n, m, gates)
    part = Partition(sp, L, log=lambda *a: None)
    for cb in range(m):
        dmap, _ = part.discard_classes(cb)
        for length in range(L + 1):
            assert same_partition(dmap[part.circuit_classes(length)], brute_keys(sp, L, length, cb))


def test_representatives_and_class_lookup():
    sp = Space(2, 1, "clifford+t")
    part = Partition(sp, 3, log=lambda *a: None)
    for k in range(part.n_classes):
        rep = part.representative(k)
        assert len(rep) == part.level[k]
        assert part.class_of(rep) == k
    assert part.class_of((("t", 0), ("t", 0))) == part.class_of((("s", 0),))
    assert part.class_of((("t", 0), ("tdg", 0))) == 0                     # the identity class


@pytest.fixture(scope="module")
def universe3():
    part = Partition(Space(3, 2, "clifford+t"), 3, log=lambda *a: None)
    return Universe(part, D, W)


def test_universe_arrays_match_direct_computation(universe3):
    u = universe3
    rng = np.random.default_rng(0)
    wvec = np.array([W[k] for k in COST_KEYS])
    for g in rng.choice(u.n, 300, replace=False):
        c = u.decode(g)
        assert u.global_index(c) == g
        assert tuple(u.cost[g]) == circuit_cost(c)
        assert u.w[g] == int(np.dot(circuit_cost(c), wvec))
        assert u.d[g] == sum(D[op[0]] for op in c)
        assert u.cls[g] == u.partition.class_of(c)


def test_optimum_is_the_cheapest_equivalent(universe3):
    u = universe3
    best = u.optimum(u.cls, "weight")
    for g in np.random.default_rng(1).choice(u.offsets[3], 200, replace=False):   # lengths <= 2, brute force
        members = np.flatnonzero(u.cls == u.cls[g])
        assert u.w[best[g]] == u.w[members].min()
        assert equivalent(u.decode(g), u.decode(best[g]))


@pytest.mark.parametrize("mode", ["weight", "duration"])
@pytest.mark.parametrize("discard", [None, 0, 1])
def test_ecc_table_entries_are_verified_strict_and_wire_respecting(universe3, mode, discard):
    u = universe3
    classes = u.cls if discard is None else Partition.discard_classes(u.partition, discard)[0][u.cls]
    lhs, rhs = ecc_table(u, classes, mode, discard=discard)
    prim = u.primary(mode)
    assert len(lhs) > 0
    assert np.all(prim[rhs] < prim[lhs])
    assert np.all((u.mask[rhs] & ~u.mask[lhs]) == 0)                 # rhs uses only lhs wires
    entries = table_entries(u, lhs, rhs, mode, discard, classes, W)
    sample = np.random.default_rng(2).choice(len(entries), min(400, len(entries)), replace=False)
    for i in sample:
        e = entries[i]
        assert equivalent(e["lhs"], e["rhs"], discard)                   # independent exact proof


def test_ecc_table_is_complete_on_length_two(universe3):
    """Brute force: every canonical length-2 circuit with a strictly cheaper wire-respecting
    equivalent of length <= 3 gets an entry, and the entry is the cheapest such circuit."""
    u = universe3
    lhs, rhs = ecc_table(u, u.cls, "weight")
    table = dict(zip(lhs.tolist(), rhs.tolist()))
    canon = u.canonical(None)
    for g in range(u.offsets[2], u.offsets[3]):
        if not canon[g]:
            continue
        members = np.flatnonzero((u.cls == u.cls[g]) & ((u.mask & ~u.mask[g]) == 0))
        cheapest = u.w[members].min()
        if cheapest < u.w[g]:
            assert g in table and u.w[table[g]] == cheapest
        else:
            assert g not in table


def test_rewrite_pass_with_complete_t_table(universe3):
    u = universe3
    lhs, rhs = ecc_table(u, u.cls, "weight")
    rules = table_entries(u, lhs, rhs, "weight", None, u.cls, W)
    pm = PassManager([DynamicRulesPass(load_rules(rules))])
    qc = QuantumCircuit(4, 2)
    qc.t(1)
    qc.t(1)
    qc.h(0)
    qc.tdg(3)
    qc.t(3)
    qc.t(2)
    qc.measure(2, 0)
    out = pm.run(qc)
    ops = out.count_ops()
    assert ops.get("t", 0) == 0 and ops.get("tdg", 0) == 0 and ops.get("s", 0) == 1
    log = pm.property_set["dynamic_rules_log"]
    assert log and all(equivalent(a, b, d) for a, b, d in log)
    # random Clifford+T circuits keep their channel and never get more expensive
    ops3 = Space(3, 2, "clifford+t").ops
    for seed in range(25):
        rng = np.random.default_rng(seed)
        c = tuple(ops3[i] for i in rng.integers(len(ops3), size=int(rng.integers(5, 12))))
        qc = QuantumCircuit(3, 2)
        for op in c:
            name = op[0]
            if name == "measure":
                qc.measure(op[1], op[2])
            elif name in ("if_x", "if_z"):
                with qc.if_test((qc.clbits[op[1]], 1)):
                    getattr(qc, name[3:])(op[2])
            elif name == "copy":
                qc.store(qc.clbits[op[2]], qc.clbits[op[1]])
            else:
                getattr(qc, name)(*op[1:])
        res = pm.run(qc)
        out_ops = tuple(_to_item(inst, res, {"h", "s", "x", "t", "tdg", "cx", "measure", "reset"}).op
                        for inst in res.data)
        assert equivalent(c, out_ops), (c, out_ops)
        wv = np.array([W[k] for k in COST_KEYS])
        assert np.dot(circuit_cost(out_ops), wv) <= np.dot(circuit_cost(c), wv)
