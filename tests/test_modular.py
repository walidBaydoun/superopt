"""Tests for modular-fingerprint grouping (modular.py) against the exact partition (classes.py)."""
import numpy as np
import pytest

from superopt import kraus
from superopt.classes import Partition
from superopt.complete import Universe
from superopt.ecc_dual import D, W
from superopt.modular import P, W_P, ModularPartition, root_of_unity_8
from superopt.space import Space


def same_partition(a, b):
    pairs = np.unique(np.stack([a, b], axis=1), axis=0)
    return len(pairs) == len(np.unique(a)) == len(np.unique(b))


def test_prime_and_root():
    assert P % 8 == 1
    assert pow(W_P, 8, P) == 1 and pow(W_P, 4, P) == P - 1
    assert root_of_unity_8() == W_P


@pytest.mark.parametrize("n, gates, max_len", [(3, "clifford+t", 3), (3, "clifford", 3), (2, "clifford+t", 4)])
def test_same_classes_as_exact_partition(n, gates, max_len):
    sp = Space(n, 2, gates)
    mod = ModularPartition(sp, max_len, log=lambda *a: None)
    ex = Partition(sp, max_len, log=lambda *a: None)
    assert mod.n_classes == ex.n_classes
    for L in range(max_len + 1):
        assert same_partition(mod.circuit_classes(L), ex.circuit_classes(L))
    for c in (0, 1):
        dm, _ = mod.discard_classes(c)
        de, _ = ex.discard_classes(c)
        for L in range(max_len + 1):
            assert same_partition(dm[mod.circuit_classes(L)], de[ex.circuit_classes(L)])


def test_four_qubit_class_members_are_proved_equal():
    # length <= 2 at 4 qubits: every circuit equals its class representative, exactly
    sp = Space(4, 2, "clifford+t")
    mod = ModularPartition(sp, 2, log=lambda *a: None)
    u = Universe(mod, D, W)
    rng = np.random.default_rng(0)
    for g in rng.choice(u.n, size=300, replace=False):
        assert kraus.equivalent(u.decode(g), mod.representative(int(u.cls[g])))
    # and representatives of different classes differ
    reps = rng.choice(mod.n_classes, size=(100, 2))
    for a, b in reps:
        if a != b:
            assert not kraus.equivalent(mod.representative(int(a)), mod.representative(int(b)))


def test_tcount_objective_ranks_t_first():
    sp = Space(1, 2, "clifford+t")
    u = Universe(Partition(sp, 2, log=lambda *a: None), D, W)
    best = u.optimum(u.cls, "tcount")
    t_t = u.global_index((("t", 0), ("t", 0)))
    assert u.decode(best[t_t]) == (("s", 0),)          # t t = s: fewer T at the same weight
    prim = u.primary("tcount")
    assert prim[t_t] > prim[best[t_t]]
