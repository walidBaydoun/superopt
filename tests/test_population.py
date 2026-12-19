"""Population statistics (experiments/v2/population.py): orbit counting and intervals."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v2"))

import population as P  # noqa: E402


@pytest.fixture(scope="module")
def universe1():
    from superopt.complete import Universe
    from superopt.ecc_dual import D, W
    from superopt.modular import ModularPartition
    from superopt.space import Space
    sp = Space(1, 2, "clifford+t")
    return Universe(ModularPartition(sp, 3, log=lambda *a: None), D, W)


def test_orbit_sizes_count_every_circuit_once(universe1):
    u = universe1
    canon = u.canonical(None)
    g = np.flatnonzero(canon & (u.length >= 1))
    rep, size = P.orbit_data(u, g)
    assert np.array_equal(rep, g)                       # a canonical circuit represents itself
    for L in range(1, 4):
        assert size[u.length[g] == L].sum() == u.n_ops ** L


def test_canonical_member_is_in_the_same_orbit(universe1):
    from superopt.enumerate import relabel_op
    u = universe1
    others = np.flatnonzero((u.length >= 2) & ~u.canonical(None))[:500]
    rep, _ = P.orbit_data(u, others)
    for x, r in zip(others, rep):
        c = u.decode(x)
        assert any(tuple(relabel_op(op, qp, cp) for op in c) == u.decode(r) for qp, cp in u.alpha.relabels)


def test_orbit_weights_reproduce_the_plain_average(universe1):
    u = universe1
    g_all = np.flatnonzero(u.length >= 1)
    rep, size = P.orbit_data(u, np.flatnonzero(u.canonical(None) & (u.length >= 1)))
    canon = np.flatnonzero(u.canonical(None) & (u.length >= 1))
    assert np.array_equal(rep, canon)
    # weight is labeling-invariant, so the weighted mean over orbits equals the plain mean
    w = u.w.astype(float)
    assert np.isclose((w[canon] * size).sum() / size.sum(), w[g_all].mean())


def test_interval_and_summary():
    mean, half = P.interval([2.0] * 50)
    assert mean == 2.0 and half == 0.0
    rng = np.random.default_rng(0)
    x = rng.normal(10, 2, size=400)
    mean, half = P.interval(x)
    assert abs(half - 1.966 * x.std(ddof=1) / 20) < 1e-2
    s = P.sample_summary([10, 10, 10, 10], [5, 10, 10, 12])
    assert s["mean_gain_pct"] == pytest.approx((50 + 0 + 0 - 20) / 4)
    assert s["aggregate_gain_pct"] == pytest.approx(100 * (1 - 37 / 40))
    assert s["improved_tied_worse"] == [1, 2, 1]
    lo, hi = s["aggregate_ci95_pct"]
    assert lo <= s["aggregate_gain_pct"] <= hi


def test_exhaustive_stats_weights_by_orbit_size():
    size = np.array([1, 3])
    w0 = np.array([10, 10])
    wopt = np.array([10, 5])
    after = {"p": np.array([10, 5])}
    t = np.array([0, 2])
    r = P.exhaustive_stats(size, w0, wopt, after, t, {"p": np.array([0, 1])}, np.array([True, True]))
    assert r["circuits"] == 4 and r["reducible_pct"] == 75.0
    assert r["optimum"]["mean_gain_pct"] == 37.5 and r["p"]["mean_gain_pct"] == 37.5
    assert r["p"]["reaches_optimum_pct"] == 100.0 and r["p"]["share_of_optimal_gain_pct"] == 100.0
    assert r["p"]["t_count_reduction_pct"] == 50.0


def test_schedule_runs_independent_gates_in_parallel():
    from superopt.ecc_dual import D
    assert P.schedule_ps((("h", 0), ("h", 1), ("cx", 0, 1)), D) == D["h"] + D["cx"]
    # a conditional gate waits for the measurement that writes its bit
    assert P.schedule_ps((("measure", 0, 0), ("if_x", 0, 1)), D) == D["measure"] + D["if_x"]
    assert P.schedule_ps((("s", 0), ("t", 0), ("tdg", 1)), D) == 0
