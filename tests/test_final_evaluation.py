"""Integrity of the published observations and final-runner integration."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.analyze_final_100 import ROOT, load_results, tables

sys.path.insert(0, str(ROOT / "benchmarks"))
import run_extended_100 as final_runner
from program_sim import output_distribution as dense_distribution
from program_sim_lowmem import output_distribution as branching_distribution


@pytest.fixture(scope="module")
def results():
    return load_results(ROOT / "experiments/final_100/raw_results")


def test_published_results_reproduce_report(results):
    c, f, s, logs = results
    data = tables(c, f, s)
    summary = data["main_summary"].set_index("pipeline")
    assert summary.total_duration_ns.to_dict() == pytest.approx({
        "o3": 1475520, "o3_dyn": 1267576, "matched_o3_dyn": 1268972,
        "ecc_weight": 1157164, "ecc_kingston": 1155252,
        "whole_only": 787456, "ecc_kingston_whole": 775852})
    assert len(c) == len(f) == 700 and len(s) == 3500 and len(logs) == 591
    outcomes = data["comparison_outcomes"].set_index(["target", "baseline"])
    assert outcomes.loc[("ecc_kingston", "matched_o3_dyn"), "regressed"] == 6
    assert outcomes.loc[("ecc_kingston_whole", "whole_only"), "regressed"] == 14
    fallback = data["fallback_summary"].set_index("strategy")
    assert fallback.loc["ecc_kingston", "with_fallback_ns"] == pytest.approx(1150700)
    assert fallback.loc["ecc_kingston_whole", "with_fallback_ns"] == pytest.approx(766376)


def test_analysis_rejects_failed_verification(monkeypatch):
    read_csv = pd.read_csv

    def failed_record(path, *args, **kwargs):
        frame = read_csv(path, *args, **kwargs)
        if Path(path).name == "compile.csv":
            frame.loc[0, "output_match"] = False
        return frame

    monkeypatch.setattr(pd, "read_csv", failed_record)
    with pytest.raises(ValueError, match="Failed output verification"):
        load_results(ROOT / "experiments/final_100/raw_results")


def test_final_suite_matches_observation_order(results):
    circuits = final_runner.e.suite_extended()
    c = results[0]
    assert len(circuits) == 100
    for i, (name, circuit) in enumerate(circuits):
        observed = c.iloc[i * 7]
        assert observed.benchmark == name
        assert observed.logical_qubits == circuit.num_qubits
        assert observed.classical_bits == circuit.num_clbits


@pytest.mark.parametrize("index", [0, 20, 30])
def test_branching_simulator_matches_independent_dense_simulator(index):
    _, circuit = final_runner.e.suite_extended()[index]
    n, m = circuit.num_qubits, circuit.num_clbits
    assert np.allclose(branching_distribution(circuit, n, m),
                       dense_distribution(circuit, n, m), rtol=0, atol=1e-12)


def test_post_processing_checkpoint_roundtrip():
    from dynopt import defer_pauli_corrections
    from benchmarks import teleport_chain

    original = teleport_chain(1)
    optimized, post = defer_pauli_corrections(original)
    assert post.n_corrections > 0
    restored = final_runner.pickle.loads(final_runner.pickle.dumps(post))
    assert restored.n_corrections == post.n_corrections
    assert [restored(i) for i in range(2 ** original.num_clbits)] == [
        post(i) for i in range(2 ** original.num_clbits)]
    n, m = optimized.num_qubits, optimized.num_clbits
    actual = final_runner.b.post_dist(branching_distribution(optimized, n, m), restored)
    assert np.allclose(actual, dense_distribution(original, n, m), rtol=0, atol=1e-12)
