"""The installed package (superopt/api.py): what it returns, that the answers are the program's, and that its data and libraries are the right ones.

CI also runs this file alone, outside the repository, against the built wheel; the tests that need the repository's files are then skipped.
"""
import hashlib
import json
import os
import platform

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.transpiler import PassManager

import superopt
from superopt import native, optimize, pass_manager
from superopt.simulate import NotSimulated, TooLarge, compare, distribution

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RULES = os.path.join(ROOT, "experiments", "v2", "rules", "clifford_t_4q", "ecc_kingston5_rules.json.gz")
in_repository = pytest.mark.skipif(not os.path.exists(RULES), reason="needs the repository")


def example():
    """README's circuit: entangle five qubits, measure the first, and flip qubit 3 if the outcome is 1."""
    qc = QuantumCircuit(5, 5, name="example")
    qc.h(0)
    for q in range(1, 5):
        qc.cx(0, q)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(3)
    qc.measure(range(1, 5), range(1, 5))
    return qc


def adder():
    """No measurement: a small Toffoli circuit with rotations."""
    qc = QuantumCircuit(4)
    qc.h([0, 1])
    qc.ccx(0, 1, 2)
    qc.rz(0.3, 2)
    qc.cx(2, 3)
    qc.ccx(0, 1, 2)
    return qc


@pytest.fixture(scope="module")
def result():
    return optimize(example())


def test_the_wheel_is_tested():
    """In CI's wheel jobs: the package that runs is the installed one, with the libraries it came with."""
    if not os.environ.get("SUPEROPT_WHEEL"):
        pytest.skip("only for the built wheel")
    here = os.path.dirname(superopt.__file__)
    assert "site-packages" in here
    assert os.path.dirname(native._build()) == os.path.dirname(native.walk_library()) == os.path.join(here, "native")


def test_the_compiled_part_is_there():
    assert native.library() is not None and native.walk_library() is not None


def test_example(result):
    assert result.time < 0.6 * result.qiskit_time                 # 2.45 us against 5.52 us
    assert "if_else" in result.qiskit_circuit.count_ops() and "if_else" not in result.circuit.count_ops()
    assert result.distance() < 1e-9 and result.check() is True
    assert "shorter" in str(result) and 0.4 < result.saving < 1


def test_it_fits_the_device(result):
    from superopt.kingston import TARGET
    for inst in result.circuit.data:
        if inst.operation.name != "barrier":
            assert TARGET.instruction_supported(inst.operation.name, tuple(result.circuit.find_bit(q).index for q in inst.qubits))


def test_same_seed_same_circuit(result):
    assert optimize(example()).circuit == result.circuit


def test_feedforward_is_kept_on_request():
    kept = optimize(example(), replace_feedforward=False, effort=0.1)
    assert kept.time <= kept.qiskit_time and kept.check()


def test_without_measurements():
    found = optimize(adder(), effort=0.1)
    assert found.time <= found.qiskit_time and found.check()
    assert len(found.circuit.layout.final_index_layout(filter_ancillas=True)) == 4


def test_pass_manager():
    pm = pass_manager(effort=0.1)
    assert isinstance(pm, PassManager)
    one, two = pm.run([example(), adder()])
    assert one.name == "example" and one.num_qubits == two.num_qubits == 156 and compare(example(), one) < 1e-9
    assert pm.run(example(), output_name="other").name == "other"


def test_another_heron_chip():
    from qiskit_ibm_runtime.fake_provider import FakeFez
    found = optimize(example(), FakeFez(), effort=0.1)
    assert found.time <= found.qiskit_time and found.check()


def test_a_conditional_in_a_conditional():
    """The model of IBM's schedule cannot time it, so the usual clock is used, for both circuits."""
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((0, 1)):
        qc.x(1)
        with qc.if_test((0, 1)):
            qc.x(2)
    qc.measure([1, 2], [1, 2])
    found = optimize(qc, effort=0.1)
    assert found.time <= found.qiskit_time and found.check() is None              # not simulated, and it says so


def test_what_is_refused():
    from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
    with pytest.raises(ValueError, match="no cz"):
        optimize(example(), FakeSherbrooke())
    qc = QuantumCircuit(1)
    qc.rz(Parameter("a"), 0)
    with pytest.raises(ValueError, match="parameters"):
        optimize(qc)
    with pytest.raises(ValueError, match="157 qubits"):
        optimize(QuantumCircuit(157))
    with pytest.raises(TypeError):
        optimize([example()])


def test_a_missing_library_is_reported(monkeypatch):
    monkeypatch.setattr(native, "library", lambda: None)
    with pytest.warns(RuntimeWarning, match="compiled part is missing"):
        assert optimize(example(), effort=0.05).check()


def test_the_check_finds_a_wrong_circuit(result):
    """One gate more, or one gate less, is another circuit."""
    where = result.circuit.layout.final_index_layout(filter_ancillas=True)
    for change in ("x", "sx"):
        wrong = result.circuit.copy_empty_like()
        getattr(wrong, change)(where[2])
        for inst in result.circuit.data:
            wrong.append(inst)
        wrong._layout = result.circuit.layout
        assert compare(example(), wrong) > 0.01
    first = next(k for k, inst in enumerate(result.circuit.data) if inst.operation.name == "cz")
    wrong = result.circuit.copy()
    del wrong.data[first]
    wrong._layout = result.circuit.layout
    assert compare(example(), wrong) > 0.01


def test_the_simulator_against_qiskit():
    from qiskit.circuit.random import random_circuit
    from qiskit.quantum_info import Statevector
    for seed in range(5):
        qc = random_circuit(5, 8, max_operands=3, seed=seed)
        there = Statevector(qc).probabilities_dict()
        qc.measure_all()
        here = {"".join(map(str, reversed(k))): p for k, p in distribution(qc, list(range(5))).items()}
        assert all(abs(here.get(k, 0) - there.get(k, 0)) < 1e-12 for k in set(here) | set(there))


def test_the_simulator_says_what_it_cannot_do():
    with pytest.raises(TooLarge):
        qc = QuantumCircuit(60, 1)
        qc.h(range(60))
        distribution(qc, [0])
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.measure(0, 0)
    with qc.if_test((0, 1)):
        qc.measure(1, 1)
    with pytest.raises(NotSimulated):
        distribution(qc, [0, 1])


def test_the_device_snapshot():
    """Every published time is for this snapshot of IBM Kingston. A new qiskit-ibm-runtime could bring another one."""
    from superopt.kingston import TARGET
    data = {n: sorted((str(q), (p.duration, p.error) if p else None) for q, p in TARGET[n].items()) for n in ("cz", "measure", "reset", "rz", "sx", "x")}
    assert hashlib.sha256(json.dumps(data).encode()).hexdigest()[:16] == "a82158814960c5ac"


@in_repository
def test_the_rules_are_the_published_ones():
    from superopt.api import load
    from superopt.packed_table import PackedTable
    table, source = load()[0], PackedTable.from_file(RULES, 4)
    assert np.array_equal(table.keys, source.keys) and np.array_equal(table.values, source.values)


@in_repository
def test_the_alternatives_are_the_published_ones():
    from superopt.api import load
    with open(os.path.join(ROOT, "experiments", "v2", "results", "alternatives.json")) as fh:
        published = json.load(fh)
    index = load()[1]
    assert (len(index), len(index.values)) == (published["left_sides_with_alternatives"], published["alternatives"])
    sizes, counts = np.unique(np.diff(index.start), return_counts=True)
    assert dict(zip(map(str, sizes.tolist()), counts.tolist())) == published["alternatives_per_left_side"]


@in_repository
def test_alternatives_are_equal_circuits():
    """300 random entries, by exact comparison of their channels."""
    from superopt.api import load
    from superopt.kraus import equivalent
    index, rng = load()[1], np.random.default_rng(0)
    keys = list(index._pos)
    for k in rng.choice(len(keys), 300, replace=False):
        left = index._decode(keys[k])
        for other in index.get(left):
            assert equivalent(left, other)


@in_repository
@pytest.mark.parametrize("line_end", [b"\n", b"\r\n"])
def test_setup_names_the_libraries_as_the_package_looks_for_them(tmp_path, line_end):
    """Also with Windows line ends, and with setup.py run as setuptools runs it: with the escape for them replaced in its text (build_meta.run_setup)."""
    pytest.importorskip("setuptools")
    path = os.path.join(ROOT, "setup.py")
    with open(path, encoding="utf-8") as fh:
        text = fh.read().replace(r"\r\n", r"\n")
    setup = {"__file__": path, "__name__": "superopt_setup"}
    exec(compile(text, path, "exec"), setup)
    end = ".dll" if platform.system() == "Windows" else ".so"
    for start, sources in (("native", native._SOURCES), ("walk", [os.path.join(ROOT, "superopt", "native", "walk.c")])):
        copies = []
        for source in sources:
            copies.append(str(tmp_path / os.path.basename(source)))
            with open(source, "rb") as fh, open(copies[-1], "wb") as out:
                out.write(fh.read().replace(b"\r\n", b"\n").replace(b"\n", line_end))
        assert setup["library_name"](start, copies, end) == native._name(start, sources)
