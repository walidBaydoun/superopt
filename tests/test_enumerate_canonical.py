"""The vectorised canonical form gives exactly what the relabeling-by-relabeling loop gives."""
import pickle
import random

import pytest

from superopt.enumerate import Alphabet, N_CLBITS, shared_alphabet


@pytest.mark.parametrize("n_qubits,gates", [(2, "clifford+t"), (3, "clifford+t"), (3, "clifford")])
def test_vectorised_canonical_form_matches_the_loop(n_qubits, gates):
    alpha = Alphabet(n_qubits, gates)
    rng = random.Random(n_qubits * 31 + len(gates))
    for _ in range(400):
        circuit = [rng.choice(alpha.ops) for _ in range(rng.randint(1, 6))]
        for discard in (None, *range(N_CLBITS)):
            expected = alpha._canonical_loop(alpha.encode(circuit), discard)
            assert alpha.canonical(circuit, discard) == expected
            assert alpha.canonical(circuit, discard) == expected        # the cached answer


def test_ties_go_to_the_first_relabeling():
    alpha = Alphabet(3, "clifford+t")
    circuit = [("h", 0)]
    canon, d, perm = alpha.canonical(circuit)
    first = next(k for k in range(len(alpha.relabels))
                 if alpha.decode(alpha.table[k][alpha.encode(circuit)]) == canon)
    assert perm == alpha.relabels[first] and d is None


def test_the_cache_is_not_pickled_and_alphabets_are_shared():
    alpha = Alphabet(2, "clifford+t")
    alpha.canonical([("h", 1)])
    assert "_canon" not in pickle.loads(pickle.dumps(alpha)).__dict__
    assert shared_alphabet(2, "clifford+t") is shared_alphabet(2, "clifford+t")
