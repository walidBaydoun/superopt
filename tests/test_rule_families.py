"""experiments/v2/rule_families.py: every rule is in one family, and an arm has the rules that it says."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), ROOT, os.path.join(ROOT, "benchmarks")]
import physical_search as P  # noqa: E402
import rule_families as F  # noqa: E402

try:
    G = P._setup()
except (OSError, FileNotFoundError):
    pytest.skip("the packed table is not here", allow_module_level=True)


def test_leaving_a_family_out_and_keeping_it_alone_split_the_rules():
    table, alts = G["table"], G["alts"]
    for x in ("measurement to copy", "CX removed", "rearranged"):
        parts = [F.without(table, alts, F.off(f"{how} {x}")) for how in ("without", "only")]
        assert sum(len(t.keys) for t, _ in parts) == len(table.keys)
        assert sum(len(a.values) for _, a in parts) == len(alts.values)
        assert set(F.of_table(parts[1][0])) <= {F.FAMILIES.index(x)} and F.FAMILIES.index(x) not in F.of_table(parts[0][0])
    nothing = F.without(table, alts, F.off("none"))
    assert not len(nothing[0].keys) and not len(nothing[1].values)


def test_a_smaller_index_gives_the_same_pieces_in_the_same_places():
    alts, x = G["alts"], "rearranged"
    small = F.without(G["table"], alts, [x])[1]
    kinds, left = F.of_alternatives(alts), list(alts._pos)
    for n in range(0, len(left), 997):
        a, b = alts.start[n], alts.start[n + 1]
        assert list(small.values[small.start[n]:small.start[n + 1]]) == [v for v, k in zip(np.asarray(alts.values)[a:b], kinds[a:b]) if k != F.FAMILIES.index(x)]


def test_one_circuit_of_every_family_of_programs():
    found = F.circuits()
    assert len({c["family"] for c in found}) == len(found) == 264
    assert F.off("all") == () and F.off("without CX removed") == ("CX removed",) and set(F.off("only CX removed + copy removed")) == set(F.FAMILIES) - {"CX removed", "copy removed"}
