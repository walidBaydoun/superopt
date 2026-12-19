from superopt.circuit import all_ops, is_valid_op


def test_38_ops():
    ops = all_ops()
    assert len(all_ops()) == 38
    assert len(set(ops)) == 38
    assert all(is_valid_op(op) for op in ops)


def test_invalid_ops_rejected():
    assert not is_valid_op(("cx", 1, 1))
    assert not is_valid_op(("h", 3))
    assert not is_valid_op(("measure", 0, 2))
    assert not is_valid_op(("rz", 0))     # was ("t", 0); T is now part of the Clifford+T gate set


def test_copy_validation():
    assert is_valid_op(("copy", 0, 1))
    assert is_valid_op(("copy", 1, 0))

    assert not is_valid_op(("copy", 0, 0))
    assert not is_valid_op(("copy", 0, 2))
