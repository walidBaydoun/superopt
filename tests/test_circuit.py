from superopt.circuit import all_ops, is_valid_op


def test_36_ops():
    ops = all_ops()
    assert len(ops) == 36
    assert len(set(ops)) == 36
    assert all(is_valid_op(op) for op in ops)


def test_invalid_ops_rejected():
    assert not is_valid_op(("cx", 1, 1))
    assert not is_valid_op(("h", 3))
    assert not is_valid_op(("measure", 0, 2))
    assert not is_valid_op(("t", 0))
