"""Run one reverify.qcec_lowered check in its own process, so it can be killed.

QCEC's own timeout is cooperative and some checks overrun it by far, so
reverify.qcec_lowered_hard runs this module with the two circuits (QPY) on stdin and
kills it at the deadline:

    python -m superopt.qcec_worker MODE TIMEOUT < pair.qpy
"""
import io
import sys


def main():
    from qiskit import qpy
    from superopt.reverify import qcec_lowered
    mode, timeout = sys.argv[1], int(sys.argv[2])
    a, b = qpy.load(io.BytesIO(sys.stdin.buffer.read()))
    print("VERDICT " + qcec_lowered(a, b, mode=mode, timeout=timeout), flush=True)


if __name__ == "__main__":
    main()
