"""The one device every number in this project refers to.

IBM Kingston (Heron r2), calibration snapshot 2026-04-15, shipped as FakeKingston in
qiskit-ibm-runtime 0.52.1. Durations, gate errors, readout errors, T1 and T2 come from that
snapshot. Two numbers are not in it and are fixed here:

  T_FF   = 600 ns  feed-forward latency. IBM, "Utility-scale dynamic circuits" (Nov 2025):
                   "Feedforward latency is also down to around ~600ns".
  T_COPY = 600 ns  classical copy (Qiskit `store`). IBM publishes no number; assumed equal to
                   one feed-forward hop. benchmarks/run_benchmarks.py --copy-ns varies it.
"""
import numpy as np
from qiskit_ibm_runtime.fake_provider import FakeKingston

BACKEND = FakeKingston()
TARGET = BACKEND.target
PROPS = BACKEND.properties()
SNAPSHOT = str(PROPS.last_update_date)
T_FF = 600e-9
T_COPY = 600e-9


def _median_error(name):
    return float(np.median([p.error for p in TARGET[name].values() if p is not None and p.error is not None]))


def _median_qubit(attr):
    return float(np.median([getattr(BACKEND.qubit_properties(i), attr) for i in range(BACKEND.num_qubits)
                            if getattr(BACKEND.qubit_properties(i), attr)]))


MEDIAN = {
    "cz": _median_error("cz"),
    "sx": _median_error("sx"),
    "measure": _median_error("measure"),
    "t1": _median_qubit("t1"),
    "t2": _median_qubit("t2"),
}


def rule_weights():
    """Error-rate weights (in %) used to rank rewrites, from the Kingston medians.
    cx    : one CZ (a logical CX compiles to one CZ plus virtual/1q gates)
    meas  : median readout error
    oneq  : median sx error
    cond  : decoherence while waiting T_FF for the feed-forward, 1 - exp(-T_FF / T2)
    reset : like a measurement. In the snapshot a reset takes 2312 ns and a measurement
            2280 ns: the hardware's conditional flip adds no separate feed-forward wait
    copy  : classical copy; assumed to take T_COPY = T_FF, so weighted like cond
    """
    cond = 1 - np.exp(-T_FF / MEDIAN["t2"])
    w = {"cx": MEDIAN["cz"], "meas": MEDIAN["measure"], "cond": cond, "oneq": MEDIAN["sx"],
         "reset": MEDIAN["measure"], "copy": 1 - np.exp(-T_COPY / MEDIAN["t2"])}
    return {k: round(100 * float(v), 4) for k, v in w.items()}
