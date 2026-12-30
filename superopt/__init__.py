"""superopt: compiles quantum circuits so that they finish sooner, with rewrite rules that are found by exhaustive search and proved exactly.

    from superopt import optimize
    result = optimize(circuit)
"""
__version__ = "2.1.0"
__all__ = ["Result", "load", "optimize", "pass_manager"]


def __getattr__(name):                   # loaded on first use, so that `import superopt.circuit` does not load Qiskit
    if name in __all__:
        from . import api
        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
