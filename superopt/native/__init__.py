"""Compiled code: the search mode's inner loop (search.cpp), the mapper (mapper.cpp), the parity rewrites (parity.cpp) and the slowest path
(critical.cpp), used when a C++ compiler is at hand.

The library is compiled once, on first use, and kept in this folder (or the user's cache folder if this one
cannot be written), named after the sources' hash. Compilers tried: $CXX, c++, g++, clang++, and `python -m
ziglang c++` (`pip install ziglang`, tried on Windows). Without a compiler, or
with SUPEROPT_NATIVE=0, the search runs in Python and gives the same circuits, only slower, and Qiskit's
SabreLayout maps in place of the mapper; only the parity rewrites (parity.py) and the step on the slowest path (critical_path.py) are then left out.
"""
import ctypes
import hashlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from bisect import bisect_left

import numpy as np

from ..circuit import ALL_ARGS, ANGLE_ARGS
from ..packed_table import PackedTable

_HERE = os.path.dirname(os.path.abspath(__file__))
_SOURCES = [os.path.join(_HERE, name) for name in ("search.cpp", "mapper.cpp", "parity.cpp", "critical.cpp")]
_LIB = None                         # None: not tried yet, False: not available
_INTS, _DOUBLES = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)
ASK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64)
MAKE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, _INTS, _DOUBLES, ctypes.c_int)
KINDS = ("h", "s", "t", "tdg", "x", "cx", "measure", "reset", "if_x", "if_z", "copy", "rz", "if_rz")      # search.cpp's Kind
_KIND = {name: i for i, name in enumerate(KINDS)}


def _compilers():
    if os.environ.get("CXX"):
        yield [os.environ["CXX"]]
    for name in ("c++", "g++", "clang++"):
        if shutil.which(name):
            yield [name]
    if importlib.util.find_spec("ziglang"):
        yield [sys.executable, "-m", "ziglang", "c++"]


def _name(start, sources):
    """File name of the library made from these sources on this machine."""
    text = b""
    for source in sources:
        with open(source, "rb") as fh:
            text += fh.read().replace(b"\r\n", b"\n")
    tag = hashlib.sha256(text).hexdigest()[:16]
    return f"{start}-{tag}-{platform.system().lower()}-{platform.machine().lower()}" + (".dll" if os.name == "nt" else ".so")


def _folders():
    """Where compiled libraries are looked for and kept: this folder (a wheel has them here), then the user's cache folder."""
    return [_HERE, os.path.join(os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache"), "superopt")]


def _build(start="native", sources=_SOURCES, flags=("-O3", "-std=c++17", "-ffp-contract=off")):
    """Path of the compiled library, or None."""
    name, folders = _name(start, sources), _folders()
    for folder in folders:
        if os.path.exists(os.path.join(folder, name)):
            return os.path.join(folder, name)
    for folder in folders:
        try:
            os.makedirs(folder, exist_ok=True)
            work = tempfile.mkdtemp(prefix="build-", dir=folder)          # some compilers leave more files beside the library
        except OSError:
            continue
        try:
            made, path = os.path.join(work, name), os.path.join(folder, name)
            command = [*flags, "-shared", *sources, "-o", made] + ([] if os.name == "nt" else ["-fPIC"])
            for compiler in _compilers():
                try:
                    done = subprocess.run(compiler + command, capture_output=True, timeout=300)
                except (OSError, subprocess.TimeoutExpired):
                    continue
                if done.returncode == 0:
                    try:
                        os.replace(made, path)
                    except OSError:                  # another process was faster and uses it: same content
                        pass
                    return path if os.path.exists(path) else None
            return None
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return None


def walk_library():
    """Path of the compiled walk.c (free_phases.py), or None."""
    return _build("walk", [os.path.join(_HERE, "walk.c")], ("-O2", "-x", "c"))


def library():
    """The loaded library, or None."""
    global _LIB
    if os.environ.get("SUPEROPT_NATIVE", "1") == "0":
        return None
    if _LIB is None:
        try:
            path = _build()
            _LIB = _declare(ctypes.CDLL(path)) if path else False
        except OSError:
            _LIB = False
    return _LIB or None


def _declare(lib):
    c_int, i64, ptr = ctypes.c_int, ctypes.c_int64, ctypes.c_void_p
    ints, longs, doubles, u64 = _INTS, ctypes.POINTER(i64), _DOUBLES, ctypes.c_uint64
    for name, result, args in (
            ("search_new", ptr, [c_int] * 7 + [ptr, ASK, MAKE]), ("search_free", None, [ptr]),
            ("search_proto", c_int, [ptr, ints, ctypes.c_char_p, c_int, ints, longs, c_int, ints, c_int, i64, i64, i64, c_int, c_int,
                                    c_int, c_int, c_int, ints, doubles, c_int]),
            ("search_order", None, [ptr, c_int, i64]), ("search_move", c_int, [ptr, c_int, ints, ints]),
            ("shapes_new", ptr, []), ("rules_free", None, [ptr]),
            ("rules_options", c_int, [ptr, ints, c_int, ints, c_int]), ("shapes_rules", None, [ptr, ptr, c_int]),
            ("rules_new", ptr, [c_int, ints, c_int, ints, longs, c_int, longs, longs, i64, longs, longs, longs, i64]), ("shapes_free", None, [ptr]), ("search_pairs", None, [ptr, ints, c_int]),
            ("shape_option", None, [ptr, u64, ints, c_int, ints, doubles, c_int, c_int]),
            ("search_pass", c_int, [ptr, ints, ints, c_int, ints, c_int, longs]), ("search_result", None, [ptr, ints, ints, ints]),
            ("mapper_new", ptr, [c_int, ints, longs, c_int, i64, i64]), ("mapper_free", None, [ptr]),
            ("mapper_circuit", c_int, [ptr, c_int, c_int, ints, ints, longs, c_int]),
            ("mapper_search", c_int, [ptr, u64, c_int, c_int, c_int, c_int, doubles]),
            ("mapper_size", None, [ptr, c_int, longs]), ("mapper_result", None, [ptr, c_int, ints, ints, ints]),
            ("parity_new", ptr, [c_int, c_int, ints, doubles, c_int, ints, ints, ints, c_int, ints, c_int, ints, c_int, c_int, c_int, c_int,
                                  ctypes.c_double, c_int, c_int]),
            ("parity_free", None, [ptr]), ("parity_steps", c_int, [ptr]), ("parity_size", None, [ptr, c_int, ints]),
            ("parity_ops", None, [ptr, c_int, c_int, ints, doubles, ints]),
            ("critical_new", ptr, [c_int, c_int, ints, doubles, c_int, ints, ints, ints, ints, ints, c_int, ints] + [c_int] * 8 + [ctypes.c_double, c_int, ints]),
            ("critical_get", None, [ptr, ints, ints, doubles]), ("critical_free", None, [ptr])):
        f = getattr(lib, name)
        f.restype, f.argtypes = result, args
    return lib


def _ints(values):
    return (ctypes.c_int * len(values))(*values)


def _longs(values):
    return (ctypes.c_int64 * len(values))(*values)


def _doubles(values):
    return (ctypes.c_double * len(values))(*values)


def _array(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


class Rules:
    """The library's copy of a PackedTable and an Alternatives index (or None)."""

    def __init__(self, lib, table, alternatives):
        self.lib, self.table, self.alternatives = lib, table, alternatives
        ops, images = [], []
        for op in table.ops:
            ops += [_KIND[op[0]], *(*op[1:], 0)[:2]]
        for (q, c), row in zip(table.alpha.relabels, table.alpha.table.tolist()):
            images += [*row, *(*q, 3)[:4], *c]
        none = np.zeros(1, dtype=np.int64)
        others = (none, none, none) if alternatives is None else [
            np.asarray(x, dtype=np.int64) for x in (list(alternatives._pos), alternatives.start, alternatives.values)]
        self.handle = lib.rules_new(len(table.ops), _ints(ops), len(table.alpha.relabels), _ints(images),
                                    _longs(table.offsets), len(table.offsets), _array(table.keys), _array(table.values),
                                    len(table.keys), *map(_array, others), 0 if alternatives is None else len(others[0]))

    def __del__(self):
        self.lib.rules_free(self.handle)

    def options(self, local):
        """GraphRewriter._options of a set without angles (for the tests; the search asks from inside)."""
        ops = [x for op in local for x in (_KIND[op[0]], *(*op[1:], 0)[:2])]
        out = (ctypes.c_int * 65536)()
        n = self.lib.rules_options(self.handle, _ints(ops), len(local), out, len(out))
        if n < 0:
            return None
        found, at = [], 0
        for _ in range(n):
            size, dead, alt = out[at:at + 3]
            rhs = [_op_of(*out[k:k + 3]) for k in range(at + 3, at + 3 + 3 * size, 3)]
            found.append((rhs, None if dead < 0 else dead, bool(alt)))
            at += 3 + 3 * size
        return found


def _rules(lib, rewriter):
    """The rewriter's table for the library, or None if it is not a packed one over the usual ops."""
    table, alternatives = rewriter.table, rewriter.alternatives
    if not isinstance(table, PackedTable) or rewriter.alpha.ops != table.ops or len(table.alpha.relabels) > 256 or \
            (alternatives is not None and alternatives.ops != table.ops) or table.n_qubits > 4:
        return None
    kept = table.native_rules
    if kept is None or kept.alternatives is not alternatives:
        kept = table.native_rules = Rules(lib, table, alternatives)
    return kept


class Shapes:
    """The library's copy of the lookups by local piece (GraphRewriter._options). It does those it can by
    itself from the rules, and asks for the rest."""

    def __init__(self, lib, rules):
        from ..angles import MAX_SYMBOLS
        self.lib, self.handle, self.rules = lib, lib.shapes_new(), rules
        if rules is not None:
            lib.shapes_rules(self.handle, rules.handle, MAX_SYMBOLS)

    def __del__(self):
        self.lib.shapes_free(self.handle)


def _op_of(kind, a, b, form=()):
    """The op tuple of the library's (kind, arguments, angle)."""
    name = KINDS[kind]
    args = (a, b)[:len(ALL_ARGS[name])]
    return (name, *args, form) if name in ANGLE_ARGS else (name, *args)


class NativeSearch:
    """The compiled pass for one SearchRewriter.rewrite_items call. It asks the rewriter for the rules of a
    local piece (_options) and for what the search needs to know about an op (_proto)."""

    def __init__(self, lib, rewriter, max_bits):
        self.lib, self.rewriter = lib, rewriter
        self.ops, self.numbers, self.opaque, self.moves, self.error = [], {}, {}, {}, None
        self.sorted, self.keys = [], []             # the ops in Python's order, and their order keys
        shapes = rewriter._local_options.get("native")
        if shapes is None:
            shapes = rewriter._local_options["native"] = Shapes(lib, _rules(lib, rewriter))
        self.shapes = shapes                        # and the callbacks: kept alive as long as the library uses them
        self.callbacks = ASK(self._ask), MAKE(self._make)
        self.handle = lib.search_new(rewriter.max_ops, rewriter.max_qubits, max_bits, rewriter.reopen, rewriter.scan,
                                     rewriter.max_depth, rewriter.alt_strict, shapes.handle, *self.callbacks)
        if self.handle and rewriter._pairs is not None:
            pairs = [x for pair in rewriter._pairs for x in pair]
            lib.search_pairs(self.handle, _ints(pairs), len(pairs) // 2)

    def close(self):
        if self.handle:
            self.lib.search_free(self.handle)
            self.handle = None

    def _add(self, p):
        writes = bytes(not w & 1 or w >> 1 in p.writes for w in p.wires)
        op = p.op
        sets = op[2] if op is not None and op[0] == "measure" and op[2] not in p.reads else -1
        self.ops.append(p)
        form = op[-1] if op is not None and op[0] in ANGLE_ARGS else ()
        args = ((0, 0) if op is None else (*op[1:1 + len(ALL_ARGS[op[0]])], 0))[:2]
        return self.lib.search_proto(
            self.handle, _ints(p.wires), writes, len(p.wires), _ints([w for w, _ in p.waits]), _longs([x for _, x in p.waits]),
            len(p.waits), _ints(p.upd), len(p.upd), p.ps, p.serial, p.weight, p.is_reset + 2 * (op is None), sets,
            0 if op is None else _KIND[op[0]], *args, _ints([x for x, _ in form]), _doubles([x for _, x in form]), len(form))

    def number(self, p):
        """The library's number of a matchable instruction."""
        n = self.numbers.get(p.op)
        if n is None:
            n = self.numbers[p.op] = self._add(p)
            i = bisect_left(self.sorted, p.op)
            lo = self.keys[i - 1] if i else 0
            hi = self.keys[i] if i < len(self.keys) else 1 << 62
            self.sorted.insert(i, p.op)
            self.keys.insert(i, (lo + hi) // 2)
            if hi - lo < 2:                          # no room between the neighbours: space all of them evenly
                step = (1 << 62) // (len(self.keys) + 1)
                self.keys = [step * (k + 1) for k in range(len(self.keys))]
                for o, key in zip(self.sorted, self.keys):
                    self.lib.search_order(self.handle, self.numbers[o], key)
            else:
                self.lib.search_order(self.handle, n, self.keys[i])
        return n

    def _make(self, kind, a, b, symbols, factors, terms):
        try:
            return self.number(self.rewriter._proto(_op_of(kind, a, b, tuple([(symbols[i], factors[i]) for i in range(terms)]))))
        except BaseException as e:                   # an exception cannot cross the library: raised again in run
            self.error = e
            return -1

    def _ask(self, shape):
        try:
            local, code = [], shape
            while code > 1:
                op = _op_of(code >> 6 & 15, code >> 3 & 7, code & 7)
                local.append(op[:-1] if op[0] in ANGLE_ARGS else op)
                code >>= 10
            for rhs, dead, alt in self.rewriter._options(tuple(reversed(local))):
                ops, terms = [], []
                for op in rhs:
                    form = op[-1] if op[0] in ANGLE_ARGS else ()
                    ops += [_KIND[op[0]], *(*op[1:1 + len(ALL_ARGS[op[0]])], 0)[:2], len(form)]
                    terms += form
                self.lib.shape_option(self.shapes.handle, shape, _ints(ops), len(rhs), _ints([x for x, _ in terms]),
                                      _doubles([x for _, x in terms]), -1 if dead is None else dead, alt)
            return 1
        except BaseException as e:
            self.error = e
            return 0

    def _move(self, number):
        """The rewriter's _Move for one of the library's."""
        mv = self.moves.get(number)
        if mv is None:
            codes, option = (ctypes.c_int * 6)(), ctypes.c_int()
            n = self.lib.search_move(self.handle, number, codes, ctypes.byref(option))
            mv = self.rewriter._replacements(tuple([self.ops[codes[i]].op for i in range(n)]), option.value)[0]
            self.moves[number] = mv
        return mv

    def run(self, base, order, cuts, result=True):
        """One pass over the entries `base` taken in `order`, cut into windows. Returns (end, serial, weight),
        the rewrites as (ids of the set, move, ids of its right side), an id below len(base) being a position
        in base, and the final circuit's _Protos; the last two only with `result`."""
        numbers, used = [], set()
        for i, e in enumerate(base):
            p = e.p
            if p.op is not None:
                numbers.append(self.number(p))
                continue
            key = id(p.item.inst)                    # one instruction keeps its number from pass to pass
            n = self.opaque.get(key)
            if n is None or n in used:
                n = self.opaque[key] = self._add(p)
            used.add(n)
            self.lib.search_order(self.handle, n, i - (1 << 40))         # before every op, in the list's order
            numbers.append(n)
        n, out = len(base), (ctypes.c_int64 * 7)()
        if not self.lib.search_pass(self.handle, _ints([numbers[i] for i in order]), _ints(order), n, _ints(cuts), len(cuts), out):
            raise self.error
        self.states = out[3]
        if not result:
            return (out[0], out[1], out[2]), None, None
        heads, ids, circuit = (ctypes.c_int * (3 * out[4]))(), (ctypes.c_int * out[5])(), (ctypes.c_int * out[6])()
        self.lib.search_result(self.handle, heads, ids, circuit)
        rewrites, at = [], 0
        for k in range(out[4]):
            move, a, b = heads[3 * k:3 * k + 3]
            rewrites.append((ids[at:at + a], self._move(move), ids[at + a:at + a + b]))
            at += a + b
        return (out[0], out[1], out[2]), rewrites, [self.ops[x] for x in circuit]
