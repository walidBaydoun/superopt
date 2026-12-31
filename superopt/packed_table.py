"""A rule table with integer keys: the same lookups as load_rules' dictionary, in a tenth of
the memory, for tables of a million rules (five_ops.py).

A circuit over the table's alphabet (Alphabet(n_qubits), local wires) is the integer
offset[len] + its op indices read in base n_ops, the numbering of complete.Universe; a key
(canonical left side, discarded bit) is 3 * code + (0, 1 + bit). The value is the code of
the right side. ``get`` takes and returns what load_rules' dictionary holds, so Rewriter,
GraphRewriter and DynamicRulesPass accept either.
"""
import gzip
import json

import numpy as np

from .circuit import OP_ARGS
from .enumerate import Alphabet

def uses(codes, offsets, marked):
    """For every circuit code, whether the circuit has an operation i with marked[i]."""
    codes, marked, n = np.asarray(codes, dtype=np.int64), np.asarray(marked), len(marked)
    offsets = np.array([o for o in offsets if o < 2 ** 63], dtype=np.int64)          # the last ones can be larger than any code
    length = np.searchsorted(offsets, codes, side="right") - 1
    rest, found = codes - offsets[length], np.zeros(len(codes), bool)
    for step in range(int(length.max(initial=0))):
        found |= (step < length) & marked[rest % n]
        rest = rest // n
    return found


class PackedTable:
    def __init__(self, keys, values, n_qubits, gates="clifford+t"):
        self.alpha = Alphabet(n_qubits, gates)
        self.ops = list(self.alpha.ops)
        self.index = {tuple(op): i for i, op in enumerate(self.ops)}
        self.n_ops = len(self.ops)
        self.offsets = [0]
        for L in range(12):
            self.offsets.append(self.offsets[-1] + self.n_ops ** L)
        self.keys = np.asarray(keys, dtype=np.int64)
        self.values = np.asarray(values, dtype=np.int64)
        self._d = dict(zip(self.keys.tolist(), self.values.tolist()))
        self.n_qubits = n_qubits
        self.local_options = {}              # search_rewrite's lookups, per alternatives index
        self.native_rules = None             # native.Rules
        from .rewrite_pass import _GATES, T_GATES
        self.gate_names = _GATES | T_GATES if gates == "clifford+t" else set(_GATES)
        self.max_lhs_qubits = n_qubits        # canonical forms live in Alphabet(n_qubits)
        lengths = np.searchsorted(np.array(self.offsets), self.keys // 3, side="right") - 1
        self.max_ops = int(lengths.max()) if len(lengths) else 0

    # ----- encoding -----
    def _length(self, code):
        L = 0
        while self.offsets[L + 1] <= code:
            L += 1
        return L

    def encode(self, circuit):
        i = 0
        for op in circuit:
            i = i * self.n_ops + self.index[tuple(op)]
        return self.offsets[len(circuit)] + i

    def decode(self, code):
        L = self._length(code)
        i = code - self.offsets[L]
        return tuple(self.ops[(i // self.n_ops ** (L - 1 - j)) % self.n_ops] for j in range(L))

    @staticmethod
    def _qubits(circuit):
        return {a for op in circuit for kind, a in zip(OP_ARGS[op[0]], op[1:]) if kind == "q"}

    # ----- the dictionary interface the matchers use -----
    def get(self, key, default=None):
        lhs, d = key
        try:
            code = self.encode(lhs)
        except KeyError:
            return default
        v = self._d.get(3 * code + (0 if d is None else 1 + d))
        return default if v is None else (self.decode(v), None)

    def __len__(self):
        return len(self._d)

    def without(self, name):
        """The table without the rules whose right side has an operation `name` ("copy" for a device without copies of bits)."""
        keep = ~uses(self.values, self.offsets, [op[0] == name for op in self.ops])
        return PackedTable(self.keys[keep], self.values[keep], self.n_qubits, "clifford+t" if "t" in self.gate_names else "clifford")

    # ----- building and storing -----
    @classmethod
    def from_rules(cls, rules, n_qubits, use_discard=True):
        """From rule dictionaries, keeping the cheapest right side per key (as load_rules)."""
        alpha = Alphabet(n_qubits, "clifford+t")
        index = {tuple(op): i for i, op in enumerate(alpha.ops)}
        n_ops = len(alpha.ops)
        offsets = [0]
        for L in range(12):
            offsets.append(offsets[-1] + n_ops ** L)

        def enc(c):
            i = 0
            for op in c:
                i = i * n_ops + index[tuple(op)]
            return offsets[len(c)] + i

        best = {}
        for r in rules:
            if r["discard"] is not None and not use_discard:
                continue
            k = 3 * enc(r["lhs"]) + (0 if r["discard"] is None else 1 + r["discard"])
            if k not in best or r["weighted_rhs"] < best[k][1]:
                best[k] = (enc(r["rhs"]), r["weighted_rhs"])
        keys = np.array(sorted(best), dtype=np.int64)
        values = np.array([best[k][0] for k in keys.tolist()], dtype=np.int64)
        return cls(keys, values, n_qubits)

    @classmethod
    def from_file(cls, path, n_qubits, use_discard=True):
        if path.endswith(".npz"):
            z = np.load(path)
            keys, values = z["keys"], z["values"]
            if not use_discard:
                keep = keys % 3 == 0
                keys, values = keys[keep], values[keep]
            return cls(keys, values, int(z["n_qubits"]))
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            return cls.from_rules(json.load(fh), n_qubits, use_discard)

    def save(self, path):
        np.savez_compressed(path, keys=self.keys, values=self.values, n_qubits=self.n_qubits)
