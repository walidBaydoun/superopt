"""Rule extraction: verified, cost-reducing rewrite rules -> rules.json.

Steps
-----
1. Fingerprint every circuit of length 0..max_len and group equal fingerprints
   (enumerate.py).
2. Inside each group, sort members by weighted cost, then length.
3. For every canonical circuit A (one per relabeling orbit) of length >= 2,
   walk the cheaper members of its group in that order and verify each against A
   exactly (verifier.py). The first verified match is A's best rewrite.
4. Classify the rule A -> B using the primary costs (CX, measurements, conditional
   ops) and the secondary costs (single-qubit gates, resets):
     pure      : no primary cost goes up and at least one goes down
                 (the rules of the problem statement; Table I)
     secondary : primary costs unchanged; no secondary cost goes up and one goes down
     trade     : anything else; kept because the weighted cost drops.
   If the best rewrite is not pure, keep scanning for the best *pure* rewrite too.
5. Context-dependent rules: repeat with classical bit c discarded at the output.
   Such a rule is kept only if it beats every rule that holds without discarding.
6. Mark a rule redundant when a contiguous window of its left side is itself the
   left side of a smaller plain rule (up to relabeling). Table I shows raw and
   minimal (non-redundant) counts.

Costs
-----
cost = (CX gates, measurements, conditional ops, single-qubit gates, resets, copies).
Rewrites are ranked by a simple error model: each count is weighted by its error
rate on IBM Kingston (superopt/kingston.py, calibration snapshot 2026-04-15):
CX 0.18% (one CZ), measurement 0.95%, single-qubit gate 0.024% (medians);
conditional op 0.42% = decoherence while waiting the 600 ns feed-forward,
1 - exp(-T_FF/T2) with the median T2; reset 0.95%, like a measurement (on
Kingston a reset takes 2312 ns vs 2280 ns for a measurement); classical copy
0.42%, like a conditional (assumed 600 ns, see kingston.py). The weights are a parameter.
"""
import argparse
import json
import time
from collections import Counter

import numpy as np

from .circuit import N_CLBITS
from .kingston import rule_weights
from .enumerate import COST_KEYS, PRIMARY, SECONDARY, Alphabet, circuit_depth, fingerprints, group_ids
from .semantics import count_h
from .verifier import discard_matrix, exact_channel_pair
from .zeta8 import pair_equal

WEIGHTS = rule_weights()   # error rates in %, IBM Kingston medians, see docstring
KINDS = ("pure", "secondary", "trade")
_P = [COST_KEYS.index(k) for k in PRIMARY]
_S = [COST_KEYS.index(k) for k in SECONDARY]


def _costs(alpha, rows):
    valid = rows >= 0
    c = alpha.cost[np.where(valid, rows, 0)] * valid[..., None]
    return c.sum(axis=1)                                   # (N, len(COST_KEYS))


def _canonical_flags(alpha, rows, lens):
    flags = np.zeros(len(rows), dtype=bool)
    for L in np.unique(lens):
        sel = lens == L
        flags[sel] = True if L == 0 else alpha.canonical_mask(rows[sel][:, :L])
    return flags


def _order_keys(alpha, rows, lens):
    key = np.zeros(len(rows), dtype=np.int64)
    for L in np.unique(lens):
        sel = lens == L
        if L:
            key[sel] = alpha.keys(rows[sel][:, :L])
    return key


def _dominates(rhs, lhs):
    return all(r <= l for r, l in zip(rhs, lhs)) and any(r < l for r, l in zip(rhs, lhs))


def classify(cost_rhs, cost_lhs):
    """'pure', 'secondary' or 'trade' for a rewrite with these cost vectors (COST_KEYS order)."""
    pr, pl = [cost_rhs[i] for i in _P], [cost_lhs[i] for i in _P]
    if _dominates(pr, pl):
        return "pure"
    sr, sl = [cost_rhs[i] for i in _S], [cost_lhs[i] for i in _S]
    if list(pr) == list(pl) and _dominates(sr, sl):
        return "secondary"
    return "trade"


class _Search:
    """Fingerprints, groups and sorted members for one setting (plain or one discarded bit)."""

    def __init__(self, alpha, max_len, weights, discard, log):
        t = time.time()
        D = None if discard is None else discard_matrix(discard).toarray()
        self.rows, self.lens, fp = fingerprints(alpha, max_len, discard_matrix=D)
        self.groups = group_ids(fp)
        self.costs = _costs(alpha, self.rows)
        self.w = self.costs @ np.array([weights[k] for k in COST_KEYS])
        self.order = np.lexsort((_order_keys(alpha, self.rows, self.lens), self.lens,
                                 self.w, self.groups))
        g_sorted = self.groups[self.order]
        starts = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1]])
        self.bounds = np.r_[starts, len(g_sorted)]
        self.pos = np.empty(len(self.order), dtype=np.int64)        # position in sorted order
        self.pos[self.order] = np.arange(len(self.order))
        self.group_start = np.repeat(starts, np.diff(self.bounds))  # start of each sorted slot's group
        self.discard = discard
        self.alpha = alpha
        log(f"  fingerprints {'plain' if discard is None else f'discard c{discard}'}: "
            f"{len(self.rows):,} circuits, {self.groups.max() + 1:,} groups, {time.time() - t:.1f}s")
        self._cache = {}

    def channel(self, i):
        if i not in self._cache:
            c = self.alpha.decode(self.rows[i])
            m = exact_channel_pair(c)          # (A, B) = A + B w; B is None without T
            if self.discard is not None:
                m = tuple(None if x is None else discard_matrix(self.discard) @ x for x in m)
            if len(self._cache) >= 50_000:
                self._cache.clear()
            self._cache[i] = (m, count_h(c))
        return self._cache[i]

    def cheaper_equivalents(self, i):
        """Members of i's group that are cheaper than i, cheapest first, verified exactly."""
        p = self.pos[i]
        for q in range(self.group_start[p], p):
            j = self.order[q]
            if self.w[j] >= self.w[i]:
                break
            mi, ni = self.channel(i)
            mj, nj = self.channel(j)
            if pair_equal(mi, ni, mj, nj):
                yield j


def _entry(alpha, search, i, j, discard, kind):
    lhs = alpha.decode(search.rows[i])
    rhs = alpha.decode(search.rows[j])
    cl = dict(zip(COST_KEYS, map(int, search.costs[i])))
    cr = dict(zip(COST_KEYS, map(int, search.costs[j])))
    return {
        "lhs": [list(op) for op in lhs],
        "rhs": [list(op) for op in rhs],
        "size": len(lhs),
        "discard": discard,
        "cost_lhs": cl,
        "cost_rhs": cr,
        "kind": kind,
        "reduces": [k for k in COST_KEYS if cr[k] < cl[k]],
        "weighted_lhs": round(float(search.w[i]), 6),
        "weighted_rhs": round(float(search.w[j]), 6),
        "depth_lhs": circuit_depth(lhs),
        "depth_rhs": circuit_depth(rhs),
        "redundant": False,
    }


def _rules_for(alpha, search, i):
    """Best rewrite of circuit i, and best pure rewrite if the best is not pure."""
    out = []
    for j in search.cheaper_equivalents(i):
        kind = classify(search.costs[j], search.costs[i])
        if not out:
            out.append((j, kind))
            if kind == "pure":
                break
        elif kind == "pure":
            out.append((j, kind))
            break
    return out


def _orbit_duplicate(alpha, row, c):
    """(A, c) duplicates (A, c') with c' < c when a relabeling fixes A and maps c to c'."""
    for k, (_, cp) in enumerate(alpha.relabels):
        if np.array_equal(alpha.table[k][row], row) and cp[c] < c:
            return True
    return False


def extract(max_len=4, n_qubits=3, weights=WEIGHTS, discards=tuple(range(N_CLBITS)),
            min_len=2, log=print, gates="clifford"):
    """Find all verified cost-reducing rules up to max_len. Returns (rules, stats).

    gates="clifford" is the published 38-op alphabet; "clifford+t" adds T and T^dagger.
    """
    t0 = time.time()
    alpha = Alphabet(n_qubits, gates)
    log(f"alphabet: {alpha.n} ops on {n_qubits} qubits, {len(alpha.relabels)} relabelings")

    plain = _Search(alpha, max_len, weights, None, log)
    canon = _canonical_flags(alpha, plain.rows, plain.lens)
    candidates = np.flatnonzero(canon & (plain.lens >= min_len) & (plain.w > 0))
    log(f"  candidates (canonical, length >= {min_len}, cost > 0): {len(candidates):,}")

    rules = []
    best_plain_w = {}
    t = time.time()
    for i in candidates:
        found = _rules_for(alpha, plain, i)
        for j, kind in found:
            rules.append(_entry(alpha, plain, i, j, None, kind))
        best_plain_w[int(i)] = plain.w[found[0][0]] if found else plain.w[i]
    log(f"  plain rules: {len(rules):,} ({time.time() - t:.1f}s)")

    for c in discards:
        search = _Search(alpha, max_len, weights, c, log)
        # rows are enumerated in the same order in every setting, so indices line up
        n_before = len(rules)
        t = time.time()
        for i in candidates:
            row = plain.rows[i][: plain.lens[i]]
            for j, kind in _rules_for(alpha, search, i):
                if search.w[j] < best_plain_w[int(i)] and not _orbit_duplicate(alpha, row, c):
                    rules.append(_entry(alpha, search, i, j, c, kind))
        log(f"  rules with bit c{c} discarded: {len(rules) - n_before:,} ({time.time() - t:.1f}s)")

    _mark_redundant(alpha, rules)
    stats = summarize(rules)
    stats.update({"max_len": max_len, "n_qubits": n_qubits, "weights": weights,
                  "seconds": round(time.time() - t0, 1)})
    if gates != "clifford":
        stats["gates"] = gates
    log(f"done: {len(rules):,} rules in {stats['seconds']}s")
    return rules, stats


def _mark_redundant(alpha, rules):
    """A rule is redundant if a contiguous window of its lhs is a smaller plain rule's lhs."""
    plain_lhs = {tuple(map(tuple, r["lhs"])) for r in rules if r["discard"] is None}
    for r in rules:
        lhs = [tuple(op) for op in r["lhs"]]
        for length in range(2, len(lhs)):
            for start in range(len(lhs) - length + 1):
                window, _, _ = alpha.canonical(lhs[start:start + length])
                if window in plain_lhs:
                    r["redundant"] = True
                    break
            if r["redundant"]:
                break


def summarize(rules):
    """Counts for Table I: rules per size x cost class, raw and minimal, pure and trade."""
    table = Counter()
    for r in rules:
        ctx = "plain" if r["discard"] is None else "discard"
        for k in r["reduces"]:
            table[(r["size"], k, r["kind"], ctx, "raw")] += 1
            if not r["redundant"]:
                table[(r["size"], k, r["kind"], ctx, "minimal")] += 1
    return {
        "n_rules": len(rules),
        "by_kind": dict(Counter(r["kind"] for r in rules)),
        "by_size": dict(Counter(r["size"] for r in rules)),
        "n_redundant": sum(r["redundant"] for r in rules),
        "table": [{"size": s, "reduces": k, "kind": kd, "context": ctx, "count_type": ct, "count": n}
                  for (s, k, kd, ctx, ct), n in sorted(table.items())],
    }


def main():
    ap = argparse.ArgumentParser(description="Extract verified dynamic-circuit rewrite rules.")
    ap.add_argument("--max-len", type=int, default=4)
    ap.add_argument("--qubits", type=int, default=3)
    ap.add_argument("--out", default="experiments/rules/rules.json")
    ap.add_argument("--stats", default="experiments/rules/rules_stats.json")
    ap.add_argument("--gates", default="clifford", choices=["clifford", "clifford+t"])
    args = ap.parse_args()
    rules, stats = extract(max_len=args.max_len, n_qubits=args.qubits, gates=args.gates)
    with open(args.out, "w") as f:
        json.dump(rules, f)
    with open(args.stats, "w") as f:
        json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
