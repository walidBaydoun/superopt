"""Re-prove every entry of the complete runtime tables with the exact verifier.

The tables come from the class partition (space.py channels). Each entry lhs -> rhs
(with its discarded bit) is proved again by superopt.verifier.equivalent, which builds
channels from semantics.py (and Z[w] pairs for T), the same check ecc_dual.py applies
to the published tables.

    python experiments/v2/verify_tables.py [--workers 8]
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

FILES = [os.path.join(ROOT, "experiments", "v2", "rules", g, f)
         for g in ("clifford", "clifford_t") for f in ("ecc_weight_rules.json.gz", "ecc_kingston_rules.json.gz")]


def _check(chunk):
    from superopt.verifier import equivalent
    return [i for i, lhs, rhs, d in chunk if not equivalent(lhs, rhs, d)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = {}
    with get_context("spawn").Pool(args.workers) as pool:
        for path in FILES:
            t = time.time()
            with gzip.open(path, "rt") as fh:
                rules = json.load(fh)
            items = [(i, tuple(map(tuple, r["lhs"])), tuple(map(tuple, r["rhs"])), r["discard"])
                     for i, r in enumerate(rules)]
            chunks = [items[i:i + 2000] for i in range(0, len(items), 2000)]
            failed = [i for f in pool.imap(_check, chunks) for i in f]
            rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
            out[rel] = {"entries": len(rules), "failed": len(failed), "seconds": round(time.time() - t, 1)}
            print(f"  {rel}: {len(rules):,} entries, {len(failed)} failed ({time.time() - t:.0f}s)", flush=True)
    with open(os.path.join(HERE, "results", "verify_tables.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    assert all(v["failed"] == 0 for v in out.values())


if __name__ == "__main__":
    main()
