
import argparse
import json

from functools import lru_cache
from pathlib import Path

from .circuit import OP_ARGS

from .enumerate import (
    Alphabet,
    COST_KEYS,
    circuit_cost,
    relabel_op
)

from .rules import WEIGHTS, classify
from .verifier import equivalent


MATCHABLE = {
    "h", "s", "x", "cx",
    "measure", "reset",
    "if_x", "if_z"
}


@lru_cache(maxsize=16384)
def info(circuit):

    costs = circuit_cost(circuit)

    weight = round(
        sum(
            WEIGHTS[k] * v
            for k, v in zip(COST_KEYS, costs)
        ),
        6
    )

    wires = frozenset(
        (kind, arg)

        for op in circuit

        for kind, arg in zip(
            OP_ARGS[op[0]],
            op[1:]
        )
    )

    return costs, weight, wires


def compile_ecc(groups):

    alpha = Alphabet()

    table = {}

    for group in groups:

        discard = group["discard"]

        members = [
            tuple(map(tuple, c))
            for c in group["members"]
        ]

        # Only use operations supported by the
        # current rewrite matcher
        members = [
            c for c in members
            if all(op[0] in MATCHABLE for op in c)
        ]

        # Find the cheapest member for each wire set
        candidates = {}

        for c in members:

            _, weight, wires = info(c)

            rank = (weight, len(c), c)

            if (
                wires not in candidates
                or rank < candidates[wires]
            ):

                candidates[wires] = rank

        ordered = sorted(
            (rank, wires)
            for wires, rank in candidates.items()
        )

        # Find a valid replacement for each member
        for lhs in members:

            if not 2 <= len(lhs) <= 4:
                continue

            lc, lw, ls = info(lhs)

            # The matcher must be able to locate
            # the discarded classical bit
            if (
                discard is not None
                and ("c", discard) not in ls
            ):
                continue

            for (rw, _, rhs), rs in ordered:

                # Require strict weighted improvement
                if rw >= lw:
                    break

                # No fresh quantum or classical wires
                if not rs.issubset(ls):
                    continue

                # Canonicalize the LHS and apply the
                # same relabeling to the RHS
                canon, d, (qp, cp) = alpha.canonical(
                    lhs, discard
                )

                mapped = tuple(
                    relabel_op(op, qp, cp)
                    for op in rhs
                )

                key = (canon, d)

                rank = (
                    rw,
                    len(mapped),
                    mapped
                )

                if (
                    key not in table
                    or rank < table[key][0]
                ):

                    rc = info(rhs)[0]

                    table[key] = (
                        rank,
                        {
                            "lhs": canon,

                            "rhs": mapped,

                            "discard": d,

                            "kind": classify(rc, lc),

                            "size": len(canon),

                            "weighted_lhs": lw,

                            "weighted_rhs": rw,

                            "ecc_group_id":
                                group["group_id"]
                        }
                    )

                break

    return [
        row
        for rank, row in table.values()
    ]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ecc",
        default="experiments/rules/ecc_groups.json"
    )

    parser.add_argument(
        "--out",
        required=True
    )

    args = parser.parse_args()

    with open(args.ecc) as f:

        groups = json.load(f)["groups"]

    rules = compile_ecc(groups)

    print(
        f"Compiled {len(rules):,} candidate rewrites",
        flush=True
    )

    # Exactly verify every generated transformation
    for i, rule in enumerate(rules, 1):

        if not equivalent(
            rule["lhs"],
            rule["rhs"],
            discard=rule["discard"]
        ):

            raise ValueError(
                f"Failed verification: {rule}"
            )

        if i % 10000 == 0 or i == len(rules):

            print(
                f"Verified {i:,}/{len(rules):,}",
                flush=True
            )

    target = Path(args.out)

    if (
        target.resolve() == Path(args.ecc).resolve()
        or target.name in {
            "rules.json",
            "rules_minimal.json",
            "ecc_groups.json"
        }
    ):

        raise ValueError(
            "Use a separate experimental output path"
        )

    target.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    target.write_text(
        json.dumps(
            rules,
            separators=(",", ":")
        )
    )

    print("Saved:", target)


if __name__ == "__main__":
    main()
