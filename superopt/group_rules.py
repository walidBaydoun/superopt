
import argparse
import json
from collections import defaultdict
from pathlib import Path


def freeze(circuit):
    return tuple(map(tuple, circuit))


def group_rules(rules):

    parent = {}

    def find(x):
        parent.setdefault(x, x)

        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]

        return x

    for rule in rules:

        d = rule["discard"]
        lhs = (d, freeze(rule["lhs"]))
        rhs = (d, freeze(rule["rhs"]))

        parent[find(lhs)] = find(rhs)

    members = defaultdict(list)

    for node in parent:
        members[find(node)].append(node[1])

    rule_ids = defaultdict(list)

    for i, rule in enumerate(rules):
        node = (
            rule["discard"],
            freeze(rule["lhs"])
        )
        rule_ids[find(node)].append(i)

    groups = []

    for i, (root, circuits) in enumerate(members.items()):

        groups.append({
            "group_id": i,
            "discard": root[0],
            "members": sorted(circuits),
            "rule_ids": rule_ids[root]
        })

    return {"groups": groups}


def signature(group):
    return (
        group["discard"],
        frozenset(freeze(c) for c in group["members"]),
        frozenset(group["rule_ids"])
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rules",
        default="experiments/rules/rules.json"
    )

    parser.add_argument(
        "--out",
        default="experiments/rules/ecc_groups_rebuilt.json"
    )

    parser.add_argument("--reference", default=None)

    args = parser.parse_args()

    rules = json.loads(Path(args.rules).read_text())
    result = group_rules(rules)

    groups = result["groups"]

    print("Rules:", len(rules))
    print("ECC groups:", len(groups))

    print("Implicit transformations:", sum(
        len(g["members"]) * (len(g["members"]) - 1)
        for g in groups
    ))

    if args.reference:
        reference = json.loads(
            Path(args.reference).read_text()
        )

        assert {
            signature(g) for g in groups
        } == {
            signature(g) for g in reference["groups"]
        }, "ECC partition mismatch"

        print("ECC partition verified against original")

    Path(args.out).write_text(
        json.dumps(result, separators=(",", ":"))
    )


if __name__ == "__main__":
    main()
