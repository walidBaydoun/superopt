
from .circuit import OP_ARGS


# ==========================================
# 1. REMOVE COMMON PREFIX AND SUFFIX
# ==========================================

def core(rule):

    a = list(map(tuple, rule["lhs"]))
    b = list(map(tuple, rule["rhs"]))

    while a and b and a[0] == b[0]:

        a.pop(0)
        b.pop(0)

    while a and b and a[-1] == b[-1]:

        a.pop()
        b.pop()

    return a, b


# ==========================================
# 2. COST-EFFECT FAMILY
# ==========================================

def effect(rule):

    labels = []

    for key, value in sorted(
        rule["cost_lhs"].items()
    ):

        after = rule["cost_rhs"][key]

        if after < value:

            labels.append(key + "_down")

        elif after > value:

            labels.append(key + "_up")

    return "__".join(labels) or "no_count_change"


# ==========================================
# 3. NORMALIZED STRUCTURAL PATTERN
# ==========================================

def pattern_key(rule):

    a, b = core(rule)

    qmap = {}
    cmap = {}

    def normalize(ops):

        result = []

        for op in ops:

            args = []

            for kind, wire in zip(
                OP_ARGS[op[0]],
                op[1:]
            ):

                mapping = (
                    qmap if kind == "q" else cmap
                )

                args.append(
                    mapping.setdefault(
                        wire,
                        len(mapping)
                    )
                )

            result.append((op[0], *args))

        return tuple(result)

    lhs = normalize(a)
    rhs = normalize(b)

    d = rule["discard"]

    discard = (
        None if d is None
        else cmap.setdefault(d, len(cmap))
    )

    return lhs, rhs, discard


# ==========================================
# 4. RECOGNIZE SPECIFIC MECHANISMS
# ==========================================

def motif(a, b, d):

    # Discarded measurement
    if (
        len(a) == 1
        and not b
        and a[0][0] == "measure"
        and a[0][2] == d
    ):
        return "discarded_measurement_elimination"

    # Cancellation of identical operations
    if a and not b and len(set(a)) == 1:

        op = a[0][0]

        if op in {"h", "x", "cx"} and len(a) % 2 == 0:

            return "unitary_cancellation"

        if op == "s" and len(a) % 4 == 0:

            return "phase_cancellation"

        if op in {"if_x", "if_z"} and len(a) % 2 == 0:

            return "conditional_cancellation"

    # Repeated reset or measurement
    if len(a) == 2 and a[0] == a[1] and b == [a[0]]:

        if a[0][0] == "reset":

            return "repeated_reset"

        if a[0][0] == "measure":

            return "repeated_measurement"

    # Two operations reduced to one
    if len(a) == 2 and len(b) == 1:

        for i in (0, 1):

            keep = a[i]
            removed = a[1-i]

            if b[0] != keep:
                continue

            if keep[0] == "measure":

                q = keep[1]

                if removed == ("s", q):

                    return "phase_next_to_measurement"

                if (
                    removed[0] == "if_z"
                    and removed[2] == q
                ):

                    return "conditional_z_next_to_measurement"

                if (
                    removed[0] == "measure"
                    and removed[1] == q
                    and removed[2] == d
                ):

                    return "discarded_measurement_elimination"

            if keep[0] == "reset":

                q = keep[1]

                if i == 1 and (
                    removed in [
                        ("h", q),
                        ("s", q),
                        ("x", q)
                    ]
                    or (
                        removed[0] in {"if_x", "if_z"}
                        and removed[2] == q
                    )
                ):

                    return "gate_before_reset"

                if i == 0 and (
                    removed == ("s", q)
                    or (
                        removed[0] == "cx"
                        and removed[1] == q
                    )
                    or (
                        removed[0] == "if_z"
                        and removed[2] == q
                    )
                ):

                    return "known_zero_after_reset"

                if (
                    removed[0] == "measure"
                    and removed[1] == q
                    and removed[2] == d
                ):

                    return "discarded_measurement_elimination"

        if (
            a[0][0] == "measure"
            and a[1] == ("if_x", a[0][2], a[0][1])
            and b == [("reset", a[0][1])]
            and d == a[0][2]
        ):

            return "feedforward_to_reset"

    # Two operations transformed into two others
    if len(a) == 2 and len(b) == 2:

        if (
            a[0][0] == "measure"
            and a[1] == ("reset", a[0][1])
            and b == [
                a[0],
                ("if_x", a[0][2], a[0][1])
            ]
        ):

            return "reset_to_feedforward"

        if (
            b[0][0] == "measure"
            and b[1][0] == "if_x"
        ):

            q, c = b[0][1:]

            if b[1][1] == c:

                cx = ("cx", q, b[1][2])

                if a == [cx, b[0]] or a == [b[0], cx]:

                    return "quantum_to_classical_control"

        if (
            b[0][0] == "measure"
            and b[1][0] == "copy"
            and a[0] == b[0]
            and a[1][0] == "measure"
            and a[1][1] == a[0][1]
            and b[1][1:] == (a[0][2], a[1][2])
        ):

            return "measurement_to_copy"

    return "composite_or_unclassified"


def mechanism(rule):

    a = list(map(tuple, rule["lhs"]))
    b = list(map(tuple, rule["rhs"]))

    # Also examine patterns embedded in a
    # common prefix or suffix.
    for p in range(min(len(a), len(b)) + 1):

        if a[:p] != b[:p]:
            break

        for s in range(
            min(len(a)-p, len(b)-p) + 1
        ):

            if s and a[-s:] != b[-s:]:
                break

            aa = a[p:len(a)-s if s else len(a)]
            bb = b[p:len(b)-s if s else len(b)]

            label = motif(
                aa, bb, rule["discard"]
            )

            if label != "composite_or_unclassified":

                return label

    return "composite_or_unclassified"
