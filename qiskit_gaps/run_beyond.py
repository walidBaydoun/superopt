"""Run battery2 (control-flow, classical-expression, loop, box, store patterns) against
Qiskit optimization level 3. Every rewrite is proven first with dynsim2, and Qiskit's
output is checked to still be equivalent."""
import csv
import warnings

from qiskit import transpile

from battery2 import CASES
from dynsim2 import equivalent_program, equivalent_rule

warnings.filterwarnings("ignore")
BASIS = ["h", "s", "sdg", "x", "z", "cx", "cz", "measure", "reset",
         "if_else", "switch_case", "for_loop", "while_loop", "box"]
KEYS = ("2q", "1q", "meas", "reset", "cond", "cf", "store")


def cost(circ, branch=False, mult=1):
    c = dict.fromkeys(KEYS, 0)

    def add(d, k):
        for key in KEYS:
            c[key] += d[key] * k

    for inst in circ.data:
        op = inst.operation
        name = op.name
        if name in ("barrier", "delay"):
            continue
        if name in ("if_else", "switch_case", "while_loop"):
            c["cf"] += mult
            for blk in op.blocks:
                if blk is not None:
                    add(cost(blk, True), mult)
            continue
        if name == "for_loop":
            c["cf"] += mult
            add(cost(op.blocks[0], branch), mult * len(op.params[0]))
            continue
        if name == "box":
            c["cf"] += mult
            add(cost(op.blocks[0], branch), mult)
            continue
        if name == "store":
            c["store"] += mult
        elif name == "measure":
            c["meas"] += mult
        elif name == "reset":
            c["reset"] += mult
        elif op.num_qubits == 2:
            c["2q"] += mult
        elif op.num_qubits == 1:
            c["1q"] += mult
        if branch and name != "store":
            c["cond"] += mult
    return c


def fmt(c):
    return " ".join(f"{k}={v}" for k, v in c.items() if v) or "(empty)"


def main():
    rows = []
    for cid, group, n, m, lhs, rhs, mode, disc, kind, note, dq in CASES:
        eq = (lambda a, b_: equivalent_rule(a, b_, n, m, disc, dq)) if mode == "rule" else \
             (lambda a, b_: equivalent_program(a, b_, n, m))
        assert eq(lhs, rhs), f"{cid}: rewrite is NOT valid"
        best = None
        err = ""
        for seed in range(5):
            try:
                out = transpile(lhs, basis_gates=BASIS, optimization_level=3, seed_transpiler=seed)
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:90]}"
                break
            assert eq(lhs, out), f"{cid}: Qiskit output not equivalent (seed {seed})!"
            oc = cost(out)
            if best is None or sum(oc.values()) < sum(best.values()):
                best = oc
        lc, rc = cost(lhs), cost(rhs)
        if err:
            verdict = "Qiskit ERROR"
        elif all(best[k] <= rc[k] for k in KEYS):
            verdict = "found"
        elif best == lc:
            verdict = "MISSED (no change)"
        else:
            verdict = "MISSED (partial)"
        rows.append(dict(id=cid, group=group, kind=kind, mode=mode, note=note, lhs=fmt(lc),
                         rhs=fmt(rc), qiskit_o3=(err or fmt(best)), verdict=verdict))
        print(f"{cid:3} {kind:5} {verdict:19} lhs[{fmt(lc)}] -> rhs[{fmt(rc)}]  qiskit[{err or fmt(best)}]\n      {note}")
    with open("results_beyond.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
