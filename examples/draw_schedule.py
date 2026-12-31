"""Draw docs/figures/example_schedule.svg: the two schedules of compile_circuit.py on one time axis.

    python examples/draw_schedule.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from compile_circuit import ROOT, build  # noqa: E402  (first: it finds superopt)
from superopt import optimize  # noqa: E402
from superopt.device_time import duration, gate_time  # noqa: E402
from superopt.feedforward_time import length  # noqa: E402
from superopt.kingston import TARGET  # noqa: E402

INK, SOFT, LINE, WAIT = "#0b0b0b", "#52514e", "#e1e0d9", "#d9d8d2"
KINDS = {"Gates": "#2a78d6", "Measurement": "#1baf7a", "Waiting": WAIT}


def schedule(circuit, seconds):
    """[(kind, program qubit, start, end)] in us. `seconds` is the time the compiler gave; the last bar must end there."""
    where = {p: v for v, p in enumerate(circuit.layout.final_index_layout())}
    target, free, bars = TARGET, {}, []
    if "if_else" in circuit.count_ops() or abs(duration(circuit, target) - seconds) > 1e-12:         # IBM's schedule
        total, items = length(circuit, target)
        steps = [(start, circuit.data[n]) for start, item in items for n in item.index]
    else:
        total, steps = duration(circuit, target), [(None, inst) for inst in circuit.data]
    assert abs(total - seconds) < 1e-12
    for start, inst in sorted(steps, key=lambda s: s[0] or 0.0):
        name, qs = inst.operation.name, [circuit.find_bit(q).index for q in inst.qubits]
        before = max(free.get(q, 0.0) for q in qs)
        start = before if start is None else start
        if name == "if_else":
            end = start + sum(gate_time(i.operation.name, qs, target) for i in inst.operation.blocks[0].data)
        else:
            end = start + gate_time(name, qs, target)
        end = min(end, total)                    # IBM's schedule counts a final measurement a little shorter
        if end > start:
            bars += [("Waiting", where[q], free[q], start) for q in qs if q in free and start - free[q] > 1e-12]
            bars += [("Measurement" if name == "measure" else "Gates", where[q], start, end) for q in qs]
            free.update((q, end) for q in qs)
    assert abs(max(free.values()) - total) < 1e-12
    return [(kind, q, 1e6 * a, 1e6 * b) for kind, q, a, b in bars]


def draw(results, path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.hashsalt": "superopt"})
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.9), sharex=True, facecolor="white")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.85, bottom=0.11, hspace=0.42)
    for ax, name, (circuit, seconds) in zip(axes, ("Qiskit, highest optimization level", "This compiler"), results):
        for kind, q, a, b in schedule(circuit, seconds):
            ax.barh(q, b - a, left=a, height=0.62, color=KINDS[kind], edgecolor="white", linewidth=0.5)
        end = seconds * 1e6
        ax.axvline(end, color=INK, linewidth=1.2)
        ax.text(end + 0.07, 2, f"{end:.2f} µs", va="center", fontsize=14, fontweight="bold", color=INK)
        ax.set_title(name, loc="left", fontsize=12, fontweight="bold", color=INK, pad=6)
        ax.set(yticks=range(5), yticklabels=[f"qubit {q}" for q in range(5)], ylim=(4.6, -0.6), xlim=(0, 6.7))
        ax.tick_params(length=0, colors=SOFT)
        ax.grid(axis="x", color=LINE, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[1].set_xlabel("Time on the chip model (µs)", color=SOFT)
    fig.legend(handles=[Patch(color=c, label=k) for k, c in KINDS.items()], loc="upper left", bbox_to_anchor=(0.08, 0.99),
               ncols=3, frameon=False, labelcolor=SOFT, handlelength=1, handleheight=1)
    fig.savefig(path, metadata={"Date": None})
    return fig


if __name__ == "__main__":
    out = ROOT / "docs/figures/example_schedule.svg"
    result = optimize(build())
    draw(((result.qiskit_circuit, result.qiskit_time), (result.circuit, result.time)), out)
    print("Wrote", out)
