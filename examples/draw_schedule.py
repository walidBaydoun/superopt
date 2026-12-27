"""Draw docs/figures/example_schedule.svg: the two schedules of compile_circuit.py on one time axis.

    python examples/draw_schedule.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from compile_circuit import ROOT, build, compile_both, hw  # noqa: E402

INK, SOFT, LINE, WAIT = "#0b0b0b", "#52514e", "#e1e0d9", "#d9d8d2"
KINDS = {"Gates": "#2a78d6", "Measurement": "#1baf7a", "Waiting for a measured bit": WAIT}


def schedule(circuit):
    """[(kind, program qubit, start, end)] in us, by the rules of hardware.duration for circuits like this one."""
    qubit_end, bit_end, bars = {}, {}, []
    where = {p: v for v, p in enumerate(circuit.layout.final_index_layout())}
    for inst in circuit.data:
        op, qs = inst.operation, [circuit.find_bit(q).index for q in inst.qubits]
        start = max(qubit_end.get(q, 0.0) for q in qs)
        if op.name == "if_else":
            ready = max(bit_end[c] for c in inst.clbits) + hw.T_FF
            bars += [("Waiting for a measured bit", where[q], start, ready) for q in qs]
            start = max(start, ready)
            end = start + sum(hw._dur(i.operation.name, qs) for i in op.blocks[0].data)
        else:
            end = start + hw._dur(op.name, qs)
        if op.name == "measure":
            bit_end[inst.clbits[0]] = end
        if end > start:
            bars += [("Measurement" if op.name == "measure" else "Gates", where[q], start, end) for q in qs]
        qubit_end.update((q, end) for q in qs)
    assert abs(max(qubit_end.values()) - hw.duration(circuit)) < 1e-12
    return [(kind, q, 1e6 * a, 1e6 * b) for kind, q, a, b in bars]


def draw(results, path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.hashsalt": "superopt"})
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.9), sharex=True, facecolor="white")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.85, bottom=0.11, hspace=0.42)
    for ax, name, (circuit, seconds) in zip(axes, ("Qiskit, highest optimization level", "This compiler"), results):
        for kind, q, a, b in schedule(circuit):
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
    draw(compile_both(build()), out)
    print("Wrote", out)
