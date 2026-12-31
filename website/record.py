"""Write static/examples.json: the ready examples with their results, so that the page shows something before, or without, a server.

    python record.py
"""
import json
from pathlib import Path

import work

HERE = Path(__file__).resolve().parent
EXAMPLES = {
    "grover": ("Grover’s search", "Finds one marked entry among eight."),
    "adder": ("Adder", "Adds two numbers, for four inputs at once."),
    "teleportation": ("Teleportation", "Moves a qubit’s state with two measurements."),
    "qft": ("QFT", "The quantum Fourier transform, a building block of Shor’s algorithm."),
    "fourier": ("QFT with measurements", "The same transform, but each measured qubit steers the next ones."),
    "correction": ("Error correction", "Finds a flipped qubit and flips it back."),
    "secret": ("Secret string", "Almost nothing to gain: it is already short."),
}

if __name__ == "__main__":
    work.warm()
    out = []
    for name, (title, about) in EXAMPLES.items():
        text = (HERE / "examples" / f"{name}.qasm").read_text(encoding="utf-8")
        found = work.answer(text)
        assert found["checked"] is True, name
        out.append({"id": name, "title": title, "about": about, "qasm": text, "result": found})
        before, after = found["before"], found["after"]
        print(f"{name:14} {before['time']:.2f} -> {after['time']:.2f} us, {100 * (1 - after['time'] / before['time']):.0f}% shorter, two-qubit gates {before['two']} -> {after['two']}, {found['seconds']} s")
    (HERE / "static" / "examples.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
