"use strict";
{
const $ = id => document.getElementById(id);
const make = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const OWN = "own", PATIENCE = 15000;           // ms before a ready example shows its saved result instead of waiting for the server
const START = `OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[3] c;

h q[0];
cx q[0], q[1];
cx q[1], q[2];
c = measure q;
`;
let examples = [], chosen = null, own = START, run = 0, shown = null, frame = 0;

// ---- the circuit as a drawing ----
const svg = (tag, attrs = {}, text) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  return e;
};
function draw(program) {
  const box = $("drawing");
  box.hidden = !program;
  if (!program) return box.replaceChildren();
  const H = 38, y = q => 24 + H * q;
  const wide = program.columns.map(c => Math.max(38, ...c.map(g => g.name === "MEASURE" || g.name === "RESET" ? 44 : 16 + 9 * g.name.length)));
  const W = 34 + wide.reduce((a, b) => a + b, 0) + 10;
  const root = svg("svg", { width: W, height: 48 + H * (program.qubits - 1) });
  for (let q = 0; q < program.qubits; q++) root.append(svg("text", { x: 12, y: y(q), class: "small" }, "q" + q), svg("line", { x1: 28, x2: W, y1: y(q), y2: y(q), class: "wire" }));
  let left = 34;
  program.columns.forEach((column, i) => {
    const x = left + wide[i] / 2;
    left += wide[i];
    for (const g of column) {
      const part = svg("g", g.if ? { class: "if" } : {}), all = [...g.on, ...g.controls], low = Math.min(...g.on), high = Math.max(...g.on), w = wide[i] - 8;
      if (all.length > 1) part.append(svg("line", { x1: x, x2: x, y1: y(Math.min(...all)), y2: y(Math.max(...all)), class: "link" }));
      for (const q of g.controls) part.append(svg("circle", { cx: x, cy: y(q), r: 4.5, class: "dot" }));
      if (g.name === "X" && g.controls.length) {
        part.append(svg("circle", { cx: x, cy: y(low), r: 11, class: "plus" }), svg("path", { d: `M${x - 11} ${y(low)}h22M${x} ${y(low) - 11}v22`, class: "arc" }));
      } else if (g.name === "Z" && g.controls.length) {
        part.append(svg("circle", { cx: x, cy: y(low), r: 4.5, class: "dot" }));
      } else if (g.name === "SWAP") {
        for (const q of g.on) part.append(svg("path", { d: `M${x - 6} ${y(q) - 6}l12 12m0-12l-12 12`, class: "arc" }));
      } else {
        part.append(svg("rect", { x: x - w / 2, y: y(low) - 14, width: w, height: y(high) - y(low) + 28, rx: 4, class: "box" }));
        if (g.name === "MEASURE") part.append(svg("path", { d: `M${x - 9} ${y(low) + 5}a9 9 0 0 1 18 0M${x} ${y(low) + 5}l6-11`, class: "arc" }));
        else part.append(svg("text", { x, y: (y(low) + y(high)) / 2 }, g.name === "RESET" ? "|0⟩" : g.name));
      }
      const title = svg("title", {}, `${g.name.toLowerCase()} on qubit ${all.join(", ")}${g.if ? ", only if the measured bit says so" : ""}`);
      part.append(title);
      root.append(part);
    }
  });
  box.replaceChildren(root);
}

// ---- the two timelines ----
const us = t => t.toFixed(2) + " µs";
function chart(id, version, end) {
  const box = $(id).querySelector(".chart");
  if (!version) return box.replaceChildren(make("p", "empty", id === "after" ? "The faster version appears here" : "Qiskit’s version appears here"));
  const names = make("div", "names"), lanes = make("div", "lanes"), axis = make("div", "axis"), at = t => 100 * t / end + "%";
  for (const { qubit, bars } of version.rows) {
    names.append(make("div", "q", "qubit " + qubit));
    const track = make("div", "track"), wait = make("div", "wait idle");
    wait.style.left = at(bars[0][2]);
    wait.style.width = at(bars.at(-1)[3] - bars[0][2]);
    track.append(wait);
    for (const [kind, name, from, to] of bars) {
      const bar = make("div", "bar " + kind);
      bar.style.left = at(from);
      bar.style.width = at(to - from);
      bar.tip = [name, `${from.toFixed(3)} to ${to.toFixed(3)} µs`];
      track.append(bar);
    }
    lanes.append(track);
  }
  const step = [0.5, 1, 2, 5, 10, 20, 50, 100, 200].find(s => end / s <= 8) ?? 500;
  for (let t = 0; t <= end * 0.96; t += step) { const tick = make("span", "", t ? String(t) : "0 µs"); tick.style.left = at(t); axis.append(tick); }
  const cover = make("div", "cover");
  cover.append(make("i"));
  cover.firstChild.hidden = true;
  lanes.append(cover);
  box.replaceChildren(names, lanes, axis);
}
function upTo(id, version, end, t) {
  const line = $(id).querySelector(".cover i");
  line.hidden = t >= version.time;
  line.style.left = 100 * t / end + "%";
  $(id).querySelector("output").textContent = us(Math.min(t, version.time));
}
function play(result, done) {
  cancelAnimationFrame(frame);
  const end = Math.max(result.before.time, result.after.time) * 1.02, longest = Math.max(result.before.time, result.after.time);
  const set = t => { upTo("before", result.before, end, t); upTo("after", result.after, end, t); };
  if (calm.matches) { set(Infinity); return done(); }
  let from;
  const tick = now => {
    from ??= now;
    const t = longest * (now - from) / 3200;
    set(t);
    if (t < longest) frame = requestAnimationFrame(tick); else done();
  };
  set(0);
  frame = requestAnimationFrame(tick);
}

// ---- results ----
function clear(result) {
  cancelAnimationFrame(frame);
  shown = null;
  $("number").textContent = "?";
  $("claim").textContent = "Press Optimize to see how much sooner this circuit can finish.";
  $("check").textContent = $("note").textContent = "";
  for (const id of ["again", "copy", "numbers"]) $(id).hidden = true;
  for (const id of ["before", "after"]) $(id).querySelector("output").textContent = "";
  chart("after");
  if (result) { chart("before", result.before, result.before.time * 1.02); $("before").querySelector("output").textContent = us(result.before.time); } else chart("before");
}
function words(result) {
  const { before, after } = result, saved = 100 * (1 - after.time / before.time), some = Math.round(saved) >= 1;
  $("number").textContent = Math.round(saved) + "%";
  $("claim").textContent = some ? "shorter estimated run time on IBM Kingston" : "shorter: Qiskit’s version of this circuit is already about as short as superopt can make it";
  $("check").textContent = result.checked ? "✓ Output checked: an exact simulation of both gives the same answers" : "Not checked: this circuit is too large or unusual for the exact simulation";
  const more = after.two > before.two, notes = [`Two-qubit gates: ${before.two} before, ${after.two} after.` + (more ? " The shorter version uses more of them, and each one can cause an error, so shorter does not have to mean more accurate here." : "")];
  if (result.conditional && !result.kept) notes.push("The optimizer replaced the steps that wait for a measured bit with gates, so nothing waits.");
  if (result.measured) notes.push("Your circuit measured nothing, so a measurement of every qubit was added at the end.");
  $("note").textContent = notes.join(" ");
}
function show(result) {
  shown = result;
  if (result.checked === false) {
    clear();
    draw(result.program);
    $("status").className = "bad";
    $("status").textContent = "The optimized circuit failed the check, so it is not shown. This is a mistake in the optimizer.";
    return;
  }
  draw(result.program);
  const top = $("verdict").getBoundingClientRect().top;      // on a phone the result is below the button
  if (top < 0 || top > innerHeight * 0.6) $("verdict").scrollIntoView({ behavior: calm.matches ? "auto" : "smooth", block: "start" });
  const end = Math.max(result.before.time, result.after.time) * 1.02;
  chart("before", result.before, end);
  chart("after", result.after, end);
  $("numbers").querySelector("tbody").replaceChildren(...[["Before", result.before], ["After", result.after]].flatMap(([name, version]) => version.rows.flatMap(({ qubit, bars }) => bars.map(([, op, from, to]) => {
    const row = make("tr");
    row.append(...[name, qubit, op, from.toFixed(3), to.toFixed(3)].map(v => make("td", "", String(v))));
    return row;
  }))));
  $("claim").textContent = "Playing both versions …";
  $("number").textContent = "…";
  $("check").textContent = $("note").textContent = "";
  play(result, () => { words(result); for (const id of ["again", "copy", "numbers"]) $(id).hidden = false; });
}

// ---- asking the server ----
async function ask(text, saved) {
  const stop = new AbortController(), timer = saved && setTimeout(() => stop.abort(), PATIENCE);
  try {
    const answer = await fetch("api/optimize", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ qasm: text }), signal: stop.signal });
    const found = await answer.json();
    if (answer.ok) return { result: found, live: true };
    if (typeof found.error !== "string") throw new Error("not our server");
    if (!saved || answer.status === 400) return { error: found.error };
  } catch {
    if (!saved) return { error: "The server that compiles pasted circuits cannot be reached right now. The ready examples still work." };
  } finally {
    clearTimeout(timer);
  }
  return { result: saved, live: false };
}
async function optimize() {
  const text = $("qasm").value, id = ++run, saved = examples.find(e => e.qasm === text)?.result, start = performance.now();
  if (!text.trim()) { $("status").className = "bad"; $("status").textContent = "Paste a circuit first."; return; }
  $("go").disabled = true;
  $("status").className = "";
  const clock = () => { $("status").textContent = `Trying many versions … ${((performance.now() - start) / 1000).toFixed(0)} s`; };
  clock();
  const timer = setInterval(clock, 1000), { result, error, live } = await ask(text, saved);
  clearInterval(timer);
  if (id !== run) return;                       // another circuit was chosen in the meantime
  $("go").disabled = false;
  if (error) { clear(); $("status").className = "bad"; $("status").textContent = error; return; }
  $("status").textContent = live ? `Found in ${result.seconds.toFixed(1)} s.` : `Saved result: the server is asleep or busy, so this is the run of this example from before, which took ${result.seconds.toFixed(1)} s.`;
  show(result);
}

// ---- choosing ----
function choose(id) {
  if (chosen === OWN) own = $("qasm").value;
  run++;
  chosen = id;
  const example = examples.find(e => e.id === id);
  for (const b of $("choices").children) b.setAttribute("aria-pressed", b.dataset.id === id);
  $("about").textContent = example ? example.about : "Write or paste a small circuit. It is compiled on the server and not stored on disk.";
  $("qasm").value = example ? example.qasm : own;
  $("code").open = !example;
  $("go").disabled = false;
  $("status").className = $("status").textContent = "";
  draw(example?.result.program);
  clear(example?.result);
}
function edited() {
  if (chosen === OWN) { if (shown) { clear(); draw(); } return; }
  own = $("qasm").value;                        // changing an example makes it the visitor's own circuit
  chosen = null;
  const at = $("qasm").selectionStart;
  choose(OWN);
  $("qasm").setSelectionRange(at, at);
}

const tip = make("div");
tip.id = "tip";
tip.hidden = true;
document.body.append(tip);
document.addEventListener("pointermove", e => {
  const bar = e.target.closest?.(".bar");
  tip.hidden = !bar;
  if (!bar) return;
  tip.replaceChildren(make("b", "", bar.tip[0]), bar.tip[1]);
  tip.style.left = Math.max(8, Math.min(e.clientX + 12, innerWidth - tip.offsetWidth - 8)) + "px";
  tip.style.top = Math.max(8, e.clientY - tip.offsetHeight - 12) + "px";
});
$("go").addEventListener("click", optimize);
$("again").addEventListener("click", () => shown && play(shown, () => {}));
$("qasm").addEventListener("input", edited);
$("copy").addEventListener("click", async () => {
  const button = $("copy"), label = "Copy the optimized circuit";
  try { await navigator.clipboard.writeText(shown.qasm); button.textContent = "Copied as OpenQASM 3"; } catch { button.textContent = "The browser did not allow copying"; }
  setTimeout(() => { button.textContent = label; }, 2000);
});

(async () => {
  const inside = $("examples");                 // the preview without a server carries them in the page
  try { examples = inside ? JSON.parse(inside.textContent) : await (await fetch("examples.json")).json(); } catch { examples = []; }
  for (const { id, title } of [...examples, { id: OWN, title: "Paste your own" }]) {
    const button = make("button", "", title);
    button.type = "button";
    button.dataset.id = id;
    button.addEventListener("click", () => choose(id));
    $("choices").append(button);
  }
  choose(examples.length ? examples[0].id : OWN);
})();
}
