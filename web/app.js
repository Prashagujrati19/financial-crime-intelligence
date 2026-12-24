import { prepare, plan } from "./planner.js";
import * as chart from "./charts.js";

const $ = id => document.getElementById(id);
const root = document.documentElement;
const num = v => v.toLocaleString("en-US", { maximumFractionDigits: 0 });
const usd = v => v >= 1e6 ? `$${(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `$${num(v / 1e3)}K` : `$${num(v)}`;
const PLANS = [["overlap", "Count shared payments once"], ["value", "Best value per hour"], ["risk", "Highest risk first"]];
const BUDGETS = Array.from({ length: 39 }, (_, i) => 20 + i * 10);

const data = await (await fetch("data.json")).json();
await document.fonts.ready;
const model = prepare(data), { accounts: acc, tx } = data;
const state = { hours: 200, plan: "overlap", goal: "count", pick: null, result: null };

/* ---------- map ---------- */
const canvas = $("map"), ctx = canvas.getContext("2d"), tip = $("maptip");
const bounds = [Math.min(...acc.x), Math.max(...acc.x), Math.min(...acc.y), Math.max(...acc.y)];
const view = { k: 1, x: 0, y: 0 };
let size = [0, 0], colors = {};
const keyHeight = () => document.querySelector(".key").offsetHeight;   // the key covers the bottom strip

function readColors() {
  const s = getComputedStyle(root);
  for (const k of ["blue", "orange", "edge", "edge-ok", "edge-miss", "node", "ink", "map"]) colors[k] = s.getPropertyValue(`--${k}`).trim();
}
function fit(box = bounds, pad = 1.03, max = 40) {
  const [w, h] = size, room = h - keyHeight();
  view.k = Math.min(w / ((box[1] - box[0]) * pad || 1), room / ((box[3] - box[2]) * pad || 1), max);
  view.x = w / 2 - (box[0] + box[1]) / 2 * view.k;
  view.y = room / 2 - (box[2] + box[3]) / 2 * view.k;
}
function draw() {
  const [w, h] = size, r = devicePixelRatio || 1, { k, x, y } = view, res = state.result;
  if (!w || !res) return;
  ctx.setTransform(r, 0, 0, r, 0, 0);
  ctx.fillStyle = colors.map; ctx.fillRect(0, 0, w, h);
  const lw = Math.min(3, Math.max(0.8, k * 0.3));
  const strokes = (test, color, width) => {
    ctx.beginPath();
    tx.a.forEach((s, e) => {
      const d = tx.b[e];
      if (s === d || !test(e)) return;
      ctx.moveTo(acc.x[s] * k + x, acc.y[s] * k + y); ctx.lineTo(acc.x[d] * k + x, acc.y[d] * k + y);
    });
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
  };
  const c = res.covered, bad = tx.laundering;
  strokes(e => !c[e] && !bad[e], colors.edge, lw);
  strokes(e => c[e] && !bad[e], colors["edge-ok"], lw);
  strokes(e => !c[e] && bad[e], colors["edge-miss"], lw * 1.6);
  strokes(e => c[e] && bad[e], colors.orange, lw * 1.9);
  const blob = (i, rad) => { ctx.moveTo(acc.x[i] * k + x + rad, acc.y[i] * k + y); ctx.arc(acc.x[i] * k + x, acc.y[i] * k + y, rad, 0, 7); };
  const small = Math.min(5, Math.max(0.9, k * 0.22)), big = Math.min(9, Math.max(size[0] < 500 ? 1.8 : 3, k * 0.5));
  ctx.beginPath(); for (let i = 0; i < model.n; i++) blob(i, small); ctx.fillStyle = colors.node; ctx.fill();
  ctx.beginPath(); for (const i of res.chosen) blob(i, big); ctx.fillStyle = colors.blue; ctx.fill();
  if (state.pick !== null) { ctx.beginPath(); blob(state.pick, big + 4); ctx.strokeStyle = colors.ink; ctx.lineWidth = 2; ctx.stroke(); }
}
let queued = false;
const redraw = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; draw(); }); } };
function zoom(f, cx = size[0] / 2, cy = (size[1] - keyHeight()) / 2) {
  const k = Math.min(60, Math.max(1, view.k * f)), g = k / view.k;
  view.x = cx - (cx - view.x) * g; view.y = cy - (cy - view.y) * g; view.k = k; redraw();
}
function nearest(ev) {
  const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
  let best = null, d = 14 ** 2;
  for (let i = 0; i < model.n; i++) {
    const q = (acc.x[i] * view.k + view.x - mx) ** 2 + (acc.y[i] * view.k + view.y - my) ** 2;
    if (q < d) { d = q; best = i; }
  }
  return [best, mx, my];
}
let drag = null;
canvas.addEventListener("pointerdown", ev => { drag = [ev.clientX, ev.clientY, view.x, view.y, false]; canvas.setPointerCapture(ev.pointerId); });
canvas.addEventListener("pointermove", ev => {
  if (drag) {
    const dx = ev.clientX - drag[0], dy = ev.clientY - drag[1];
    if (Math.hypot(dx, dy) > 4) drag[4] = true;
    if (drag[4]) { canvas.classList.add("drag"); tip.hidden = true; view.x = drag[2] + dx; view.y = drag[3] + dy; redraw(); }
    return;
  }
  const [i, mx, my] = nearest(ev);
  canvas.classList.toggle("hit", i !== null);
  tip.hidden = i === null;
  if (i !== null) {
    const top = Math.max(...model.byAccount[i].map(e => tx.p[e]));
    tip.textContent = `${acc.id[i]}\n${model.byAccount[i].length} flagged, highest probability ${top.toFixed(2)}\n${state.result.chosen.includes(i) ? "opened by this plan" : "not opened"}`;
    tip.style.left = `${Math.min(mx + 14, size[0] - tip.offsetWidth - 4)}px`; tip.style.top = `${Math.min(my + 14, size[1] - tip.offsetHeight - 4)}px`;
  }
});
canvas.addEventListener("pointerup", ev => {
  const moved = drag?.[4]; drag = null; canvas.classList.remove("drag");
  if (!moved) { const [i] = nearest(ev); if (i !== null) open(i, false); }
});
canvas.addEventListener("pointercancel", () => { drag = null; canvas.classList.remove("drag"); });
canvas.addEventListener("pointerleave", () => { tip.hidden = true; });
canvas.addEventListener("wheel", ev => {   // plain scrolling still moves the page
  if (!ev.ctrlKey && !ev.metaKey) return;
  ev.preventDefault();
  const r = canvas.getBoundingClientRect();
  zoom(Math.exp(-ev.deltaY / 200), ev.clientX - r.left, ev.clientY - r.top);
}, { passive: false });
$("zin").onclick = () => zoom(1.6); $("zout").onclick = () => zoom(1 / 1.6); $("zfit").onclick = () => { fit(); redraw(); };
new ResizeObserver(() => {
  const r = canvas.getBoundingClientRect(), first = !size[0];
  const cx = (size[0] / 2 - view.x) / view.k, cy = ((size[1] - keyHeight()) / 2 - view.y) / view.k;
  size = [r.width, r.height];
  canvas.width = r.width * (devicePixelRatio || 1); canvas.height = r.height * (devicePixelRatio || 1);
  if (first) fit(); else { view.x = r.width / 2 - cx * view.k; view.y = (r.height - keyHeight()) / 2 - cy * view.k; }
  draw();
}).observe(canvas);

/* ---------- planner ---------- */
const curves = {};
function curve(goal) {
  return curves[goal] ??= PLANS.map(([k]) => BUDGETS.map(B => [B, plan(model, k, goal, B).found]));
}
function drawCurve() {
  const money = state.goal === "usd", c = curve(state.goal), max = money ? 24e6 : 600;
  const color = { overlap: "var(--blue)", value: "var(--aqua)", risk: "var(--rest)" };
  chart.lines("c-budget", "Laundering found by each plan at every budget", PLANS.map(([k, name], i) => ({ name, color: color[k], points: c[i] })), {
    xName: "Investigator hours", xTicks: [20, 100, 200, 300, 400], yTicks: money ? [0, 6e6, 12e6, 18e6, 24e6] : [0, 200, 400, 600], yMax: max,
    fx: num, fy: money ? v => v ? usd(v) : "$0" : num, mark: state.hours });
}
function update() {
  const r = state.result = plan(model, state.plan, state.goal, state.hours), f = state.goal === "usd" ? usd : num;
  const all = tx.laundering.reduce((s, y, e) => s + y * model.value[state.goal][e], 0);
  $("hoursOut").textContent = state.hours; $("found").textContent = f(r.found); $("expected").textContent = f(r.expected);
  $("opened").textContent = num(r.chosen.length); $("missed").textContent = f(all - r.found);
  const body = $("queue").tBodies[0]; body.textContent = "";
  for (const i of r.chosen) {
    const tr = body.insertRow(), es = model.byAccount[i]; tr.dataset.i = i;
    const b = tr.insertCell().appendChild(document.createElement("button")); b.type = "button"; b.textContent = acc.id[i];
    for (const v of [acc.hours[i].toFixed(1), es.length, es.reduce((s, e) => s + tx.p[e], 0).toFixed(1)]) { const c = tr.insertCell(); c.className = "n"; c.textContent = v; }
  }
  if (state.pick === null || !r.chosen.includes(state.pick)) state.pick = r.chosen[0] ?? null;
  drawCase(); mark(); redraw(); drawCurve();
}
function mark() { for (const tr of $("queue").tBodies[0].rows) tr.classList.toggle("on", +tr.dataset.i === state.pick); }
function drawCase() {
  const box = $("case"), i = state.pick; box.textContent = "";
  if (i === null) return;
  const es = [...model.byAccount[i]].sort((p, q) => tx.p[q] - tx.p[p]);
  box.append(Object.assign(document.createElement("h2"), { textContent: `Account ${acc.id[i]}` }));
  const wrap = box.appendChild(document.createElement("div")); wrap.className = "scroll"; wrap.tabIndex = 0; wrap.setAttribute("aria-label", "Flagged payments");
  const t = wrap.appendChild(document.createElement("table")), head = t.createTHead().insertRow();
  [["Probability", 1], ["Payment"], ["Amount", 1], ["Format"], ["When"], ["True label"], ["Why the model flagged it"]].forEach(([h, n]) => { const c = document.createElement("th"); c.textContent = h; if (n) c.className = "n"; head.append(c); });
  const tb = t.createTBody();
  for (const e of es) {
    const tr = tb.insertRow(), sent = tx.a[e] === i, other = sent ? tx.b[e] : tx.a[e];
    const cell = (v, k = "") => { const c = tr.insertCell(); c.textContent = v; c.className = k; };
    cell(tx.p[e].toFixed(2), "n"); cell(`${sent ? "to" : "from"} ${acc.id[other]}`); cell(usd(tx.usd[e]), "n"); cell(data.formats[tx.format[e]]); cell(tx.time[e]);
    tr.insertCell().innerHTML = tx.laundering[e] ? '<span class="flag bad">Laundering</span>' : '<span class="flag">Legitimate</span>';
    cell(tx.why[e].slice(0, 3).map(([k, v]) => `${data.reasons[k]} ${v > 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}`).join(", "), "why");
  }
  box.append(Object.assign(document.createElement("p"), { className: "note", textContent: "Reasons are contributions to the score in log-odds, from one of the three averaged models. They explain the model, not what caused the payment." }));
}
function open(i, move = true) {
  state.pick = i; drawCase(); mark();
  if (move) {   // zoom to the account and everything it pays or is paid by
    const near = [i, ...model.byAccount[i].flatMap(e => [tx.a[e], tx.b[e]])], xs = near.map(j => acc.x[j]), ys = near.map(j => acc.y[j]);
    fit([Math.min(...xs) - 6, Math.max(...xs) + 6, Math.min(...ys) - 6, Math.max(...ys) + 6], 1, 26);
  }
  redraw();
}
$("queue").addEventListener("click", ev => { const tr = ev.target.closest("tbody tr"); if (tr) open(+tr.dataset.i); });
$("hours").addEventListener("input", ev => { state.hours = +ev.target.value; update(); });
for (const k of ["plan", "goal"]) document.querySelectorAll(`[name=${k}]`).forEach(n => n.addEventListener("change", () => { state[k] = n.value; update(); }));

/* ---------- results ---------- */
const S = data.summary, C = data.calibration_elliptic, F = data.fdr.real;
const score = (rows, names) => names.map(([id, name]) => { const r = rows.find(q => q.model === id); return { name, v: r.ap, lo: r.ap_ci[0], hi: r.ap_ci[1] }; });
chart.dots("c-aml", "Average precision by model on simulated bank data", score(S.aml, [["xgb|format only", "Payment format only"], ["xgb|transaction", "Payment details"], ["xgb|+ account history", "+ account history"], ["xgb|+ graph", "+ network features"], ["gnn|temporal attention", "Graph neural network"]]), 3);
chart.dots("c-ell", "Average precision by model on real Bitcoin data", score(S.elliptic.all, [["xgb|local", "Transaction details"], ["xgb|local + neighbours", "+ neighbour features"], ["sage|local", "Graph neural network"]]), 1);
for (const n of document.querySelectorAll("[data-fact]")) n.textContent = data.facts[n.dataset.fact];
const top = Math.ceil(Math.max(...data.rolling.map(r => r.graph)) * 4) / 4;
chart.lines("c-roll", "Average precision on each test day, with and without network features", [
  { name: "With network features", color: "var(--blue)", points: data.rolling.map(r => [r.day, r.graph]) },
  { name: "Account history only", color: "var(--rest)", points: data.rolling.map(r => [r.day, r.history]) }],
  { xName: "Test day, September 2022", xTicks: data.rolling.map(r => r.day), yTicks: Array.from({ length: top * 4 + 1 }, (_, i) => i / 4), yMax: top, fx: d => `${d} Sep`, fy: v => v.toFixed(2) });
const full = S.aml.find(r => r.model === "xgb|+ graph").ap_seed_mean;
chart.bars("c-abl", "Score lost when a feature group is removed", [["pair history", "Earlier payments between the pair"], ["degree and fan rates", "Number and rate of partners"], ["flow-through", "Money passing straight through"], ["reciprocity", "Payments in both directions"], ["motifs", "Loops and shared intermediaries"]].map(([k, name]) => ({ name, v: full - S.ablation[`drop|${k}`] })), "Average precision lost without it");
const fan = ["FAN-IN", "FAN-OUT", "GATHER-SCATTER", "SCATTER-GATHER"], fams = [...fan, "BIPARTITE", "CYCLE", "RANDOM", "STACK"];
chart.dumbbell("c-unseen", "Share of payments caught, by pattern", fams.map(k => ({ name: k[0] + k.slice(1).toLowerCase(), n: S.test_family_counts[k], seen: S.unseen.none[k], solo: S.unseen[k][k], out: S.unseen[fan.includes(k) ? "all fan-type" : "all chain-type"][k] })));
$("f-none").textContent = `${Math.round(S.unseen.none.NONE_POS * 100)}%`;
$("f-unsup").textContent = `${Math.round(fams.reduce((s, k) => s + S.unsupervised.mahalanobis[k], 0) / fams.length * 100)}%`;
chart.counts("c-count", "Illicit transactions per time step with two kinds of 90% interval", C.counts);
const pc = v => `${Math.round(v * 100)}%`;
$("n-count").textContent = `A 90% interval should contain the actual count 9 times in 10. The usual one manages ${pc(C.coverage.online)}, because it shrinks as labels arrive while the world keeps moving. Allowing each step to vary raises that to ${pc(C.coverage["online + step effect"])}, still well short.`;
const fdr = k => F.filter(r => r.setting === k).map(r => [r.alpha, r.fdp]);
chart.lines("c-fdr", "Promised and actual share of false alarms", [
  { name: "Promised", color: "var(--soft)", dash: true, points: [0.05, 0.1, 0.2, 0.3, 0.5].map(v => [v, v]) },
  { name: "Same day", color: "var(--blue)", points: fdr("same day, random split") }, { name: "Next day, Friday", color: "var(--orange)", points: fdr("next days: 9 Sept") },
  { name: "Two days later, Saturday", color: "var(--aqua)", points: fdr("next days: 10 Sept") }],
  { xName: "Promised share of false alarms", xTicks: [0, 0.1, 0.2, 0.3, 0.4, 0.5], yTicks: [0, 0.25, 0.5, 0.75, 1], yMax: 1, fx: pc, fy: pc });
chart.bars("c-ll", "Log loss after step 43 by method", [["online Bayes", "Updated every step"], ["raw", "Model output as is"], ["static Platt", "Calibrated once"], ["EM prior (no labels)", "Base rate corrected"]].map(([k, name]) => ({ name, v: C.table.find(r => r.method === k && r.period === "43-49").log_loss })), "Log loss");

/* ---------- theme ---------- */
function theme(t) { root.dataset.theme = t; $("theme").textContent = t === "dark" ? "Light" : "Dark"; readColors(); redraw(); }
$("theme").onclick = () => { const t = root.dataset.theme === "dark" ? "light" : "dark"; localStorage.setItem("theme", t); theme(t); };
theme(localStorage.getItem("theme") ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
update();
root.dataset.ready = "1";
