// Small SVG charts. Each redraws to its container's width and carries a table with the same numbers.
const NS = "http://www.w3.org/2000/svg";
const measure = document.createElement("canvas").getContext("2d");
const width = (s, px = 13.5) => { measure.font = `${px}px "Schibsted Grotesk", sans-serif`; return measure.measureText(s).width; };

function el(parent, tag, attrs = {}, text) {
  const n = document.createElementNS(NS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (text !== undefined) n.textContent = text;
  parent.append(n);
  return n;
}

function mount(id, height, label, table, legend, draw) {
  const root = document.getElementById(id);
  root.className = "chart";
  root.textContent = "";
  if (legend) {
    const ul = root.appendChild(document.createElement("ul"));
    ul.className = "legend";
    for (const [name, color, round] of legend) {
      const li = ul.appendChild(document.createElement("li")), i = li.appendChild(document.createElement("i"));
      i.style.background = color; if (round) i.className = "round";
      li.append(name);
    }
  }
  const svg = el(root, "svg", { role: "img", "aria-label": label, height });
  const tip = root.appendChild(document.createElement("div"));
  tip.className = "tip"; tip.hidden = true;
  const hover = (node, text) => {
    node.addEventListener("pointermove", ev => {
      const r = root.getBoundingClientRect();
      tip.textContent = text; tip.hidden = false;
      tip.style.left = `${Math.max(0, Math.min(ev.clientX - r.left + 14, r.width - tip.offsetWidth))}px`;
      tip.style.top = `${ev.clientY - r.top + 16}px`;
    });
    node.addEventListener("pointerleave", () => { tip.hidden = true; });
  };
  if (table) {
    const d = root.appendChild(document.createElement("details"));
    d.appendChild(document.createElement("summary")).textContent = "Show as table";
    const t = d.appendChild(document.createElement("div")).appendChild(document.createElement("table"));
    table.forEach((row, i) => {
      const tr = (i ? t.tBodies[0] || t.createTBody() : t.createTHead()).insertRow();
      row.forEach((v, j) => { const c = tr.appendChild(document.createElement(i ? "td" : "th")); c.textContent = v; if (j) c.className = "n"; });
    });
  }
  let last = 0;
  const redraw = force => {
    const w = Math.round(root.clientWidth);
    if (!w || (w === last && !force)) return;
    last = w; svg.textContent = ""; svg.setAttribute("viewBox", `0 0 ${w} ${height}`);
    draw(svg, w, hover);
  };
  new ResizeObserver(() => redraw()).observe(root);
  redraw(true);
}

const gutter = (labels, w) => Math.min(Math.max(...labels.map(s => width(s))) + 14, w * 0.6);

function xAxis(svg, ticks, x, y0, y1, fmt) {
  for (const t of ticks) {
    el(svg, "line", { x1: x(t), x2: x(t), y1: y0, y2: y1, stroke: "var(--grid)" });
    el(svg, "text", { x: x(t), y: y1 + 18, "text-anchor": "middle", class: "soft" }, fmt(t));
  }
}

const bar = (x0, x1, y, h) => {   // rounded at the data end only
  const r = Math.min(4, Math.abs(x1 - x0)), s = Math.sign(x1 - x0) || 1;
  return `M${x0} ${y}H${x1 - s * r}Q${x1} ${y} ${x1} ${y + r}V${y + h - r}Q${x1} ${y + h} ${x1 - s * r} ${y + h}H${x0}Z`;
};

export function dots(id, label, rows, focus) {
  const step = 46, h = rows.length * step + 26;
  mount(id, h, label, [["Model", "Score", "95% low", "95% high"], ...rows.map(r => [r.name, ...[r.v, r.lo, r.hi].map(v => v.toFixed(3))])], null,
    (svg, w, hover) => {
      const g = gutter(rows.map(r => r.name), w), x = v => g + v * (w - g - 12);
      xAxis(svg, w < 420 ? [0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1], x, 0, h - 26, t => t);
      rows.forEach((r, i) => {
        const y = i * step + 28;
        el(svg, "text", { x: 0, y: y + 5 }, r.name);
        el(svg, "line", { x1: x(r.lo), x2: x(r.hi), y1: y, y2: y, stroke: "var(--soft)", "stroke-width": 1.5 });
        el(svg, "circle", { cx: x(r.v), cy: y, r: 6, fill: i === focus ? "var(--blue)" : "var(--rest)", stroke: "var(--page)", "stroke-width": 2 });
        el(svg, "text", { x: x(r.v), y: y - 12, "text-anchor": "middle", "font-weight": 650 }, r.v.toFixed(2));
        hover(el(svg, "rect", { x: 0, y: y - 23, width: w, height: step, class: "hit" }), `${r.name}\n${r.v.toFixed(3)}, 95% interval ${r.lo.toFixed(3)} to ${r.hi.toFixed(3)}`);
      });
    });
}

export function bars(id, label, rows, unit) {
  const step = 38, h = rows.length * step + 4, lo = Math.min(0, ...rows.map(r => r.v)), hi = Math.max(...rows.map(r => r.v));
  mount(id, h, label, [["", unit], ...rows.map(r => [r.name, r.v.toFixed(3)])], null, (svg, w, hover) => {
    const pad = lo < 0 ? 48 : 0, g = gutter(rows.map(r => r.name), w) + pad, x = v => g + (v - lo) / (hi - lo) * (w - g - 52);
    el(svg, "line", { x1: x(0), x2: x(0), y1: 0, y2: h, stroke: "var(--axis)" });
    rows.forEach((r, i) => {
      const y = i * step + 10;
      el(svg, "text", { x: 0, y: y + 14 }, r.name);
      el(svg, "path", { d: bar(x(0), x(r.v), y, 18), fill: "var(--blue)" });
      el(svg, "text", { x: x(r.v) + (r.v < 0 ? -6 : 6), y: y + 14, "text-anchor": r.v < 0 ? "end" : "start", "font-weight": 650 }, r.v.toFixed(3));
      hover(el(svg, "rect", { x: 0, y: y - 10, width: w, height: step, class: "hit" }), `${r.name}\n${unit}: ${r.v.toFixed(3)}`);
    });
  });
}

export function dumbbell(id, label, rows) {
  const step = 40, h = rows.length * step + 30, pct = v => `${Math.round(v * 100)}%`;
  mount(id, h, label, [["Pattern", "Test payments", "In training", "Only this one held out", "Group held out"], ...rows.map(r => [r.name, r.n, pct(r.seen), pct(r.solo), pct(r.out)])],
    [["Whole pattern group held out of training", "var(--blue)", 1], ["Pattern was in training", "var(--rest)", 1]], (svg, w, hover) => {
      const g = gutter(rows.map(r => r.name), w), x = v => g + v * (w - g - 24);
      xAxis(svg, [0, 0.25, 0.5, 0.75, 1], x, 0, h - 26, pct);
      rows.forEach((r, i) => {
        const y = i * step + 22;
        el(svg, "text", { x: 0, y: y + 5 }, r.name);
        el(svg, "line", { x1: x(r.out), x2: x(r.seen), y1: y, y2: y, stroke: "var(--axis)", "stroke-width": 2 });
        for (const [v, c, side] of [[r.seen, "var(--rest)", 1], [r.out, "var(--blue)", -1]]) {
          el(svg, "circle", { cx: x(v), cy: y, r: 7, fill: c, stroke: "var(--page)", "stroke-width": 2 });
          el(svg, "text", { x: x(v) + side * 12, y: y + 5, "text-anchor": side > 0 ? "start" : "end", "font-weight": side < 0 ? 650 : 400 }, pct(v));
        }
        hover(el(svg, "rect", { x: 0, y: y - 20, width: w, height: step, class: "hit" }), `${r.name}, ${r.n} test payments\nin training ${pct(r.seen)}\nonly this one held out ${pct(r.solo)}\ngroup held out ${pct(r.out)}`);
      });
    });
}

export function counts(id, label, rows) {
  const h = 320, top = 8, base = h - 44, max = 320;
  mount(id, h, label, [["Step", "Actual", "Parameters only", "With step variation"], ...rows.map(r => [r.step, r.observed, `${Math.round(r.lo)} to ${Math.round(r.hi)}`, `${Math.round(r.re_lo)} to ${Math.round(r.re_hi)}`])],
    [["Actual count", "var(--ink)", 1], ["Interval with step-to-step variation", "var(--blue)"], ["Usual interval, parameters only", "var(--rest)"]], (svg, w, hover) => {
      const g = 36, bw = (w - g) / rows.length, y = v => base - v / max * (base - top);
      for (const t of [0, 100, 200, 300]) {
        el(svg, "line", { x1: g, x2: w, y1: y(t), y2: y(t), stroke: t ? "var(--grid)" : "var(--axis)" });
        el(svg, "text", { x: g - 8, y: y(t) + 5, "text-anchor": "end", class: "soft" }, t);
      }
      rows.forEach((r, i) => {
        const c = g + bw * (i + 0.5), t = Math.min(6, bw / 5), o = Math.min(12, bw / 3.4);
        for (const [a, b, k, dx] of [[r.lo, r.hi, "var(--rest)", -o], [r.re_lo, r.re_hi, "var(--blue)", o]])
          el(svg, "rect", { x: c + dx - t / 2, y: y(b), width: t, height: Math.max(2, y(a) - y(b)), rx: 2, fill: k });
        el(svg, "circle", { cx: c, cy: y(r.observed), r: 5, fill: "var(--ink)", stroke: "var(--page)", "stroke-width": 1.5 });
        if (w > 560 || i % 2 === 0) el(svg, "text", { x: c, y: base + 19, "text-anchor": "middle", class: "soft" }, r.step);
        hover(el(svg, "rect", { x: g + bw * i, y: top, width: bw, height: base - top, class: "hit" }), `Step ${r.step}: ${r.observed} illicit\nparameters only ${Math.round(r.lo)} to ${Math.round(r.hi)}\nwith variation ${Math.round(r.re_lo)} to ${Math.round(r.re_hi)}`);
      });
      el(svg, "text", { x: g + (w - g) / 2, y: h - 4, "text-anchor": "middle", class: "soft" }, "Time step, about two weeks each");
    });
}

// series: {name, color, dash, points: [[x, y]]}; one shared x grid, crosshair reads every series at once.
export function lines(id, label, series, o) {
  const h = 300, top = 12, base = h - 44, xs = series.at(-1).points.map(p => p[0]);
  const at = (s, v) => s.points.find(p => p[0] === v)?.[1];
  mount(id, h, label, [[o.xName, ...series.map(s => s.name)], ...xs.map(v => [o.fx(v), ...series.map(s => o.fy(at(s, v)))])],
    series.map(s => [s.name, s.color]), (svg, w, hover) => {
      const g = Math.max(...o.yTicks.map(t => width(o.fy(t)))) + 12, x0 = o.xTicks[0], x1 = o.xTicks.at(-1);
      const pad = Math.max(20, width(o.fx(x1)) / 2 + 4);   // room for half of the last tick label
      const x = v => g + (v - x0) / (x1 - x0) * (w - g - pad), y = v => base - v / o.yMax * (base - top);
      for (const t of o.yTicks) {
        el(svg, "line", { x1: g, x2: w - pad, y1: y(t), y2: y(t), stroke: t ? "var(--grid)" : "var(--axis)" });
        el(svg, "text", { x: g - 8, y: y(t) + 5, "text-anchor": "end", class: "soft" }, o.fy(t));
      }
      for (const t of o.xTicks) el(svg, "text", { x: x(t), y: base + 19, "text-anchor": "middle", class: "soft" }, o.fx(t));
      el(svg, "text", { x: g + (w - g) / 2, y: h - 4, "text-anchor": "middle", class: "soft" }, o.xName);
      if (o.mark !== undefined) el(svg, "line", { x1: x(o.mark), x2: x(o.mark), y1: top, y2: base, stroke: "var(--soft)", "stroke-width": 1.5, "stroke-dasharray": "6 4" });
      for (const s of [...series].reverse()) {
        el(svg, "path", { d: s.points.map((p, i) => `${i ? "L" : "M"}${x(p[0])} ${y(p[1])}`).join(""), fill: "none", stroke: s.color, "stroke-width": s.dash ? 1.5 : 2.5, "stroke-linejoin": "round", "stroke-linecap": "round", ...(s.dash ? { "stroke-dasharray": "6 4" } : {}) });
        const dots = s.dash ? [] : o.mark !== undefined ? s.points.filter(p => p[0] === o.mark) : s.points;
        for (const p of dots) el(svg, "circle", { cx: x(p[0]), cy: y(p[1]), r: 5, fill: s.color, stroke: "var(--page)", "stroke-width": 2 });
      }
      xs.forEach((v, i) => {
        const l = i ? (x(xs[i - 1]) + x(v)) / 2 : g, r = i < xs.length - 1 ? (x(v) + x(xs[i + 1])) / 2 : w - pad;
        hover(el(svg, "rect", { x: l, y: top, width: r - l, height: base - top, class: "hit" }), `${o.fx(v)}\n${series.map(s => `${s.name}: ${o.fy(at(s, v))}`).join("\n")}`);
      });
    });
}
