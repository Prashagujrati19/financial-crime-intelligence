// Case selection, ported from src/shadow/coverage.py. tests/test_web.py checks both agree.

export function prepare(data) {
  const { a, b, p, usd, laundering } = data.tx, n = data.accounts.id.length;
  const byAccount = Array.from({ length: n }, () => []);
  a.forEach((s, e) => { byAccount[s].push(e); if (b[e] !== s) byAccount[b[e]].push(e); });
  const value = { count: a.map(() => 1), usd: usd.map(u => Math.min(u, 1e6)) };
  return { a, b, p, laundering, n, byAccount, value, cost: data.accounts.hours, orders: data.orders };
}

// Take accounts in a fixed order, skipping any that no longer fits.
function fill(order, cost, budget) {
  const chosen = []; let left = budget;
  for (const i of order) if (cost[i] <= left) { chosen.push(i); left -= cost[i]; }
  return chosen;
}

// Repeatedly take the account with the most not-yet-covered expected value per hour.
function greedy(m, goal, budget) {
  const v = m.p.map((q, e) => q * m.value[goal][e]);
  const gain = new Float64Array(m.n), done = new Uint8Array(v.length), used = new Uint8Array(m.n);
  v.forEach((x, e) => { gain[m.a[e]] += x; });
  v.forEach((x, e) => { if (m.a[e] !== m.b[e]) gain[m.b[e]] += x; });
  const chosen = []; let left = budget;
  for (;;) {
    let best = -1, rate = -1;
    for (let i = 0; i < m.n; i++) {
      if (used[i] || m.cost[i] > left || gain[i] <= 1e-12) continue;
      const r = gain[i] / m.cost[i];
      if (r > rate) { rate = r; best = i; }
    }
    if (best < 0) return chosen;
    chosen.push(best); used[best] = 1; left -= m.cost[best];
    for (const e of m.byAccount[best]) {
      if (done[e]) continue;
      done[e] = 1; gain[m.a[e]] -= v[e];
      if (m.b[e] !== m.a[e]) gain[m.b[e]] -= v[e];
    }
  }
}

export function plan(m, kind, goal, budget) {
  const chosen = kind === "overlap" ? greedy(m, goal, budget)
    : fill(m.orders[kind === "risk" ? "risk" : `value_${goal}`], m.cost, budget);
  const covered = new Uint8Array(m.a.length);
  for (const i of chosen) for (const e of m.byAccount[i]) covered[e] = 1;
  let expected = 0, found = 0, hours = 0;
  covered.forEach((c, e) => { if (c) { expected += m.p[e] * m.value[goal][e]; found += m.laundering[e] * m.value[goal][e]; } });
  for (const i of chosen) hours += m.cost[i];
  return { chosen, covered, expected, found, hours };
}
