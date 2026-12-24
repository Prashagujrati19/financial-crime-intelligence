"""Budgeted case selection with overlapping cases. No I/O, so the dashboard reuses it as is."""
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


def account_costs(n_tx, base=1.0, per_payment=0.05, cap=8.0):
    """Assumed hours to investigate an account that made n_tx payments in the window."""
    return np.minimum(base + per_payment * np.asarray(n_tx, float), cap)


def covered(sel, src, dst):
    return np.isin(src, sel) | np.isin(dst, sel)


def rank_fill(order, cost, budget):
    """Take accounts in the given order, skipping any that no longer fits."""
    sel, left = [], budget
    for a in order:
        if cost[a] <= left:
            sel.append(a)
            left -= cost[a]
    return np.array(sel, int)


def greedy_coverage(src, dst, v, cost, budget):
    """Repeatedly take the account with the most not-yet-covered value per hour."""
    gain = np.bincount(src, v, len(cost)) + np.bincount(dst, np.where(src == dst, 0, v), len(cost))
    done, sel, left = np.zeros(len(v), bool), [], budget
    avail = np.ones(len(cost), bool)
    while True:
        ok = avail & (cost <= left) & (gain > 1e-12)
        if not ok.any():
            return np.array(sel, int)
        a = int(np.argmax(np.where(ok, gain / cost, -1)))
        sel.append(a)
        avail[a] = False
        left -= cost[a]
        for e in np.flatnonzero(((src == a) | (dst == a)) & ~done):
            done[e] = True
            gain[src[e]] -= v[e]
            if dst[e] != src[e]:
                gain[dst[e]] -= v[e]


def plain_knapsack(value, cost, budget, unit=0.05):
    """Exact 0/1 knapsack by dynamic programming. Costs must be multiples of unit.

    Values simply add up here, so a payment shared by two accounts counts twice.
    """
    w = np.round(np.asarray(cost) / unit).astype(int)
    if not np.allclose(w * unit, cost):
        raise ValueError(f"costs are not multiples of {unit}")
    cap = int(np.floor(budget / unit + 1e-9))
    items = np.flatnonzero((np.asarray(value) > 0) & (w <= cap))
    best, take = np.zeros(cap + 1), np.zeros((len(items), cap + 1), bool)
    for r, i in enumerate(items):
        with_i = best[:cap + 1 - w[i]] + value[i]
        take[r, w[i]:] = with_i > best[w[i]:]
        best[w[i]:] = np.maximum(best[w[i]:], with_i)
    sel, left = [], cap
    for r in range(len(items) - 1, -1, -1):
        if take[r, left]:
            sel.append(items[r])
            left -= w[items[r]]
    return np.array(sel[::-1], int)


def solve_exact(src, dst, v, cost, budget, seconds=60):
    """Overlap-aware optimum by mixed-integer programming (HiGHS) -> (accounts, relative gap).

    y_e can stay continuous: for binary x the best y_e is min(1, x_src + x_dst), which
    is already 0 or 1. Raises if the time limit ends the search before optimality is
    proven, because the best plan so far then depends on how busy the machine was.
    """
    n, m, v = len(cost), len(v), np.asarray(v, float) / max(np.max(v), 1e-12)
    e, loop = np.arange(m), src != dst
    link = sparse.csr_matrix((np.r_[np.ones(m), -np.ones(m), -np.ones(loop.sum())],
                              (np.r_[e, e, e[loop]], np.r_[n + e, src, dst[loop]])), (m, n + m))
    r = milp(-np.r_[np.zeros(n), v], integrality=np.r_[np.ones(n), np.zeros(m)], bounds=Bounds(0, 1),
             constraints=[LinearConstraint(sparse.csr_matrix(np.r_[cost, np.zeros(m)]), ub=budget), LinearConstraint(link, ub=0)],
             options=dict(time_limit=seconds, mip_rel_gap=1e-6))
    if r.status != 0:
        raise RuntimeError(f"no proven optimum within {seconds} s: {r.message}")
    return np.flatnonzero(r.x[:n] > 0.5), float(r.mip_gap)
