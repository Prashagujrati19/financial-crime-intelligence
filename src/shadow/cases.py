"""Which accounts should a team with a fixed number of hours investigate?

Investigating an account reviews every flagged transaction it takes part in. Two
linked accounts share transactions, so their values overlap and must not be added
twice. With x_a = investigate account a and y_e = transaction e gets reviewed:

    maximise    sum_e p_e L_e y_e
    subject to  y_e <= x_src(e) + x_dst(e),   sum_a c_a x_a <= B,   x, y binary

Costs are ASSUMED (the data has none): one hour per account plus three minutes per
transaction it made in the test window, capped at eight hours in total.

Usage: python -m shadow.cases
"""
import json

import numpy as np
import pandas as pd

from .coverage import account_costs, covered, greedy_coverage, plain_knapsack, rank_fill, solve_exact
from .paths import ARTIFACTS, PROCESSED

BUDGETS = (50, 100, 200, 400)
N_CAND = 4000


def load_candidates():
    d = pd.read_parquet(PROCESSED / "aml_features.parquet", columns=["src", "dst", "usd", "label", "split", "timestamp", "family"])
    d = d[d["split"] == "test"].reset_index(drop=True)
    d["p"] = pd.read_parquet(ARTIFACTS / "scores" / "aml_calibrated_test.parquet")["p"].to_numpy()
    activity = pd.concat([d["src"], d["dst"].where(d["dst"] != d["src"]).dropna().astype(int)]).value_counts()
    c = d.nlargest(N_CAND, "p").reset_index(drop=True)
    codes, acct = pd.factorize(np.r_[c["src"], c["dst"]])
    c["a"], c["b"] = codes[:len(c)], codes[len(c):]
    n_tx = activity.reindex(acct).to_numpy()
    return d, c, acct, account_costs(n_tx), n_tx


# Cost assumptions the conclusion is checked against: hours per account and minutes per payment.
# The eight-hour cap is left alone: few flagged accounts reach it, so varying it changes almost nothing.
COST_GRID = [(b, m) for b in (0.5, 1.0, 2.0) for m in (0, 3, 6)]


def plans_found(src, dst, p, y, cost, budget):
    """Laundering payments found by the three rankings under one cost model."""
    n = len(cost)
    add = np.bincount(src, p, n) + np.bincount(dst, np.where(src == dst, 0, p), n)
    top = np.zeros(n)
    np.maximum.at(top, src, p)
    np.maximum.at(top, dst, p)
    sel = {"risk": rank_fill(np.argsort(-top), cost, budget), "value": rank_fill(np.argsort(-add / cost), cost, budget),
           "overlap": greedy_coverage(src, dst, p, cost, budget)}
    return {k: int(y[covered(s, src, dst)].sum()) for k, s in sel.items()}


def sensitivity(src, dst, p, y, n_tx, budget=200):
    rows = [dict(base=b, minutes=m, **plans_found(src, dst, p, y, account_costs(n_tx, b, m / 60), budget)) for b, m in COST_GRID]
    (ARTIFACTS / "cost_sensitivity.json").write_text(json.dumps(rows, indent=1))
    return rows


def main():
    d, c, acct, cost, n_tx = load_candidates()
    src, dst, p, y = c["a"].to_numpy(), c["b"].to_numpy(), c["p"].to_numpy(float), c["label"].to_numpy()
    usd = np.minimum(c["usd"].to_numpy(), 1e6)   # capped so that a single huge payment cannot decide everything
    n = len(cost)
    print(f"{len(c)} candidate transactions, {n} accounts, {y.sum()} of {d['label'].sum()} laundering rows are candidates")
    rows = []
    for goal, L in {"transactions": np.ones(len(p)), "capped USD": usd}.items():
        v = p * L
        add = np.bincount(src, v, n) + np.bincount(dst, np.where(src == dst, 0, v), n)
        top = np.zeros(n)
        np.maximum.at(top, src, p)
        np.maximum.at(top, dst, p)
        for B in BUDGETS:
            greedy = greedy_coverage(src, dst, v, cost, B)
            exact, gap = solve_exact(src, dst, v, cost, B)
            knap = plain_knapsack(add, cost, B)
            rng = np.random.default_rng(0)
            plans = {"random": [rank_fill(rng.permutation(n), cost, B) for _ in range(50)],
                     "highest risk first": [rank_fill(np.argsort(-top), cost, B)],
                     "value per hour": [rank_fill(np.argsort(-add / cost), cost, B)],
                     "plain knapsack": [knap], "greedy, overlap-aware": [greedy], "exact, overlap-aware": [exact]}
            for k, sels in plans.items():
                h = [covered(s, src, dst) for s in sels]
                rows.append(dict(goal=goal, budget=B, plan=k, accounts=float(np.mean([len(s) for s in sels])),
                                 hours=float(np.mean([cost[s].sum() for s in sels])),
                                 expected=float(np.mean([v[m].sum() for m in h])),
                                 realised=float(np.mean([(y * L)[m].sum() for m in h])),
                                 available=float((d["label"] * (1 if goal == "transactions" else d["usd"].clip(upper=1e6))).sum()),
                                 gap=gap if k.startswith("exact") else None))
    t = pd.DataFrame(rows)
    (ARTIFACTS / "cases.json").write_text(json.dumps(rows, indent=1))
    s = pd.DataFrame(sensitivity(src, dst, p, y, n_tx))
    print("cost models where overlap >= value >= risk:", int(((s.overlap >= s.value) & (s.value >= s.risk)).sum()), "of", len(s))
    print(t.drop(columns=["available"]).round(3).to_string())


if __name__ == "__main__":
    main()
