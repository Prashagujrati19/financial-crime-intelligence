"""Conformal p-values and Benjamini-Hochberg selection.

If licit calibration scores and a licit test score are exchangeable, then
    p = (1 + #{calibration scores >= s}) / (n + 1)
satisfies P(p <= a) <= a for any score function. Benjamini-Hochberg applied to
these p-values controls the false discovery rate (Bates et al., 2023).
"""
import numpy as np


def conformal_pvalues(cal_licit, test):
    c = np.sort(np.asarray(cal_licit, float))
    return (1.0 + len(c) - np.searchsorted(c, np.asarray(test, float), side="left")) / (len(c) + 1.0)


def benjamini_hochberg(p, alpha):
    p = np.asarray(p)
    s = np.sort(p)
    ok = np.flatnonzero(s <= alpha * np.arange(1, len(p) + 1) / len(p))
    return p <= s[ok[-1]] if len(ok) else np.zeros(len(p), bool)


def fdp_power(selected, y):
    k = selected.sum()
    return (float((selected & (y == 0)).sum() / k) if k else 0.0), float(selected[y == 1].mean())


def simulate(shift=0.0, alpha=0.1, n_cal=2000, n_test=2000, pi=0.05, effect=3.5, reps=400, seed=0):
    """Known-truth check: licit test scores are N(shift, 1), illicit ones N(effect, 1)."""
    rng = np.random.default_rng(seed)
    r = []
    for _ in range(reps):
        y = rng.random(n_test) < pi
        s = rng.normal(size=n_test) + np.where(y, effect, shift)
        r.append(fdp_power(benjamini_hochberg(conformal_pvalues(rng.normal(size=n_cal), s), alpha), y.astype(int)))
    return np.mean(r, 0)
