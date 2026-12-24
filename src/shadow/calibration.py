"""Turning scores into probabilities, and keeping them honest under drift.

The Elliptic stream is replayed step by step. At step t each method may use the
labels of steps up to t - delay only, then it is scored on step t.

  raw            model output as is
  static Platt   logistic recalibration fitted once on the validation steps
  EM prior       label-free prior-shift correction (Saerens et al., 2002)
  online Bayes   Bayesian logistic recalibration, Laplace posterior carried
                 forward with a forgetting factor

Usage: python -m shadow.calibration
"""
import json

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .metrics import brier, ci, ece, log_loss, reliability
from .paths import ARTIFACTS, PROCESSED

sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -35, 35)))
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7)) - np.log1p(-np.clip(p, 1e-7, 1 - 1e-7))


def laplace_update(m0, P0, X, y, iters=50):
    """Gaussian approximation to p(w | data) for logistic regression with prior N(m0, P0^-1).

    Newton's method finds the mode; the precision is the Hessian there:
    P = P0 + X' diag(p(1-p)) X.
    """
    m = m0.copy()
    for _ in range(iters):
        p = sig(X @ m)
        H = P0 + (X * (p * (1 - p))[:, None]).T @ X
        g = P0 @ (m - m0) + X.T @ (p - y)
        step = np.linalg.solve(H, g)
        step *= min(1.0, 2.0 / (np.abs(step).max() + 1e-12))   # damped, so separable steps cannot diverge
        m = m - step
        if np.abs(step).max() < 1e-9:
            break
    p = sig(X @ m)
    return m, P0 + (X * (p * (1 - p))[:, None]).T @ X


def predictive(m, P, X):
    """Posterior mean probability (MacKay's approximation) and the logit's mean and sd."""
    mu = X @ m
    var = np.einsum("ij,jk,ik->i", X, np.linalg.inv(P), X)
    return sig(mu / np.sqrt(1 + np.pi * var / 8)), mu, np.sqrt(var)


def em_prior(p, pi_train, iters=500):
    """Class prior of an unlabelled batch by EM, assuming only the prior moved."""
    pi = pi_train
    for _ in range(iters):
        r1, r0 = pi / pi_train * p, (1 - pi) / (1 - pi_train) * (1 - p)
        q = r1 / (r1 + r0)
        if abs(q.mean() - pi) < 1e-8:
            break
        pi = q.mean()
    return q, pi


def design(z):
    return np.c_[np.ones_like(z), z]


WEAK_M, WEAK_P = np.array([0.0, 1.0]), np.diag([1 / 9.0, 1.0])   # prior centred on "the score is already right"


def online(z, y, step, steps, forget, delay=1):
    """Yields (step, mask, probability, posterior) with the posterior based on steps <= t - delay."""
    m, P = laplace_update(WEAK_M, WEAK_P, design(z[step < steps[0] - delay + 1]), y[step < steps[0] - delay + 1])
    for t in steps:
        k = step == t
        # Forgetting flattens the old posterior before new evidence arrives.
        yield t, k, predictive(m, P, design(z[k]))[0], (m, P)
        new = step == t - delay + 1
        m, P = laplace_update(m, forget * P + (1 - forget) * WEAK_P, design(z[new]), y[new])


def count_interval(m, P, z, rng, tau=0.0, draws=4000, level=0.9):
    """Posterior predictive interval for the number of illicit nodes in a step.

    tau is the sd of a step-specific shift of the logit. With tau = 0 the interval
    only reflects parameter uncertainty, which vanishes as labels accumulate.
    """
    w = rng.multivariate_normal(m, np.linalg.inv(P), draws)
    w[:, 0] += tau * rng.normal(size=draws)
    n = np.array([rng.binomial(1, sig(design(z) @ a)).sum() for a in w])
    return np.quantile(n, [(1 - level) / 2, (1 + level) / 2])


def step_sd(m, z, y, step, past):
    """MAP estimate of tau from past steps: b_t ~ N(0, tau^2), tau ~ HalfNormal(1).

    Each step's shift b_t is integrated out on a grid, so tau is learned from how
    far past steps strayed from the pooled calibration curve.
    """
    b = np.linspace(-8, 8, 321)
    ll = []
    for t in past:
        k = step == t
        eta = design(z[k]) @ m
        ll.append([np.sum(y[k] * (eta + v) - np.logaddexp(0, eta + v)) for v in b])
    ll = np.array(ll)
    top = ll.max(1, keepdims=True)
    taus = np.linspace(0.05, 4, 80)
    post = []
    for tau in taus:
        w = np.exp(-0.5 * (b / tau) ** 2)
        post.append(np.sum(np.log(np.exp(ll - top) @ (w / w.sum()) + 1e-300)) - 0.5 * tau ** 2)
    return float(taus[int(np.argmax(post))])


def elliptic():
    d = pd.read_parquet(ARTIFACTS / "scores" / "elliptic.parquet")
    d = d[(d["label"] >= 0) & (d["step"] >= 30)].reset_index(drop=True)
    step, y = d["step"].to_numpy(), d["label"].to_numpy(float)
    z = logit(d[[f"xgb|local + neighbours|{s}" for s in range(3)]].mean(axis=1).to_numpy(float))
    val, steps = step <= 34, list(range(35, 50))

    # Forgetting factor: prequential log loss inside the validation steps only.
    def preq(f):
        yv = y[val]
        v = [(log_loss(yv[k], p), k.sum()) for _, k, p, _ in online(z[val], yv, step[val], [32, 33, 34], f)]
        return np.average([a for a, _ in v], weights=[b for _, b in v])
    grid = {f: preq(f) for f in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)}
    forget = min(grid, key=grid.get)

    m, P = laplace_update(WEAK_M, WEAK_P, design(z[val]), y[val])
    pred = {"raw": sig(z), "static Platt": predictive(m, P, design(z))[0]}
    pi0 = y[val].mean()
    em = pred["static Platt"].copy()
    for t in steps:
        em[step == t] = em_prior(em[step == t], pi0)[0]
    pred["EM prior (no labels)"] = em
    rng, cover = np.random.default_rng(0), []
    for delay in (1, 2, 4):
        p = np.full(len(y), np.nan)
        for t, k, q, (mt, Pt) in online(z, y, step, steps, forget, delay):
            p[k] = q
            if delay == 1:
                lo, hi = count_interval(mt, Pt, z[k], rng)
                slo, shi = count_interval(m, P, z[k], rng)
                tau = step_sd(mt, z, y, step, range(30, t))
                rlo, rhi = count_interval(mt, Pt, z[k], rng, tau)
                cover.append(dict(step=t, observed=int(y[k].sum()), n=int(k.sum()), lo=lo, hi=hi, static_lo=slo,
                                  static_hi=shi, re_lo=rlo, re_hi=rhi, tau=tau))
        pred["online Bayes" if delay == 1 else f"online Bayes, labels {delay} steps late"] = p
    te = step >= 35
    rows, by_step = [], []
    for name, p in pred.items():
        for period, k in {"35-42": te & (step < 43), "43-49": step >= 43, "all": te}.items():
            i = np.flatnonzero(k)
            r = np.random.default_rng(1)
            boot = [log_loss(y[j], p[j]) for j in (r.choice(i, len(i)) for _ in range(300))]
            rows.append(dict(method=name, period=period, log_loss=log_loss(y[k], p[k]), ll_ci=ci(boot),
                             brier=brier(y[k], p[k]), ece=ece(y[k], p[k]), mean_pred=p[k].mean(), observed=y[k].mean()))
        by_step += [dict(method=name, step=t, log_loss=log_loss(y[step == t], p[step == t]),
                         mean_pred=p[step == t].mean(), observed=y[step == t].mean()) for t in steps]
    cov = pd.DataFrame(cover)
    inside = lambda a, b: float(((cov["observed"] >= cov[a]) & (cov["observed"] <= cov[b])).mean())
    out = dict(forget=forget, forget_grid={str(k): v for k, v in grid.items()}, table=rows, by_step=by_step,
               counts=cover, coverage={"online": inside("lo", "hi"), "static": inside("static_lo", "static_hi"),
                         "online + step effect": inside("re_lo", "re_hi")})
    (ARTIFACTS / "calibration_elliptic.json").write_text(json.dumps(out, indent=1, default=float))
    print("forget", forget, {k: round(v, 4) for k, v in grid.items()}, "coverage", out["coverage"])
    print(cov.round(2).to_string())
    print(pd.DataFrame(rows).drop(columns="ll_ci").round(4).to_string())


def aml():
    meta = pd.read_parquet(PROCESSED / "aml_features.parquet", columns=["label", "split"])
    y = {s: meta.loc[meta["split"] == s, "label"].to_numpy(float) for s in ("cal", "test")}
    raw = {s: pd.read_parquet(ARTIFACTS / "scores" / f"aml_3_{s}.parquet")
           .filter(like="xgb").mean(axis=1).to_numpy(float) for s in ("cal", "test")}
    m, P = laplace_update(WEAK_M, WEAK_P, design(logit(raw["cal"])), y["cal"])
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw["cal"], y["cal"])
    pred = {"raw": raw["test"], "Bayesian Platt": predictive(m, P, design(logit(raw["test"])))[0],
            "isotonic": iso.predict(raw["test"]), "base rate only": np.full(len(y["test"]), y["cal"].mean())}
    rows = [dict(method=k, log_loss=log_loss(y["test"], p), brier=brier(y["test"], p), expected=p.sum(),
                 observed=y["test"].sum()) for k, p in pred.items()]
    # Reliability among scored-risky rows; the other 99% sit at almost exactly zero.
    top = np.argsort(-raw["test"])[:5000]
    rel = {k: reliability(y["test"][top], pred[k][top], 10).tolist() for k in list(pred)[:3]}
    for r in rows[:3]:
        r["ece_top5000"] = ece(y["test"][top], pred[r["method"]][top])
    pd.DataFrame({"p": pred["Bayesian Platt"].astype(np.float32)}).to_parquet(ARTIFACTS / "scores" / "aml_calibrated_test.parquet")
    (ARTIFACTS / "calibration_aml.json").write_text(json.dumps(dict(weights=m.tolist(), table=rows, reliability=rel), indent=1, default=float))
    print("platt", m, "\n", pd.DataFrame(rows).round(6).to_string())


if __name__ == "__main__":
    elliptic()
    aml()
