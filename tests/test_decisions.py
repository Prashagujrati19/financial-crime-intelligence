import itertools

import numpy as np

from shadow.calibration import em_prior, laplace_update, sig, step_sd
from shadow.coverage import covered, greedy_coverage, plain_knapsack, solve_exact
from shadow.conformal import benjamini_hochberg, conformal_pvalues, simulate


def toy(seed):
    r = np.random.default_rng(seed)
    return r.integers(0, 8, 14), r.integers(0, 8, 14), r.random(14), r.integers(1, 5, 8).astype(float)


def value(sel, s, d, v):
    return v[covered(np.array(sel, int), s, d)].sum()


def test_exact_plan_matches_brute_force_and_beats_greedy():
    for seed in range(5):
        s, d, v, c = toy(seed)
        best = max(value(q, s, d, v) for k in range(9) for q in itertools.combinations(range(8), k)
                   if c[list(q)].sum() <= 7)
        sel, _ = solve_exact(s, d, v, c, 7.0)
        assert c[sel].sum() <= 7
        assert np.isclose(value(sel, s, d, v), best, atol=1e-6)
        g = greedy_coverage(s, d, v, c, 7.0)
        assert c[g].sum() <= 7 and value(g, s, d, v) <= best + 1e-9


def test_conformal_pvalues_are_valid_and_fdr_is_controlled():
    r = np.random.default_rng(0)
    p = np.concatenate([conformal_pvalues(r.normal(size=99), r.normal(size=20)) for _ in range(2000)])
    for a in (0.05, 0.1, 0.5):
        assert p.size and (p <= a).mean() <= a + 0.01
    assert simulate(0.0, 0.1, reps=200)[0] <= 0.11
    assert simulate(0.5, 0.1, reps=200)[0] > 0.2     # the guarantee must fail once exchangeability does


def test_bh_known_example():
    p = np.array([0.01, 0.02, 0.03, 0.5, 0.9])
    assert benjamini_hochberg(p, 0.05).tolist() == [True, True, True, False, False]


def test_laplace_mode_and_em_prior_recover_truth():
    r = np.random.default_rng(1)
    X = np.c_[np.ones(20000), r.normal(size=20000)]
    y = (r.random(20000) < sig(X @ [-1.0, 2.0])).astype(float)
    m, P = laplace_update(np.zeros(2), np.eye(2) * 1e-4, X, y)
    assert np.all(np.abs(m - [-1, 2]) < 4 * np.sqrt(np.diag(np.linalg.inv(P))))
    # Two Gaussians, trained at 50% prevalence, deployed at 10%.
    k = r.random(20000) < 0.1
    x = r.normal(size=20000) + 2 * k
    assert abs(em_prior(sig(2 * x - 2), 0.5)[1] - 0.1) < 0.02


def test_step_effect_grows_with_real_heterogeneity():
    r = np.random.default_rng(2)
    step, z = np.repeat(np.arange(12), 400), r.normal(size=4800)
    out = [step_sd(np.array([0.0, 1.0]), z, (r.random(4800) < sig(z + sd * r.normal(size=12)[step])).astype(float),
                   step, range(12)) for sd in (0.0, 1.5)]
    assert out[0] < 0.3 and 0.8 < out[1] < 2.5


def test_plain_knapsack_matches_brute_force():
    r = np.random.default_rng(4)
    for _ in range(10):
        v, c = r.random(9), np.round(r.integers(20, 100, 9) * 0.05, 2)
        best = max(v[list(q)].sum() for k in range(10) for q in itertools.combinations(range(9), k)
                   if c[list(q)].sum() <= 7 + 1e-9)
        sel = plain_knapsack(v, c, 7.0)
        assert c[sel].sum() <= 7 + 1e-9 and np.isclose(v[sel].sum(), best)
