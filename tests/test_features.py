import numpy as np
from sklearn.metrics import average_precision_score

from shadow.features import ACCT, GRAPH, _stream
from shadow.metrics import average_precision

NAMES = ACCT + GRAPH


def toy(n=600, accts=12, seed=0):
    r = np.random.default_rng(seed)
    t = np.sort(r.integers(0, 250, n)).astype(np.int64)  # many ties on purpose
    return t, r.integers(0, accts, n), r.integers(0, accts, n), r.random(n) * 5, accts


def test_matches_brute_force_on_strict_past():
    t, s, d, a, n = toy()
    f = _stream(t, s, d, a, n)
    for i in range(0, len(t), 7):
        past = (t < t[i]) & (s != d)
        out_s, in_d = past & (s == s[i]), past & (d == d[i])
        assert f[i, NAMES.index("src_out_n")] == out_s.sum()
        assert f[i, NAMES.index("dst_in_n")] == in_d.sum()
        assert f[i, NAMES.index("src_outdeg")] == len(set(d[out_s]))
        assert f[i, NAMES.index("pair_n")] == (out_s & (d == d[i])).sum()
        rate = np.sum(0.5 ** ((t[i] - t[out_s]) / 1440))
        assert np.isclose(f[i, NAMES.index("src_out_rate")], rate, rtol=1e-4)
        if out_s.any():
            assert np.isclose(f[i, NAMES.index("src_amt_z")], a[i] - a[out_s].mean(), atol=1e-4)


def test_future_cannot_change_the_past():
    t, s, d, a, n = toy(seed=1)
    base = _stream(t, s, d, a, n)
    cut = np.searchsorted(t, t[300])
    s2, d2, a2 = s.copy(), d.copy(), a.copy()
    s2[cut:], d2[cut:], a2[cut:] = (s[cut:] + 3) % n, (d[cut:] + 5) % n, 9.0
    np.testing.assert_array_equal(base[:cut], _stream(t, s2, d2, a2, n)[:cut])


def test_detects_cycle_and_scatter_gather():
    t = np.arange(4, dtype=np.int64)
    c3 = _stream(t[:3], np.array([0, 1, 2]), np.array([1, 2, 0]), np.ones(3), 3)
    assert c3[2, NAMES.index("cycle3")] == 1 and c3[1, NAMES.index("cycle3")] == 0
    c4 = _stream(t, np.array([0, 1, 2, 3]), np.array([1, 2, 3, 0]), np.ones(4), 4)
    assert c4[3, NAMES.index("cycle4")] == 1
    sg = _stream(t[:3], np.array([0, 1, 0]), np.array([1, 2, 2]), np.ones(3), 3)
    assert sg[2, NAMES.index("common_mid")] == 1


def test_average_precision_matches_sklearn_with_ties():
    r = np.random.default_rng(3)
    y, s = r.integers(0, 2, 500), r.integers(0, 20, 500)
    assert np.isclose(average_precision(y, s), average_precision_score(y, s))
