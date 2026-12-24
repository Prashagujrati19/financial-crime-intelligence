"""Ranking metrics with uncertainty that respects how the positives are clustered."""
import numpy as np


def _curve(order_y, w):
    tp = np.cumsum(order_y * w)
    fp = np.cumsum((1 - order_y) * w)
    return tp, fp


def average_precision(y, s, w=None):
    """Step-wise AP; tied scores are handled as one threshold."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    o = np.argsort(-s, kind="stable")
    last = np.r_[np.diff(s[o]) != 0, True]
    return _ap(y[o], w[o], last)


def _ap(y, w, last):
    tp, fp = _curve(y, w)
    tp, fp = tp[last], fp[last]
    keep = tp + fp > 0
    tp, fp = tp[keep], fp[keep]
    return float(np.sum(np.diff(np.r_[0.0, tp]) * tp / (tp + fp)) / tp[-1])


def recall_at_fpr(y, s, fpr=1e-3):
    y, s = np.asarray(y), np.asarray(s, float)
    neg = np.sort(s[y == 0])[::-1]
    thr = neg[int(np.floor(fpr * len(neg)))]
    return float((s[y == 1] > thr).mean())


def cluster_weights(y, cluster, rng):
    """Bootstrap weights: Poisson(1) per laundering attempt, Poisson(1) per other row.

    Transactions of one attempt are correlated, so they are resampled together.
    """
    w = rng.poisson(1.0, len(y)).astype(float)
    c = np.asarray(cluster)
    m = c >= 0
    if m.any():
        w[m] = rng.poisson(1.0, c.max() + 1)[c[m]]
    return w


def bootstrap_ap(y, scores: dict, cluster, n_boot=200, seed=0):
    """Paired bootstrap: every model sees the same resample. Returns {name: array}."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    prep = {}
    for k, s in scores.items():
        s = np.asarray(s, float)
        o = np.argsort(-s, kind="stable")
        prep[k] = (o, y[o], np.r_[np.diff(s[o]) != 0, True])
    res = {k: np.empty(n_boot) for k in scores}
    for b in range(n_boot):
        w = cluster_weights(y, cluster, rng)
        for k, (o, yo, last) in prep.items():
            res[k][b] = _ap(yo, w[o], last)
    return res


def ci(x, level=0.95):
    a = (1 - level) / 2
    return [float(v) for v in np.quantile(x, [a, 1 - a])]


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability(y, p, bins=10):
    """Equal-mass bins over predicted probability: (mean predicted, observed rate, n)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    parts = np.array_split(np.argsort(p, kind="stable"), bins)
    return np.array([(p[i].mean(), y[i].mean(), len(i)) for i in parts if len(i)])


def ece(y, p, bins=10):
    r = reliability(y, p, bins)
    return float(np.sum(np.abs(r[:, 0] - r[:, 1]) * r[:, 2]) / r[:, 2].sum())
