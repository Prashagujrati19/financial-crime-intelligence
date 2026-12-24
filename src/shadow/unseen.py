"""H4: are laundering patterns that were absent from training still detected?

Every condition removes some pattern families from training, then measures recall
on exactly those families in the test days. The alert threshold is fixed
beforehand at a 0.1% false-positive rate on licit calibration-day transactions.

Usage: python -m shadow.unseen <worker> <n_workers>   |   python -m shadow.unseen unsupervised
"""
import json
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest

from .config import tuned
from .features import FEATURE_SETS
from .paths import ARTIFACTS, PROCESSED
from .train_aml import CAT, PARAMS, dmatrix, sample_train

COLS = FEATURE_SETS["+ graph"]
TUNED = tuned("xgb_3")
ROUNDS = TUNED.get("rounds", 190)   # fixed, so held-out families cannot influence early stopping
PARAMS = {**PARAMS, **{k: v for k, v in TUNED.items() if k != "rounds"}}
FAMILIES = ["BIPARTITE", "CYCLE", "FAN-IN", "FAN-OUT", "GATHER-SCATTER", "RANDOM", "SCATTER-GATHER", "STACK"]
FAN = ["FAN-IN", "FAN-OUT", "GATHER-SCATTER", "SCATTER-GATHER"]
CHAIN = ["BIPARTITE", "CYCLE", "RANDOM", "STACK"]
# Holding out one family leaves close relatives in training (a gather-scatter
# contains a fan-in), so whole groups are held out as the stricter test.
CONDITIONS = {"none": [], **{f: [f] for f in FAMILIES}, "all fan-type": FAN, "all chain-type": CHAIN}
FPR = 1e-3


def recalls(score_cal, y_cal, score_test, y_test, fam_test):
    thr = np.quantile(score_cal[y_cal == 0], 1 - FPR)
    hit = score_test > thr
    return {"test_fpr": float(hit[y_test == 0].mean()),
            **{f: float(hit[fam_test == f].mean()) for f in FAMILIES + ["NONE_POS"]}}


def load():
    d = pd.read_parquet(PROCESSED / "aml_features.parquet", columns=COLS + ["label", "family", "split"])
    d["family"] = d["family"].astype(str)
    d.loc[(d["label"] == 1) & (d["family"] == "NONE"), "family"] = "NONE_POS"
    d = d[d["split"] != "val"]
    return {s: d[d["split"] == s].drop(columns="split") for s in ("train", "cal", "test")}


def supervised(worker, n_workers, seeds=(0, 1)):
    part = load()
    dm = {}
    for s in ("cal", "test"):       # keep only the labels once the matrix is built: several workers share the RAM
        dm[s] = dmatrix(part[s][COLS])
        part[s] = part[s][["label", "family"]].copy()
    tr, res = part["train"], {}
    jobs = [(c, s) for c in CONDITIONS for s in seeds][worker::n_workers]
    for cond, seed in jobs:
        t = tr[~tr["family"].isin(CONDITIONS[cond])]
        y = t["label"].to_numpy()
        keep, w = sample_train(y, np.random.default_rng(seed))
        m = xgb.train({**PARAMS, "seed": seed}, dmatrix(t.loc[keep, COLS], y[keep], w), ROUNDS)
        res[f"{cond}|{seed}"] = recalls(m.predict(dm["cal"]), part["cal"]["label"].to_numpy(), m.predict(dm["test"]),
                                        part["test"]["label"].to_numpy(), part["test"]["family"].to_numpy())
        print(cond, seed, {k: round(v, 3) for k, v in res[f"{cond}|{seed}"].items()}, flush=True)
    (ARTIFACTS / f"unseen_{worker}.json").write_text(json.dumps(res, indent=1))


def numeric(X: pd.DataFrame) -> np.ndarray:
    """Signed-log scaling of numeric features plus payment-format dummies."""
    num = X[[c for c in COLS if c not in CAT]].fillna(-1).to_numpy(np.float64)
    num = np.sign(num) * np.log1p(np.abs(num))
    return np.c_[num, np.eye(7)[X["fmt"].to_numpy(int)]].astype(np.float32)


def unsupervised():
    """Label-free detectors fitted on the training days, labels ignored."""
    part = load()
    rng = np.random.default_rng(0)
    A = {s: numeric(p) for s, p in part.items()}
    fit = A["train"][rng.choice(len(A["train"]), 200_000, replace=False)]
    iso = IsolationForest(n_estimators=200, max_samples=4096, n_jobs=4, random_state=0).fit(fit)
    mu = fit.mean(0)
    prec = np.linalg.pinv(np.cov(fit.T) + 1e-3 * np.eye(fit.shape[1]))   # ridge: format dummies are collinear
    maha = lambda X: np.einsum("ij,jk,ik->i", X - mu, prec, X - mu)
    res, save = {}, {}
    for name, f in {"isolation forest": lambda X: -iso.score_samples(X), "mahalanobis": maha}.items():
        s = {k: f(A[k]) for k in ("cal", "test")}
        res[name] = recalls(s["cal"], part["cal"]["label"].to_numpy(), s["test"],
                            part["test"]["label"].to_numpy(), part["test"]["family"].to_numpy())
        print(name, {k: round(v, 3) for k, v in res[name].items()}, flush=True)
        for k in s:
            save.setdefault(k, {})[f"{name}"] = s[k].astype(np.float32)
    for k, v in save.items():
        pd.DataFrame(v).to_parquet(ARTIFACTS / "scores" / f"aml_unsup_{k}.parquet")
    (ARTIFACTS / "unseen_unsupervised.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    unsupervised() if sys.argv[1] == "unsupervised" else supervised(int(sys.argv[1]), int(sys.argv[2]))
