"""H1: does each layer of information add detection power on AMLworld?

Usage: python -m shadow.train_aml "<feature set>"      (one feature set, all seeds)
"""
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer

from .config import tuned
from .features import FEATURE_SETS
from .metrics import average_precision
from .paths import ARTIFACTS, PROCESSED

SEEDS = (0, 1, 2)
NEG_FRAC = 0.2
CAT = ["fmt", "cur_paid", "cur_recv"]
PARAMS = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", learning_rate=0.08,
              max_depth=7, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
              max_bin=128, nthread=3)


def sample_train(label: np.ndarray, rng, frac=NEG_FRAC):
    """Keep every positive and a fraction of negatives, weighted 1/frac.

    The weighted log loss is unbiased for the full-data loss, so scores stay
    on the natural prior instead of an artificially balanced one.
    """
    keep = (label == 1) | (rng.random(len(label)) < frac)
    return keep, np.where(label[keep] == 1, 1.0, 1.0 / frac)


def types_for(cols):
    return ["c" if c in CAT else "float" for c in cols]


def dmatrix(X: pd.DataFrame, y=None, w=None):
    return xgb.DMatrix(X.to_numpy(np.float32), label=y, weight=w, feature_names=list(X.columns),
                       feature_types=types_for(X.columns), enable_categorical=True)


def tuned_params(name: str) -> dict:
    """Tuned XGBoost settings for a feature set, without the round count."""
    t = tuned(f"xgb_{list(FEATURE_SETS).index(name)}")
    return {k: v for k, v in t.items() if k != "rounds"}


def fit_xgb(X, y, Xv, yv, seed, rounds=1200, params=None):
    keep, w = sample_train(y, np.random.default_rng(seed))
    return xgb.train({**PARAMS, **(params or {}), "seed": seed}, dmatrix(X[keep], y[keep], w), rounds,
                     evals=[(dmatrix(Xv, yv), "val")], early_stopping_rounds=40, verbose_eval=False)


def predict(model, X):
    return model.predict(dmatrix(X), iteration_range=(0, model.best_iteration + 1))


def fit_lr(X, y, cols, seed=0):
    keep, w = sample_train(y, np.random.default_rng(seed), 0.05)
    cat = [c for c in cols if c in CAT]
    num = [c for c in cols if c not in CAT]
    pre = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), cat),
        (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num))
    m = make_pipeline(pre, LogisticRegression(C=0.1, max_iter=300))
    m.fit(X[keep], y[keep], logisticregression__sample_weight=w)
    return m


def main(name: str):
    cols = FEATURE_SETS[name]
    d = pd.read_parquet(PROCESSED / "aml_features.parquet", columns=cols + ["label", "split"])
    part = {s: d[d["split"] == s] for s in ("train", "val", "cal", "test")}
    y = {s: p["label"].to_numpy() for s, p in part.items()}
    out = {}
    for seed in SEEDS:
        t0 = time.time()
        m = fit_xgb(part["train"][cols], y["train"], part["val"][cols], y["val"], seed, params=tuned_params(name))
        out[f"xgb|{name}|{seed}"] = {s: predict(m, part[s][cols]) for s in ("val", "cal", "test")}
        ap = {s: round(average_precision(y[s], v), 4) for s, v in out[f"xgb|{name}|{seed}"].items()}
        print(f"xgb {name} seed {seed}: rounds {m.best_iteration + 1} AP {ap} {time.time() - t0:.0f}s", flush=True)
        if seed == 0:
            m.save_model(ARTIFACTS / f"xgb_{list(FEATURE_SETS).index(name)}.json")
    lr = fit_lr(part["train"][cols], y["train"], cols)
    out[f"lr|{name}|0"] = {s: lr.predict_proba(part[s][cols])[:, 1] for s in ("val", "cal", "test")}
    print(f"lr {name}: AP", {s: round(average_precision(y[s], v), 4) for s, v in out[f"lr|{name}|0"].items()})
    for s in ("val", "cal", "test"):
        pd.DataFrame({k: v[s].astype(np.float32) for k, v in out.items()}).to_parquet(
            ARTIFACTS / "scores" / f"aml_{list(FEATURE_SETS).index(name)}_{s}.parquet")


if __name__ == "__main__":
    main(sys.argv[1])
