"""Final comparison tables with cluster-bootstrap confidence intervals.

Usage: python -m shadow.summary
"""
import glob
import json

import numpy as np
import pandas as pd

from .features import FEATURE_SETS
from .metrics import average_precision, bootstrap_ap, ci, recall_at_fpr
from .paths import ARTIFACTS, PROCESSED

SC = ARTIFACTS / "scores"


def seed_groups(cols):
    g = {}
    for c in cols:
        model, feats, _ = c.split("|")
        g.setdefault(f"{model}|{feats}", []).append(c)
    return g


def compare(y, frame, cluster, pairs, n_boot):
    """Per model: AP averaged over seeds, plus a CI for the seed-averaged score."""
    groups = seed_groups(frame.columns)
    avg = {k: frame[c].mean(axis=1).to_numpy(float) for k, c in groups.items()}
    boot = bootstrap_ap(y, avg, cluster, n_boot)
    rows = [dict(model=k, seeds=len(c), ap_seed_mean=float(np.mean([average_precision(y, frame[i]) for i in c])),
                 ap_seed_sd=float(np.std([average_precision(y, frame[i]) for i in c])),
                 ap=average_precision(y, avg[k]), ap_ci=ci(boot[k]), recall_fpr_0_1pct=recall_at_fpr(y, avg[k]))
            for k, c in groups.items()]
    diffs = [dict(a=a, b=b, diff=average_precision(y, avg[a]) - average_precision(y, avg[b]),
                  ci=ci(boot[a] - boot[b])) for a, b in pairs]
    return rows, diffs


def main():
    meta = pd.read_parquet(PROCESSED / "aml_features.parquet", columns=["label", "split", "attempt", "timestamp"])
    t = meta[meta["split"] == "test"]
    f = pd.concat([pd.read_parquet(SC / f"aml_{i}_test.parquet") for i in range(4)]
                  + [pd.read_parquet(SC / f"aml_gnn{s}_test.parquet") for s in range(3)], axis=1)
    X = [f"xgb|{k}" for k in FEATURE_SETS]
    aml, aml_d = compare(t["label"].to_numpy(), f, t["attempt"].to_numpy(),
                         [(X[1], X[0]), (X[2], X[1]), (X[3], X[2]), (X[3], "gnn|temporal attention"),
                          ("gnn|temporal attention", X[2])], 200)
    e = pd.read_parquet(SC / "elliptic.parquet")
    e = e[(e["label"] >= 0) & (e["step"] >= 35)]
    ell = {}
    for name, k in {"all": e["step"] > 0, "35-42": e["step"] < 43, "43-49": e["step"] >= 43}.items():
        p = e[k]
        ell[name], d = compare(p["label"].to_numpy(), p.drop(columns=["step", "label"]), np.full(len(p), -1),
                               [(f"{m}|local + neighbours", f"{m}|local") for m in ("xgb", "rf", "sage")]
                               + [("sage|local", "xgb|local")], 500)
        ell[name + "_diffs"] = d
    ab = {}
    for g in glob.glob(str(ARTIFACTS / "ablation_*.json")):
        ab.update(json.loads(open(g).read()))
    un = {}
    for g in glob.glob(str(ARTIFACTS / "unseen_[0-9]*.json")):
        un.update(json.loads(open(g).read()))
    conds = sorted({k.split("|")[0] for k in un})
    unseen = {c: pd.DataFrame([v for k, v in un.items() if k.split("|")[0] == c]).mean().to_dict() for c in conds}
    assert len(un) == 22, f"expected 22 unseen-pattern runs, found {len(un)}"
    n_fam = pd.read_parquet(PROCESSED / "aml_features.parquet", columns=["family", "split", "label"])
    n_fam = n_fam[(n_fam["split"] == "test") & (n_fam["label"] == 1)]["family"].astype(str).value_counts().to_dict()
    res = dict(aml=aml, aml_diffs=aml_d, elliptic=ell, ablation=ab, unseen=unseen, test_family_counts=n_fam,
               unsupervised=json.loads((ARTIFACTS / "unseen_unsupervised.json").read_text()),
               counts=dict(transactions=len(meta), laundering=int(meta["label"].sum()), test=len(t),
                           test_laundering=int(t["label"].sum())))
    (ARTIFACTS / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    show = lambda r: print(pd.DataFrame(r).to_string(float_format=lambda v: f"{v:.4f}"))
    show(aml); show(aml_d)
    for k, v in ell.items():
        print(k); show(v)
    print(ab); print(n_fam)
    print(pd.DataFrame(unseen).T.round(3).to_string())


if __name__ == "__main__":
    main()
