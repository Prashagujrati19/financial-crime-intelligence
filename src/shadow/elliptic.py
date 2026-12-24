"""Replication of the feature-layer comparison on real Bitcoin data (Elliptic).

Train on steps 1-29, select on 30-34, test on 35-49. Unknown nodes carry messages
in the graph model but are never used as labels or counted in a metric.

Usage: python -m shadow.elliptic
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import SAGEConv

from .config import tuned
from .metrics import average_precision
from .paths import ARTIFACTS, PROCESSED

LOCAL = [f"f{i}" for i in range(93)]          # the transaction itself
AGG = [f"f{i}" for i in range(93, 165)]       # published one-hop neighbour aggregates
FEATURES = {"local": LOCAL, "local + neighbours": LOCAL + AGG}


class SAGE(torch.nn.Module):
    def __init__(self, d, h=128, dropout=0.3):
        super().__init__()
        self.dropout = dropout
        self.f1, self.b1 = SAGEConv(d, h), SAGEConv(d, h)     # with and against the money flow
        self.f2, self.b2 = SAGEConv(2 * h, h), SAGEConv(2 * h, h)
        self.out = torch.nn.Linear(4 * h + d, 1)

    def forward(self, x, e, r):
        h1 = F.dropout(F.relu(torch.cat([self.f1(x, e), self.b1(x, r)], 1)), self.dropout, self.training)
        h2 = F.dropout(F.relu(torch.cat([self.f2(h1, e), self.b2(h1, r)], 1)), self.dropout, self.training)
        return self.out(torch.cat([x, h1, h2], 1)).squeeze(1)


XGB_DEFAULT = dict(learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.5, min_child_weight=1, reg_lambda=1.0)
SAGE_DEFAULT = dict(h=128, dropout=0.3, lr=5e-3, wd=5e-3)


def run_xgb(X, y, tr, va, seed, cfg=None):
    """Returns (probability for every node, validation AP)."""
    bst = xgb.train({**XGB_DEFAULT, **(cfg or {}), "objective": "binary:logistic", "eval_metric": "aucpr", "nthread": 4, "seed": seed},
                    xgb.DMatrix(X[tr], y[tr]), 800, evals=[(xgb.DMatrix(X[va], y[va]), "v")],
                    early_stopping_rounds=60, verbose_eval=False)
    p = bst.predict(xgb.DMatrix(X), iteration_range=(0, bst.best_iteration + 1))
    return p, average_precision(y[va], p[va])


def run_sage(d, cols, tr, va, seed, cfg=None, epochs=200):
    """Returns (probability for every node at the best validation epoch, that validation AP)."""
    cfg = {**SAGE_DEFAULT, **(cfg or {})}
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    e = torch.as_tensor(pd.read_parquet(PROCESSED / "ell_edges.parquet").to_numpy().T.copy(), device=dev)
    X = StandardScaler().fit(d.loc[d["step"] <= 29, cols]).transform(d[cols]).clip(-10, 10)
    x = torch.as_tensor(X, dtype=torch.float32, device=dev)
    y = torch.as_tensor(d["label"].to_numpy(), dtype=torch.float32, device=dev)
    ti, vi = np.flatnonzero(tr), np.flatnonzero(va)
    m = SAGE(len(cols), cfg["h"], cfg["dropout"]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    best, keep = -1, None
    for ep in range(epochs):
        m.train()
        loss = F.binary_cross_entropy_with_logits(m(x, e, e.flip(0))[ti], y[ti])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % 5 == 4:
            m.eval()
            with torch.no_grad():
                p = torch.sigmoid(m(x, e, e.flip(0))).cpu().numpy()
            ap = average_precision(d["label"].to_numpy()[vi], p[vi])
            if ap > best:
                best, keep = ap, p
    return keep, best


def main():
    d = pd.read_parquet(PROCESSED / "ell_nodes.parquet")
    y, step = d["label"].to_numpy(), d["step"].to_numpy()
    lab = y >= 0
    tr, va, te = lab & (step <= 29), lab & (step >= 30) & (step <= 34), lab & (step >= 35)
    out, cfg = {}, tuned("elliptic")
    for name, cols in FEATURES.items():
        X = d[cols].to_numpy()
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000)).fit(X[tr], y[tr])
        out[f"lr|{name}|0"] = lr.predict_proba(X)[:, 1]
        for seed in (0, 1, 2):
            rf = RandomForestClassifier(300, max_features=0.2, min_samples_leaf=2, n_jobs=4, random_state=seed)
            out[f"rf|{name}|{seed}"] = rf.fit(X[tr], y[tr]).predict_proba(X)[:, 1]
            out[f"xgb|{name}|{seed}"] = run_xgb(X, y, tr, va, seed, cfg.get(f"xgb|{name}"))[0]
            out[f"sage|{name}|{seed}"] = run_sage(d, cols, tr, va, seed, cfg.get(f"sage|{name}"))[0]
    res = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in out.items()})
    res.insert(0, "step", step)
    res.insert(1, "label", y)
    res.to_parquet(ARTIFACTS / "scores" / "elliptic.parquet")
    for k in out:
        a = [average_precision(y[m], out[k][m]) for m in (va, te, te & (step < 43), te & (step >= 43))]
        print(f"{k:32s} val {a[0]:.3f} test {a[1]:.3f} | 35-42 {a[2]:.3f} 43-49 {a[3]:.3f}", flush=True)


if __name__ == "__main__":
    main()
