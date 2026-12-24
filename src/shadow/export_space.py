"""Assemble the files the dashboard needs into space/.

Elliptic's licence (CC BY-NC-ND) does not allow sharing adapted data, so only
aggregate metrics from it are exported. The AMLworld sample is shared under its
own licence, CDLA-Sharing-1.0.

Usage: python -m shadow.export_space
"""
import json
import shutil

import numpy as np
import pandas as pd
import xgboost as xgb

from .cases import load_candidates
from .features import FEATURE_SETS
from .paths import ARTIFACTS, PROCESSED, ROOT
from .train_aml import dmatrix

SPACE = ROOT / "space"
LABELS = {
    "log_usd": "payment size", "hour": "time of day", "fmt": "payment format", "cur_paid": "currency",
    "cur_recv": "currency received", "same_bank": "same bank", "self_loop": "transfer to self",
    "cross_cur": "currency conversion", "src_out_rate": "sender's recent payment rate",
    "src_out_n": "sender's payment count", "src_amt_z": "size versus sender's usual",
    "src_since_out": "time since sender last paid", "dst_in_rate": "receiver's recent inflow rate",
    "dst_in_n": "receiver's inflow count", "dst_amt_z": "size versus receiver's usual",
    "dst_since_in": "time since receiver was last paid", "src_fanout_rate": "sender's new payees recently",
    "src_outdeg": "sender's number of payees", "src_fanin_rate": "sender's new payers recently",
    "src_indeg": "sender's number of payers", "src_since_in": "time since sender got a new payer",
    "dst_fanin_rate": "receiver's new payers recently", "dst_indeg": "receiver's number of payers",
    "dst_fanout_rate": "receiver's new payees recently", "dst_outdeg": "receiver's number of payees",
    "dst_since_out": "time since receiver paid someone new", "pair_n": "earlier payments between the two",
    "reverse_n": "earlier payments in the other direction", "passthrough": "sender's inflow versus outflow",
    "inflow_match": "size versus sender's last inflow", "cycle3": "closes a 3-step loop",
    "cycle4": "closes a 4-step loop", "common_mid": "shared intermediaries"}


def main():
    (SPACE / "data").mkdir(parents=True, exist_ok=True)
    d, c, acct, cost, _ = load_candidates()
    cols = FEATURE_SETS["+ graph"]
    X = pd.read_parquet(PROCESSED / "aml_features.parquet", columns=cols + ["split"])
    X = X[X["split"] == "test"].reset_index(drop=True)[cols]
    X = X.loc[d.nlargest(len(c), "p").index].reset_index(drop=True)   # same order as load_candidates
    m = xgb.Booster(model_file=str(ARTIFACTS / "xgb_3.json"))
    phi = m.predict(dmatrix(X), pred_contribs=True)[:, :-1]           # exact TreeSHAP, in log-odds
    top = np.argsort(-np.abs(phi), 1)[:, :4]
    fmt = pd.read_parquet(PROCESSED / "aml.parquet", columns=["fmt"])["fmt"].cat.categories
    names = pd.read_parquet(PROCESSED / "aml_accounts.parquet")["account"].to_numpy()
    out = pd.DataFrame({
        "a": c["a"].astype(np.int32), "b": c["b"].astype(np.int32), "p": c["p"].astype(np.float32),
        "usd": c["usd"].round(2), "time": c["timestamp"], "format": fmt.to_numpy()[X["fmt"].to_numpy(int)],
        "laundering": c["label"].astype(np.int8), "pattern": c["family"].astype(str),
        "why": ["; ".join(f"{LABELS[cols[j]]} ({phi[i, j]:+.1f})" for j in top[i]) for i in range(len(c))]})
    out.to_parquet(SPACE / "data" / "candidates.parquet")
    pd.DataFrame({"account": names[acct], "hours": cost.astype(np.float32)}).to_parquet(SPACE / "data" / "accounts.parquet")
    for f in ("summary", "calibration_elliptic", "calibration_aml", "fdr", "cases", "rolling", "cost_sensitivity"):
        json.loads((ARTIFACTS / f"{f}.json").read_text())   # fail here rather than in the app
        shutil.copy(ARTIFACTS / f"{f}.json", SPACE / "data" / f"{f}.json")
    shutil.copy(ROOT / "src" / "shadow" / "coverage.py", SPACE / "coverage.py")
    size = sum(f.stat().st_size for f in SPACE.rglob("*") if f.is_file()) / 1e6
    print(f"{len(out)} transactions, {len(acct)} accounts, space is {size:.1f} MB")


if __name__ == "__main__":
    main()
