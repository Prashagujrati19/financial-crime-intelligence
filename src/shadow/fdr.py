"""Alert lists with a target false discovery rate, checked against the true labels.

Usage: python -m shadow.fdr
"""
import json

import numpy as np
import pandas as pd

from .conformal import benjamini_hochberg, conformal_pvalues, fdp_power, simulate
from .paths import ARTIFACTS, PROCESSED

ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.5)


def main():
    meta = pd.read_parquet(PROCESSED / "aml_features.parquet", columns=["label", "split", "timestamp"])
    part = {s: meta[meta["split"] == s] for s in ("val", "cal", "test")}
    y = {s: p["label"].to_numpy() for s, p in part.items()}
    s = {k: pd.read_parquet(ARTIFACTS / "scores" / f"aml_3_{k}.parquet").filter(like="xgb").mean(axis=1).to_numpy(float)
         for k in part}
    rng, rows = np.random.default_rng(0), []

    # Reference case where exchangeability holds by design: calibration day split at random.
    for a in ALPHAS:
        r = []
        for _ in range(20):
            half = rng.random(len(y["cal"])) < 0.5
            p = conformal_pvalues(s["cal"][half & (y["cal"] == 0)], s["cal"][~half])
            r.append(fdp_power(benjamini_hochberg(p, a), y["cal"][~half]))
        rows.append(dict(setting="same day, random split", alpha=a, fdp=np.mean(r, 0)[0], power=np.mean(r, 0)[1]))
    # Deployment case: calibrate on 8 Sept, alert on each later day.
    day = part["test"]["timestamp"].dt.day.to_numpy()
    for d in (9, 10):
        p = conformal_pvalues(s["cal"][y["cal"] == 0], s["test"][day == d])
        for a in ALPHAS:
            sel = benjamini_hochberg(p, a)
            f = fdp_power(sel, y["test"][day == d])
            rows.append(dict(setting=f"next days: {d} Sept", alpha=a, fdp=f[0], power=f[1], alerts=int(sel.sum())))
    sim = [dict(shift=h, alpha=0.1, fdr=float(v[0]), power=float(v[1])) for h in (0, 0.1, 0.25, 0.5, 1.0)
           for v in [simulate(h)]]
    (ARTIFACTS / "fdr.json").write_text(json.dumps(dict(real=rows, simulation=sim), indent=1, default=float))
    print(pd.DataFrame(rows).round(3).to_string())
    print(pd.DataFrame(sim).round(3).to_string())


if __name__ == "__main__":
    main()
