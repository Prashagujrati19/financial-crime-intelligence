"""Does the gain from graph features hold on every day, not only on the two test days?

For each test day from 5 to 10 September: train on everything up to two days earlier,
stop early on the day before, test on that day. Settings are the tuned ones. They were
chosen on 7 September, so the folds that test on or before that day are not blind to them.

Usage: python -m shadow.rolling
"""
import json

import numpy as np
import pandas as pd

from .features import FEATURE_SETS
from .metrics import average_precision, bootstrap_ap, ci
from .paths import ARTIFACTS, PROCESSED
from .train_aml import fit_xgb, predict, tuned_params

DAYS = range(5, 11)
SETS = {"history": "+ account history", "graph": "+ graph"}


def main():
    cols = FEATURE_SETS["+ graph"]
    d = pd.read_parquet(PROCESSED / "aml_features.parquet", columns=cols + ["label", "attempt", "timestamp"])
    day, y, attempt = d["timestamp"].dt.day.to_numpy(), d["label"].to_numpy(), d["attempt"].to_numpy()
    rows = []
    for test in DAYS:
        tr, va, te = day <= test - 2, day == test - 1, day == test
        s = {}
        for key, name in SETS.items():
            c = FEATURE_SETS[name]
            m = fit_xgb(d.loc[tr, c], y[tr], d.loc[va, c], y[va], 0, params=tuned_params(name))
            s[key] = predict(m, d.loc[te, c])
        boot = bootstrap_ap(y[te], s, attempt[te], 200)
        rows.append(dict(day=test, weekday=pd.Timestamp(2022, 9, test).day_name(), payments=int(te.sum()),
                         laundering=int(y[te].sum()), history=average_precision(y[te], s["history"]),
                         graph=average_precision(y[te], s["graph"]), gain_ci=ci(boot["graph"] - boot["history"])))
        rows[-1]["gain"] = rows[-1]["graph"] - rows[-1]["history"]
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    (ARTIFACTS / "rolling.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
