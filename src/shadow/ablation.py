"""Which graph features carry the gain? Refit XGBoost with one group removed or added.

Usage: python -m shadow.ablation <worker> <n_workers>
"""
import json
import sys

import pandas as pd

from .features import ACCT, FEATURE_SETS, TX
from .metrics import average_precision
from .paths import ARTIFACTS, PROCESSED
from .train_aml import fit_xgb, predict, tuned_params

GROUPS = {"reciprocity": ["reverse_n"], "motifs": ["cycle3", "cycle4", "common_mid"],
          "flow-through": ["passthrough", "inflow_match", "src_since_in", "dst_since_out"],
          "degree and fan rates": ["src_fanout_rate", "src_outdeg", "src_fanin_rate", "src_indeg", "dst_fanin_rate",
                                   "dst_indeg", "dst_fanout_rate", "dst_outdeg"],
          "pair history": ["pair_n"]}

if __name__ == "__main__":
    w, n = int(sys.argv[1]), int(sys.argv[2])
    full, base = FEATURE_SETS["+ graph"], TX + ACCT
    jobs = {**{f"drop|{g}": [c for c in full if c not in v] for g, v in GROUPS.items()},
            **{f"add|{g}": base + v for g, v in GROUPS.items()}}
    d = pd.read_parquet(PROCESSED / "aml_features.parquet", columns=full + ["label", "split"])
    tr, va, te = (d[d["split"] == s] for s in ("train", "val", "test"))
    res = {}
    for k in list(jobs)[w::n]:
        m = fit_xgb(tr[jobs[k]], tr["label"].to_numpy(), va[jobs[k]], va["label"].to_numpy(), 0, params=tuned_params("+ graph"))
        res[k] = average_precision(te["label"], predict(m, te[jobs[k]]))
        print(k, round(res[k], 4), flush=True)
    (ARTIFACTS / f"ablation_{w}.json").write_text(json.dumps(res, indent=1))
