"""Hyperparameter search with the same budget for every model.

Each search tries N_CONFIGS settings: the hand-set default first, then random draws.
The winner is chosen by average precision on the validation period only and written
to configs/, where every later step reads it. Test data never influences a setting.

The graph network is too slow to train every candidate in full. All candidates train for a
third of the epochs, then the best three train in full and the winner is chosen among those.
A setting that looks best in a short run can diverge in a full one, so the short runs alone
are not trusted. A run whose loss diverges is rejected whatever its score.

Usage: python -m shadow.tune xgb "<feature set>" | gnn | gnn finalists | elliptic
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from .paths import CONFIGS, PROCESSED

N_CONFIGS = 8
XGB_SPACE = dict(learning_rate=[0.03, 0.05, 0.08, 0.15], max_depth=[4, 6, 7, 9, 11], min_child_weight=[1, 5, 20],
                 subsample=[0.6, 0.8, 1.0], colsample_bytree=[0.5, 0.8, 1.0], reg_lambda=[1.0, 5.0, 20.0])
GNN_SPACE = dict(dim=[32, 64, 96], k1=[4, 8, 12], k2=[2, 4], lr=[1e-3, 3e-3, 6e-3], wd=[1e-4, 1e-3, 1e-2],
                 dropout=[0.0, 0.1, 0.3])
GNN_SEARCH_EPOCHS, GNN_FULL_EPOCHS, GNN_FINALISTS = 10, 30, 3   # short runs for all, full runs for the best three
ELL_XGB_SPACE = dict(learning_rate=[0.02, 0.05, 0.1], max_depth=[4, 6, 8, 10], subsample=[0.6, 0.8, 1.0],
                     colsample_bytree=[0.3, 0.5, 0.8], min_child_weight=[1, 5], reg_lambda=[1.0, 5.0, 20.0])
# GraphSAGE runs full-batch on 203,769 nodes: widths above 128 do not fit a 4 GB GPU.
SAGE_SPACE = dict(h=[32, 64, 128], dropout=[0.1, 0.3, 0.5], lr=[2e-3, 5e-3, 1e-2], wd=[5e-4, 5e-3, 5e-2])


def draws(space: dict, default: dict, seed=0, n=N_CONFIGS) -> list:
    """The default, then n - 1 distinct random settings."""
    rng, out = np.random.default_rng(seed), [{k: default[k] for k in space}]
    while len(out) < n:
        c = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        if c not in out:
            out.append(c)
    return out


def search(configs, evaluate, label):
    """evaluate(config) -> (validation AP, extra settings to keep). Returns (best, trials)."""
    trials = []
    for i, c in enumerate(configs):
        t0 = time.time()
        ap, extra = evaluate(c)
        trials.append({**c, **extra, "val_ap": round(float(ap), 5)})
        print(f"{label} {i} {trials[-1]} {time.time() - t0:.0f}s", flush=True)
    best = max(trials, key=lambda t: t["val_ap"])
    return {k: v for k, v in best.items() if k != "val_ap"}, trials


def save(name, best, trials, note, **more):
    CONFIGS.mkdir(exist_ok=True)
    (CONFIGS / f"{name}.json").write_text(json.dumps(dict(selected_on=note, best=best, trials=trials, **more), indent=1) + "\n")


def tune_xgb(name):
    from .features import FEATURE_SETS
    from .metrics import average_precision
    from .train_aml import PARAMS, fit_xgb, predict
    cols = FEATURE_SETS[name]
    d = pd.read_parquet(PROCESSED / "aml_features.parquet", columns=cols + ["label", "split"])
    tr, va = d[d["split"] == "train"], d[d["split"] == "val"]
    del d

    def evaluate(c):
        m = fit_xgb(tr[cols], tr["label"].to_numpy(), va[cols], va["label"].to_numpy(), 0, params=c)
        return average_precision(va["label"], predict(m, va[cols])), {"rounds": m.best_iteration + 1}
    best, trials = search(draws(XGB_SPACE, PARAMS), evaluate, f"xgb {name}")
    save(f"xgb_{list(FEATURE_SETS).index(name)}", best, trials, "average precision on the validation day, 7 Sept")


def tune_gnn(reuse_short_runs=False):
    import torch
    from .temporal_gnn import DEFAULT, main

    def evaluate(epochs, last_only):
        def run(c):
            try:
                return main(0, epochs, c, search=True, last_only=last_only), {}
            except torch.OutOfMemoryError:
                return -1.0, {"failed": "out of GPU memory"}
            except FloatingPointError as e:
                return -1.0, {"failed": str(e)}
            finally:
                torch.cuda.empty_cache()
        return run
    if reuse_short_runs:
        trials = json.loads((CONFIGS / "gnn.json").read_text())["trials"]
    else:
        _, trials = search(draws(GNN_SPACE, DEFAULT), evaluate(GNN_SEARCH_EPOCHS, True), "gnn")
    top = sorted(trials, key=lambda t: -t["val_ap"])[:GNN_FINALISTS]
    best, finalists = search([{k: t[k] for k in GNN_SPACE} for t in top], evaluate(GNN_FULL_EPOCHS, False), "gnn full")
    if "failed" in best:
        raise RuntimeError("every finalist failed")
    save("gnn", best, trials, f"average precision on the validation day, 7 Sept: {GNN_SEARCH_EPOCHS} epochs for every setting, "
         f"then {GNN_FULL_EPOCHS} epochs for the best {GNN_FINALISTS}", finalists=finalists)


def tune_elliptic():
    from . import elliptic as E
    d = pd.read_parquet(PROCESSED / "ell_nodes.parquet")
    y, step = d["label"].to_numpy(), d["step"].to_numpy()
    tr, va = (y >= 0) & (step <= 29), (y >= 0) & (step >= 30) & (step <= 34)
    best, trials = {}, {}
    for name, cols in E.FEATURES.items():
        X = d[cols].to_numpy()
        best[f"xgb|{name}"], trials[f"xgb|{name}"] = search(
            draws(ELL_XGB_SPACE, E.XGB_DEFAULT), lambda c: (E.run_xgb(X, y, tr, va, 0, c)[1], {}), f"xgb {name}")
        best[f"sage|{name}"], trials[f"sage|{name}"] = search(
            draws(SAGE_SPACE, E.SAGE_DEFAULT), lambda c: (E.run_sage(d, cols, tr, va, 0, c)[1], {}), f"sage {name}")
    save("elliptic", best, trials, "average precision on validation steps 30 to 34")


if __name__ == "__main__":
    {"xgb": lambda: tune_xgb(sys.argv[2]), "gnn": lambda: tune_gnn(sys.argv[2:] == ["finalists"]),
     "elliptic": tune_elliptic}[sys.argv[1]]()
