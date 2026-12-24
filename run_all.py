"""Reproduce everything from raw data to dashboard files and documents.

About an hour with a 4 GB GPU. The two graph networks train on the GPU while the tree
models run on the CPU; peak memory is about 8 GB. Tuned settings are read from
configs/. To repeat the search itself, run `python -m shadow.tune` first (see its help).

Usage: python run_all.py
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

PREP = [["download"], ["data", "amlworld"], ["data", "elliptic"], ["features"]]
GPU = [*[["temporal_gnn", str(s)] for s in range(3)], ["elliptic"]]
CPU = [*[["train_aml", s] for s in ("format only", "transaction", "+ account history", "+ graph")],
       ["unseen", "0", "1"], ["unseen", "unsupervised"], ["ablation", "0", "1"], ["rolling"]]
LAST = [["calibration"], ["fdr"], ["cases"], ["summary"], ["export_space"], ["export_web"], ["report"]]
ENV = {**os.environ, "PYTHONPATH": "src", "PYTHONUTF8": "1", "PYTHONWARNINGS": "ignore"}


def lane(steps):
    for mod, *args in steps:
        t = time.time()
        subprocess.run([sys.executable, "-m", f"shadow.{mod}", *args], check=True, env=ENV)
        print(f"{mod} {' '.join(args)}: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    start = time.time()
    for d in ("data/processed", "artifacts/scores"):
        os.makedirs(d, exist_ok=True)
    lane(PREP)
    with ThreadPoolExecutor(2) as ex:
        for f in [ex.submit(lane, GPU), ex.submit(lane, CPU)]:
            f.result()   # re-raises if a lane failed
    lane(LAST)
    print(f"all done in {(time.time() - start) / 60:.0f} min")
