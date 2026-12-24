"""Reproduce everything from raw data to dashboard files, about 45 minutes with a 4 GB GPU.

Steps run one after another so that memory stays under about 8 GB.
Usage: python run_all.py [first step number]
"""
import os
import subprocess
import sys
import time

STEPS = [["download"], ["data", "amlworld"], ["data", "elliptic"], ["features"],
         *[["train_aml", s] for s in ("format only", "transaction", "+ account history", "+ graph")],
         *[["temporal_gnn", str(s)] for s in range(3)], ["elliptic"],
         ["unseen", "0", "1"], ["unseen", "unsupervised"], ["ablation", "0", "1"],
         ["calibration"], ["fdr"], ["cases"], ["summary"], ["export_space"], ["export_web"]]

if __name__ == "__main__":
    env = {**os.environ, "PYTHONPATH": "src", "PYTHONUTF8": "1"}
    for d in ("data/processed", "artifacts/scores"):
        os.makedirs(d, exist_ok=True)
    for i, (mod, *args) in enumerate(STEPS):
        if i < (int(sys.argv[1]) if len(sys.argv) > 1 else 0):
            continue
        t = time.time()
        print(f"[{i}] {mod} {' '.join(args)}", flush=True)
        subprocess.run([sys.executable, "-m", f"shadow.{mod}", *args], check=True, env=env)
        print(f"[{i}] done in {time.time() - t:.0f}s", flush=True)
