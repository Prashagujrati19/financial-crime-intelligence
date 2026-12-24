"""Load the raw datasets and write typed parquet files.

Usage: python -m shadow.data amlworld | elliptic
"""
import sys

import numpy as np
import pandas as pd
import pyarrow.csv as pv

from .paths import PROCESSED, RAW

COLS = ["timestamp", "from_bank", "from_acct", "to_bank", "to_acct", "amt_recv",
        "cur_recv", "amt_paid", "cur_paid", "fmt", "label"]
KEY = COLS  # a pattern line repeats the full transaction row


def parse_patterns(text: str) -> pd.DataFrame:
    """One row per transaction listed in the patterns file, with attempt id and family."""
    rows, attempt, family = [], -1, None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("BEGIN"):
            attempt += 1
            family = line.split(" - ", 1)[1].split(":")[0].strip()
        elif line.startswith("END"):
            family = None
        elif line and family is not None:
            rows.append(line.split(",") + [attempt, family])
    df = pd.DataFrame(rows, columns=COLS + ["attempt", "family"])
    for c in ("amt_recv", "amt_paid"):
        df[c] = df[c].astype(float)
    df["label"] = df["label"].astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y/%m/%d %H:%M")
    return df


def prepare_amlworld() -> pd.DataFrame:
    src = RAW / "amlworld"
    text = {c: "string" for c in ("from_bank", "from_acct", "to_bank", "to_acct")}
    df = pv.read_csv(
        src / "HI-Small_Trans.csv",
        read_options=pv.ReadOptions(column_names=COLS, skip_rows=1),
        convert_options=pv.ConvertOptions(column_types=text, timestamp_parsers=["%Y/%m/%d %H:%M"]),
    ).to_pandas()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    pat = parse_patterns((src / "HI-Small_Patterns.txt").read_text())

    # Identical rows are matched one-to-one through an occurrence counter.
    pos = df[df["label"] == 1].copy()
    pos["row"] = pos.index
    pos["occ"] = pos.groupby(KEY).cumcount()
    pat["occ"] = pat.groupby(KEY).cumcount()
    hit = pos.merge(pat, on=KEY + ["occ"], how="inner")
    print(f"pattern rows {len(pat)}, matched to transactions {len(hit)}")
    df["attempt"] = np.int32(-1)
    df["family"] = "NONE"
    df.loc[hit["row"], "attempt"] = hit["attempt"].to_numpy(np.int32)
    df.loc[hit["row"], "family"] = hit["family"].to_numpy()

    src_key = df["from_bank"] + "_" + df["from_acct"]
    dst_key = df["to_bank"] + "_" + df["to_acct"]
    codes, uniq = pd.factorize(pd.concat([src_key, dst_key], ignore_index=True))
    n = len(df)
    df["src"], df["dst"] = codes[:n].astype(np.int32), codes[n:].astype(np.int32)
    for c in ("cur_recv", "cur_paid", "fmt", "family"):
        df[c] = df[c].astype("category")
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df.drop(columns=["from_acct", "to_acct"]).to_parquet(PROCESSED / "aml.parquet")
    pd.DataFrame({"account": uniq}).to_parquet(PROCESSED / "aml_accounts.parquet")
    return df


def prepare_elliptic() -> pd.DataFrame:
    src = RAW / "elliptic"
    feats = pv.read_csv(src / "elliptic_txs_features.csv",
                        read_options=pv.ReadOptions(autogenerate_column_names=True)).to_pandas()
    feats.columns = ["tx", "step"] + [f"f{i}" for i in range(feats.shape[1] - 2)]
    cls = pd.read_csv(src / "elliptic_txs_classes.csv", dtype=str)
    # -1 keeps "unknown" separate from licit throughout the project.
    lab = cls["class"].map({"1": 1, "2": 0, "unknown": -1})
    feats["label"] = feats["tx"].map(dict(zip(cls["txId"].astype("int64"), lab))).astype(np.int8)
    fcols = [c for c in feats if c.startswith("f")]
    feats[fcols] = feats[fcols].astype(np.float32)
    feats.to_parquet(PROCESSED / "ell_nodes.parquet")
    pos = pd.Series(np.arange(len(feats)), index=feats["tx"])
    e = pd.read_csv(src / "elliptic_txs_edgelist.csv")
    pd.DataFrame({"src": pos.loc[e["txId1"]].to_numpy(), "dst": pos.loc[e["txId2"]].to_numpy()}
                 ).to_parquet(PROCESSED / "ell_edges.parquet")
    return feats


if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    {"amlworld": prepare_amlworld, "elliptic": prepare_elliptic}[sys.argv[1]]()
