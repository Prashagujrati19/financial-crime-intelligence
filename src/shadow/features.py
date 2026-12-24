"""Causal features for AMLworld transactions.

Every history feature of a transaction at minute t uses only transactions with
timestamp strictly below t. Transactions sharing a minute are scored together
before any of them updates the state, so ties cannot leak either.

Usage: python -m shadow.features
"""
import numpy as np
import pandas as pd
from numba import njit, types
from numba.typed import Dict

from .paths import PROCESSED

START, TRAIN_END = pd.Timestamp("2022-09-01"), pd.Timestamp("2022-09-07")
VAL_END, CAL_END, TEST_END = (pd.Timestamp(f"2022-09-{d:02d}") for d in (8, 9, 11))
HALF_LIFE = 1440.0  # minutes
K = 8               # recent distinct neighbours remembered per account and direction

TX = ["log_usd", "hour", "fmt", "cur_paid", "cur_recv", "same_bank", "self_loop", "cross_cur"]
ACCT = ["src_out_rate", "src_out_n", "src_amt_z", "src_since_out",
        "dst_in_rate", "dst_in_n", "dst_amt_z", "dst_since_in"]
GRAPH = ["src_fanout_rate", "src_outdeg", "src_fanin_rate", "src_indeg", "src_since_in",
         "dst_fanin_rate", "dst_indeg", "dst_fanout_rate", "dst_outdeg", "dst_since_out",
         "pair_n", "reverse_n", "passthrough", "inflow_match", "cycle3", "cycle4", "common_mid"]
FEATURE_SETS = {"format only": ["fmt"], "transaction": TX, "+ account history": TX + ACCT,
                "+ graph": TX + ACCT + GRAPH}


@njit(cache=True)
def _stream(t, src, dst, amt, n_acct):
    """amt is log1p(USD). Returns float32 [n, len(ACCT) + len(GRAPH)]."""
    n = len(t)
    out = np.empty((n, 25), np.float32)
    # rates: 0 out tx, 1 in tx, 2 new out counterparties, 3 new in counterparties
    rate = np.zeros((n_acct, 4))
    seen = np.full((n_acct, 4), -1, np.int64)
    cnt = np.zeros((n_acct, 4), np.int64)       # same layout, undecayed
    mean = np.zeros((n_acct, 2))                # running mean of log amount, out / in
    last_in_amt = np.full(n_acct, np.nan)
    nb_out = np.full((n_acct, K), -1, np.int64)
    nb_in = np.full((n_acct, K), -1, np.int64)
    pair = Dict.empty(types.int64, types.int64)
    N = np.int64(n_acct)

    def_rate = np.log(2.0) / HALF_LIFE
    i = 0
    while i < n:
        j = i
        while j < n and t[j] == t[i]:
            j += 1
        now = t[i]
        for r in range(i, j):
            s, d, a = np.int64(src[r]), np.int64(dst[r]), amt[r]
            rs = np.zeros(4)
            rd = np.zeros(4)
            for q in range(4):
                if seen[s, q] >= 0:
                    rs[q] = rate[s, q] * np.exp(-def_rate * (now - seen[s, q]))
                if seen[d, q] >= 0:
                    rd[q] = rate[d, q] * np.exp(-def_rate * (now - seen[d, q]))
            f = out[r]
            f[0], f[1] = rs[0], cnt[s, 0]
            f[2] = a - mean[s, 0] if cnt[s, 0] else np.nan
            f[3] = now - seen[s, 0] if cnt[s, 0] else np.nan
            f[4], f[5] = rd[1], cnt[d, 1]
            f[6] = a - mean[d, 1] if cnt[d, 1] else np.nan
            f[7] = now - seen[d, 1] if cnt[d, 1] else np.nan
            f[8], f[9], f[10], f[11] = rs[2], cnt[s, 2], rs[3], cnt[s, 3]
            f[12] = now - seen[s, 3] if cnt[s, 3] else np.nan
            f[13], f[14], f[15], f[16] = rd[3], cnt[d, 3], rd[2], cnt[d, 2]
            f[17] = now - seen[d, 2] if cnt[d, 2] else np.nan
            f[18] = pair.get(s * N + d, 0)
            f[19] = pair.get(d * N + s, 0) if s != d else 0
            f[20] = np.log((rs[1] + 0.5) / (rs[0] + 0.5))
            f[21] = abs(a - last_in_amt[s])
            c3 = c4 = mid = 0
            if s != d:
                for x in range(K):
                    w = nb_in[s, x]
                    if w >= 0 and w != d and (d * N + w) in pair:      # d -> w -> s, closing s -> d
                        c3 += 1
                    v = nb_out[s, x]
                    if v >= 0 and v != d and (v * N + d) in pair:      # s -> v -> d already exists
                        mid += 1
                    if w >= 0 and w != d:
                        for y in range(K):
                            u = nb_out[d, y]
                            if u >= 0 and u != s and u != w and (u * N + w) in pair:
                                c4 += 1                                # d -> u -> w -> s
            f[22], f[23], f[24] = c3, c4, mid
        for r in range(i, j):
            s, d, a = np.int64(src[r]), np.int64(dst[r]), amt[r]
            if s == d:
                continue  # self transfers carry no network information
            key = s * N + d
            new = key not in pair
            pair[key] = pair.get(key, 0) + 1
            for acc, q in ((s, 0), (d, 1), (s, 2), (d, 3)):
                if q >= 2 and not new:
                    continue
                old = rate[acc, q] * np.exp(-def_rate * (now - seen[acc, q])) if seen[acc, q] >= 0 else 0.0
                rate[acc, q] = old + 1.0
                seen[acc, q] = now
                cnt[acc, q] += 1
            mean[s, 0] += (a - mean[s, 0]) / cnt[s, 0]
            mean[d, 1] += (a - mean[d, 1]) / cnt[d, 1]
            last_in_amt[d] = a
            if new:
                nb_out[s, (cnt[s, 2] - 1) % K] = d
                nb_in[d, (cnt[d, 3] - 1) % K] = s
        i = j
    return out


def fx_to_usd(df: pd.DataFrame) -> dict:
    """USD per unit of each currency, from cross-currency transactions in the training days."""
    x = df[(df["timestamp"] < TRAIN_END) & (df["cur_recv"] == "US Dollar") & (df["cur_paid"] != "US Dollar")]
    rate = (x["amt_recv"] / x["amt_paid"]).groupby(x["cur_paid"].astype(str)).median().to_dict()
    rate["US Dollar"] = 1.0
    missing = set(df["cur_paid"].astype(str).unique()) - set(rate)
    if missing:
        raise ValueError(f"no exchange rate for {missing}")
    return rate


def split_of(ts: pd.Series) -> np.ndarray:
    return np.select([ts < TRAIN_END, ts < VAL_END, ts < CAL_END], ["train", "val", "cal"], "test")


def build() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / "aml.parquet")
    df = df[df["timestamp"] < TEST_END].reset_index(drop=True)  # drop the simulator's tail
    rate = fx_to_usd(df)
    usd = df["amt_paid"].to_numpy() * df["cur_paid"].astype(str).map(rate).to_numpy()
    f = pd.DataFrame({
        "log_usd": np.log1p(usd), "hour": df["timestamp"].dt.hour,
        "fmt": df["fmt"].cat.codes, "cur_paid": df["cur_paid"].cat.codes, "cur_recv": df["cur_recv"].cat.codes,
        "same_bank": df["from_bank"] == df["to_bank"], "self_loop": df["src"] == df["dst"],
        "cross_cur": df["cur_paid"].astype(str) != df["cur_recv"].astype(str)}).astype(np.float32)
    minute = ((df["timestamp"] - START) // pd.Timedelta(minutes=1)).to_numpy(np.int64)
    n_acct = int(max(df["src"].max(), df["dst"].max())) + 1
    hist = _stream(minute, df["src"].to_numpy(), df["dst"].to_numpy(), np.log1p(usd), n_acct)
    f = pd.concat([f, pd.DataFrame(hist, columns=ACCT + GRAPH)], axis=1)
    meta = df[["timestamp", "src", "dst", "label", "attempt", "family"]].assign(
        usd=usd, minute=minute, split=split_of(df["timestamp"]))
    out = pd.concat([meta, f], axis=1)
    out.to_parquet(PROCESSED / "aml_features.parquet")
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    d = build()
    print(d.shape, f"{time.time() - t0:.0f}s")
    print(d.groupby("split")["label"].agg(["size", "sum", "mean"]))
    print(d.groupby("label")[GRAPH + ACCT].mean().T.round(3).to_string())
