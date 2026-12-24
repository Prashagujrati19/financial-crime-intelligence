"""Temporal graph attention network for transaction scoring on AMLworld.

For a transaction (s, r, t) the model reads the most recent transactions of both
parties before t, and for each of those the counterparty's own recent
transactions before that earlier time. Sampling is strictly causal by
construction, so no future edge can enter a prediction.

Usage: python -m shadow.temporal_gnn <seed>
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import tuned
from .metrics import average_precision
from .paths import ARTIFACTS, PROCESSED

# dim: hidden width. k1, k2: neighbours per direction at hop 1 and hop 2. lr: peak of the one-cycle schedule.
DEFAULT = dict(dim=64, k1=8, k2=4, lr=3e-3, wd=1e-3, dropout=0.1)
BIG = 1 << 20            # larger than any minute value
NEG_PER_POS = 100


class Events:
    """All transactions on the device, plus per-account time-sorted incidence lists."""

    def __init__(self, d: pd.DataFrame, dev):
        T = lambda a, ty: torch.as_tensor(np.asarray(a), dtype=ty, device=dev)
        self.src, self.dst, self.t = T(d["src"], torch.long), T(d["dst"], torch.long), T(d["minute"], torch.long)
        self.num = torch.stack([T((d["log_usd"] - 7) / 3, torch.float32), T(d["same_bank"], torch.float32),
                                T(d["cross_cur"], torch.float32)], 1)
        self.fmt, self.cur = T(d["fmt"], torch.long), T(d["cur_paid"], torch.long)
        idx = T(np.flatnonzero((d["src"] != d["dst"]).to_numpy()), torch.long)
        self.order, self.key = [], []
        for acct in (self.src, self.dst):      # 0: account is sender, 1: account is receiver
            key, o = torch.sort(acct[idx] * BIG + self.t[idx], stable=True)
            self.key.append(key)
            self.order.append(idx[o])

    def recent(self, acct, t, k):
        """Last k outgoing and k incoming events of acct with minute < t -> (event, valid, direction)."""
        ev, ok, di = [], [], []
        back = torch.arange(1, k + 1, device=acct.device)
        for d in (0, 1):
            pos = torch.searchsorted(self.key[d], acct * BIG + t)[..., None] - back
            lo = torch.searchsorted(self.key[d], acct * BIG)[..., None]
            valid = pos >= lo
            ev.append(self.order[d][pos.clamp_min(0)])
            ok.append(valid)
            di.append(torch.full_like(pos, d))
        return torch.cat(ev, -1), torch.cat(ok, -1), torch.cat(di, -1)


class Attend(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.h = heads
        self.q, self.kv = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim)
        self.out = nn.Sequential(nn.Linear(2 * dim + 1, dim), nn.GELU(), nn.LayerNorm(dim))

    def forward(self, query, mem, ok):
        B, K, D = mem.shape
        q = self.q(query).view(B, 1, self.h, -1).transpose(1, 2)
        k, v = self.kv(mem).view(B, K, 2, self.h, -1).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2)) / k.shape[-1] ** 0.5
        a = a.masked_fill(~ok[:, None, None], -1e4).softmax(-1) * ok[:, None, None]
        msg = (a @ v).transpose(1, 2).reshape(B, D)
        return self.out(torch.cat([query, msg, ok.float().mean(1, keepdim=True)], 1))


class TemporalGNN(nn.Module):
    def __init__(self, dim=64, k1=8, k2=4, dropout=0.1):
        super().__init__()
        self.k1, self.k2 = k1, k2
        self.fmt, self.cur = nn.Embedding(7, 8), nn.Embedding(15, 8)
        self.freq = nn.Parameter(torch.logspace(0, -4, 8), requires_grad=False)
        self.edge = nn.Sequential(nn.Linear(3 + 16, dim), nn.GELU())
        self.event = nn.Sequential(nn.Linear(3 + 16 + 16 + 1 + 2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.up = nn.Linear(dim, dim)
        self.a1, self.a2 = Attend(dim), Attend(dim)
        self.role = nn.Embedding(2, dim)
        self.head = nn.Sequential(nn.Linear(3 * dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, 1))

    def raw(self, E, ev):
        return torch.cat([E.num[ev], self.fmt(E.fmt[ev]), self.cur(E.cur[ev])], -1)

    def events(self, E, ev, di, age, mark):
        ang = age[..., None].float() * self.freq
        return self.event(torch.cat([self.raw(E, ev), ang.cos(), ang.sin(), di[..., None].float(), mark], -1))

    def forward(self, E, tx):
        B = len(tx)
        acct = torch.cat([E.src[tx], E.dst[tx]])
        other = torch.cat([E.dst[tx], E.src[tx]])
        t = E.t[tx].repeat(2)
        ev, ok, di = E.recent(acct, t, self.k1)
        cp = torch.where(di == 0, E.dst[ev], E.src[ev])
        # Marks say whether a neighbour is one of the two scored accounts; without
        # them message passing cannot tell a closed cycle from an open path.
        mark = torch.stack([cp == other[:, None], cp == acct[:, None]], -1).float()
        m1 = self.events(E, ev, di, t[:, None] - E.t[ev], mark)

        fcp, ft = cp.reshape(-1), E.t[ev].reshape(-1)
        ev2, ok2, di2 = E.recent(fcp, ft, self.k2)
        ok2 = ok2 & ok.reshape(-1, 1)
        cp2 = torch.where(di2 == 0, E.dst[ev2], E.src[ev2])
        mark2 = torch.stack([cp2 == other.repeat_interleave(2 * self.k1)[:, None],
                             cp2 == acct.repeat_interleave(2 * self.k1)[:, None]], -1).float()
        m2 = self.events(E, ev2, di2, ft[:, None] - E.t[ev2], mark2)
        h1 = self.a1(m1.reshape(-1, m1.shape[-1]), m2, ok2).view_as(m1)
        e = self.edge(self.raw(E, tx))
        role = torch.arange(2, device=tx.device).repeat_interleave(B)
        h = self.a2(e.repeat(2, 1) + self.role(role), m1 + self.up(h1), ok)
        return self.head(torch.cat([e, h[:B], h[B:]], 1)).squeeze(1)


@torch.no_grad()
def score(model, E, idx, batch):
    model.eval()
    with torch.autocast("cuda", dtype=torch.float16, enabled=idx.is_cuda):
        return torch.cat([model(E, b).float() for b in idx.split(batch)]).cpu().numpy()


def batch_size(cfg):
    """Shrink the batch as the neighbourhood or width grows, so GPU memory stays near the default's."""
    return int(np.clip(2048 * (8 * 4 * 64) / (cfg["k1"] * cfg["k2"] * cfg["dim"]), 512, 2048))


def main(seed: int, epochs=30, cfg=None, search=False, last_only=False):
    """Train and score. With search=True: save nothing, return the best validation AP, stop if the loss diverges.

    last_only validates once, after the final epoch, instead of every third epoch.
    """
    cfg = {**DEFAULT, **tuned("gnn"), **(cfg or {})}
    batch = batch_size(cfg)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = pd.read_parquet(PROCESSED / "aml_features.parquet",
                        columns=["src", "dst", "minute", "log_usd", "same_bank", "cross_cur", "fmt",
                                 "cur_paid", "label", "split"])
    E = Events(d, dev)
    y = d["label"].to_numpy()
    idx = {s: torch.as_tensor(np.flatnonzero((d["split"] == s).to_numpy()), device=dev)
           for s in ("train", "val", "cal", "test")}
    tr = idx["train"].cpu().numpy()
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    n_neg = NEG_PER_POS * len(pos)
    offset = np.log(n_neg / len(neg))   # prior correction for negative sampling, added at inference
    model = TemporalGNN(cfg["dim"], cfg["k1"], cfg["k2"], cfg["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps = epochs * ((len(pos) + n_neg) // batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    rng, best, state = np.random.default_rng(seed), -1.0, None
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        ids = rng.permutation(np.r_[pos, rng.choice(neg, n_neg, replace=False)])
        total = 0.0
        for b in np.array_split(ids, len(ids) // batch + 1):
            bt = torch.as_tensor(b, device=dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                z = model(E, bt)
            loss = F.binary_cross_entropy_with_logits(z.float(), torch.as_tensor(y[b], dtype=torch.float32, device=dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(b)
        if not np.isfinite(total):
            if search:
                raise FloatingPointError(f"loss diverged in epoch {ep}")
            print(f"seed {seed} epoch {ep}: loss is not finite", flush=True)
        if ep != epochs - 1 if last_only else ep % 3 != 2:
            continue  # validation costs as much as an epoch of training
        ap = average_precision(y[idx["val"].cpu().numpy()], score(model, E, idx["val"], 4 * batch))
        if ap > best:
            best, state = ap, {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"seed {seed} epoch {ep} loss {total / len(ids):.4f} val AP {ap:.4f} {time.time() - t0:.0f}s", flush=True)
    if search:
        return best
    model.load_state_dict(state)
    torch.save(state, ARTIFACTS / f"tgnn_{seed}.pt")
    for s in ("val", "cal", "test"):
        z = score(model, E, idx[s], 4 * batch) + offset
        p = 1 / (1 + np.exp(-z))
        print(f"seed {seed} {s} AP {average_precision(y[idx[s].cpu().numpy()], z):.4f}")
        pd.DataFrame({f"gnn|temporal attention|{seed}": p}).to_parquet(ARTIFACTS / "scores" / f"aml_gnn{seed}_{s}.parquet")
    if dev.type == "cuda":
        print(f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main(int(sys.argv[1]))
