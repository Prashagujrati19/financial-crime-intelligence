"""Build web/data.json for the frontend from the dashboard sample in space/data.

Needs no raw data. The network map is laid out here once, so the browser only draws it.

Usage: python -m shadow.export_web
"""
import json
import re

import networkx as nx
import numpy as np
import pandas as pd
from numba import njit

from .paths import ROOT

SRC, OUT = ROOT / "space" / "data", ROOT / "web" / "data.json"
REASON = re.compile(r"(.+) \(([+-][\d.]+)\)$")


@njit(cache=True)
def pack(radii):
    """Centre of each circle: the first free slot along a widened spiral. Radii must be descending."""
    out, k = np.empty((len(radii), 2)), 0
    for i, r in enumerate(radii):
        k = int(k * 0.9)
        while True:
            rad, ang = 0.32 * np.sqrt(k), k * 2.399963
            x, y = 1.45 * rad * np.cos(ang), rad * np.sin(ang)
            free = True
            for j in range(i):
                gap = radii[j] + r + 0.25
                if (out[j, 0] - x) ** 2 + (out[j, 1] - y) ** 2 <= gap * gap:
                    free = False
                    break
            if free:
                break
            k += 1
        out[i] = x, y
    return out


def layout(a, b, n):
    """Lay out each connected group on its own, then pack the groups outwards on a spiral, largest first."""
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from((int(s), int(d)) for s, d in zip(a, b) if s != d)
    groups = sorted((sorted(c) for c in nx.connected_components(g)), key=lambda c: (-len(c), c[0]))
    shapes, radii = [], []
    for c in groups:
        if len(c) == 1:
            local, r = np.zeros((1, 2)), 0.6
        elif len(c) == 2:
            t = (c[0] * 2.399963) % np.pi
            local, r = np.array([[np.cos(t), np.sin(t)], [-np.cos(t), -np.sin(t)]]) * 0.7, 1.1
        else:
            h = g.subgraph(c)
            pos = nx.kamada_kawai_layout(h) if len(c) <= 120 else nx.spring_layout(h, seed=0, iterations=200)
            local = np.array([pos[i] for i in c])
            local -= (local.max(0) + local.min(0)) / 2
            r = 0.95 * np.sqrt(len(c)) + 0.5
            local *= (r - 0.4) / max(np.linalg.norm(local, axis=1).max(), 1e-9)
        shapes.append(local)
        radii.append(r)
    xy = np.zeros((n, 2))
    for c, local, centre in zip(groups, shapes, pack(np.array(radii))):
        xy[c] = local + centre
    return xy


def main():
    tx, acc = pd.read_parquet(SRC / "candidates.parquet"), pd.read_parquet(SRC / "accounts.parquet")
    a, b, p, n = tx["a"].to_numpy(), tx["b"].to_numpy(), tx["p"].to_numpy(float), len(acc)
    cost = acc["hours"].to_numpy(float).round(2)
    xy = layout(a, b, n)

    # Rankings are exported because ties are common and must break the same way as in cases.py.
    top = np.zeros(n)
    np.maximum.at(top, a, p)
    np.maximum.at(top, b, p)
    orders = {"risk": np.argsort(-top)}
    for goal, L in {"count": np.ones(len(p)), "usd": np.minimum(tx["usd"].to_numpy(), 1e6)}.items():
        add = np.bincount(a, p * L, n) + np.bincount(b, np.where(a == b, 0, p * L), n)
        orders[f"value_{goal}"] = np.argsort(-add / cost)

    names, why = {}, []
    for w in tx["why"]:
        pairs = [REASON.match(x).groups() for x in w.split("; ")]
        why.append([[names.setdefault(k, len(names)), float(v)] for k, v in pairs])
    fmts = sorted(tx["format"].unique())
    J = {f: json.loads((SRC / f"{f}.json").read_text()) for f in ("summary", "calibration_elliptic", "fdr", "cases", "rolling")}
    S, sens = J["summary"], pd.DataFrame(json.loads((SRC / "cost_sensitivity.json").read_text()))
    gain = next(r["diff"] for r in S["elliptic"]["all_diffs"] if r["a"] == "xgb|local + neighbours" and r["b"] == "xgb|local")
    sat = next(r["fdp"] for r in J["fdr"]["real"] if r["setting"] == "next days: 10 Sept" and r["alpha"] == 0.1)
    facts = dict(test=f"{S['counts']['test']:,}", cand=f"{len(tx):,}", ell_gain=f"{gain:.3f}", none=str(S["test_family_counts"]["NONE"]),
                 test_laundering=str(S["counts"]["test_laundering"]), cand_laundering=str(int(tx["laundering"].sum())), fdr_sat=f"{sat:.0%}",
                 sens_n=str(len(sens)), sens_ordered=str(int(((sens.overlap >= sens.value) & (sens.value >= sens.risk)).sum())))
    data = dict(
        accounts=dict(id=acc["account"].tolist(), hours=cost.tolist(), x=xy[:, 0].round(2).tolist(), y=xy[:, 1].round(2).tolist()),
        tx=dict(a=a.tolist(), b=b.tolist(), p=p.tolist(), usd=tx["usd"].tolist(), laundering=tx["laundering"].tolist(),
                time=tx["time"].dt.strftime("%d %b %H:%M").tolist(), format=[fmts.index(f) for f in tx["format"]],
                pattern=tx["pattern"].tolist(), why=why),
        formats=fmts, reasons=list(names), facts=facts, orders={k: v.tolist() for k, v in orders.items()}, **J)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"{OUT.name}: {OUT.stat().st_size / 1e6:.2f} MB, map spans {np.ptp(xy, axis=0).round(0)}")


if __name__ == "__main__":
    main()
