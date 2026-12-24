import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from coverage import covered, greedy_coverage, rank_fill

DATA = Path(__file__).parent / "data"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, AXIS, REST = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b8b8b8"

st.set_page_config(page_title="SHADOW", page_icon="🔎", layout="wide")


@st.cache_data
def load():
    j = {f.stem: json.loads(f.read_text()) for f in DATA.glob("*.json")}
    return j, pd.read_parquet(DATA / "candidates.parquet"), pd.read_parquet(DATA / "accounts.parquet")


J, TX, ACC = load()
S = J["summary"]


def style(fig, height, x="", y="", legend=True):
    fig.update_layout(height=height, margin=dict(l=8, r=16, t=36 if legend else 12, b=8), plot_bgcolor="#ffffff",
                      paper_bgcolor="#ffffff", font=dict(family="system-ui, Segoe UI, sans-serif", size=13, color=INK),
                      showlegend=legend, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), barcornerradius=4,
                      hoverlabel=dict(bgcolor="#ffffff", font_color=INK), bargap=0.35, bargroupgap=0.08)
    fig.update_xaxes(title=x, gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont_color=MUTED, title_font_color=MUTED)
    fig.update_yaxes(title=y, gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont_color=MUTED, title_font_color=MUTED)
    return fig


def show(fig, key):
    st.plotly_chart(fig, key=key, config=dict(displayModeBar=False))


def table(df, label="Show the numbers"):
    with st.expander(label):
        st.dataframe(df, hide_index=True)


NAMES = {"xgb|format only": "Payment format only", "xgb|transaction": "Transaction details",
         "xgb|+ account history": "+ account history", "xgb|+ graph": "+ graph features",
         "gnn|temporal attention": "Temporal graph network"}


def interval_chart(rows, names, key, highlight):
    r = [next(x for x in rows if x["model"] == m) for m in names][::-1]
    lab = [names[x["model"]] for x in r]
    ap = np.array([x["ap"] for x in r])
    lo, hi = np.array([x["ap_ci"] for x in r]).T
    fig = go.Figure(go.Scatter(
        x=ap, y=lab, mode="markers+text", text=[f"{v:.2f}" for v in ap], textposition="top center", cliponaxis=False,
        marker=dict(size=11, color=[BLUE if x["model"] == highlight else REST for x in r]),
        error_x=dict(type="data", symmetric=False, array=hi - ap, arrayminus=ap - lo, color=MUTED, thickness=1.5, width=0),
        customdata=np.c_[lo, hi], hovertemplate="%{y}<br>%{x:.3f} (95% CI %{customdata[0]:.3f} to %{customdata[1]:.3f})<extra></extra>"))
    style(fig, 60 + 56 * len(r), "Average precision on the test period (1 is perfect)", legend=False)
    fig.update_xaxes(range=[-0.02, 1])
    fig.update_yaxes(showgrid=False, tickfont_color=INK, range=[-0.5, len(r) - 0.4])
    show(fig, key)
    table(pd.DataFrame([{"Model": names[x["model"]], "Average precision": round(x["ap"], 4), "95% low": round(x["ap_ci"][0], 4),
                         "95% high": round(x["ap_ci"][1], 4), "Recall at 0.1% false positives": round(x["recall_fpr_0_1pct"], 3),
                         "Seeds": x["seeds"]} for x in r[::-1]]))


st.title("SHADOW")
st.markdown("Finding money laundering in payment networks, and checking where the statistics stop holding.")
tabs = st.tabs(["Case planner", "Do networks help?", "Unseen patterns", "Drift and uncertainty", "Method and limits"])

with tabs[0]:
    c1, c2, c3 = st.columns([2, 2, 2])
    hours = c1.slider("Investigator hours available", 20, 400, 200, 10)
    goal = c2.selectbox("Maximise", ["Laundering transactions found", "Laundered money found (USD, capped at 1M each)"])
    plan = c3.selectbox("Show plan", ["Overlap-aware", "Value per hour", "Highest risk first"])
    a, b, p = TX["a"].to_numpy(), TX["b"].to_numpy(), TX["p"].to_numpy(float)
    cost, n = ACC["hours"].to_numpy(float), len(ACC)
    money = goal.startswith("Laundered")
    L = np.minimum(TX["usd"].to_numpy(), 1e6) if money else np.ones(len(TX))
    v = p * L

    @st.cache_data
    def plans(hours, money):
        add = np.bincount(a, v, n) + np.bincount(b, np.where(a == b, 0, v), n)
        top = np.zeros(n)
        np.maximum.at(top, a, p)
        np.maximum.at(top, b, p)
        return {"Overlap-aware": greedy_coverage(a, b, v, cost, hours),
                "Value per hour": rank_fill(np.argsort(-add / cost), cost, hours),
                "Highest risk first": rank_fill(np.argsort(-top), cost, hours)}

    P = plans(hours, money)
    truth = TX["laundering"].to_numpy() * L
    found = {k: truth[covered(s, a, b)].sum() for k, s in P.items()}
    f = (lambda x: f"${x / 1e6:,.1f}M") if money else (lambda x: f"{x:,.0f}")
    sel = P[plan]
    m = covered(sel, a, b)
    k = st.columns(4)
    k[0].metric("Accounts to investigate", f"{len(sel):,}")
    k[1].metric("Hours used", f"{cost[sel].sum():,.0f} of {hours}")
    k[2].metric("Model expects to find", f((v[m]).sum()))
    k[3].metric("Actually there", f(found[plan]), help="From the simulator's labels, which a real team would not have.")

    left, right = st.columns([2, 3])
    with left:
        st.subheader("Same hours, different plan")
        o = list(P)[::-1]
        fig = go.Figure(go.Bar(x=[found[i] for i in o], y=o, orientation="h", width=0.42, text=[f(found[i]) for i in o],
                               textposition="outside", cliponaxis=False, marker_color=[BLUE if i == plan else REST for i in o],
                               hovertemplate="%{y}: %{text}<extra></extra>"))
        style(fig, 220, "Laundering actually found", legend=False)
        fig.update_xaxes(range=[0, max(found.values()) * 1.2 + 1e-9])
        fig.update_yaxes(showgrid=False, tickfont_color=INK)
        show(fig, "plans")
        st.caption("Two linked accounts share payments. Counting a shared payment once, not twice, is what separates the "
                   "top plan from the second.")
    with right:
        st.subheader("Investigate in this order")
        inv = pd.DataFrame([{"Account": ACC["account"][i], "Hours": round(float(cost[i]), 1),
                             "Flagged payments": int(((a == i) | (b == i)).sum()),
                             "Expected laundering": round(float(p[(a == i) | (b == i)].sum()), 1),
                             "Highest probability": round(float(p[(a == i) | (b == i)].max()), 2)} for i in sel])
        st.dataframe(inv, hide_index=True, height=240)

    st.subheader("Look inside a case")
    pick = st.selectbox("Account", list(sel), format_func=lambda i: ACC["account"][i])
    if pick is not None:
        # One step out from the account, then payments among everything reached.
        near = set(a[b == pick]) | set(b[a == pick]) | {pick}
        ring = (np.isin(a, list(near)) | np.isin(b, list(near))) & (a != b)
        e = TX[ring].nlargest(80, "p")
        nodes = list(dict.fromkeys([pick, *e["a"], *e["b"]]))
        inner = [i for i in nodes if i in near and i != pick]
        outer = [i for i in nodes if i not in near]
        pos = {pick: (0.0, 0.0)}
        for r, group, off in ((1.0, inner, 0.0), (2.0, outer, 0.2)):
            for q, i in enumerate(group):
                t = 2 * np.pi * q / max(len(group), 1) + off
                pos[i] = (r * np.cos(t), r * np.sin(t))
        fig = go.Figure()
        for name, mask, color in (("Laundering (true label)", e["laundering"] == 1, ORANGE), ("Legitimate", e["laundering"] == 0, REST)):
            xs, ys = [], []
            for s_, d_ in zip(e["a"][mask], e["b"][mask]):
                xs += [pos[s_][0], pos[d_][0], None]
                ys += [pos[s_][1], pos[d_][1], None]
            fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=2), name=name, hoverinfo="skip")
        fig.add_scatter(x=[pos[i][0] for i in nodes], y=[pos[i][1] for i in nodes], mode="markers", name="Account",
                        marker=dict(size=[18 if i == pick else 10 for i in nodes], color=BLUE, line=dict(color="#ffffff", width=2)),
                        text=[ACC["account"][i] for i in nodes], hovertemplate="%{text}<extra></extra>")
        style(fig, 420)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False, scaleanchor="x")
        g1, g2 = st.columns([2, 3])
        with g1:
            show(fig, "ego")
            st.caption("Flagged payments within two steps of the account in the centre, up to 80.")
        with g2:
            w = TX[(TX["a"] == pick) | (TX["b"] == pick)].sort_values("p", ascending=False)
            st.dataframe(pd.DataFrame({
                "Probability": w["p"].round(2), "Direction": np.where(w["a"] == pick, "paid", "received"),
                "Other account": ACC["account"].to_numpy()[np.where(w["a"] == pick, w["b"], w["a"])],
                "USD": w["usd"].round(0), "Format": w["format"], "Main reasons (log-odds)": w["why"]}),
                hide_index=True, height=400)
            st.caption("Reasons are exact TreeSHAP contributions from one of the three averaged models. They explain the "
                       "model's score, not what caused the payment.")

with tabs[1]:
    st.subheader("In simulated bank data, knowing the network more than doubles detection")
    interval_chart(S["aml"], NAMES, "aml", "xgb|+ graph")
    st.markdown("Each row adds information to the one above it. The graph network learns from raw neighbouring payments "
                "instead of hand-built features, and comes close but not level.")
    st.subheader("In real Bitcoin data, it adds almost nothing")
    interval_chart(S["elliptic"]["all"], {"xgb|local": "Transaction details", "xgb|local + neighbours": "+ neighbour features",
                                          "sage|local": "Graph network (GraphSAGE)"}, "ell", "xgb|local + neighbours")
    st.markdown("So the first result says as much about the simulator as about laundering. A project that stopped at the "
                "first chart would have overclaimed.")
    st.subheader("What the graph features are really picking up")
    full = next(x for x in S["aml"] if x["model"] == "xgb|+ graph")["ap_seed_mean"]
    ab = {k[5:]: full - v_ for k, v_ in S["ablation"].items() if k.startswith("drop|")}
    ab = dict(sorted(ab.items(), key=lambda q: q[1]))
    fig = go.Figure(go.Bar(x=list(ab.values()), y=["Loops and shared intermediaries" if i == "motifs" else i.capitalize() for i in ab], orientation="h", width=0.42, marker_color=BLUE,
                           text=[f"{i:.3f}" for i in ab.values()], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    style(fig, 280, "Average precision lost when the group is removed", legend=False)
    fig.update_xaxes(range=[-0.02, max(ab.values()) * 1.2])
    fig.update_yaxes(showgrid=False, tickfont_color=INK)
    show(fig, "ablation")
    st.markdown("The explicit loop and shared-intermediary detectors contribute nothing. Being a first payment between two "
                "accounts, and how fast an account gains new counterparties, carry the signal. One training run per bar, so "
                "differences near 0.01 are noise.")

with tabs[2]:
    st.subheader("Laundering patterns the model never saw are caught less often, but mostly still caught")
    U = S["unseen"]
    fan, chain = ["FAN-IN", "FAN-OUT", "GATHER-SCATTER", "SCATTER-GATHER"], ["BIPARTITE", "CYCLE", "RANDOM", "STACK"]
    fam = fan + chain
    nice = [i.capitalize() for i in fam]
    out = [U["all fan-type" if i in fan else "all chain-type"][i] for i in fam]
    fig = go.Figure([go.Bar(name="Pattern in training", x=nice, y=[U["none"][i] for i in fam], marker_color=BLUE),
                     go.Bar(name="Whole pattern group held out", x=nice, y=out, marker_color=ORANGE)])
    fig.update_traces(hovertemplate="%{x}: %{y:.0%}<extra>%{fullData.name}</extra>")
    style(fig, 380, y="Share of payments caught")
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    fig.update_xaxes(showgrid=False)
    show(fig, "unseen")
    st.markdown("Alert threshold fixed in advance at 0.1% false positives. Removing only one pattern hardly matters, because "
                "its relatives stay in training: a gather-scatter contains a fan-in. Holding out the whole related group is "
                "the honest test.")
    un = S["unsupervised"]
    table(pd.DataFrame({"Pattern": nice, "Test payments": [S["test_family_counts"][i] for i in fam],
                        "In training": [round(U["none"][i], 3) for i in fam], "Only this one held out": [round(U[i][i], 3) for i in fam],
                        "Whole group held out": np.round(out, 3), "Isolation forest": [round(un["isolation forest"][i], 3) for i in fam],
                        "Mahalanobis distance": [round(un["mahalanobis"][i], 3) for i in fam]}))
    q1, q2 = st.columns(2)
    q1.metric("Laundering outside any named pattern, caught", f"{U['none']['NONE_POS']:.0%}",
              help=f"{S['test_family_counts']['NONE']} of {S['counts']['test_laundering']} laundering payments in the test days.")
    q2.metric("Best label-free detector, average over patterns", f"{np.mean([un['mahalanobis'][i] for i in fam]):.0%}")
    st.markdown("Both are weak spots. Laundering with no network shape is nearly invisible to this model, and "
                "detectors trained without labels mostly flag unusual but legitimate payments.")

with tabs[3]:
    C = J["calibration_elliptic"]
    st.subheader("The model's stated uncertainty is far too narrow")
    cn = pd.DataFrame(C["counts"])
    fig = go.Figure()
    for name, lo, hi, col, dx in (("90% interval, parameters only", "lo", "hi", ORANGE, -0.14),
                                  ("90% interval, with step-to-step variation", "re_lo", "re_hi", BLUE, 0.14)):
        xs, ys = [], []
        for t, l_, h_ in zip(cn["step"], cn[lo], cn[hi]):
            xs += [t + dx, t + dx, None]
            ys += [l_, h_, None]
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=col, width=5), name=name, hoverinfo="skip")
    fig.add_scatter(x=cn["step"], y=cn["observed"], mode="markers", name="Actual count",
                    marker=dict(size=9, color=INK, line=dict(color="#ffffff", width=2)),
                    customdata=cn[["lo", "hi", "re_lo", "re_hi"]],
                    hovertemplate="Step %{x}: %{y} illicit<br>parameters only %{customdata[0]:.0f} to %{customdata[1]:.0f}"
                                  "<br>with variation %{customdata[2]:.0f} to %{customdata[3]:.0f}<extra></extra>")
    style(fig, 400, "Time step (about two weeks each)", "Illicit transactions in the step")
    show(fig, "counts")
    cov = C["coverage"]
    st.markdown(f"The intervals should contain the actual count 90% of the time. The usual Bayesian version manages "
                f"**{cov['online']:.0%}**, because its uncertainty shrinks with every label while the world keeps moving. "
                f"Adding a random effect per step raises that to **{cov['online + step effect']:.0%}**, still well short. "
                "The misses start before step 43, when a dark market shut down, and continue after it.")
    table(cn.round(2))

    st.subheader("Probability quality after the shutdown, steps 43 to 49")
    order = ["online Bayes", "raw", "static Platt", "EM prior (no labels)"]
    lab = {"online Bayes": "Updated every step", "raw": "Model output as is", "static Platt": "Calibrated once",
           "EM prior (no labels)": "Base-rate correction, no labels"}
    r = {x["method"]: x for x in C["table"] if x["period"] == "43-49"}
    fig = go.Figure(go.Bar(x=[r[i]["log_loss"] for i in order[::-1]], y=[lab[i] for i in order[::-1]], orientation="h", width=0.42,
                           marker_color=BLUE, text=[f"{r[i]['log_loss']:.3f}" for i in order[::-1]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    style(fig, 240, "Log loss (lower is better)", legend=False)
    fig.update_xaxes(range=[0, max(x["log_loss"] for x in r.values()) * 1.15])
    fig.update_yaxes(showgrid=False, tickfont_color=INK)
    show(fig, "ll")
    st.markdown("The label-free correction assumes only the base rate moved. It does worst here, which suggests the "
                "illicit transactions themselves changed. No recalibration can repair a ranking that has collapsed: average "
                f"precision falls from {next(x for x in S['elliptic']['35-42'] if x['model'] == 'xgb|local + neighbours')['ap']:.2f} to "
                f"{next(x for x in S['elliptic']['43-49'] if x['model'] == 'xgb|local + neighbours')['ap']:.2f}.")
    table(pd.DataFrame(C["table"]).drop(columns="ll_ci").round(4))

    st.subheader("A guarantee on false alarms that holds only while days look alike")
    F = pd.DataFrame(J["fdr"]["real"])
    over = lambda key: int((F[F["setting"] == key]["fdp"] > F[F["setting"] == key]["alpha"]).sum())
    fig = go.Figure(go.Scatter(x=[0, 0.5], y=[0, 0.5], mode="lines", name="Promised limit",
                               line=dict(color=MUTED, width=1.5, dash="6px,4px"), hoverinfo="skip"))
    for (key, name), col in zip({"same day, random split": "Same day", "next days: 9 Sept": "Friday 9 Sept",
                                 "next days: 10 Sept": "Saturday 10 Sept"}.items(), (BLUE, ORANGE, AQUA)):
        g = F[F["setting"] == key]
        fig.add_scatter(x=g["alpha"], y=g["fdp"], mode="lines+markers", name=name, line=dict(color=col, width=2),
                        marker=dict(size=8), hovertemplate="target %{x:.0%}, actual %{y:.0%}<extra>" + name + "</extra>")
    style(fig, 380, "Target share of false alarms", "Actual share of false alarms")
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
    show(fig, "fdr")
    st.markdown("Conformal p-values with the Benjamini-Hochberg rule promise a cap on false alarms for any model, provided "
                "calibration and new payments are exchangeable. Calibrated on Thursday and tested on Thursday, the promise "
                "holds to within sampling error. On the days after, it breaks: the actual share was above the target at "
                f"{over('next days: 10 Sept')} of {F['alpha'].nunique()} targets on Saturday and {over('next days: 9 Sept')} on Friday.")
    table(F.round(3))

with tabs[4]:
    n_ = S["counts"]
    st.markdown(f"""
### Data
- **AMLworld HI-Small** (IBM, synthetic): {n_['transactions']:,} payments over 1 to 10 September, {n_['laundering']:,} of them laundering.
  The published file runs to 18 September, but after the 10th only leftover schemes remain and about 59% of payments are
  laundering. Testing there would inflate every score, so those days are dropped.
- **Elliptic** (real Bitcoin transactions): 203,769 transactions over 49 time steps, 23% of them labelled. Unlabelled ones are never
  treated as legitimate.

### Rules followed
- Training, tuning, calibration and test periods are in time order.
- Every history feature uses only payments from strictly earlier minutes. A test compares it against a brute-force calculation.
- Confidence intervals resample whole laundering schemes, because payments in one scheme are not independent.

### Limits
- Bank results come from a simulator. The Elliptic comparison shows they may not carry over.
- Investigation hours are assumed: one hour per account plus three minutes per payment, at most eight hours.
- The planner looks only at the 4,000 highest-scored payments, which contain {int(TX['laundering'].sum())} of the
  {n_['test_laundering']} laundering payments in the test days.
- The step-to-step variation term was added after seeing the first intervals fail, so its improvement is not a blind test.
- A high score is a reason to look, not evidence of a crime.
""")
