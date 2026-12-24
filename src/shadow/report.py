"""Write README.md and reports/report.md from their templates and the results files.

Every number in both documents is read from artifacts/ or configs/, so the documents
cannot drift from the results. A placeholder looks like [[expression|format]].

Usage: python -m shadow.report
"""
import json
import re

import numpy as np
import pandas as pd

from .coverage import covered, greedy_coverage
from .paths import ARTIFACTS, CONFIGS, ROOT

TEMPLATES = ROOT / "docs" / "templates"
OUTPUTS = {"README.md": ROOT / "README.md", "report.md": ROOT / "reports" / "report.md"}
PLACEHOLDER = re.compile(r"\[\[(.+?)(?:\|([^\]|]*))?\]\]")
FAN, CHAIN = ["FAN-IN", "FAN-OUT", "GATHER-SCATTER", "SCATTER-GATHER"], ["BIPARTITE", "CYCLE", "RANDOM", "STACK"]
AML = {"fmt": ("xgb|format only", "Payment format only"), "tx": ("xgb|transaction", "Payment details"),
       "hist": ("xgb|+ account history", "+ account history"), "graph": ("xgb|+ graph", "**+ graph features**"),
       "gnn": ("gnn|temporal attention", "Temporal graph network")}
PLANS = {"random": "Random", "highest risk first": "Highest risk first", "value per hour": "Value per hour",
         "plain knapsack": "Plain knapsack", "greedy, overlap-aware": "Greedy, overlap-aware", "exact, overlap-aware": "Exact, overlap-aware"}
CAL = {"raw": "Model output as is", "static Platt": "Calibrated once on steps 30 to 34", "EM prior (no labels)": "Base-rate correction without labels (EM)",
       "online Bayes": "Bayesian, updated every step", "online Bayes, labels 4 steps late": "Bayesian, labels 4 steps late"}
FDR = {"same": "same day, random split", "fri": "next days: 9 Sept", "sat": "next days: 10 Sept"}


class D(dict):
    """A dict read with dots. A key named like a dict method would return the method, so it is refused."""
    __getattr__ = dict.__getitem__

    def __init__(self, *a, **k):
        super().__init__()
        for key, value in dict(*a, **k).items():
            setattr(self, key, value)

    def __setattr__(self, key, value):
        if hasattr(dict, str(key)):
            raise KeyError(f"rename {key!r}: the name belongs to dict")
        self[key] = value


def load(name, folder=ARTIFACTS):
    return json.loads((folder / f"{name}.json").read_text())


def pct(x):
    return f"{x:.0%}"


def signed(x):
    s = f"{x:+.3f}"
    return "0.000" if s in ("+0.000", "-0.000") else s


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def scores(rows, names):
    by = {r["model"]: r for r in rows}
    return D({k: D(ap=by[m]["ap"], lo=by[m]["ap_ci"][0], hi=by[m]["ap_ci"][1], rec=by[m]["recall_fpr_0_1pct"],
                   mean=by[m]["ap_seed_mean"]) for k, m in names.items()})


def diffs(rows, names):
    by = {(r["a"], r["b"]): r for r in rows}
    return D({k: D(d=by[ab]["diff"], lo=by[ab]["ci"][0], hi=by[ab]["ci"][1]) for k, ab in names.items()})


def settings(d):
    return ", ".join(f"{k} {v}" for k, v in d.items() if k not in ("val_ap", "failed"))


def example(cand, acct, budget, first=5, payments=4):
    """The overlap-aware plan on the published sample: the first accounts it opens, and the first one's case file."""
    a, b, p, y = (cand[k].to_numpy() for k in ("a", "b", "p", "laundering"))
    sel = greedy_coverage(a, b, p, acct["hours"].to_numpy(), budget)
    seen, rows = np.zeros(len(cand), bool), []
    for i in sel[:first]:
        new = ((a == i) | (b == i)) & ~seen   # payments this account adds to those already under review
        seen |= new
        rows.append([f"`{acct['account'][i]}`", f"{acct['hours'][i]:.1f}", int(new.sum()), f"{p[new].sum():.1f}", int(y[new].sum())])
    first_acct = sel[0]
    case = cand[(a == first_acct) | (b == first_acct)].nlargest(payments, "p")
    why = lambda w: ", ".join(part.replace(" (", " ").rstrip(")") for part in w.split("; ")[:3])
    t_case = table(["Probability", "Payment", "Amount", "When", "True label", "Why the model flagged it"],
                   [[f"{r.p:.2f}", ("to " if r.a == first_acct else "from ") + f"`{acct['account'][r.b if r.a == first_acct else r.a]}`",
                     f"${r.usd:,.0f}", f"{r.time:%d %b %H:%M}", "Laundering" if r.laundering else "Legitimate", why(r.why)] for r in case.itertuples()])
    return D(t_plan=table(["Order", "Account", "Hours", "New flagged payments", "Expected laundering", "Actual laundering"],
                          [[n + 1, *r] for n, r in enumerate(rows)]),
             t_case=t_case, account=acct["account"][first_acct], accounts=len(sel), found=int(y[covered(sel, a, b)].sum()),
             hours=float(acct["hours"].to_numpy()[sel].sum()), n_case=int(((a == first_acct) | (b == first_acct)).sum()), shown=len(case))


def context():
    S, C, CA, F, cases = (load(f) for f in ("summary", "calibration_elliptic", "calibration_aml", "fdr", "cases"))
    roll, sens = pd.DataFrame(load("rolling")), pd.DataFrame(load("cost_sensitivity"))
    c = D(n=D(S["counts"]), pct=pct, signed=signed)

    # model comparison
    X = {k: m for k, (m, _) in AML.items()}
    c.aml = scores(S["aml"], X)
    c.lr_best = max(r["ap"] for r in S["aml"] if r["model"].startswith("lr|"))
    c.d = diffs(S["aml_diffs"], {"hist_tx": (X["hist"], X["tx"]), "graph_hist": (X["graph"], X["hist"]),
                                 "graph_gnn": (X["graph"], X["gnn"]), "gnn_hist": (X["gnn"], X["hist"])})
    c.t_aml = table(["Model", "Average precision", "95% CI", "Recall at 0.1% false positives"],
                    [[name, f"{c.aml[k].ap:.3f}", f"{c.aml[k].lo:.3f} to {c.aml[k].hi:.3f}", pct(c.aml[k].rec)] for k, (_, name) in AML.items()])
    E = {f"{m}_{s}": f"{m}|{f}" for m in ("xgb", "rf", "sage") for s, f in (("local", "local"), ("nb", "local + neighbours"))}
    c.ell = D({k: scores(S["elliptic"][p], E) for k, p in (("all", "all"), ("early", "35-42"), ("late", "43-49"))})
    c.ed = diffs(S["elliptic"]["all_diffs"], {**{m: (E[f"{m}_nb"], E[f"{m}_local"]) for m in ("xgb", "rf", "sage")},
                                              "sage_xgb": (E["sage_local"], E["xgb_local"])})
    c.t_ell = table(["Model", "Own features", "+ neighbour features", "Difference (95% CI)"],
                    [[n, f"{c.ell.all[m + '_local'].ap:.3f}", f"{c.ell.all[m + '_nb'].ap:.3f}",
                      f"{signed(c.ed[m].d)} ({signed(c.ed[m].lo)} to {signed(c.ed[m].hi)})"]
                     for m, n in (("xgb", "XGBoost"), ("rf", "Random forest"), ("sage", "GraphSAGE"))])
    groups = {"pair history": "Earlier payments between the pair", "degree and fan rates": "Number and rate of counterparties",
              "flow-through": "Flow-through", "reciprocity": "Reciprocity", "motifs": "Loops and shared intermediaries"}
    c.abl = D({k.split()[0].split("-")[0]: c.aml.graph.mean - S["ablation"][f"drop|{k}"] for k in groups})
    c.t_abl = table(["Removed", "Average precision lost"],
                    sorted(([n, signed(c.aml.graph.mean - S["ablation"][f"drop|{k}"])] for k, n in groups.items()), key=lambda r: -float(r[1])))

    # tuning
    tune = {"XGBoost, payment details": load("xgb_1", CONFIGS), "XGBoost, + account history": load("xgb_2", CONFIGS),
            "XGBoost, + graph features": load("xgb_3", CONFIGS), "Temporal graph network": load("gnn", CONFIGS)}
    ell = load("elliptic", CONFIGS)
    for k, n in (("xgb|local", "Bitcoin: XGBoost, own features"), ("xgb|local + neighbours", "Bitcoin: XGBoost, + neighbours"),
                 ("sage|local", "Bitcoin: GraphSAGE, own features"), ("sage|local + neighbours", "Bitcoin: GraphSAGE, + neighbours")):
        tune[n] = dict(best=ell["best"][k], trials=ell["trials"][k])
    c.t_tune = table(["Model", "Default", "Best of 8", "Chosen settings"],
                     [[n, f"{t['trials'][0]['val_ap']:.3f}", f"{max(x['val_ap'] for x in t['trials']):.3f}", settings(t["best"])] for n, t in tune.items()])
    G = tune["Temporal graph network"]
    c.n_configs = len(G["trials"])
    c.gnn = D(G["best"])
    short = sorted(G["trials"], key=lambda t: -t["val_ap"])
    full = lambda f: "diverged" if "failed" in f else f"{f['val_ap']:.3f}"
    c.t_gnn = table(["Finalist", "Settings", "After 10 epochs", "After 30 epochs"],
                    [[i + 1, settings(f), f"{s['val_ap']:.3f}", f"**{full(f)}**" if settings(f) == settings(G["best"]) else full(f)]
                     for i, (s, f) in enumerate(zip(short, G["finalists"]))])
    lead = G["finalists"][0]
    c.gnn_note = ("The setting that led after 10 epochs diverged when trained in full." if "failed" in lead else
                  "The setting that led after 10 epochs was also the best in full." if settings(lead) == settings(G["best"]) else
                  "The setting that led after 10 epochs was overtaken when trained in full.")
    c.gnn_default = settings(G["best"]) == settings(G["trials"][0])

    # day by day
    c.t_roll = table(["Test day", "Payments", "Laundering", "+ account history", "+ graph features", "Gain (95% CI)"],
                     [[f"{r.weekday[:3]} {r.day} Sept", f"{r.payments:,}", r.laundering, f"{r.history:.3f}", f"{r.graph:.3f}",
                       f"{signed(r.gain)} ({signed(r.gain_ci[0])} to {signed(r.gain_ci[1])})"] for r in roll.itertuples()])
    c.roll = D(lo=roll["gain"].min(), hi=roll["gain"].max(), days=len(roll), nonzero=int((roll["gain_ci"].str[0] > 0).sum()))

    # unseen patterns
    U, un, fam = S["unseen"], S["unsupervised"], FAN + CHAIN
    out = {f: U["all fan-type" if f in FAN else "all chain-type"][f] for f in fam}
    c.t_unseen = table(["Family", "Test payments", "In training", "Only it held out", "Whole group held out"],
                       [[f.capitalize(), S["test_family_counts"][f], pct(U["none"][f]), pct(U[f][f]), pct(out[f])] for f in fam])
    mean = lambda k: sum(un[k][f] for f in fam) / len(fam)
    c.u = D(out_lo=min(out.values()), out_hi=max(out.values()), seen_lo=min(U["none"][f] for f in fam), seen_hi=max(U["none"][f] for f in fam),
            none=U["none"]["NONE_POS"], n_none=S["test_family_counts"]["NONE"], maha=mean("mahalanobis"), iso=mean("isolation forest"),
            fpr_lo=min(un[k]["test_fpr"] for k in un), fpr_hi=max(un[k]["test_fpr"] for k in un))

    # false alarms
    real = {(r["setting"], r["alpha"]): r["fdp"] for r in F["real"]}
    c.fdr = lambda k, a: real[FDR[k], a]
    c.sim = lambda shift: next(r["fdr"] for r in F["simulation"] if r["shift"] == shift)
    c.t_fdr = table(["Target", "Same day, random split", "Friday 9 Sept", "Saturday 10 Sept"],
                    [[pct(a), *(pct(real[FDR[k], a]) for k in FDR)] for a in (0.05, 0.1, 0.2, 0.3, 0.5)])

    # drift
    ll = {(r["method"], r["period"]): r["log_loss"] for r in C["table"]}
    c.ll = lambda m, p: ll[m, p]
    best = {p: min(ll[m, p] for m in CAL) for p in ("35-42", "43-49")}
    bold = lambda m, p: f"**{ll[m, p]:.3f}**" if ll[m, p] == best[p] else f"{ll[m, p]:.3f}"
    c.t_cal = table(["Method", "Log loss, steps 35 to 42", "Log loss, steps 43 to 49"], [[n, bold(m, "35-42"), bold(m, "43-49")] for m, n in CAL.items()])
    steps = len(C["counts"])
    c.cov = D(online=C["coverage"]["online"], re=C["coverage"]["online + step effect"], steps=steps,
              online_n=round(C["coverage"]["online"] * steps), re_n=round(C["coverage"]["online + step effect"] * steps))
    ca = {r["method"]: r for r in CA["table"]}
    c.ca = D(raw=ca["raw"]["log_loss"], platt=ca["Bayesian Platt"]["log_loss"], expected=ca["Bayesian Platt"]["expected"], observed=ca["raw"]["observed"])

    # case selection
    found = {(r["plan"], r["budget"]): r["realised"] for r in cases if r["goal"] == "transactions"}
    c.found = lambda plan, budget: found[plan, budget]
    row = lambda k, n: [n, *(f"{found[k, b]:.0f}" for b in (50, 100, 200, 400))]
    head = ["Plan", "50 h", "100 h", "200 h", "400 h"]
    c.t_cases = table(head, [row(k, n) for k, n in PLANS.items()])
    c.t_cases_short = table(["Laundering payments found", *head[1:]],
                            [[f"**{c}**" for c in row("greedy, overlap-aware", "Count shared payments once")],
                             row("value per hour", "Best value per hour"), row("highest risk first", "Highest risk first")])
    exp = {(r["goal"], r["budget"], r["plan"]): r["expected"] for r in cases}
    cand = pd.read_parquet(ROOT / "space" / "data" / "candidates.parquet")
    acct = pd.read_parquet(ROOT / "space" / "data" / "accounts.parquet")
    c.ex = example(cand, acct, 200)
    c.t_plan, c.t_case = c.ex.t_plan, c.ex.t_case
    c.cases = D(greedy_short=1 - min(exp[g, b, "greedy, overlap-aware"] / exp[g, b, "exact, overlap-aware"] for g, b, p in exp if p.startswith("exact")),
                n_cand=len(cand), cand_laundering=int(cand["laundering"].sum()))
    ratio, price = sens.overlap / sens.risk, sens.base + sens.minutes / 60
    c.sens = D(n=len(sens), ordered=int(((sens.overlap >= sens.value) & (sens.value >= sens.risk)).sum()),
               lo=ratio.min(), hi=ratio.max(), v_lo=(sens.overlap / sens.value - 1).min(), v_hi=(sens.overlap / sens.value - 1).max())

    # Sentences in the templates that state a direction or a size. If a result stops supporting one, fail here
    # so that the sentence gets rewritten, not silently published.
    late = lambda m: ll[m, "43-49"]
    c.claims = {
        "network features more than double average precision": c.aml.graph.ap > 2 * c.aml.hist.ap,
        "XGBoost with graph features is ahead of the graph network": c.d.graph_gnn.d > 0,
        "neighbour features add almost nothing on Bitcoin": abs(c.ed.xgb.d) < 0.03,
        "GraphSAGE is below XGBoost on Bitcoin": c.ed.sage_xgb.hi < 0,
        "the pattern detectors contribute nothing": abs(c.abl.motifs) < 0.015,
        "held-out groups are caught less often than seen ones": c.u.out_hi < c.u.seen_lo,
        "the cap holds on the same day and fails on Saturday": real[FDR["same"], 0.1] < 0.13 and real[FDR["sat"], 0.1] > 0.2,
        "a shift raises the simulated false-alarm share": c.sim(0.5) > 1.5 * c.sim(0),
        "calibrating once did not help late": late("static Platt") > late("raw"),
        "the label-free correction failed late": late("EM prior (no labels)") > late("raw"),
        "updating every step is best late": late("online Bayes") == min(late(m) for m in CAL),
        "average precision falls after step 43": c.ell.late.xgb_nb.ap < c.ell.early.xgb_nb.ap - 0.1,
        "intervals are too narrow, and the step effect widens them": c.cov.online < c.cov.re < 0.9,
        "the overlap-aware plan finds about twice as much as risk ranking": 1.7 < found["greedy, overlap-aware", 200] / found["highest risk first", 200] < 2.3,
        "most of the planning gain comes from value per hour": found["value per hour", 200] - found["highest risk first", 200]
                                                               > found["greedy, overlap-aware", 200] - found["value per hour", 200] > 0,
        "greedy is close to the optimum": c.cases.greedy_short < 0.02,
        "plain knapsack is no better than a simple ranking": all(found["plain knapsack", b] <= found["value per hour", b] * 1.02 for b in (50, 100, 200, 400)),
        "the advantage is smallest under the cheapest costs and largest under the dearest": ratio.idxmin() == price.idxmin() and ratio.idxmax() == price.idxmax(),
        "the day-by-day gain is clear on every day": c.roll.nonzero == c.roll.days,
        "the example plan finds the published number": c.ex.found == found["greedy, overlap-aware", 200],
    }
    return c


def check(ctx):
    broken = [k for k, ok in ctx.claims.items() if not ok]
    if broken:
        raise AssertionError("The results no longer support these sentences in docs/templates: " + "; ".join(broken))


def render(text, ctx):
    def fill(m):
        return format(eval(m.group(1), {"__builtins__": {}}, ctx), m.group(2) or "")
    return PLACEHOLDER.sub(fill, text)


def documents():
    ctx = context()
    check(ctx)
    return {out: render((TEMPLATES / name).read_text(encoding="utf8"), ctx) for name, out in OUTPUTS.items()}


if __name__ == "__main__":
    for out, text in documents().items():
        out.write_text(text, encoding="utf8", newline="\n")
        print("wrote", out.relative_to(ROOT))
