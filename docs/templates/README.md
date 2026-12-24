# SHADOW: financial crime intelligence

Finding money laundering in payment networks, and checking where the statistics stop holding.

SHADOW scores 5 million bank payments, tests whether the scores survive new laundering patterns and changing data, and turns them into
a work plan for a team with limited hours. It reports where a method failed as carefully as where it worked.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/planner-dark.png">
  <img alt="Case planner: a map of the riskiest payments, showing which accounts a team should open with the hours it has" src="docs/img/planner-light.png">
</picture>

## Key numbers

| | |
|---|---|
| Payments analysed | [[n.transactions|,d]] simulated bank payments, [[n.laundering|,d]] of them laundering |
| Best model (XGBoost with network features) | average precision **[[aml.graph.ap|.3f]]**, 95% CI [[aml.graph.lo|.2f]] to [[aml.graph.hi|.2f]] |
| Same model without network features | [[aml.hist.ap|.3f]] |
| Laundering found with 200 investigator hours | **[[found("greedy, overlap-aware", 200)|.0f]]** payments, against [[found("highest risk first", 200)|.0f]] when ranking by risk |
| Caught when a whole pattern group was never in training | [[pct(u.out_lo)]] to [[pct(u.out_hi)]], against [[pct(u.seen_lo)]] to [[pct(u.seen_hi)]] when it was |
| Coverage of 90% intervals under drift | [[pct(cov.online)]], raised to [[pct(cov.re)]] by a random effect per time step |

## Results

### The network helps a lot in simulated data, and barely in real data

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/network-dark.png">
  <img alt="Average precision by model, for simulated bank data and for real Bitcoin data" src="docs/img/network-light.png">
</picture>

Average precision on later, unseen days, with 95% confidence intervals. Network features add [[d.graph_hist.d|.3f]] in IBM's simulated bank data
(CI [[d.graph_hist.lo|.3f]] to [[d.graph_hist.hi|.3f]]) and [[signed(ed.xgb.d)]] in real Bitcoin data (CI [[signed(ed.xgb.lo)]] to [[signed(ed.xgb.hi)]]).
The first result therefore says as much about the simulator as about laundering.

[[t_aml]]

### A better plan finds about twice as much as ranking by risk

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/budget-dark.png">
  <img alt="Laundering payments found by investigator hours for three plans" src="docs/img/budget-light.png">
</picture>

[[t_cases_short]]

Most of the gain comes from weighing expected finds against hours. Counting a payment between two opened accounts only once adds
another [[found("greedy, overlap-aware", 200) / found("value per hour", 200) - 1|.0%]] at 200 hours. The greedy plan is within [[cases.greedy_short|.1%]] of the proven optimum in expected value.

### Patterns it never trained on are caught less often

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/unseen-dark.png">
  <img alt="Share of payments caught by pattern, with the pattern in training and with its whole group held out" src="docs/img/unseen-light.png">
</picture>

Share of payments caught at 0.1% false positives. The largest blind spot is laundering outside any named pattern, where only about [[pct(u.none)]] is caught.

### When the data shifts, stated confidence is wrong

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/drift-dark.png">
  <img alt="Actual illicit transactions per time step against two kinds of 90% interval" src="docs/img/drift-light.png">
</picture>

Bitcoin transactions, replayed one step at a time. False-alarm guarantees break in the same way: a 10% cap gave [[pct(fdr("same", 0.1))]] on the same day and [[pct(fdr("sat", 0.1))]] two days later.

The method, derivations and limits are in [reports/report.md](reports/report.md).

## Example output

Everything in this section is produced by the code in this repository. The planner and the tables use the [[cases.n_cand|,d]] riskiest payments of the test days.

### The planner at work

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/demo-dark.gif">
  <img alt="Animation of the case planner: more accounts are opened on the map as the hours grow, then three plans are compared at 200 hours" src="docs/img/demo-light.gif">
</picture>

The budget grows from 20 to 400 hours. Then the three plans take turns at 200 hours: [[found("greedy, overlap-aware", 200)|.0f]] laundering payments found when shared payments are counted once, [[found("value per hour", 200)|.0f]] by value per hour and [[found("highest risk first", 200)|.0f]] when ranking by risk.

### A work plan for 200 hours

The overlap-aware plan opens [[ex.accounts]] accounts in [[ex.hours|.0f]] hours and finds [[ex.found]] laundering payments. These are the first five it opens:

[[t_plan]]

Expected laundering is the sum of the model's probabilities for the payments an account adds. Actual laundering comes from the simulator's labels, which the plan never sees.

### A case file

Each opened account comes with its flagged payments and the reasons behind every score. These are the [[ex.shown]] highest-scored of the [[ex.n_case]] flagged payments of account `[[ex.account]]`, the first one opened:

[[t_case]]

Reasons are contributions to the score in log-odds, from one of the three averaged models. They explain the model, not what caused the payment.

### A full run

`python run_all.py` rebuilt every result from an empty folder in 76 minutes. These are the stage timings it printed, on a laptop with a 4 GB graphics card that other work was using at the same time:

```
download : 60s
data amlworld: 10s
data elliptic: 4s
features : 28s
train_aml format only: 16s
train_aml transaction: 50s
train_aml + account history: 144s
train_aml + graph: 300s
temporal_gnn 0: 835s
unseen 0 1: 1022s
unseen unsupervised: 45s
temporal_gnn 1: 1011s
ablation 0 1: 846s
rolling : 596s
temporal_gnn 2: 1848s
elliptic : 611s
calibration : 20s
fdr : 8s
cases : 57s
summary : 67s
export_space : 6s
export_web : 24s
report : 1s
all done in 76 min
```

The tests then check the results, the frontend and these documents:

```
$ pytest -q
....................                                                     [100%]
20 passed in 8.22s
```

## Checks behind the numbers

- **Same tuning budget for every model.** Each model tried [[n_configs]] settings, chosen on the validation period only. Test data never influenced a setting.
- **More than one test period.** Retrained and tested on each of [[roll.days]] days, network features added between [[roll.lo|.2f]] and [[roll.hi|.2f]] average precision every time.
- **Assumed costs checked.** Investigation hours are assumed, so the plans were compared under [[sens.n]] cost models. The plan order held in [[sens.ordered]] of them, with the advantage over risk ranking between [[sens.lo|.1f]] and [[sens.hi|.1f]] times.
- **No peeking at the future.** A test compares every history feature against a brute-force calculation on strictly earlier payments.
- **Documents cannot drift.** This README and the report are generated from the results files, and a test fails if they differ.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/roll-dark.png">
  <img alt="Average precision on each test day from 5 to 10 September, with and without network features" src="docs/img/roll-light.png">
</picture>

Average precision on each test day, with both models retrained for that day. The gap is the gain from network features.

## Run it

The frontend needs only Python, with nothing to install:

```
python serve.py
```

It opens at http://localhost:8765. The planner runs in the browser and gives the same results as the Python code.

To rebuild everything from raw data (Python 3.11, 16 GB RAM, about 1.5 GB of disk, GPU strongly recommended for the graph network):

```
pip install -r requirements.txt
python run_all.py
pytest
```

## Layout

| Path | Contents |
|---|---|
| `web/` | Frontend: network map, case planner and results. Plain HTML, CSS and JavaScript |
| `src/shadow/features.py` | Features that use only strictly earlier payments |
| `src/shadow/train_aml.py`, `temporal_gnn.py`, `elliptic.py` | Models |
| `src/shadow/tune.py`, `configs/` | Hyperparameter search and the settings it chose |
| `src/shadow/rolling.py`, `unseen.py`, `ablation.py` | Day-by-day test, held-out patterns, and which features matter |
| `src/shadow/conformal.py`, `fdr.py`, `calibration.py` | False-alarm control, calibration, drift |
| `src/shadow/coverage.py`, `cases.py` | Case selection under a budget |
| `src/shadow/report.py`, `docs/templates/` | Generates this README and the report from the results |
| `space/` | Streamlit version, packaged for a Hugging Face Docker Space |
| `tests/` | Leakage, statistics, optimiser, frontend and document checks |

## Data and licences

- [IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), HI-Small: synthetic, CDLA-Sharing-1.0. A [[cases.n_cand|,d]]-payment sample with added scores is included in `space/data` and `web/data.json`.
- [Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set): real, CC BY-NC-ND 4.0. Only aggregate results are included.
- Schibsted Grotesk typeface: SIL Open Font License, in `web/fonts`.
