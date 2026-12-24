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
| Payments analysed | 5,077,237 simulated bank payments, 4,522 of them laundering |
| Best model (XGBoost with network features) | average precision **0.579**, 95% CI 0.53 to 0.63 |
| Same model without network features | 0.237 |
| Laundering found with 200 investigator hours | **451** payments, against 213 when ranking by risk |
| Caught when a whole pattern group was never in training | 61% to 82%, against 83% to 95% when it was |
| Coverage of 90% intervals under drift | 13%, raised to 47% by a random effect per time step |

## Results

### The network helps a lot in simulated data, and barely in real data

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/network-dark.png">
  <img alt="Average precision by model, for simulated bank data and for real Bitcoin data" src="docs/img/network-light.png">
</picture>

Average precision on later, unseen days, with 95% confidence intervals. Network features add 0.342 in IBM's simulated bank data
(CI 0.305 to 0.368) and +0.011 in real Bitcoin data (CI +0.006 to +0.015).
The first result therefore says as much about the simulator as about laundering.

| Model | Average precision | 95% CI | Recall at 0.1% false positives |
|---|---|---|---|
| Payment format only | 0.006 | 0.006 to 0.007 | 0% |
| Payment details | 0.074 | 0.057 to 0.100 | 15% |
| + account history | 0.237 | 0.198 to 0.282 | 33% |
| **+ graph features** | 0.579 | 0.530 to 0.628 | 60% |
| Temporal graph network | 0.548 | 0.494 to 0.596 | 56% |

### A better plan finds about twice as much as ranking by risk

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/budget-dark.png">
  <img alt="Laundering payments found by investigator hours for three plans" src="docs/img/budget-light.png">
</picture>

| Laundering payments found | 50 h | 100 h | 200 h | 400 h |
|---|---|---|---|---|
| **Count shared payments once** | **202** | **318** | **451** | **518** |
| Best value per hour | 188 | 293 | 395 | 459 |
| Highest risk first | 59 | 114 | 213 | 343 |

Most of the gain comes from weighing expected finds against hours. Counting a payment between two opened accounts only once adds
another 14% at 200 hours. The greedy plan is within 1.0% of the proven optimum in expected value.

### Patterns it never trained on are caught less often

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/unseen-dark.png">
  <img alt="Share of payments caught by pattern, with the pattern in training and with its whole group held out" src="docs/img/unseen-light.png">
</picture>

Share of payments caught at 0.1% false positives. The largest blind spot is laundering outside any named pattern, where only about 9% is caught.

### When the data shifts, stated confidence is wrong

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/drift-dark.png">
  <img alt="Actual illicit transactions per time step against two kinds of 90% interval" src="docs/img/drift-light.png">
</picture>

Bitcoin transactions, replayed one step at a time. False-alarm guarantees break in the same way: a 10% cap gave 8% on the same day and 26% two days later.

The method, derivations and limits are in [reports/report.md](reports/report.md).

## Example output

Everything in this section is produced by the code in this repository. The planner and the tables use the 4,000 riskiest payments of the test days.

### The planner at work

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/demo-dark.gif">
  <img alt="Animation of the case planner: more accounts are opened on the map as the hours grow, then three plans are compared at 200 hours" src="docs/img/demo-light.gif">
</picture>

The budget grows from 20 to 400 hours. Then the three plans take turns at 200 hours: 451 laundering payments found when shared payments are counted once, 395 by value per hour and 213 when ranking by risk.

### A work plan for 200 hours

The overlap-aware plan opens 137 accounts in 200 hours and finds 451 laundering payments. These are the first five it opens:

| Order | Account | Hours | New flagged payments | Expected laundering | Actual laundering |
|---|---|---|---|---|---|
| 1 | `01292_80AE68D00` | 1.6 | 12 | 9.0 | 11 |
| 2 | `0015085_81121FAB0` | 1.9 | 12 | 9.6 | 10 |
| 3 | `021749_80154AAF0` | 1.8 | 9 | 8.3 | 9 |
| 4 | `021611_808D6F2D0` | 1.9 | 8 | 7.9 | 8 |
| 5 | `013862_8078765D0` | 2.2 | 11 | 9.2 | 11 |

Expected laundering is the sum of the model's probabilities for the payments an account adds. Actual laundering comes from the simulator's labels, which the plan never sees.

### A case file

Each opened account comes with its flagged payments and the reasons behind every score. These are the 4 highest-scored of the 12 flagged payments of account `01292_80AE68D00`, the first one opened:

| Probability | Payment | Amount | When | True label | Why the model flagged it |
|---|---|---|---|---|---|
| 0.98 | from `006_80A1FB9F0` | $6,616 | 10 Sep 04:14 | Laundering | payment format +3.3, earlier payments between the two +1.5, receiver's number of payers +1.2 |
| 0.98 | from `0013029_804F47D50` | $8,384 | 10 Sep 05:52 | Laundering | payment format +3.3, earlier payments between the two +1.5, payment size +1.2 |
| 0.97 | from `023537_802929810` | $7,697 | 10 Sep 17:11 | Laundering | payment format +3.2, receiver's number of payers +1.5, earlier payments between the two +1.4 |
| 0.94 | from `022828_80104ABA0` | $6,742 | 10 Sep 12:14 | Laundering | payment format +2.9, earlier payments between the two +1.4, receiver's number of payers +1.4 |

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

- **Same tuning budget for every model.** Each model tried 8 settings, chosen on the validation period only. Test data never influenced a setting.
- **More than one test period.** Retrained and tested on each of 6 days, network features added between 0.21 and 0.36 average precision every time.
- **Assumed costs checked.** Investigation hours are assumed, so the plans were compared under 9 cost models. The plan order held in 9 of them, with the advantage over risk ranking between 1.2 and 2.8 times.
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

- [IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), HI-Small: synthetic, CDLA-Sharing-1.0. A 4,000-payment sample with added scores is included in `space/data` and `web/data.json`.
- [Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set): real, CC BY-NC-ND 4.0. Only aggregate results are included.
- Schibsted Grotesk typeface: SIL Open Font License, in `web/fonts`.
