# SHADOW: financial crime intelligence

Finding money laundering in payment networks, and checking where the statistics stop holding.

SHADOW scores 5 million bank payments, tests whether the scores survive new laundering patterns and changing data, and turns them into
a work plan for a team with limited hours. It reports where a method failed as carefully as where it worked.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/planner-dark.png">
  <img alt="Case planner: with 200 hours, opening 137 accounts finds 448 laundering payments, shown on a map of the 4,000 riskiest payments" src="docs/img/planner-light.png">
</picture>

## Key numbers

| | |
|---|---|
| Payments analysed | 5,077,237 simulated bank payments, 4,522 of them laundering |
| Best model (XGBoost with network features) | average precision **0.571**, 95% CI 0.52 to 0.62 |
| Same model without network features | 0.237 |
| Laundering found with 200 investigator hours | **448** payments, against 224 when ranking by risk |
| Caught when a whole pattern group was never in training | 66 to 77%, against 85 to 95% when it was |
| Coverage of 90% intervals under drift | 20%, raised to 47% by a random effect per time step |

## Results

### The network helps a lot in simulated data, and barely in real data

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/network-dark.png">
  <img alt="Average precision by model. Simulated bank data: 0.01, 0.07, 0.24, 0.57 as features are added, graph neural network 0.54. Bitcoin data: 0.78, 0.79, graph neural network 0.62" src="docs/img/network-light.png">
</picture>

Average precision on later, unseen days, with 95% confidence intervals. Network features add 0.334 in IBM's simulated bank data (CI 0.299 to 0.362)
and 0.006 in real Bitcoin data (CI 0.002 to 0.011). The first result therefore says as much about the simulator as about laundering.

### A better plan finds twice as much as ranking by risk

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/budget-dark.png">
  <img alt="Laundering payments found by investigator hours for three plans. Counting shared payments once stays on top at every budget" src="docs/img/budget-light.png">
</picture>

| Laundering payments found | 50 h | 100 h | 200 h | 400 h |
|---|---|---|---|---|
| **Count shared payments once** | **201** | **315** | **448** | **521** |
| Best value per hour | 187 | 287 | 392 | 458 |
| Highest risk first | 67 | 123 | 224 | 345 |

Most of the gain comes from weighing expected finds against hours. Counting a payment between two opened accounts only once adds
another 14% at 200 hours. Hours per account are assumed. The greedy plan is within 1% of the proven optimum in expected value.

### Patterns it never trained on are caught less often

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/unseen-dark.png">
  <img alt="Share of payments caught by pattern, with the pattern in training and with its whole group held out" src="docs/img/unseen-light.png">
</picture>

Share of payments caught at 0.1% false positives. The largest blind spot is laundering outside any named pattern, where only about 8% is caught.

### When the data shifts, stated confidence is wrong

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/drift-dark.png">
  <img alt="Actual illicit transactions per time step against two kinds of 90% interval. The usual interval misses most steps" src="docs/img/drift-light.png">
</picture>

Bitcoin transactions, replayed one step at a time. False-alarm guarantees break in the same way: a 10% cap gave 8% on the same day and 26% two days later.

The method, derivations and limits are in [reports/report.md](reports/report.md).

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
| `src/shadow/unseen.py`, `ablation.py` | Held-out patterns, and which features matter |
| `src/shadow/conformal.py`, `fdr.py`, `calibration.py` | False-alarm control, calibration, drift |
| `src/shadow/coverage.py`, `cases.py` | Case selection under a budget |
| `space/` | Streamlit version, packaged for a Hugging Face Docker Space |
| `tests/` | Leakage, statistics, optimiser and frontend checks against known answers |

## Data and licences

- [IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), HI-Small: synthetic, CDLA-Sharing-1.0. A 4,000-payment sample with added scores is included in `space/data` and `web/data.json`.
- [Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set): real, CC BY-NC-ND 4.0. Only aggregate results are included.
- Schibsted Grotesk typeface: SIL Open Font License, in `web/fonts`.
