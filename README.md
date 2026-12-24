# SHADOW

Finding money laundering in payment networks, and checking where the statistics stop holding.

SHADOW scores 5 million bank payments, tests whether the scores survive new laundering patterns and changing data, and turns
them into a work plan for a team with limited hours. It reports the places where a method failed as carefully as the places
where it worked.

## What it found

| Question | Answer |
|---|---|
| Does knowing the payment network help? | **In simulated bank data, a lot:** average precision rises from 0.24 to 0.57 (gain 0.33, 95% CI 0.30 to 0.36). **In real Bitcoin data, barely:** 0.781 to 0.787. |
| Is a graph neural network better than XGBoost with graph features? | No. 0.544 against 0.571 in the bank data (gap 0.027, CI 0.006 to 0.049), and clearly worse on Bitcoin. |
| Are laundering patterns that were never in training still caught? | 66 to 77% of payments, against 85 to 95% when the pattern was in training, at 0.1% false positives. |
| Do probabilities stay reliable when the world changes? | No. 90% intervals covered the truth 20% of the time. A random effect per time step raised that to 47%. |
| Can false alarms be capped with a guarantee? | Only while days look alike. A 10% target gave 8% on the same day and 26% two days later. |
| What should investigators open first? | With 200 hours, a plan that counts shared payments once reaches 448 laundering payments. Ranking by risk reaches 224. |

The full method, derivations and limits are in [reports/report.md](reports/report.md).

## Run it

Dashboard only, with the included sample:

```
pip install -r space/requirements.txt
cd space && streamlit run app.py
```

Everything from raw data (Python 3.11, 16 GB RAM, about 1.5 GB of disk; a GPU is strongly recommended for the graph network):

```
pip install -r requirements.txt
python run_all.py
pytest
```

## Layout

| Path | Contents |
|---|---|
| `src/shadow/features.py` | Features that use only strictly earlier payments |
| `src/shadow/train_aml.py`, `temporal_gnn.py`, `elliptic.py` | Models |
| `src/shadow/unseen.py`, `ablation.py` | Held-out patterns, and which features matter |
| `src/shadow/conformal.py`, `fdr.py`, `calibration.py` | False-alarm control, calibration, drift |
| `src/shadow/coverage.py`, `cases.py` | Case selection under a budget |
| `space/` | Self-contained dashboard, ready for a Hugging Face Docker Space |
| `tests/` | Leakage, statistics and optimiser checks against known answers |

## Data and licences

- [IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), HI-Small: synthetic, CDLA-Sharing-1.0. A 4,000-payment sample is included in `space/data`.
- [Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set): real, CC BY-NC-ND 4.0. Only aggregate results are included.
