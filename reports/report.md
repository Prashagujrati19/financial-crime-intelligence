# SHADOW: method, results and limits

## 1. Summary

Network features more than double detection of simulated laundering but add almost nothing on real Bitcoin data. The model
generalises partly to patterns it never saw. Its probabilities and false-alarm guarantees fail once the data shifts, in ways
that can be measured and partly repaired. Choosing which accounts to investigate matters as much as the model: at the same cost,
a plan that weighs value against hours and counts shared payments once finds about twice as much laundering as ranking by risk
under the assumed costs, and at least 1.2 times as much under every cost model tried.

## 2. Data

**AMLworld HI-Small** is IBM's synthetic bank data: 5,078,345 payments between 515,088 accounts, with 5,177 labelled as laundering.
3,209 of those belong to 370 listed schemes in eight pattern families. All 3,209 were matched back to their payments.

Two properties shape the evaluation:

- After 10 September only leftover schemes remain: 1,108 payments, about 59% of them laundering. Including them would inflate every
  metric, so they are removed. That leaves 5,077,237 payments and 4,522 laundering cases.
- ACH payments make up 12% of the remaining data and 85% of its laundering. Payment format alone is therefore included as a baseline.

| Part | Days | Payments | Laundering |
|---|---|---|---|
| Training | 1 to 6 Sept | 3,248,921 | 2,530 |
| Validation (tuning and early stopping) | 7 Sept | 482,751 | 497 |
| Calibration | 8 Sept | 482,773 | 539 |
| Test | 9 to 10 Sept | 862,792 | 956 |

**Elliptic** is real: 203,769 Bitcoin transactions in 49 time steps, 4,545 illicit, 42,019 licit and 157,205 unknown. Training uses steps
1 to 29, validation 30 to 34, test 35 to 49. Unknown nodes pass messages in the graph model but are never used as labels.

## 3. Does the network help?

### Features

Each layer contains the previous one: payment format; payment details; the sender's and receiver's own history; and the graph
layer (new counterparties, reciprocity, flow-through, short loops, shared intermediaries).

Every history feature of a payment at minute *t* uses only payments strictly before *t*, and payments in the same minute do not see
each other. Rates use exponential decay with a one-day half-life:

$$r_a(t) = \sum_{t_i < t} 2^{-(t - t_i)/1440}$$

This updates in constant time, since $r(t) = r(t')\,2^{-(t-t')/1440}$ between events.

### Models

XGBoost keeps all positives and 20% of negatives, each weighted by 5. The weighted loss has the same expectation as the full loss, so
the scores stay on the natural base rate. The temporal graph network attends over the 16 most recent payments of each party and, for
each of those, 8 earlier payments of the counterparty. Neighbours are sampled strictly from the past. It trains on 100 negatives per
positive, so $\log(n_{\text{sampled}}/n_{\text{all}})$ is added to its logit to restore the base rate.

### Tuning

Every model got the same search budget: 8 settings, the hand-set default plus random draws, compared by average precision on the
validation period only.

| Model | Default | Best of 8 | Chosen settings |
|---|---|---|---|
| XGBoost, payment details | 0.089 | 0.089 | learning_rate 0.08, max_depth 7, min_child_weight 5, subsample 0.8, colsample_bytree 0.8, reg_lambda 5.0, rounds 44 |
| XGBoost, + account history | 0.381 | 0.381 | learning_rate 0.08, max_depth 7, min_child_weight 5, subsample 0.8, colsample_bytree 0.8, reg_lambda 5.0, rounds 254 |
| XGBoost, + graph features | 0.604 | 0.611 | learning_rate 0.03, max_depth 6, min_child_weight 5, subsample 0.8, colsample_bytree 0.8, reg_lambda 1.0, rounds 476 |
| Temporal graph network | 0.481 | 0.500 | dim 64, k1 8, k2 4, lr 0.003, wd 0.001, dropout 0.1 |
| Bitcoin: XGBoost, own features | 0.985 | 0.988 | learning_rate 0.1, max_depth 8, subsample 0.8, colsample_bytree 0.3, min_child_weight 1, reg_lambda 1.0 |
| Bitcoin: XGBoost, + neighbours | 0.987 | 0.990 | learning_rate 0.1, max_depth 8, subsample 0.8, colsample_bytree 0.3, min_child_weight 1, reg_lambda 1.0 |
| Bitcoin: GraphSAGE, own features | 0.968 | 0.968 | h 128, dropout 0.3, lr 0.005, wd 0.005 |
| Bitcoin: GraphSAGE, + neighbours | 0.948 | 0.955 | h 32, dropout 0.5, lr 0.01, wd 0.0005 |

The graph network is too slow to train every candidate in full. All 8 trained for 10 epochs, which is what the table shows for it,
and the best three were then trained for the full 30. The choice was made among those full runs, and a run whose loss diverged was rejected.

| Finalist | Settings | After 10 epochs | After 30 epochs |
|---|---|---|---|
| 1 | dim 64, k1 12, k2 2, lr 0.006, wd 0.01, dropout 0.0 | 0.500 | diverged |
| 2 | dim 64, k1 8, k2 4, lr 0.006, wd 0.001, dropout 0.1 | 0.484 | diverged |
| 3 | dim 64, k1 8, k2 4, lr 0.003, wd 0.001, dropout 0.1 | 0.481 | **0.550** |

The setting that led after 10 epochs diverged when trained in full. A short run is a cheap screen, not a reliable ranking.

### Results on AMLworld (test days)

| Model | Average precision | 95% CI | Recall at 0.1% false positives |
|---|---|---|---|
| Payment format only | 0.006 | 0.006 to 0.007 | 0% |
| Payment details | 0.074 | 0.057 to 0.100 | 15% |
| + account history | 0.237 | 0.198 to 0.282 | 33% |
| **+ graph features** | 0.579 | 0.530 to 0.628 | 60% |
| Temporal graph network | 0.548 | 0.494 to 0.596 | 56% |

Scores are averaged over three seeds. Intervals come from a paired bootstrap that resamples whole laundering schemes, because payments
in one scheme are correlated. Graph features add 0.342 over account history (95% CI 0.305 to 0.368).
XGBoost with graph features is ahead of the graph network by 0.032 (CI +0.011 to +0.051).
Logistic regression on the same features reached at most 0.036.

### The gain on each day

The main test covers two days. To check that the result is not specific to them, both models were retrained for each test day from
5 to 10 September, using only earlier days.

| Test day | Payments | Laundering | + account history | + graph features | Gain (95% CI) |
|---|---|---|---|---|---|
| Mon 5 Sept | 482,650 | 471 | 0.185 | 0.395 | +0.211 (+0.165 to +0.252) |
| Tue 6 Sept | 482,089 | 531 | 0.246 | 0.508 | +0.262 (+0.215 to +0.304) |
| Wed 7 Sept | 482,751 | 497 | 0.333 | 0.583 | +0.250 (+0.205 to +0.290) |
| Thu 8 Sept | 482,773 | 539 | 0.303 | 0.595 | +0.292 (+0.250 to +0.323) |
| Fri 9 Sept | 654,467 | 514 | 0.192 | 0.551 | +0.359 (+0.318 to +0.388) |
| Sat 10 Sept | 208,325 | 442 | 0.349 | 0.625 | +0.275 (+0.233 to +0.314) |

The interval excludes zero on 6 of 6 days. Settings were tuned once on the main split, so the folds that test on or before 7 September are
not blind to them.

### Results on Elliptic (steps 35 to 49)

| Model | Own features | + neighbour features | Difference (95% CI) |
|---|---|---|---|
| XGBoost | 0.784 | 0.795 | +0.011 (+0.006 to +0.015) |
| Random forest | 0.775 | 0.776 | 0.000 (-0.004 to +0.005) |
| GraphSAGE | 0.626 | 0.477 | -0.149 (-0.174 to -0.126) |

### What the graph features pick up

Removing one group at a time from the full model (0.572, mean of three seeds):

| Removed | Average precision lost |
|---|---|
| Earlier payments between the pair | +0.106 |
| Number and rate of counterparties | +0.073 |
| Reciprocity | +0.029 |
| Flow-through | +0.026 |
| Loops and shared intermediaries | -0.005 |

The detectors built to find laundering shapes contribute nothing. The model mainly learns that laundering uses new relationships.
That may be a property of the simulator, whose ordinary accounts mostly pay the same partners. Each row is one training run, so
differences near 0.01 are noise.

## 4. Patterns that were never in training

Pattern families are removed from training and recall is measured on exactly those families. The threshold is set in advance at a 0.1%
false-positive rate on 8 September. Numbers are means of two seeds.

| Family | Test payments | In training | Only it held out | Whole group held out |
|---|---|---|---|---|
| Fan-in | 57 | 94% | 91% | 61% |
| Fan-out | 65 | 95% | 92% | 75% |
| Gather-scatter | 127 | 92% | 88% | 67% |
| Scatter-gather | 110 | 95% | 92% | 74% |
| Bipartite | 44 | 83% | 82% | 82% |
| Cycle | 55 | 94% | 93% | 70% |
| Random | 43 | 92% | 92% | 69% |
| Stack | 84 | 90% | 88% | 77% |

Holding out one family looks reassuring only because its relatives stay in training: a gather-scatter contains a fan-in. Holding out all
four related families is the meaningful test.

Two weak spots:

- 371 of the 956 test cases belong to no named pattern, and only about 9% of them are caught.
- Detectors trained without labels do poorly. Averaged over families, Mahalanobis distance catches 11% and an isolation forest
  catches 0%, with more false alarms (0.3% to 0.4%). In this data, unusual is not the same as illicit.

## 5. Capping false alarms

### Derivation

Let $S_1,\dots,S_n$ be scores of legitimate calibration payments and $S$ the score of a new legitimate payment. If all $n+1$ are
exchangeable, the rank of $S$ among them is uniform on $1,\dots,n+1$ (or conservative with ties). Therefore

$$p = \frac{1 + \#\{i : S_i \ge S\}}{n+1} \quad\text{satisfies}\quad P(p \le \alpha) \le \alpha$$

for any model, however poor. The p-values share a calibration set, so they are dependent, but positively (PRDS). The
Benjamini-Hochberg rule therefore still keeps the expected share of false alarms at or below $\alpha$ (Bates et al., 2023).

### Results

| Target | Same day, random split | Friday 9 Sept | Saturday 10 Sept |
|---|---|---|---|
| 5% | 4% | 1% | 11% |
| 10% | 8% | 3% | 26% |
| 20% | 20% | 8% | 50% |
| 30% | 30% | 21% | 74% |
| 50% | 50% | 41% | 95% |

Where exchangeability holds by design, the cap holds to within sampling error. On later days it does not. A simulation with known truth
shows the same mechanism: at a 10% target, shifting legitimate scores by half a standard deviation raises the false-alarm share from
9% to 33%.

## 6. Probabilities under drift

Elliptic is replayed one step at a time, using only labels from earlier steps. The Bayesian recalibration models
$\text{logit}\,P(y=1) = w_0 + w_1 z$ for model logit $z$. After each step the posterior is approximated by a Gaussian at its mode with precision

$$\Lambda_{t} = \Lambda_{t-1} + X^\top \mathrm{diag}\big(p(1-p)\big) X$$

and becomes the prior for the next step.

| Method | Log loss, steps 35 to 42 | Log loss, steps 43 to 49 |
|---|---|---|
| Model output as is | 0.080 | 0.166 |
| Calibrated once on steps 30 to 34 | 0.092 | 0.198 |
| Base-rate correction without labels (EM) | 0.092 | 0.443 |
| Bayesian, updated every step | **0.080** | **0.131** |
| Bayesian, labels 4 steps late | 0.085 | 0.139 |

- **Calibrating once did not help.** The validation steps were nearly perfectly separable, so the fitted curve became overconfident.
- **The label-free correction failed.** It assumes $p(x \mid y)$ is fixed and only $P(y)$ moves. Its poor result from step 43, when a dark
  market shut down, suggests the illicit transactions themselves changed.
- **Updating every step is the safest choice after the shift, but no cure.** XGBoost's average precision falls from 0.92 to 0.04
  after step 43, and recalibration cannot repair a ranking.

### Intervals that are too narrow

A 90% interval for the number of illicit transactions in a step contained the truth in 2 of 15 steps. Parameter uncertainty shrinks as labels
arrive, while step-to-step variation does not. Adding a shift per step, $b_t \sim N(0, \tau^2)$, with $\tau$ estimated from earlier steps
only, raised this to 7 of 15. This term was added after seeing the first result, so the gain is not a blind test.

On AMLworld, where drift is mild, Bayesian recalibration changed log loss from 0.00352 to 0.00346. It predicted 1,123 laundering payments
against 956 actual, a difference of +17% in total.

## 7. Which accounts to investigate

Investigating account $a$ costs $c_a$ hours and reviews every flagged payment it takes part in. With payment probability $p_e$ and value $L_e$:

$$\max_{x,y} \sum_e p_e L_e y_e \quad \text{s.t.}\quad y_e \le x_{s(e)} + x_{r(e)},\quad \sum_a c_a x_a \le B,\quad x \in \{0,1\}$$

A plain knapsack would add account values and count a payment between two chosen accounts twice. The constraint on $y_e$ prevents that. This
is budgeted maximum coverage: the objective is submodular, so a greedy rule that recomputes gains after each choice is a natural fit.

Laundering payments found, by hours available:

| Plan | 50 h | 100 h | 200 h | 400 h |
|---|---|---|---|---|
| Random | 7 | 14 | 29 | 58 |
| Highest risk first | 59 | 114 | 213 | 343 |
| Value per hour | 188 | 293 | 395 | 459 |
| Plain knapsack | 189 | 291 | 395 | 460 |
| Greedy, overlap-aware | 202 | 318 | 451 | 518 |
| Exact, overlap-aware | 202 | 318 | 451 | 518 |

Modelling the overlap matters. Solving to proven optimality does not: greedy is within 1.0% of the optimum in expected value, and
the plain knapsack is no better than a simple ranking.

### Do the assumed costs drive this?

The data has no investigation costs, so the hours are assumed: one per account plus three minutes per payment, at most eight. The three
rankings were compared again at 200 hours under 9 cost models: 0.5, 1 or 2 hours per account, combined with 0, 3 or 6 minutes per payment.
The order overlap-aware, then value per hour, then risk first held in 9 of 9. The size of the advantage does depend on the costs:
the overlap-aware plan found between 1.2 and 2.8 times as much as ranking by risk, and between +8% and +24% relative to
value per hour. The advantage over risk ranking is smallest under the cheapest cost model, where the budget covers most worthwhile accounts
in any order, and largest under the most expensive one.

## 8. Limits

- The bank data is simulated, and the Elliptic comparison shows its main result may not carry over.
- Investigation hours are assumed. Section 7 varies them, but real costs could differ in kind, not only in size.
- The planner considers the 4,000 highest-scored payments, which contain 660 of the 956 laundering cases.
- All bank data spans ten days. The day-by-day test shows stability within them, not over months.
- Elliptic metrics cover labelled transactions only, and those were not labelled at random.
- The search was small: 8 settings per model, and only three graph network settings were trained in full. A larger search could
  change the order of the two best models.
- A score is a reason to look, not evidence of a crime.

## References

- Altman et al. (2023). Realistic Synthetic Financial Transactions for Anti-Money Laundering Models. NeurIPS Datasets and Benchmarks. [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)
- Bates, Candès, Lei, Romano, Sesia (2023). Testing for Outliers with Conformal p-values. Annals of Statistics.
- Benjamini, Hochberg (1995). Controlling the False Discovery Rate. JRSS B.
- Saerens, Latinne, Decaestecker (2002). Adjusting the Outputs of a Classifier to New a Priori Probabilities. Neural Computation.
- Weber et al. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.
