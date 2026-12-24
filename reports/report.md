# SHADOW: method, results and limits

## 1. Summary

Network features more than double detection of simulated laundering but add almost nothing on real Bitcoin data. The model
generalises partly to patterns it never saw. Its probabilities and false-alarm guarantees fail once the data shifts, in ways
that can be measured and partly repaired. Choosing which accounts to investigate matters as much as the model: at the same cost,
a plan that weighs value against hours and counts shared payments once finds twice as much laundering as ranking by risk.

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
| Validation (early stopping) | 7 Sept | 482,751 | 497 |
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

### Results on AMLworld (test days)

| Model | Average precision | 95% CI | Recall at 0.1% false positives |
|---|---|---|---|
| Payment format only | 0.006 | 0.006 to 0.007 | 0% |
| Payment details | 0.074 | 0.057 to 0.100 | 15% |
| + account history | 0.237 | 0.198 to 0.282 | 33% |
| **+ graph features** | **0.571** | 0.521 to 0.618 | 59% |
| Temporal graph network | 0.544 | 0.490 to 0.590 | 55% |

Scores are averaged over three seeds. Intervals come from a paired bootstrap that resamples whole laundering schemes, because payments
in one scheme are correlated. Logistic regression on the same features reached at most 0.036.

### Results on Elliptic (steps 35 to 49)

| Model | Own features | + neighbour features | Difference (95% CI) |
|---|---|---|---|
| XGBoost | 0.781 | 0.787 | +0.006 (0.002 to 0.011) |
| Random forest | 0.775 | 0.776 | 0.000 (-0.004 to 0.005) |
| GraphSAGE | 0.620 | 0.437 | -0.183 (-0.209 to -0.158) |

### What the graph features pick up

Removing one group at a time from the full model (0.559, mean of three seeds):

| Removed | Average precision lost |
|---|---|
| Earlier payments between the pair | 0.096 |
| Number and rate of counterparties | 0.081 |
| Flow-through | 0.025 |
| Reciprocity | 0.014 |
| Loops and shared intermediaries | -0.004 |

The detectors built to find laundering shapes contribute nothing. The model mainly learns that laundering uses new relationships.
That may be a property of the simulator, whose ordinary accounts mostly pay the same partners. Each row is one training run, so
differences near 0.01 are noise.

## 4. Patterns that were never in training

Pattern families are removed from training and recall is measured on exactly those families. The threshold is set in advance at a 0.1%
false-positive rate on 8 September. Numbers are means of two seeds.

| Family | Test payments | In training | Only it held out | Whole group held out |
|---|---|---|---|---|
| Fan-in | 57 | 92% | 91% | 66% |
| Fan-out | 65 | 95% | 92% | 75% |
| Gather-scatter | 127 | 90% | 89% | 67% |
| Scatter-gather | 110 | 95% | 93% | 73% |
| Bipartite | 44 | 85% | 80% | 77% |
| Cycle | 55 | 93% | 90% | 71% |
| Random | 43 | 95% | 94% | 72% |
| Stack | 84 | 89% | 85% | 71% |

Holding out one family looks reassuring only because its relatives stay in training: a gather-scatter contains a fan-in. Holding out all
four related families is the meaningful test.

Two weak spots:

- 371 of the 956 test cases belong to no named pattern, and only about 8% of them are caught.
- Detectors trained without labels do poorly. Averaged over families, Mahalanobis distance catches 11% and an isolation forest
  catches none, with more false alarms (0.3 to 0.4%). In this data, unusual is not the same as illicit.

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
| 5% | 5% | 1% | 9% |
| 10% | 8% | 4% | 26% |
| 20% | 19% | 8% | 55% |
| 30% | 31% | 23% | 77% |
| 50% | 51% | 98% | 95% |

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
| Model output as is | **0.077** | 0.145 |
| Calibrated once on steps 30 to 34 | 0.104 | 0.224 |
| Base-rate correction without labels (EM) | 0.098 | 0.404 |
| Bayesian, updated every step | 0.083 | **0.139** |
| Bayesian, labels 4 steps late | 0.092 | 0.148 |

- **Calibrating once made things worse.** The validation steps were nearly perfectly separable, so the fitted curve became overconfident.
- **The label-free correction failed.** It assumes $p(x \mid y)$ is fixed and only $P(y)$ moves. Its poor result from step 43, when a dark
  market shut down, suggests the illicit transactions themselves changed.
- **Updating every step is safest but no cure.** It only matches the raw output overall. XGBoost's average precision falls from 0.91 to 0.03
  after step 43, and recalibration cannot repair a ranking.

### Intervals that are too narrow

A 90% interval for the number of illicit transactions in a step contained the truth in 3 of 15 steps. Parameter uncertainty shrinks as labels
arrive, while step-to-step variation does not. Adding a shift per step, $b_t \sim N(0, \tau^2)$, with $\tau$ estimated from earlier steps
only, raised this to 7 of 15. This term was added after seeing the first result, so the gain is not a blind test.

On AMLworld, where drift is mild, Bayesian recalibration reduced log loss from 0.00362 to 0.00355. It predicted 1,161 laundering payments
against 956 actual, so probabilities still run about 20% high in total.

## 7. Which accounts to investigate

Investigating account $a$ costs $c_a$ hours and reviews every flagged payment it takes part in. With payment probability $p_e$ and value $L_e$:

$$\max_{x,y} \sum_e p_e L_e y_e \quad \text{s.t.}\quad y_e \le x_{s(e)} + x_{r(e)},\quad \sum_a c_a x_a \le B,\quad x \in \{0,1\}$$

A plain knapsack would add account values and count a payment between two chosen accounts twice. The constraint on $y_e$ prevents that. This
is budgeted maximum coverage: the objective is submodular, so a greedy rule that recomputes gains after each choice is a natural fit.

Laundering payments found, by hours available:

| Plan | 50 h | 100 h | 200 h | 400 h |
|---|---|---|---|---|
| Random | 7 | 15 | 28 | 54 |
| Highest risk first | 67 | 123 | 224 | 345 |
| Value per hour | 187 | 287 | 392 | 458 |
| Plain knapsack | 188 | 288 | 392 | 460 |
| Greedy, overlap-aware | 201 | 315 | 448 | 521 |
| Exact, overlap-aware | 204 | 316 | 446 | 523 |

Modelling the overlap matters. Solving to proven optimality does not: greedy is within 1% of the optimum in expected value, and
the plain knapsack is no better than a simple ranking.

## 8. Limits

- The bank data is simulated, and the Elliptic comparison shows its main result may not carry over.
- Investigation hours are assumed: one per account plus three minutes per payment, at most eight. Other costs would change the numbers.
- The planner considers the 4,000 highest-scored payments, which contain 650 of the 956 laundering cases.
- The test covers two days, one of them a Saturday. Longer drift in bank data is not measured.
- Elliptic metrics cover labelled transactions only, and those were not labelled at random.
- Hyperparameters were set by hand and not tuned, for the graph networks as well. A tuned network might close the gap.
- A score is a reason to look, not evidence of a crime.

## References

- Altman et al. (2023). Realistic Synthetic Financial Transactions for Anti-Money Laundering Models. NeurIPS Datasets and Benchmarks. [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)
- Bates, Candès, Lei, Romano, Sesia (2023). Testing for Outliers with Conformal p-values. Annals of Statistics.
- Benjamini, Hochberg (1995). Controlling the False Discovery Rate. JRSS B.
- Saerens, Latinne, Decaestecker (2002). Adjusting the Outputs of a Classifier to New a Priori Probabilities. Neural Computation.
- Weber et al. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.
