# SHADOW: method, results and limits

## 1. Summary

Network features more than double detection of simulated laundering but add almost nothing on real Bitcoin data. The model
generalises partly to patterns it never saw. Its probabilities and false-alarm guarantees fail once the data shifts, in ways
that can be measured and partly repaired. Choosing which accounts to investigate matters as much as the model: at the same cost,
a plan that weighs value against hours and counts shared payments once finds about twice as much laundering as ranking by risk
under the assumed costs, and at least [[sens.lo|.1f]] times as much under every cost model tried.

## 2. Data

**AMLworld HI-Small** is IBM's synthetic bank data: 5,078,345 payments between 515,088 accounts, with 5,177 labelled as laundering.
3,209 of those belong to 370 listed schemes in eight pattern families. All 3,209 were matched back to their payments.

Two properties shape the evaluation:

- After 10 September only leftover schemes remain: 1,108 payments, about 59% of them laundering. Including them would inflate every
  metric, so they are removed. That leaves [[n.transactions|,d]] payments and [[n.laundering|,d]] laundering cases.
- ACH payments make up 12% of the remaining data and 85% of its laundering. Payment format alone is therefore included as a baseline.

| Part | Days | Payments | Laundering |
|---|---|---|---|
| Training | 1 to 6 Sept | 3,248,921 | 2,530 |
| Validation (tuning and early stopping) | 7 Sept | 482,751 | 497 |
| Calibration | 8 Sept | 482,773 | 539 |
| Test | 9 to 10 Sept | [[n.test|,d]] | [[n.test_laundering|,d]] |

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
the scores stay on the natural base rate. The temporal graph network attends over the [[2 * gnn.k1]] most recent payments of each party and, for
each of those, [[2 * gnn.k2]] earlier payments of the counterparty. Neighbours are sampled strictly from the past. It trains on 100 negatives per
positive, so $\log(n_{\text{sampled}}/n_{\text{all}})$ is added to its logit to restore the base rate.

### Tuning

Every model got the same search budget: [[n_configs]] settings, the hand-set default plus random draws, compared by average precision on the
validation period only.

[[t_tune]]

The graph network is too slow to train every candidate in full. All [[n_configs]] trained for 10 epochs, which is what the table shows for it,
and the best three were then trained for the full 30. The choice was made among those full runs, and a run whose loss diverged was rejected.

[[t_gnn]]

[[gnn_note]] A short run is a cheap screen, not a reliable ranking.

### Results on AMLworld (test days)

[[t_aml]]

Scores are averaged over three seeds. Intervals come from a paired bootstrap that resamples whole laundering schemes, because payments
in one scheme are correlated. Graph features add [[d.graph_hist.d|.3f]] over account history (95% CI [[d.graph_hist.lo|.3f]] to [[d.graph_hist.hi|.3f]]).
XGBoost with graph features is ahead of the graph network by [[d.graph_gnn.d|.3f]] (CI [[signed(d.graph_gnn.lo)]] to [[signed(d.graph_gnn.hi)]]).
Logistic regression on the same features reached at most [[lr_best|.3f]].

### The gain on each day

The main test covers two days. To check that the result is not specific to them, both models were retrained for each test day from
5 to 10 September, using only earlier days.

[[t_roll]]

The interval excludes zero on [[roll.nonzero]] of [[roll.days]] days. Settings were tuned once on the main split, so the folds that test on or before 7 September are
not blind to them.

### Results on Elliptic (steps 35 to 49)

[[t_ell]]

### What the graph features pick up

Removing one group at a time from the full model ([[aml.graph.mean|.3f]], mean of three seeds):

[[t_abl]]

The detectors built to find laundering shapes contribute nothing. The model mainly learns that laundering uses new relationships.
That may be a property of the simulator, whose ordinary accounts mostly pay the same partners. Each row is one training run, so
differences near 0.01 are noise.

## 4. Patterns that were never in training

Pattern families are removed from training and recall is measured on exactly those families. The threshold is set in advance at a 0.1%
false-positive rate on 8 September. Numbers are means of two seeds.

[[t_unseen]]

Holding out one family looks reassuring only because its relatives stay in training: a gather-scatter contains a fan-in. Holding out all
four related families is the meaningful test.

Two weak spots:

- [[u.n_none]] of the [[n.test_laundering]] test cases belong to no named pattern, and only about [[pct(u.none)]] of them are caught.
- Detectors trained without labels do poorly. Averaged over families, Mahalanobis distance catches [[pct(u.maha)]] and an isolation forest
  catches [[pct(u.iso)]], with more false alarms ([[u.fpr_lo|.1%]] to [[u.fpr_hi|.1%]]). In this data, unusual is not the same as illicit.

## 5. Capping false alarms

### Derivation

Let $S_1,\dots,S_n$ be scores of legitimate calibration payments and $S$ the score of a new legitimate payment. If all $n+1$ are
exchangeable, the rank of $S$ among them is uniform on $1,\dots,n+1$ (or conservative with ties). Therefore

$$p = \frac{1 + \#\{i : S_i \ge S\}}{n+1} \quad\text{satisfies}\quad P(p \le \alpha) \le \alpha$$

for any model, however poor. The p-values share a calibration set, so they are dependent, but positively (PRDS). The
Benjamini-Hochberg rule therefore still keeps the expected share of false alarms at or below $\alpha$ (Bates et al., 2023).

### Results

[[t_fdr]]

Where exchangeability holds by design, the cap holds to within sampling error. On later days it does not. A simulation with known truth
shows the same mechanism: at a 10% target, shifting legitimate scores by half a standard deviation raises the false-alarm share from
[[pct(sim(0))]] to [[pct(sim(0.5))]].

## 6. Probabilities under drift

Elliptic is replayed one step at a time, using only labels from earlier steps. The Bayesian recalibration models
$\text{logit}\,P(y=1) = w_0 + w_1 z$ for model logit $z$. After each step the posterior is approximated by a Gaussian at its mode with precision

$$\Lambda_{t} = \Lambda_{t-1} + X^\top \mathrm{diag}\big(p(1-p)\big) X$$

and becomes the prior for the next step.

[[t_cal]]

- **Calibrating once did not help.** The validation steps were nearly perfectly separable, so the fitted curve became overconfident.
- **The label-free correction failed.** It assumes $p(x \mid y)$ is fixed and only $P(y)$ moves. Its poor result from step 43, when a dark
  market shut down, suggests the illicit transactions themselves changed.
- **Updating every step is the safest choice after the shift, but no cure.** XGBoost's average precision falls from [[ell.early.xgb_nb.ap|.2f]] to [[ell.late.xgb_nb.ap|.2f]]
  after step 43, and recalibration cannot repair a ranking.

### Intervals that are too narrow

A 90% interval for the number of illicit transactions in a step contained the truth in [[cov.online_n]] of [[cov.steps]] steps. Parameter uncertainty shrinks as labels
arrive, while step-to-step variation does not. Adding a shift per step, $b_t \sim N(0, \tau^2)$, with $\tau$ estimated from earlier steps
only, raised this to [[cov.re_n]] of [[cov.steps]]. This term was added after seeing the first result, so the gain is not a blind test.

On AMLworld, where drift is mild, Bayesian recalibration changed log loss from [[ca.raw|.5f]] to [[ca.platt|.5f]]. It predicted [[ca.expected|,.0f]] laundering payments
against [[ca.observed|,.0f]] actual, a difference of [[ca.expected / ca.observed - 1|+.0%]] in total.

## 7. Which accounts to investigate

Investigating account $a$ costs $c_a$ hours and reviews every flagged payment it takes part in. With payment probability $p_e$ and value $L_e$:

$$\max_{x,y} \sum_e p_e L_e y_e \quad \text{s.t.}\quad y_e \le x_{s(e)} + x_{r(e)},\quad \sum_a c_a x_a \le B,\quad x \in \{0,1\}$$

A plain knapsack would add account values and count a payment between two chosen accounts twice. The constraint on $y_e$ prevents that. This
is budgeted maximum coverage: the objective is submodular, so a greedy rule that recomputes gains after each choice is a natural fit.

Laundering payments found, by hours available:

[[t_cases]]

Modelling the overlap matters. Solving to proven optimality does not: greedy is within [[cases.greedy_short|.1%]] of the optimum in expected value, and
the plain knapsack is no better than a simple ranking.

### Do the assumed costs drive this?

The data has no investigation costs, so the hours are assumed: one per account plus three minutes per payment, at most eight. The three
rankings were compared again at 200 hours under [[sens.n]] cost models: 0.5, 1 or 2 hours per account, combined with 0, 3 or 6 minutes per payment.
The order overlap-aware, then value per hour, then risk first held in [[sens.ordered]] of [[sens.n]]. The size of the advantage does depend on the costs:
the overlap-aware plan found between [[sens.lo|.1f]] and [[sens.hi|.1f]] times as much as ranking by risk, and between [[sens.v_lo|+.0%]] and [[sens.v_hi|+.0%]] relative to
value per hour. The advantage over risk ranking is smallest under the cheapest cost model, where the budget covers most worthwhile accounts
in any order, and largest under the most expensive one.

## 8. Limits

- The bank data is simulated, and the Elliptic comparison shows its main result may not carry over.
- Investigation hours are assumed. Section 7 varies them, but real costs could differ in kind, not only in size.
- The planner considers the [[cases.n_cand|,d]] highest-scored payments, which contain [[cases.cand_laundering]] of the [[n.test_laundering]] laundering cases.
- All bank data spans ten days. The day-by-day test shows stability within them, not over months.
- Elliptic metrics cover labelled transactions only, and those were not labelled at random.
- The search was small: [[n_configs]] settings per model, and only three graph network settings were trained in full. A larger search could
  change the order of the two best models.
- A score is a reason to look, not evidence of a crime.

## References

- Altman et al. (2023). Realistic Synthetic Financial Transactions for Anti-Money Laundering Models. NeurIPS Datasets and Benchmarks. [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)
- Bates, Candès, Lei, Romano, Sesia (2023). Testing for Outliers with Conformal p-values. Annals of Statistics.
- Benjamini, Hochberg (1995). Controlling the False Discovery Rate. JRSS B.
- Saerens, Latinne, Decaestecker (2002). Adjusting the Outputs of a Classifier to New a Priori Probabilities. Neural Computation.
- Weber et al. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.
