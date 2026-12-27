# Chapter 54 — Working with real data: missing, categorical, rare and strange

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Distinguish the three reasons for missing values, and choose a suitable treatment.
    2. Encode categories, also those with thousands of levels, without leaking the target.
    3. Handle rare classes with thresholds and costs rather than with copies.
    4. Find unusual cases with isolation forests, and judge such methods honestly.
    5. Find frequent combinations with the Apriori principle, and read support, confidence and lift.

**Prerequisites:** Chapters 1, 7, 9, 11.

---

## 54.1 Before the model

Most courses begin with a clean matrix $\mathbf X$. Most projects end before they reach one. Whoever works with data spends most of the time on questions like: why is this value missing? What does "99" mean? Is this column known at the time of the prediction?

**Look first.** For each column: the type, the share of missing values, the number of different values, minimum and maximum, a histogram. For every pair with the target: a plot. Typical finds are temperatures of $-999$, two units in one column, duplicates in the training *and* the test set, and an identification number that predicts the target because the cases were sorted.

**One rule stands above all.** Everything that is *learned* from the data (averages, scales, encodings, the choice of the variables) belongs *inside* cross-validation. Computed on all the data, it carries information about the test cases into the training. In practice this means: pack all the steps into a `Pipeline`.

**Scales.** Trees don't care about the scale. Linear models with a penalty, kernels, neighbours and networks do. For long-tailed positive values (income, concentrations) take the logarithm, or the quantiles.

---

## 54.2 Missing values

*Why* is the value missing? Let $\mathbf m$ mark what is missing. Rubin (1976) distinguishes:

- **MCAR** (completely at random): the reason has nothing to do with the data. A tube was dropped.
- **MAR** (at random, given the rest): the reason depends only on *observed* values. Older people were measured less often, and the age is known.
- **MNAR** (not at random): the reason depends on the missing value itself. People with a high income don't state it.

The data alone can't tell MAR from MNAR, since the values that would decide it are missing. You need to know how the data were collected.

| Method | Good for | Problem |
|---|---|---|
| Delete rows | MCAR, few gaps | with 20 columns and 5 % gaps in each, only $0.95^{20}=36\,\%$ of the rows remain |
| Average or median | a quick start | too little variation, weaker correlations |
| **Additional column "was missing"** | prediction, also with MNAR | twice as many columns |
| Regression on the other columns, in turns (MICE) | MAR | takes time; a single completed table hides the uncertainty |
| Let the tree decide (LightGBM, XGBoost, HistGradientBoosting) | prediction | only for such models |

For **prediction** a simple filling with an indicator column is often enough: the model only has to give good answers for cases with the same kinds of gaps. For **inference** (is this coefficient different from zero?) use *multiple imputation*: fill the gaps $M$ times at random from their estimated distribution, analyse each table, and combine. If $\bar U$ is the average variance within the tables and $B$ the variance between the $M$ results, then (Rubin's rule) the total variance is $\bar U+(1+\frac1M)B$. The second part is what a single filling conceals.

---

## 54.3 Categories

**One-hot encoding**: a column for each level. Right for a few levels. (For linear models without a penalty leave one level out, or the columns add up to the constant.)

**Ordinal numbers** only if there's an order (small, medium, large), or for trees, which can isolate a level by several cuts.

**Many levels** (postcodes, products): one-hot encoding gives thousands of nearly empty columns. **Target encoding** replaces the level by the average of the target in it. For rare levels this average is noise, so it's pulled towards the overall average $\bar y$:

$$
e_c=\frac{n_c\bar y_c+k\,\bar y}{n_c+k}.
$$

This is the posterior mean of a hierarchical normal model with $k=\sigma^2/\tau^2$ (Chapter 14): noise within the levels against differences between them.

**The trap.** For a level with one case, $\bar y_c$ *is* the target of this case. The model learns to trust the column and fails on new data. The remedy: calculate the code of a case from *other folds* only. The code lab shows how large the damage is.

**Embeddings** (Chapter 44) learn several numbers for each level. **Hashing** maps levels to a fixed number of columns, and also accepts levels that nobody has seen before.

**Cyclic values.** Hour 23 is close to hour 0. Use $\sin(2\pi h/24)$ and $\cos(2\pi h/24)$.

---

## 54.4 Rare classes

One transaction in a thousand is fraud. "Never fraud" is right in 99.9 % of the cases, and useless.

1. **Choose the right measure.** Precision and recall, the area under the *precision–recall* curve, or best of all the cost in money. The ROC curve looks too good here, because the many true negatives make the rate of false alarms small (Chapter 7).
2. **Estimate probabilities, then decide.** If a missed fraud costs $c_{FN}$ and a false alarm $c_{FP}$, raise the alarm if $p\,c_{FN}>(1-p)\,c_{FP}$, that is

$$
p>\frac{c_{FP}}{c_{FP}+c_{FN}} .
$$

With 1 € against 100 € the threshold is about 0.01, not 0.5. Most problems with "imbalanced data" are only a wrong threshold.

3. **Changing the data** (dropping the majority, copying the minority, inventing new cases as SMOTE does) shifts the probabilities. For a logistic model that was trained with only a fraction $s$ of the negative cases, the correct value is $p=\frac{s\,q}{s\,q+1-q}$, if $q$ is the output. Dropping saves computing time. For good probabilistic models it seldom improves the ranking.

---

## 54.5 The strange ones

**Anomaly detection** looks for cases that don't fit, usually without labels. Three ideas:

- **Density.** Fit a model (a Gaussian, a mixture), and report cases with a small likelihood.
- **Neighbours.** The distance to the $k$-th neighbour, or, as in the *local outlier factor*, the density compared with that of the neighbours.
- **Isolation.** Cut the data at random: a random column and a random value between minimum and maximum. A strange case stands alone after a few cuts, a normal one only after many. An **isolation forest** averages the depth $h(\mathbf x)$ over many trees, each with only about 256 cases, and calculates the score $2^{-\mathbb E[h(\mathbf x)]/c(n)}$. Here $c(n)=2H_{n-1}-\frac{2(n-1)}n$ is the average depth of an unsuccessful search in a random tree ($H$ is the harmonic number).

**Judging it honestly** is the hard part. Without labels nobody knows whether the report is right. With a few labels: don't use them to choose the method *and* to report its quality. And remember the base rate (Chapter 48): with one real anomaly in 10,000 cases even an excellent detector produces mostly false alarms.

---

## 54.6 What goes together?

People who buy bread and butter also buy milk. **Association rules** $A\Rightarrow B$ describe such patterns in "baskets" by three numbers:

$$
\text{support}=P(A\cap B),\qquad\text{confidence}=P(B\mid A),\qquad\text{lift}=\frac{P(B\mid A)}{P(B)} .
$$

High confidence alone says little: if 90 % of all baskets contain milk, every rule "$\Rightarrow$ milk" has a confidence of about 90 %. The lift compares with chance: 1 means "no connection".

With $d$ products there are $2^d$ possible sets. The **Apriori principle** makes the search possible: *every subset of a frequent set is frequent*. So build the sets level by level, and extend only those that are frequent themselves. FP-growth stores the baskets in a prefix tree and doesn't generate candidates at all.

**Two warnings.** Among a million tested rules many are remarkable by chance (Chapter 51). And a rule is no cause: whether a discount on bread sells more milk is a question for Chapter 29.

---

## 54.7 Code lab

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score

rng = np.random.default_rng(0)

# 1) missing values: x is missing more often when it is large (MNAR)
n = 6000
X = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], n)
y = 2 * X[:, 0] + X[:, 1] + rng.normal(0, 0.5, n)
gone = rng.random(n) < 1 / (1 + np.exp(-2 * X[:, 0] + 1))
Xm = X.copy(); Xm[gone, 0] = np.nan
tr, te = np.arange(n) < 4000, np.arange(n) >= 4000
mean = np.nanmean(Xm[tr, 0])
filled = np.where(gone, mean, X[:, 0])
line = np.polyfit(X[tr & ~gone, 1], X[tr & ~gone, 0], 1)
regress = np.where(gone, np.polyval(line, X[:, 1]), X[:, 0])
def score(*cols):
    Z = np.stack(cols, 1)
    return r2_score(y[te], Ridge(1e-3).fit(Z[tr], y[tr]).predict(Z[te]))
print(f"{gone.mean():.0%} missing. R² on new cases: average {score(filled, X[:, 1]):.3f}, regression {score(regress, X[:, 1]):.3f}, "
      f"regression + indicator {score(regress, X[:, 1], gone):.3f}, nothing missing {score(X[:, 0], X[:, 1]):.3f}")

# 2) target encoding with and without a leak: 2000 levels that mean NOTHING
n, levels = 6000, 2000
c = rng.integers(0, levels, n); u = rng.normal(size=n); y = u + rng.normal(size=n)
tr, te = np.arange(n) < 4000, np.arange(n) >= 4000
def encode(ci, yi, cq, k=1.0):
    s, m = np.bincount(ci, yi, levels), np.bincount(ci, minlength=levels)
    return ((s + k * yi.mean()) / (m + k))[cq]
leaky = encode(c[tr], y[tr], c)
clean = leaky.copy()
fold = rng.integers(0, 5, tr.sum()); idx = np.flatnonzero(tr)
for f in range(5):
    clean[idx[fold == f]] = encode(c[idx[fold != f]], y[idx[fold != f]], c[idx[fold == f]])
for name, code in (("without the column", np.zeros(n)), ("naive code", leaky), ("code from other folds", clean)):
    Z = np.stack([u, code], 1)
    g = GradientBoostingRegressor(random_state=0).fit(Z[tr], y[tr])
    print(f"  {name:22s} R² training {g.score(Z[tr], y[tr]):.3f}, new cases {g.score(Z[te], y[te]):.3f}")

# 3) rare class: the threshold matters, copies don't
n = 60000
X = rng.normal(size=(n, 3)); p = 1 / (1 + np.exp(-(X @ [1.5, 1.0, 0.0] - 6.5)))
y = rng.random(n) < p; tr = np.arange(n) < n // 2
cost = lambda alarm: 100 * np.sum(y[~tr] & ~alarm) + np.sum(~y[~tr] & alarm)
plain = LogisticRegression().fit(X[tr], y[tr]).predict_proba(X[~tr])[:, 1]
balanced = LogisticRegression(class_weight="balanced").fit(X[tr], y[tr]).predict_proba(X[~tr])[:, 1]
print(f"share of the rare class {y.mean():.2%}; cost without a model {cost(np.zeros((~tr).sum(), bool))}")
for name, q, thr in (("plain, threshold 0.5", plain, 0.5), ("plain, threshold 1/101", plain, 1 / 101), ("reweighted, threshold 0.5", balanced, 0.5)):
    print(f"  {name:26s} cost {cost(q > thr):5d}, ROC {roc_auc_score(y[~tr], q):.3f}, precision-recall {average_precision_score(y[~tr], q):.3f}, "
          f"average forecast {q.mean():.4f}")

# 4) isolation forest: 10 strange cases among 2000
a = rng.uniform(0, 2 * np.pi, 2000)
Z = np.c_[3 * np.cos(a), 3 * np.sin(a)] + rng.normal(0, 0.2, (2000, 2)); Z[:10] = rng.normal(0, 0.3, (10, 2))   # in the middle of a ring
s = -IsolationForest(n_estimators=300, random_state=0).fit(Z).score_samples(Z)
d = np.linalg.norm(Z - Z.mean(0), axis=1)
k = np.sort(np.linalg.norm(Z[:, None] - Z[None], axis=2), 1)[:, 15]
hits = lambda v: int(np.sum(np.argsort(-v)[:10] < 10))
print(f"strange cases among the top 10: isolation forest {hits(s)}, distance to the centre {hits(d)}, 15th neighbour {hits(k)}")

# 5) Apriori
items = np.array(["bread", "butter", "milk", "beer", "crisps", "soap"])
B = rng.random((3000, 6)) < [0.4, 0.1, 0.5, 0.15, 0.1, 0.2]
B[:, 1] |= B[:, 0] & (rng.random(3000) < 0.5); B[:, 4] |= B[:, 3] & (rng.random(3000) < 0.6)
support = {frozenset([i]): B[:, i].mean() for i in range(6) if B[:, i].mean() >= 0.05}
level = list(support); tested = 6
while level:
    cand = {a | b for a in level for b in level if len(a | b) == len(a) + 1}
    cand = [c for c in cand if all(c - {i} in support for i in c)]          # the Apriori principle
    tested += len(cand); level = []
    for c in cand:
        v = B[:, list(c)].all(1).mean()
        if v >= 0.05: support[c] = v; level.append(c)
rules = [(support[s] / support[s - {j}] / support[frozenset([j])], s - {j}, j) for s in support if len(s) == 2 for j in s]
for lift, a, j in sorted(rules, key=lambda r: -r[0])[:4]:
    print(f"  {' + '.join(items[list(a)])} => {items[j]}: support {support[a | {j}]:.2f}, confidence {support[a | {j}] / support[a]:.2f}, lift {lift:.2f}")
print(f"tested {tested} of {2 ** 6 - 1} sets")
```

**What you should see.** The indicator column recovers a part of what the gaps hide. The naive target code looks great in training and makes the model *worse* on new cases, although the column contains nothing at all; the code from other folds does little harm. For the rare class the threshold decides the cost, and reweighting leaves the ranking as it was but ruins the probabilities. The last test is a warning: the strange cases lie in the middle of a ring. The distance to the centre finds none of them, and neither does the isolation forest, because its cuts run parallel to the axes, and seen along each axis these cases look quite normal. The distance to the 15th neighbour finds all of them. There is no best detector, only one that fits the shape of the data.

---

## 54.8 Worked problems

**P1.** *Show that filling with the average weakens a correlation.* Let a share $q$ of the values of $x$ be missing completely at random and be replaced by the average. The covariance with $y$ becomes $(1-q)\operatorname{Cov}(x,y)$, and the variance of $x$ becomes $(1-q)\operatorname{Var}(x)$. So the correlation is multiplied by $\frac{1-q}{\sqrt{1-q}}=\sqrt{1-q}$. For 30 % gaps, 0.8 turns into 0.67. The *slope* of a regression on $x$ alone stays right.

**P2.** *Derive the correction for dropped negative cases.* Keep each negative case with the probability $s$. By Bayes' theorem the odds in the reduced data are $\frac q{1-q}=\frac{p}{(1-p)\,s}$. Hence $\frac p{1-p}=\frac{s\,q}{1-q}$, and $p=\frac{sq}{sq+1-q}$. For a logistic model only the constant changes, by $\ln s$. All the other coefficients stay the same.

**P3.** *A rule has a confidence of 80 % and a lift of 0.9. Is it interesting?* It says that $B$ is *rarer* among the buyers of $A$ than among all: $P(B)=0.8/0.9=0.89$. As a recommendation it's useless. As a hint that $A$ replaces $B$ it may be of interest.

---

## 54.9 Quiz

**Q1 (single).** People with high blood pressure skip the measurement of the blood pressure. The values are

- (A) MCAR (B) MAR (C) MNAR (D) not missing

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The reason depends on the missing value itself.
</details>

**Q2 (multiple).** Which steps belong inside cross-validation?

- (A) Calculating the average for filling gaps (B) Choosing the 20 best variables (C) Taking the logarithm of a column (D) Target encoding

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** They learn something from the data. The logarithm of a value depends only on this value.
</details>

**Q3 (single).** A missed case costs 50 times as much as a false alarm. With calibrated probabilities, raise the alarm from

- (A) $p>0.5$ (B) $p>0.02$ (C) $p>0.98$ (D) $p>0.2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $1/(1+50)\approx0.0196$.
</details>

**Q4 (single).** Why does an isolation forest use only about 256 cases per tree?

- (A) To save memory only (B) With fewer cases, anomalies stand out better and don't hide each other (C) Because deeper trees are impossible (D) So that the trees are identical

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** In a large sample a group of anomalies looks like a small cluster of its own ("masking"). It saves time as well.
</details>

**Q5 (multiple).** $\{a,b,c\}$ is frequent. Then for certain also frequent is

- (A) $\{a\}$ (B) $\{a,c\}$ (C) $\{a,b,c,d\}$ (D) $\{b,c\}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Every basket that contains the set also contains its subsets. For larger sets nothing follows.
</details>

**Q6 (single).** Target encoding with smoothing uses $k=20$. A level with 5 cases and an average of 0.9, overall average 0.3, gets the code

- (A) 0.90 (B) 0.42 (C) 0.60 (D) 0.30

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $(5\cdot0.9+20\cdot0.3)/25=10.5/25=0.42$.
</details>

---

## 54.10 Projects

!!! example "Project 54.1 — A table that fights back"
    Take a competition data set with mixed columns and many gaps. Build the pipeline step by step, and after each step note the change in the cross-validated loss with its standard error. Which steps helped more than the noise? Write a page about the three finds in the data that mattered most.

!!! example "Project 54.2 — How bad are the gaps?"
    Start with a complete table. Remove values in all three ways (MCAR, MAR, MNAR) and compare five treatments, for prediction and for the estimate of a coefficient. Show a case in which the best method for the one is a poor one for the other.

---

## 54.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Foundation models for tables** | In-context learning on synthetic tables, honest comparison with boosted trees | ICML, TMLR |
| **Data-centric benchmarks** | Fixed model, changing data treatment; automatic detection of wrong labels | NeurIPS Datasets and Benchmarks, DMLR |
| **Missing values under a changing collection process** | Causal graphs of the missingness, robust predictors | AISTATS, JASA |

---

## 54.12 Summary

* Ask why a value is missing. An indicator column is cheap and often good; multiple imputation is for inference.
* Target encoding needs smoothing and separate folds.
* Rare classes need probabilities and a threshold that follows from the costs.
* Isolation forests find what is easy to separate. Judge detectors with the base rate in mind.
* Association rules: look at the lift, prune with Apriori, and correct for many tests.
