# Chapter 7 — The learning problem

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Formalise supervised learning as risk minimisation and distinguish true, empirical and test risk.
    2. Prove the bias–variance decomposition and use it to reason about model complexity.
    3. Design train/validation/test splits and cross-validation that avoid leakage.
    4. Choose and compute evaluation metrics (accuracy, precision/recall, ROC-AUC, PR-AUC, calibration, regression metrics).
    5. Run ML experiments that a reviewer will trust.

**Prerequisites:** Chapters 4–5.

---

## 7.1 Supervised learning as risk minimisation

Data $(\mathbf{x},y)\sim\mathcal{P}$ (unknown). A **hypothesis** $h:\mathcal{X}\to\mathcal{Y}$ from a class $\mathcal{H}$, and a **loss** $\ell(h(\mathbf{x}),y)$.

* **True risk:** $R(h)=\mathbb{E}_{\mathcal{P}}[\ell(h(\mathbf{x}),y)]$ — what we care about.
* **Empirical risk:** $\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(h(\mathbf{x}_i),y_i)$ — what we can compute.
* **Empirical risk minimisation (ERM):** $\hat h=\arg\min_{h\in\mathcal{H}}\hat R_n(h)$.

**Bayes-optimal predictor.** For squared loss, $h^*(\mathbf{x})=\mathbb{E}[y\mid\mathbf{x}]$. *Proof:* for any $h$, $\mathbb{E}[(y-h)^2\mid\mathbf{x}]=\mathbb{E}[(y-\mathbb{E}[y|\mathbf{x}])^2|\mathbf{x}]+(\mathbb{E}[y|\mathbf{x}]-h(\mathbf{x}))^2$ (add and subtract the conditional mean; the cross term has zero conditional expectation). The first term does not depend on $h$; the second is minimised at $h=\mathbb{E}[y|\mathbf{x}]$. For 0–1 loss, $h^*(\mathbf{x})=\arg\max_yp(y\mid\mathbf{x})$. The **Bayes risk** $R(h^*)$ is irreducible.

**Error decomposition.** With $h_{\mathcal{H}}=\arg\min_{\mathcal{H}}R$:
$$
R(\hat h)-R(h^*)=\underbrace{R(\hat h)-R(h_{\mathcal{H}})}_{\text{estimation}}+\underbrace{R(h_{\mathcal{H}})-R(h^*)}_{\text{approximation}} .
$$
Bigger $\mathcal{H}$ shrinks approximation error but (classically) grows estimation error. Add the **optimisation error** when we do not find $\hat h$ exactly.

---

## 7.2 The bias–variance decomposition

Setting: $y=f(\mathbf{x})+\varepsilon$, $\mathbb{E}\varepsilon=0$, $\mathrm{Var}\,\varepsilon=\sigma^2$. Training set $\mathcal{D}$ random; predictor $\hat h_{\mathcal{D}}$. Fix a test point $\mathbf{x}$ and let $\bar h(\mathbf{x})=\mathbb{E}_{\mathcal{D}}[\hat h_{\mathcal{D}}(\mathbf{x})]$.

### Theorem. $\mathbb{E}_{\mathcal{D},\varepsilon}\big[(y-\hat h_{\mathcal{D}}(\mathbf{x}))^2\big]=\sigma^2+\big(f(\mathbf{x})-\bar h(\mathbf{x})\big)^2+\mathbb{E}_{\mathcal{D}}\big[(\hat h_{\mathcal{D}}(\mathbf{x})-\bar h(\mathbf{x}))^2\big].$

*Proof (line by line).*
1. Write $y-\hat h=(y-f)+(f-\bar h)+(\bar h-\hat h)$, abbreviating evaluation at $\mathbf{x}$.
2. Square: $(y-\hat h)^2=(y-f)^2+(f-\bar h)^2+(\bar h-\hat h)^2+2(y-f)(f-\bar h)+2(y-f)(\bar h-\hat h)+2(f-\bar h)(\bar h-\hat h)$.
3. $y-f=\varepsilon$ is the *test* noise, independent of $\mathcal{D}$ and zero-mean: so $\mathbb{E}[2\varepsilon(f-\bar h)]=0$ and $\mathbb{E}[2\varepsilon(\bar h-\hat h)]=2\mathbb{E}[\varepsilon]\mathbb{E}[\bar h-\hat h]=0$.
4. $f-\bar h$ is a constant (no randomness), and $\mathbb{E}_{\mathcal{D}}[\bar h-\hat h]=0$ by definition of $\bar h$: so the last cross term vanishes.
5. The remaining terms are noise $\sigma^2$, squared bias, and variance. $\square$

**Reading it.** Simple models: high bias, low variance. Flexible models: low bias, high variance. Regularisation, bagging (Chapter 11) and more data reduce variance. Classical theory predicts a U-shaped test error versus complexity; over-parameterised models show **double descent** (test error peaks near the interpolation threshold then falls again), studied in Chapter 28.

---

## 7.3 Model selection and validation

**Three-way split.** Train (fit parameters) / validation (choose hyperparameters, early stopping) / test (one final estimate). Every decision informed by the test set biases it.

**k-fold cross-validation.** Split into $k$ folds; train on $k-1$, evaluate on the held-out fold; average. Use for small data. **Nested CV** (inner loop for tuning, outer loop for estimation) gives an unbiased estimate of the *tuning procedure's* performance.

**Leakage** — information from the evaluation data reaching training — is the most common cause of irreproducible results:

| Leak | Example | Fix |
|---|---|---|
| Preprocessing on all data | fitting a scaler/PCA before splitting | fit transforms inside each training fold (pipelines) |
| Duplicate / near-duplicate samples | same molecule in train and test; augmented copies | deduplicate; group-aware splits |
| Temporal leakage | random split of a time series | train on past, test on future |
| Group leakage | same patient, same material composition, same protein family in both sets | `GroupKFold`, scaffold splits (Chapter 39), structure-based splits (Chapter 36) |
| Target leakage | a feature computed using the label | audit feature provenance |

In scientific ML, **random splits usually overestimate generalisation**. A materials model tested on random splits of a database mostly interpolates between near-identical compounds; "leave-one-cluster-out" or out-of-distribution splits are what a reviewer at a top journal will ask for.

---

## 7.4 Classification metrics

Confusion matrix entries TP, FP, TN, FN.

* Accuracy $=\frac{TP+TN}{N}$ — misleading under class imbalance (99% accuracy by always predicting "benign" at 1% prevalence).
* Precision $=\frac{TP}{TP+FP}$; recall (sensitivity, TPR) $=\frac{TP}{TP+FN}$; FPR $=\frac{FP}{FP+TN}$.
* $F_1=\frac{2PR}{P+R}$, the harmonic mean.
* **ROC curve**: TPR vs FPR as the threshold varies. **AUC** $=P(s(\mathbf{x}^+)>s(\mathbf{x}^-))$: the probability a random positive outranks a random negative.
* **PR curve** and average precision: preferred with rare positives, since FPR stays small even with many false positives.

*Proof that AUC equals the ranking probability.* Sort negatives by score. Moving the threshold down past a negative increases FPR by $1/N_-$; the TPR at that moment is the fraction of positives scored above that negative. The area is $\sum_{\text{neg }j}\frac{1}{N_-}\cdot\frac{\#\{\text{pos } i:s_i>s_j\}}{N_+}$, which is exactly the fraction of (positive, negative) pairs ranked correctly. $\square$

**Calibration.** A classifier is calibrated if among examples given confidence $p$, a fraction $p$ are positive. Measure with reliability diagrams and expected calibration error (ECE); fix with temperature scaling (Chapter 30). Proper scoring rules (log loss, Brier score) reward both discrimination and calibration.

**Regression metrics.** MSE/RMSE (penalise large errors), MAE (robust; minimised by the median), $R^2=1-\mathrm{SSE}/\mathrm{SST}$, and for science, parity plots with error bars and per-regime errors.

---

## 7.5 Code lab: bias–variance by simulation, honest CV, and leakage

```python
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score
from sklearn.feature_selection import SelectKBest, f_classif

rng = np.random.default_rng(0)
f = lambda x: np.sin(2 * np.pi * x)
sigma, n, x0 = 0.3, 25, 0.35

# Bias-variance of polynomial regression at a test point, over 500 training sets
for deg in (1, 3, 9, 15):
    preds = []
    for _ in range(500):
        x = rng.random(n); y = f(x) + sigma * rng.normal(size=n)
        m = make_pipeline(PolynomialFeatures(deg), LinearRegression()).fit(x[:, None], y)
        preds.append(m.predict([[x0]])[0])
    preds = np.array(preds)
    print(f"deg {deg:2d}: bias^2 {(f(x0) - preds.mean())**2:8.4f}  variance {preds.var():10.4f}")

# Leakage: feature selection on ALL data before CV produces fake accuracy on pure noise
X = rng.normal(size=(100, 5000)); y = rng.integers(0, 2, 100)
sel = SelectKBest(f_classif, k=20).fit(X, y)                # LEAK: uses all labels
leaky = cross_val_score(LogisticRegression(max_iter=1000), sel.transform(X), y, cv=5).mean()
honest = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)),
                         X, y, cv=5).mean()
print(f"labels are random: leaky CV accuracy {leaky:.2f}, honest CV accuracy {honest:.2f}")
```

The leaky pipeline reports high accuracy on random labels: it selected features that happen to correlate with *all* labels, including the test folds. This exact mistake has invalidated published genomics and materials papers.

---

## 7.6 Worked problems

**Problem 1.** At 0.5% prevalence, a classifier has TPR 0.9 and FPR 0.02. Compute precision.
*Solution.* Per 100,000 cases: 500 positives → 450 TP; 99,500 negatives → 1,990 FP. Precision $=450/2440=0.184$. Report PR metrics, not just ROC, for such problems.

**Problem 2.** Show that MAE is minimised by the median.
*Solution.* $\frac{d}{dc}\mathbb{E}|y-c|=P(y<c)-P(y>c)$ (derivative of $|y-c|$ in $c$ is $-1$ if $y>c$, $+1$ if $y<c$). Setting to zero: $P(y<c)=P(y>c)$, the median.

**Problem 3.** Your model achieves 0.92 AUC with random splits but 0.71 with splits by chemical family. What do you report?
*Solution.* Both, clearly labelled. The random-split number measures interpolation within families; the group split measures what users need (prediction for new families). The gap itself is a finding worth discussing.

---

## 7.7 Quiz

**Q1 (single).** The Bayes-optimal predictor under squared loss is

- (A) the conditional median (B) the conditional mean (C) the conditional mode (D) the unconditional mean

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Proof in Section 7.1: the expected squared loss splits into a term independent of $h$ plus $(\mathbb{E}[y|\mathbf{x}]-h(\mathbf{x}))^2$. The median is optimal for absolute loss, the mode for 0–1 loss.
</details>

**Q2 (single).** In the bias–variance decomposition, which term does bagging primarily reduce?

- (A) noise (B) bias (C) variance (D) all equally

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Averaging $B$ predictors with variance $v$ and pairwise correlation $\rho$ gives variance $\rho v+\frac{1-\rho}{B}v$ (Chapter 11); the mean, hence the bias, is unchanged. Noise is a property of the data.
</details>

**Q3 (single).** You standardise features using the mean and std of the full data set, then run 5-fold CV. This is

- (A) correct (B) leakage that is usually small but should be avoided (C) required for CV (D) only a problem for tree models

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Test-fold statistics influence the training transform. For simple scaling the effect is typically small, but the principle is the same as the severe feature-selection leak in the lab; put all fitted preprocessing inside a pipeline. Tree models are scale-invariant, so (D) is reversed.
</details>

**Q4 (single).** AUC = 0.5 means

- (A) the classifier is always wrong (B) ranking is no better than random (C) half of predictions are correct at every threshold (D) the classifier is perfectly calibrated

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** AUC is $P(s^+>s^-)$; 0.5 means a random positive outranks a random negative half the time. An always-wrong ranking gives AUC 0 (and flipping it gives 1). AUC says nothing about calibration.
</details>

**Q5 (single).** For forecasting next month's demand from 5 years of monthly data, the right validation scheme is

- (A) shuffled 10-fold CV (B) leave-one-out CV (C) rolling-origin (forward-chaining) validation (D) bootstrap

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Train on months $1..t$, test on $t+1$ (or $t+h$), roll $t$ forward. Shuffled schemes let the model see the future (temporal leakage) and break autocorrelation structure.
</details>

**Q6 (multiple).** Which are data leakage?

- (A) Oversampling the minority class before splitting into train and test.
- (B) Choosing the number of epochs by test-set accuracy.
- (C) Fitting PCA on the training fold only and applying it to the validation fold.
- (D) The same patient's scans appearing in both train and test sets.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** (A) duplicates minority examples across the split. (B) uses test data for selection. (D) group leakage: the model can recognise the patient rather than the disease. (C) is the correct procedure.
</details>

**Q7 (multiple).** With 1% positives, which metrics remain informative about performance on the positive class?

- (A) accuracy (B) precision (C) recall (D) PR-AUC

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.** Accuracy is dominated by the 99% negatives: predicting all-negative scores 0.99. Precision, recall and PR-AUC are defined in terms of the positives. ROC-AUC is still valid as a ranking measure but can look optimistic because FPR has a huge denominator.
</details>

**Q8 (multiple).** In the decomposition $\mathbb{E}(y-\hat h)^2=\sigma^2+\text{bias}^2+\text{variance}$, which assumptions were used?

- (A) Test noise has zero mean.
- (B) Test noise is independent of the training set.
- (C) The model is linear.
- (D) The noise is Gaussian.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.** Step 3 of the proof uses only zero mean and independence. No linearity or Gaussianity is needed: the decomposition holds for any learning algorithm under squared loss.
</details>

---

## 7.8 Projects

!!! example "Project 7.1 — Leakage audit of a published data set"
    Pick a public scientific benchmark (materials property, molecular property, or a medical imaging set). Search for duplicates and near-duplicates (by composition/structure hash, molecular fingerprint similarity, or image hashing). Re-evaluate a standard model under random, group and out-of-distribution splits. Quantify how much reported performance is due to leakage. Such audits are published in venues like *Nature Machine Intelligence*, *Patterns* and the NeurIPS Datasets & Benchmarks track.

!!! example "Project 7.2 — Empirical double descent"
    Using random-features regression (fixed random ReLU features + least-squares readout), plot test error versus number of features through the interpolation threshold ($p=n$). Add ridge regularisation and show the peak disappears. Explain the peak through the smallest singular value of the feature matrix (Chapter 2).

---

## 7.9 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Evaluating out-of-distribution generalisation in science** — what split reflects real discovery? | Define splits by time of discovery, chemistry or structure; build benchmarks where models are evaluated prospectively (predict, then verify) | Nature Mach. Intell., npj Comput. Mater., NeurIPS D&B |
| **Benchmark saturation and contamination** | Create dynamic benchmarks, measure contamination with membership-inference tools (Chapter 46) | ICLR, ACL, NeurIPS |
| **Small-data regimes** typical of experiments (tens to hundreds of samples) | Combine strong physics priors, transfer learning and honest nested CV; quantify uncertainty of the *evaluation* itself | J. Chem. Inf. Model., Digital Discovery |

---

## 7.10 Summary

* Learn to minimise true risk; you can only minimise empirical risk; the test set estimates true risk once.
* Expected squared error = noise + bias² + variance.
* Most impressive-looking results that fail to replicate had leakage; split by group/time where appropriate.
* Choose metrics that match the decision: PR for rare positives, calibration for probabilities.
