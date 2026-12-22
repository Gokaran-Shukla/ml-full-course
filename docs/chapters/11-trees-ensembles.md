# Chapter 11 — Decision trees, ensembles and boosting

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Grow and prune decision trees using impurity criteria, and explain their bias and variance.
    2. Prove the variance-reduction formula for averaging correlated predictors and explain random forests.
    3. Derive AdaBoost as stage-wise exponential-loss minimisation and gradient boosting as functional gradient descent.
    4. Derive the second-order split gain used by XGBoost/LightGBM.
    5. Know when gradient-boosted trees beat deep learning (tabular data) and how to interpret them.

**Prerequisites:** Chapters 4, 6, 7.

---

## 11.1 Decision trees

A tree partitions input space into axis-aligned boxes $R_m$ and predicts a constant $c_m$ in each. **Greedy growth (CART):** at each node choose feature $j$ and threshold $s$ to minimise the weighted impurity of the two children.

* Regression: impurity = sum of squared errors; the best constant in a region is the mean.
* Classification: **Gini** $G=\sum_kp_k(1-p_k)$ or **entropy** $H=-\sum_kp_k\log p_k$, with $p_k$ the class proportions.

**Why not misclassification error as the split criterion?** It is not strictly concave in $\mathbf{p}$, so many useful splits show zero decrease. Example: parent (400, 400); split A → (300,100)+(100,300); split B → (200,400)+(200,0). Both have misclassification 200/800 = 0.25, but split B produces a pure node. Gini: A gives $2\cdot\frac{400}{800}\cdot2\cdot\frac34\cdot\frac14=0.375$; B gives $\frac{600}{800}\cdot2\cdot\frac13\cdot\frac23+\frac{200}{800}\cdot0=0.333$. Gini prefers B, as we want.

**Properties.** Trees handle mixed feature types, need no scaling, capture interactions, and are interpretable when shallow. Deep trees have low bias and **very high variance** (a small change in data changes the top split and hence the whole tree). Control with depth limits, minimum leaf size, or cost-complexity pruning (minimise $\sum_m\text{SSE}_m+\alpha|T|$).

---

## 11.2 Bagging and random forests

**Bootstrap aggregating:** train $B$ trees on bootstrap resamples and average.

### Variance of an average of correlated predictors

Let $f_1,\dots,f_B$ each have variance $\sigma^2$ and pairwise correlation $\rho$. Then
$$
\mathrm{Var}\Big(\frac1B\sum_bf_b\Big)=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2 .
$$
*Proof.* $\mathrm{Var}(\sum f_b)=\sum_b\mathrm{Var}f_b+\sum_{b\ne b'}\mathrm{Cov}(f_b,f_{b'})=B\sigma^2+B(B-1)\rho\sigma^2$. Divide by $B^2$: $\frac{\sigma^2}{B}+\frac{B-1}{B}\rho\sigma^2=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$. $\square$

As $B\to\infty$ the variance floor is $\rho\sigma^2$: **to reduce variance further you must decorrelate the trees**. Random forests do this by considering only a random subset of $m\approx\sqrt d$ (classification) or $d/3$ (regression) features at each split.

**Out-of-bag (OOB) error.** Each bootstrap sample omits a fraction $(1-1/n)^n\to e^{-1}\approx0.368$ of points. Predicting each point with the trees that did not see it gives a free validation estimate.

**Feature importance.** Impurity-based importance is biased towards high-cardinality features; **permutation importance** (drop in OOB/validation score when a feature is shuffled) is more reliable, and SHAP values (Chapter 31) give per-prediction attributions.

---

## 11.3 Boosting

Boosting builds an additive model $F_M(\mathbf{x})=\sum_{m=1}^M\nu h_m(\mathbf{x})$ of weak learners, each correcting the previous ones. It mainly reduces **bias**.

### AdaBoost as exponential-loss minimisation

Labels $y\in\{\pm1\}$, loss $L=\sum_ie^{-y_iF(\mathbf{x}_i)}$. Suppose $F_{m-1}$ is fixed and we add $\alpha h$ with $h(\mathbf{x})\in\{\pm1\}$.
1. $L=\sum_iw_ie^{-\alpha y_ih(\mathbf{x}_i)}$ with weights $w_i=e^{-y_iF_{m-1}(\mathbf{x}_i)}$ (current difficulty of each point).
2. Split by correctness: $L=e^{-\alpha}\sum_{\text{correct}}w_i+e^{\alpha}\sum_{\text{wrong}}w_i$.
3. For fixed $\alpha>0$ this is minimised by the $h$ with smallest weighted error $\epsilon=\sum_{\text{wrong}}w_i/\sum w_i$.
4. Normalising, $L\propto(1-\epsilon)e^{-\alpha}+\epsilon e^{\alpha}$. Set the derivative in $\alpha$ to zero: $-(1-\epsilon)e^{-\alpha}+\epsilon e^\alpha=0\Rightarrow e^{2\alpha}=\frac{1-\epsilon}{\epsilon}\Rightarrow\alpha=\tfrac12\log\frac{1-\epsilon}{\epsilon}$.
5. Weight update: $w_i\leftarrow w_ie^{-\alpha y_ih(\mathbf{x}_i)}$ — misclassified points gain weight by $e^\alpha$.

These are exactly AdaBoost's rules, derived rather than postulated. **Training error bound:** after $M$ rounds with $\epsilon_m=\tfrac12-\gamma_m$, the training error is at most $\prod_m2\sqrt{\epsilon_m(1-\epsilon_m)}\le e^{-2\sum\gamma_m^2}$ (the exponential loss upper-bounds the 0–1 loss, and each round multiplies the normalised loss by $2\sqrt{\epsilon(1-\epsilon)}=\sqrt{1-4\gamma^2}\le e^{-2\gamma^2}$).

### Gradient boosting

For any differentiable loss, view boosting as **gradient descent in function space**:
1. Compute pseudo-residuals $r_i=-\frac{\partial\ell(y_i,F)}{\partial F}\big|_{F=F_{m-1}(\mathbf{x}_i)}$.
2. Fit a regression tree $h_m$ to $\{(\mathbf{x}_i,r_i)\}$.
3. Update $F_m=F_{m-1}+\nu h_m$ with a small learning rate $\nu$ (shrinkage, e.g. 0.05).

For squared loss $r_i=y_i-F(\mathbf{x}_i)$: fit the residuals. For log-loss $r_i=y_i-\sigma(F(\mathbf{x}_i))$.

### The XGBoost second-order objective

At round $m$, expand the loss to second order around $F_{m-1}$, with $g_i=\partial_F\ell$, $h_i=\partial_F^2\ell$:
$$
\sum_i\ell(y_i,F_{m-1}+f(\mathbf{x}_i))\approx\sum_i\big[g_if(\mathbf{x}_i)+\tfrac12h_if(\mathbf{x}_i)^2\big]+\text{const}.
$$
A tree assigns value $w_j$ to all points in leaf $j$ (index set $I_j$). With regularisation $\gamma T+\frac\lambda2\sum_jw_j^2$:
1. Objective per leaf: $G_jw_j+\tfrac12(H_j+\lambda)w_j^2$, with $G_j=\sum_{i\in I_j}g_i$, $H_j=\sum_{i\in I_j}h_i$.
2. Minimise in $w_j$: $w_j^*=-\frac{G_j}{H_j+\lambda}$ (a Newton step per leaf).
3. Plug back: optimal leaf objective $-\frac12\frac{G_j^2}{H_j+\lambda}$.
4. **Split gain** for splitting a leaf into L and R:
$$
\text{Gain}=\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma .
$$
Split only if the gain is positive. Histogram binning of features (LightGBM) makes finding the best split $O(\#\text{bins})$ per feature.

---

## 11.4 Why trees still win on tabular data

On medium-size tabular data (thousands to millions of rows, heterogeneous features), tuned gradient-boosted trees usually match or beat deep networks. Reasons identified by benchmark studies: tabular targets are often irregular functions of individual features (trees handle non-smoothness well); many features are uninformative (trees ignore them; MLPs are rotation-invariant and get confused); and trees are robust to feature scaling and missing values. Deep tabular models (TabTransformer, FT-Transformer, and pretrained "tabular foundation models" that do in-context learning) are closing the gap — an active research area.

---

## 11.5 Code lab: boosting from scratch vs libraries

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.datasets import make_friedman1

rng = np.random.default_rng(0)
X, y = make_friedman1(n_samples=2000, noise=1.0, random_state=0)
Xtr, ytr, Xte, yte = X[:1500], y[:1500], X[1500:], y[1500:]
mse = lambda a, b: np.mean((a - b)**2)

# Gradient boosting for squared loss, from scratch
F0 = ytr.mean(); F = np.full(len(ytr), F0); Fte = np.full(len(yte), F0)
nu, trees = 0.1, []
for m in range(300):
    r = ytr - F                                         # pseudo-residuals
    t = DecisionTreeRegressor(max_depth=3, random_state=m).fit(Xtr, r)
    F += nu * t.predict(Xtr); Fte += nu * t.predict(Xte)
    if m in (0, 9, 99, 299):
        print(f"round {m+1:3d}: train MSE {mse(F, ytr):.3f}  test MSE {mse(Fte, yte):.3f}")

single = DecisionTreeRegressor(random_state=0).fit(Xtr, ytr)
rf = RandomForestRegressor(300, random_state=0, oob_score=True).fit(Xtr, ytr)
gb = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.1, random_state=0).fit(Xtr, ytr)
print(f"single deep tree test MSE {mse(single.predict(Xte), yte):.3f}")
print(f"random forest     test MSE {mse(rf.predict(Xte), yte):.3f}  (OOB R^2 {rf.oob_score_:.3f})")
print(f"sklearn GB        test MSE {mse(gb.predict(Xte), yte):.3f}")

# Variance floor of averaging correlated predictors
sigma2, rho = 1.0, 0.3
for B in (1, 10, 100, 1000):
    print(B, rho * sigma2 + (1 - rho) / B * sigma2)
```

---

## 11.6 Worked problems

**Problem 1.** For logistic loss $\ell=\log(1+e^{-yF})$ with $y\in\{\pm1\}$, compute $g$ and $h$ for XGBoost.
*Solution.* With $p=\sigma(F)$ and $y'=(y+1)/2\in\{0,1\}$, the loss is binary cross-entropy in $F$, so $g=p-y'$ and $h=p(1-p)$ (Chapter 9).

**Problem 2.** A random forest's trees have variance 4 and correlation 0.25. What is the variance with 100 trees, and the floor?
*Solution.* $0.25\cdot4+\frac{0.75}{100}\cdot4=1+0.03=1.03$. Floor $=1$.

**Problem 3.** Why does gradient boosting need shrinkage $\nu<1$?
*Solution.* Each tree is fitted greedily to noisy residuals; small steps behave like a small learning rate in gradient descent: they average many trees, reduce variance, and allow early stopping to control complexity. Empirically $\nu\in[0.01,0.1]$ with more trees generalises better.

---

## 11.7 Quiz

**Q1 (single).** The fraction of points not included in a bootstrap sample of size $n$ tends to

- (A) 0.5 (B) $1/e\approx0.368$ (C) $1-1/e\approx0.632$ (D) 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A given point is missed in each draw with probability $1-1/n$; in $n$ independent draws, $(1-1/n)^n\to e^{-1}$. So 63.2% of distinct points appear (C is the included fraction).
</details>

**Q2 (single).** In AdaBoost, a weak learner with weighted error $\epsilon=0.2$ receives weight

- (A) $\tfrac12\log4\approx0.693$ (B) $\log4$ (C) 0.8 (D) $\tfrac12\log0.25$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $\alpha=\tfrac12\log\frac{1-\epsilon}{\epsilon}=\tfrac12\log\frac{0.8}{0.2}=\tfrac12\log4=\log2\approx0.693$. (D) is negative; a learner better than chance gets positive weight.
</details>

**Q3 (single).** Random forests decorrelate trees mainly by

- (A) using shallow trees (B) random feature subsets at each split (C) shrinkage (D) reweighting misclassified points

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Bootstrap alone leaves trees highly correlated because strong features dominate the top splits in every tree; restricting candidate features breaks this. (C) and (D) are boosting ideas; RF trees are typically deep.
</details>

**Q4 (single).** The optimal leaf value in XGBoost with gradient sum $G$, Hessian sum $H$ and L2 parameter $\lambda$ is

- (A) $-G/H$ (B) $-G/(H+\lambda)$ (C) $G/(H+\lambda)$ (D) $-G^2/(H+\lambda)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Minimise $Gw+\tfrac12(H+\lambda)w^2$: derivative $G+(H+\lambda)w=0$. (D) is (twice) the resulting objective value, not the weight.
</details>

**Q5 (single).** For gradient boosting with squared loss, the pseudo-residuals are

- (A) $y_i-F(\mathbf{x}_i)$ (B) $\mathrm{sign}(y_i-F(\mathbf{x}_i))$ (C) $(y_i-F(\mathbf{x}_i))^2$ (D) $F(\mathbf{x}_i)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $-\partial_F\tfrac12(y-F)^2=y-F$. (B) arises for absolute loss.
</details>

**Q6 (multiple).** Which are advantages of tree ensembles on tabular data?

- (A) Invariance to monotone transformations of individual features.
- (B) Native handling of irrelevant features via split selection.
- (C) Smooth extrapolation outside the training range.
- (D) Ability to model feature interactions.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Splits depend only on feature order (A). Uninformative features are rarely chosen (B). Interactions arise along root-to-leaf paths (D). (C) is false: trees predict constants outside the training range — a serious limitation for scientific extrapolation (e.g. predicting properties of materials more extreme than any seen).
</details>

**Q7 (multiple).** Which statements about bagging and boosting are correct?

- (A) Bagging mainly reduces variance.
- (B) Boosting mainly reduces bias.
- (C) Boosting rounds can be trained in parallel like bagging.
- (D) Boosting can overfit if run for too many rounds without regularisation.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** (C) false: each boosting round depends on the previous residuals, so rounds are sequential (only split finding within a tree is parallelised).
</details>

**Q8 (multiple).** Impurity-based feature importance in random forests

- (A) is biased towards features with many possible split points
- (B) is computed from training data, so it can reward overfit features
- (C) is identical to permutation importance
- (D) can be complemented by SHAP values for per-example explanations

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** High-cardinality features (IDs, continuous noise) offer more thresholds and more chances for spurious impurity decrease; computed on training data, these appear important. Permutation importance on held-out data measures predictive value directly, so (C) is false.
</details>

---

## 11.8 Projects

!!! example "Project 11.1 — XGBoost-lite"
    Implement a histogram-based gradient-boosting library using the second-order gain of Section 11.3: binning, split search, leaf weights, $\lambda$ and $\gamma$ regularisation, column subsampling and early stopping. Match LightGBM's accuracy within 1% on two tabular data sets and profile speed.

!!! example "Project 11.2 — Trees vs deep nets on scientific tabular data"
    On a materials or chemistry tabular data set (composition descriptors), compare tuned gradient boosting, random forests, an MLP and a tabular foundation model, using in-distribution and out-of-distribution splits. Analyse where each fails (extrapolation, small data).

---

## 11.9 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Tabular foundation models** that do in-context learning across data sets | Pretrain transformers on synthetic data from structural causal models; study what priors make them beat boosting | NeurIPS, ICLR, Nature |
| **Extrapolation with tree models** in science | Hybrid models: trees on residuals of a physics-based baseline; linear-leaf trees; evaluate on OOD splits | npj Comput. Mater., JCIM |
| **Theory of boosting with modern losses and interpolation** | Margin-based bounds; connections to implicit regularisation of GD | COLT, JMLR |

---

## 11.10 Summary

* Trees: greedy impurity-based partitions; low bias, high variance.
* Averaging correlated predictors leaves a floor $\rho\sigma^2$; random forests lower $\rho$.
* AdaBoost = exponential-loss stagewise fitting; gradient boosting = functional gradient descent; XGBoost = per-leaf Newton steps.
* Boosted trees remain the default for tabular data, but cannot extrapolate.
