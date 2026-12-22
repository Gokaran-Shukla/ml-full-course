# Chapter 8 — Linear regression and regularisation

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Derive ordinary least squares three ways (calculus, geometry, maximum likelihood) and prove the Gauss–Markov theorem.
    2. Derive ridge regression, its SVD form, and its shrinkage and Bayesian interpretations.
    3. Explain why the lasso produces sparse solutions and solve it by coordinate descent.
    4. Compute the Bayesian posterior and predictive distribution for linear regression.
    5. Use basis functions and regularisation paths to model non-linear data.

**Prerequisites:** Chapters 2–7.

---

## 8.1 Ordinary least squares

Model $y_i=\mathbf{w}^\top\mathbf{x}_i+\varepsilon_i$. Stack into $\mathbf{y}=\mathbf{X}\mathbf{w}+\boldsymbol\varepsilon$ with $\mathbf{X}\in\mathbb{R}^{n\times d}$ (include a column of ones for the intercept).

**Derivation 1 (calculus).** $L(\mathbf{w})=\|\mathbf{y}-\mathbf{X}\mathbf{w}\|^2$, $\nabla L=-2\mathbf{X}^\top(\mathbf{y}-\mathbf{X}\mathbf{w})$ (Chapter 2 table). Setting to zero gives $\mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}}=\mathbf{X}^\top\mathbf{y}$, so $\hat{\mathbf{w}}=(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$ when $\mathbf{X}$ has full column rank. $L$ is convex (Hessian $2\mathbf{X}^\top\mathbf{X}\succeq0$), so this is the global minimum.

**Derivation 2 (geometry).** $\mathbf{X}\hat{\mathbf{w}}$ is the orthogonal projection of $\mathbf{y}$ onto the column space of $\mathbf{X}$; residuals are orthogonal to every feature (Chapter 2, Section 2.3). Fitted values $\hat{\mathbf{y}}=\mathbf{H}\mathbf{y}$ with the "hat" matrix $\mathbf{H}=\mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$, $\mathrm{tr}\,\mathbf{H}=d$.

**Derivation 3 (maximum likelihood).** With $\varepsilon_i\sim\mathcal{N}(0,\sigma^2)$ i.i.d.: $\log p(\mathbf{y}\mid\mathbf{X},\mathbf{w})=-\frac{n}{2}\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\|\mathbf{y}-\mathbf{X}\mathbf{w}\|^2$. Maximising over $\mathbf{w}$ = minimising squared error. MLE for the noise: $\hat\sigma^2=\frac1n\|\mathbf{y}-\mathbf{X}\hat{\mathbf{w}}\|^2$ (biased; $\frac{1}{n-d}$ is unbiased, the regression analogue of Bessel's correction).

### Sampling distribution

If $\mathbf{y}=\mathbf{X}\mathbf{w}^*+\boldsymbol\varepsilon$ with $\mathbb{E}\boldsymbol\varepsilon=0$, $\mathrm{Cov}\,\boldsymbol\varepsilon=\sigma^2\mathbf{I}$:
1. $\hat{\mathbf{w}}=(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top(\mathbf{X}\mathbf{w}^*+\boldsymbol\varepsilon)=\mathbf{w}^*+(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\boldsymbol\varepsilon$.
2. Unbiased: $\mathbb{E}\hat{\mathbf{w}}=\mathbf{w}^*$.
3. $\mathrm{Cov}\,\hat{\mathbf{w}}=(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top(\sigma^2\mathbf{I})\mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}=\sigma^2(\mathbf{X}^\top\mathbf{X})^{-1}$.

Collinear features make $\mathbf{X}^\top\mathbf{X}$ nearly singular and blow up this variance.

### Theorem (Gauss–Markov). Under the assumptions above, OLS has the smallest variance among all linear unbiased estimators.

*Proof.*
1. Any linear estimator is $\tilde{\mathbf{w}}=\mathbf{C}\mathbf{y}$. Write $\mathbf{C}=(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top+\mathbf{D}$.
2. Unbiasedness for all $\mathbf{w}^*$: $\mathbb{E}\tilde{\mathbf{w}}=\mathbf{C}\mathbf{X}\mathbf{w}^*=\mathbf{w}^*+\mathbf{D}\mathbf{X}\mathbf{w}^*$, so we need $\mathbf{D}\mathbf{X}=0$.
3. $\mathrm{Cov}\,\tilde{\mathbf{w}}=\sigma^2\mathbf{C}\mathbf{C}^\top=\sigma^2[(\mathbf{X}^\top\mathbf{X})^{-1}+(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{D}^\top+\mathbf{D}\mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}+\mathbf{D}\mathbf{D}^\top]$.
4. The middle terms vanish because $\mathbf{D}\mathbf{X}=0$. So $\mathrm{Cov}\,\tilde{\mathbf{w}}=\mathrm{Cov}\,\hat{\mathbf{w}}+\sigma^2\mathbf{D}\mathbf{D}^\top\succeq\mathrm{Cov}\,\hat{\mathbf{w}}$. $\square$

"Best linear *unbiased*" leaves room for *biased* estimators with lower total error — which is exactly what regularisation exploits.

---

## 8.2 Ridge regression

$$
\hat{\mathbf{w}}_\lambda=\arg\min_{\mathbf{w}}\|\mathbf{y}-\mathbf{X}\mathbf{w}\|^2+\lambda\|\mathbf{w}\|^2=(\mathbf{X}^\top\mathbf{X}+\lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}.
$$
(Gradient $-2\mathbf{X}^\top(\mathbf{y}-\mathbf{X}\mathbf{w})+2\lambda\mathbf{w}=0$.) The matrix is always invertible for $\lambda>0$: its eigenvalues are $\sigma_i^2+\lambda>0$. Do not penalise the intercept; centre the data instead.

**SVD view.** With $\mathbf{X}=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$:
$$
\hat{\mathbf{w}}_\lambda=\sum_i\frac{\sigma_i}{\sigma_i^2+\lambda}(\mathbf{u}_i^\top\mathbf{y})\mathbf{v}_i,\qquad\hat{\mathbf{y}}=\sum_i\underbrace{\frac{\sigma_i^2}{\sigma_i^2+\lambda}}_{\text{shrinkage}}(\mathbf{u}_i^\top\mathbf{y})\mathbf{u}_i .
$$
*Derivation.* $\mathbf{X}^\top\mathbf{X}+\lambda\mathbf{I}=\mathbf{V}(\boldsymbol\Sigma^2+\lambda\mathbf{I})\mathbf{V}^\top$ and $\mathbf{X}^\top\mathbf{y}=\mathbf{V}\boldsymbol\Sigma\mathbf{U}^\top\mathbf{y}$; multiply. Directions with small singular values (low-variance, noisy directions) are shrunk most. OLS is $\lambda=0$, with factor $1/\sigma_i$ that explodes for small $\sigma_i$.

**Effective degrees of freedom:** $\mathrm{df}(\lambda)=\mathrm{tr}\,\mathbf{H}_\lambda=\sum_i\frac{\sigma_i^2}{\sigma_i^2+\lambda}$, decreasing from $d$ to 0.

**Bias–variance.** Ridge is biased ($\mathbb{E}\hat{\mathbf{w}}_\lambda=(\mathbf{X}^\top\mathbf{X}+\lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{X}\mathbf{w}^*\ne\mathbf{w}^*$) but has smaller variance. A classic theorem (Hoerl–Kennard) shows some $\lambda>0$ always has lower mean-squared estimation error than OLS.

---

## 8.3 Lasso and sparsity

$$
\hat{\mathbf{w}}=\arg\min_{\mathbf{w}}\tfrac12\|\mathbf{y}-\mathbf{X}\mathbf{w}\|^2+\lambda\|\mathbf{w}\|_1 .
$$

**Why exact zeros?** Geometric view: minimising the loss subject to $\|\mathbf{w}\|_1\le t$; the L1 ball is a diamond (cross-polytope) whose corners lie on the axes, so the elliptical loss contours usually touch it at a corner. Analytic view (orthonormal design $\mathbf{X}^\top\mathbf{X}=\mathbf{I}$):
1. The objective separates: $\sum_j\left[\tfrac12(w_j-z_j)^2+\lambda|w_j|\right]+\text{const}$ with $z_j=\mathbf{x}_j^\top\mathbf{y}$ (the OLS coefficient).
2. Each term is the soft-threshold problem of Chapter 6: $\hat w_j=\mathrm{sign}(z_j)\max(|z_j|-\lambda,0)$.
3. Coefficients with $|z_j|\le\lambda$ are *exactly* zero. Ridge, in contrast, gives $\hat w_j=z_j/(1+\lambda)$: shrunk, never zero.

**Coordinate descent** (general $\mathbf{X}$). Cycle over $j$; with the partial residual $\mathbf{r}_j=\mathbf{y}-\sum_{k\ne j}\mathbf{x}_kw_k$, the one-dimensional problem gives
$$
w_j\leftarrow\frac{S_\lambda(\mathbf{x}_j^\top\mathbf{r}_j)}{\|\mathbf{x}_j\|^2},\qquad S_\lambda(z)=\mathrm{sign}(z)\max(|z|-\lambda,0).
$$
This is how `glmnet` and scikit-learn solve the lasso along a path of $\lambda$ values (warm starts).

**Elastic net** $\lambda_1\|\mathbf{w}\|_1+\lambda_2\|\mathbf{w}\|^2$ keeps sparsity but handles correlated features (lasso arbitrarily picks one of a correlated group).

**Sparse regression in science.** SINDy discovers governing equations by lasso-type regression of time derivatives on a library of candidate terms; compressed sensing recovers signals from few measurements when the restricted isometry property holds. Both are recurring themes in Parts V–VI.

---

## 8.4 Bayesian linear regression

Prior $\mathbf{w}\sim\mathcal{N}(0,\alpha^{-1}\mathbf{I})$, likelihood $\mathbf{y}\mid\mathbf{w}\sim\mathcal{N}(\mathbf{X}\mathbf{w},\beta^{-1}\mathbf{I})$ ($\beta$ = noise precision).

**Posterior.**
1. $\log p(\mathbf{w}\mid\mathbf{y})=-\frac\beta2\|\mathbf{y}-\mathbf{X}\mathbf{w}\|^2-\frac\alpha2\|\mathbf{w}\|^2+c$.
2. Collect the quadratic and linear terms in $\mathbf{w}$: $-\tfrac12\mathbf{w}^\top(\beta\mathbf{X}^\top\mathbf{X}+\alpha\mathbf{I})\mathbf{w}+\beta\mathbf{w}^\top\mathbf{X}^\top\mathbf{y}+c'$.
3. Match with a Gaussian $-\frac12(\mathbf{w}-\mathbf{m})^\top\mathbf{S}^{-1}(\mathbf{w}-\mathbf{m})$: $\mathbf{S}^{-1}=\alpha\mathbf{I}+\beta\mathbf{X}^\top\mathbf{X}$ and $\mathbf{S}^{-1}\mathbf{m}=\beta\mathbf{X}^\top\mathbf{y}$.
4. So $\mathbf{w}\mid\mathbf{y}\sim\mathcal{N}(\mathbf{m},\mathbf{S})$ with $\mathbf{m}=\beta\mathbf{S}\mathbf{X}^\top\mathbf{y}$. The mean is the ridge solution with $\lambda=\alpha/\beta$.

**Predictive distribution** at $\mathbf{x}_*$: $y_*\mid\mathbf{y}\sim\mathcal{N}(\mathbf{m}^\top\mathbf{x}_*,\;\beta^{-1}+\mathbf{x}_*^\top\mathbf{S}\mathbf{x}_*)$. The first variance term is noise (aleatoric), the second parameter uncertainty (epistemic), which grows away from the data. *Derivation:* $y_*=\mathbf{w}^\top\mathbf{x}_*+\varepsilon$ is a sum of independent Gaussians; variances add.

**Evidence (marginal likelihood)** $p(\mathbf{y}\mid\alpha,\beta)=\mathcal{N}(\mathbf{y}\mid0,\beta^{-1}\mathbf{I}+\alpha^{-1}\mathbf{X}\mathbf{X}^\top)$ can be maximised to choose $\alpha,\beta$ without a validation set (type-II maximum likelihood) — the same idea as GP hyperparameter learning (Chapter 15).

---

## 8.5 Basis functions

Replace $\mathbf{x}$ with features $\boldsymbol\phi(\mathbf{x})$ (polynomials, Fourier, Gaussian bumps, splines, or physics-based descriptors). The model is still linear in $\mathbf{w}$, so everything above applies. Choosing $\boldsymbol\phi$ is "feature engineering"; kernels (Chapter 10) use infinitely many features implicitly; neural networks (Part III) *learn* $\boldsymbol\phi$.

---

## 8.6 Code lab

```python
import numpy as np
from sklearn.linear_model import Lasso
rng = np.random.default_rng(0)

n, d = 100, 30
X = rng.normal(size=(n, d))
X[:, 1] = X[:, 0] + 0.01 * rng.normal(size=n)          # near-collinear pair
w_true = np.zeros(d); w_true[[0, 5, 10]] = [3.0, -2.0, 1.5]
y = X @ w_true + 0.5 * rng.normal(size=n)

w_ols = np.linalg.lstsq(X, y, rcond=None)[0]
def ridge(X, y, lam):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt.T @ (s / (s**2 + lam) * (U.T @ y))
w_ridge = ridge(X, y, 5.0)

def lasso_cd(X, y, lam, iters=500):
    w = np.zeros(X.shape[1]); col2 = (X**2).sum(0); r = y.copy()
    for _ in range(iters):
        for j in range(X.shape[1]):
            r += X[:, j] * w[j]                       # remove j's contribution
            z = X[:, j] @ r
            w[j] = np.sign(z) * max(abs(z) - lam, 0) / col2[j]
            r -= X[:, j] * w[j]
    return w
w_lasso = lasso_cd(X, y, lam=20.0)
w_sk = Lasso(alpha=20.0 / n, fit_intercept=False, max_iter=10000).fit(X, y).coef_   # sklearn scales loss by 1/n

print("OLS   w0, w1:", np.round(w_ols[:2], 2), " (unstable: collinear)")
print("ridge w0, w1:", np.round(w_ridge[:2], 2))
print("lasso nonzeros:", np.flatnonzero(np.abs(w_lasso) > 1e-8))
print("max |ours - sklearn|:", np.abs(w_lasso - w_sk).max())

# Bayesian predictive variance grows away from data
alpha, beta = 1.0, 4.0
x1 = rng.uniform(-1, 1, 20); Phi = np.vander(x1, 4); t = np.sin(3 * x1) + rng.normal(0, 0.5, 20)
S = np.linalg.inv(alpha * np.eye(4) + beta * Phi.T @ Phi); m = beta * S @ Phi.T @ t
for xs in (0.0, 1.0, 2.0, 3.0):
    phi = np.vander([xs], 4)[0]
    print(f"x*={xs}: mean {phi @ m:+.2f}, std {np.sqrt(1 / beta + phi @ S @ phi):.2f}")
```

---

## 8.7 Worked problems

**Problem 1.** Show that ridge regression equals OLS on an augmented data set.
*Solution.* Append $\sqrt\lambda\mathbf{I}$ as $d$ extra rows of $\mathbf{X}$ and zeros to $\mathbf{y}$: $\|\mathbf{y}-\mathbf{X}\mathbf{w}\|^2+\|0-\sqrt\lambda\mathbf{w}\|^2$ is the ridge objective. Ridge = "pretend you observed each weight to be 0 with some noise".

**Problem 2.** With $d>n$, OLS has infinitely many solutions. Which does $\lambda\to0^+$ ridge select?
*Solution.* $\hat{\mathbf{w}}_\lambda=\sum_i\frac{\sigma_i}{\sigma_i^2+\lambda}(\mathbf{u}_i^\top\mathbf{y})\mathbf{v}_i\to\sum_{\sigma_i>0}\frac{1}{\sigma_i}(\mathbf{u}_i^\top\mathbf{y})\mathbf{v}_i=\mathbf{X}^+\mathbf{y}$, the minimum-norm interpolator.

**Problem 3.** Derive the lasso's critical $\lambda_{\max}$ above which all coefficients are zero.
*Solution.* $\mathbf{w}=0$ is optimal iff $0\in\partial$: $-\mathbf{X}^\top\mathbf{y}+\lambda\partial\|\mathbf{0}\|_1\ni0$, i.e. $|\mathbf{x}_j^\top\mathbf{y}|\le\lambda$ for all $j$. So $\lambda_{\max}=\|\mathbf{X}^\top\mathbf{y}\|_\infty$; regularisation paths start there.

---

## 8.8 Quiz

**Q1 (single).** The OLS residual vector is orthogonal to

- (A) $\mathbf{y}$ (B) every column of $\mathbf{X}$ (C) $\hat{\mathbf{w}}$ (D) nothing in general

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Normal equations: $\mathbf{X}^\top(\mathbf{y}-\mathbf{X}\hat{\mathbf{w}})=0$, i.e. each column dotted with the residual is zero. With an intercept column, residuals sum to zero.
</details>

**Q2 (single).** In ridge regression, the shrinkage factor applied to the component of $\mathbf{y}$ along $\mathbf{u}_i$ is

- (A) $\frac{\lambda}{\sigma_i^2+\lambda}$ (B) $\frac{\sigma_i^2}{\sigma_i^2+\lambda}$ (C) $\frac{1}{\sigma_i}$ (D) $\frac{\sigma_i}{\sigma_i+\lambda}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** From $\hat{\mathbf{y}}=\mathbf{X}\hat{\mathbf{w}}_\lambda=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top\sum\frac{\sigma_i}{\sigma_i^2+\lambda}(\mathbf{u}_i^\top\mathbf{y})\mathbf{v}_i=\sum\frac{\sigma_i^2}{\sigma_i^2+\lambda}(\mathbf{u}_i^\top\mathbf{y})\mathbf{u}_i$. Factor near 1 for large $\sigma_i$, near 0 for small. (A) is one minus the correct factor.
</details>

**Q3 (single).** With an orthonormal design, OLS coefficient $z_j=0.8$ and $\lambda=0.5$, the lasso and ridge (same $\lambda$, objective $\tfrac12\|\cdot\|^2+\tfrac\lambda2\|\mathbf{w}\|^2$) estimates are

- (A) 0.3 and 0.533 (B) 0 and 0.533 (C) 0.3 and 0.4 (D) 0.8 and 0.8

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Lasso: $S_{0.5}(0.8)=0.3$. Ridge with $\tfrac12(w-z)^2+\tfrac\lambda2w^2$: derivative $w-z+\lambda w=0\Rightarrow w=z/(1+\lambda)=0.8/1.5=0.533$.
</details>

**Q4 (single).** The Gauss–Markov theorem does **not** require

- (A) zero-mean errors (B) uncorrelated, equal-variance errors (C) Gaussian errors (D) a linear model

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The proof used only $\mathbb{E}\boldsymbol\varepsilon=0$ and $\mathrm{Cov}\,\boldsymbol\varepsilon=\sigma^2\mathbf{I}$. Gaussianity is needed for exact $t$/$F$ tests and for OLS to equal the MLE, not for BLUE.
</details>

**Q5 (single).** In Bayesian linear regression, predictive variance at a test point far from the training data is dominated by

- (A) the noise variance $\beta^{-1}$ (B) the parameter uncertainty $\mathbf{x}_*^\top\mathbf{S}\mathbf{x}_*$ (C) zero (D) the prior mean

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The term $\mathbf{x}_*^\top\mathbf{S}\mathbf{x}_*$ grows with $\|\mathbf{x}_*\|$ along poorly constrained directions (polynomial features grow fast), while $\beta^{-1}$ is constant. The lab output shows the standard deviation rising from about 0.5 to large values.
</details>

**Q6 (multiple).** Which are true for ridge with $\lambda>0$?

- (A) The solution is unique even if $d>n$.
- (B) It is the MAP estimate under a Gaussian prior.
- (C) It produces exactly sparse solutions.
- (D) Its effective degrees of freedom are less than $\mathrm{rank}(\mathbf{X})$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** (A) $\mathbf{X}^\top\mathbf{X}+\lambda\mathbf{I}\succ0$, so strictly convex. (B) Chapter 4. (C) false: shrinkage never reaches zero. (D) $\sum_i\frac{\sigma_i^2}{\sigma_i^2+\lambda}<\#\{\sigma_i>0\}$.
</details>

**Q7 (multiple).** Two features are almost perfectly correlated and both truly matter. Which statements describe typical behaviour?

- (A) OLS coefficients have huge variance.
- (B) Lasso tends to keep one and drop the other.
- (C) Ridge tends to split the weight between them.
- (D) Elastic net tends to keep both with similar weights.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** (A) $\mathrm{Cov}\,\hat{\mathbf{w}}=\sigma^2(\mathbf{X}^\top\mathbf{X})^{-1}$ explodes for near-singular $\mathbf{X}^\top\mathbf{X}$. (B) the L1 penalty prefers corners; any split costs the same L1 norm while the loss is indifferent, and coordinate descent lands on one. (C) for fixed sum $w_1+w_2$, $w_1^2+w_2^2$ is minimised at equal split. (D) the L2 part gives this grouping effect.
</details>

**Q8 (multiple).** Which choices of $\lambda$ for the lasso give $\hat{\mathbf{w}}=0$?

- (A) $\lambda\ge\|\mathbf{X}^\top\mathbf{y}\|_\infty$ (B) any $\lambda>0$ (C) $\lambda=\|\mathbf{X}^\top\mathbf{y}\|_2$ when $d\ge 1$ (D) $\lambda=0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.** Worked problem 3: zero is optimal iff $\lambda\ge\max_j|\mathbf{x}_j^\top\mathbf{y}|$. (C) $\|\mathbf{v}\|_2\ge\|\mathbf{v}\|_\infty$ always, so it also qualifies. (B) small $\lambda$ gives non-zero coefficients; (D) is OLS.
</details>

---

## 8.9 Projects

!!! example "Project 8.1 — Equation discovery with sparse regression (SINDy)"
    Simulate the Lorenz system and a damped pendulum. Build a library of polynomial and trigonometric terms, estimate derivatives from noisy trajectories (finite differences vs total-variation regularised differentiation), and recover the equations with sequentially thresholded least squares and the lasso. Map the noise level at which recovery fails. Extend to a PDE (Burgers' equation).

!!! example "Project 8.2 — Descriptor-based property regression for materials"
    Using a public data set of formation energies or band gaps (e.g. from the Materials Project via `matminer`), build composition descriptors, fit ridge/lasso/Bayesian linear models with group-aware CV (by chemical system), and report which descriptors survive the lasso. Compare to the kernel methods of Chapter 10 later.

---

## 8.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Benign overfitting**: when does the minimum-norm interpolator generalise? | Analyse $\mathbf{X}^+\mathbf{y}$ under spiked covariance; effective-rank conditions; extend to kernels and random features | COLT, Annals of Stat., PNAS |
| **Robust equation discovery from noisy, sparse experimental data** | Combine weak-form (integral) SINDy with Bayesian sparsity priors and uncertainty quantification | Proc. R. Soc. A, PRL, J. Comput. Phys. |
| **Interpretable linear models with learned features for science** (e.g. SISSO for materials) | Compare symbolic-feature linear models with deep models on OOD splits; prove when sparse descriptors suffice | npj Comput. Mater., Phys. Rev. Mater. |

---

## 8.11 Summary

* OLS = calculus = projection = Gaussian MLE; it is BLUE but can have huge variance.
* Ridge shrinks low-variance directions, always has a unique solution, and is Gaussian MAP.
* Lasso soft-thresholds and gives sparse models; elastic net handles correlated groups.
* Bayesian regression gives predictive uncertainty and principled hyperparameters.
