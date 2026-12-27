# Chapter 50 — Smooth curves and additive models

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Explain why global polynomials misbehave and how regression splines repair them.
    2. Derive the smoothing spline as a penalised regression, and read its effective degrees of freedom.
    3. Choose the smoothness with generalised cross-validation.
    4. Fit local regression, and explain the boundary bias of the simple kernel average.
    5. Fit a generalised additive model by backfitting, and interpret its component curves.

**Prerequisites:** Chapters 2, 7, 8, 9.

---

## 50.1 Beyond the straight line

Linear models are easy to read and to test, but the world is seldom straight. Chapter 8 offered basis functions: replace $x$ by $\phi_1(x),\dots,\phi_K(x)$ and stay linear in the weights. Which basis is good?

**Polynomials** are the obvious choice and a poor one for high degrees. Every monomial is large at the edges, so one point at the left edge moves the curve at the right edge. Near the ends the curve swings wildly.

**Regression splines** are piecewise polynomials that join smoothly. Choose *knots* $\xi_1<\dots<\xi_K$. A **cubic spline** is a cubic polynomial between two knots, and it's continuous at every knot together with its first and second derivatives. The eye can't see a jump in the third derivative.

*How many parameters?* $K$ knots give $K+1$ intervals with 4 coefficients each. Every knot imposes 3 conditions. So there are $4(K+1)-3K=K+4$ free parameters. One basis that shows this directly is

$$
1,\;x,\;x^2,\;x^3,\;(x-\xi_1)_+^3,\dots,(x-\xi_K)_+^3,\qquad (u)_+=\max(u,0).
$$

Each additional function is 0 up to its knot and has continuous first and second derivatives there. For computing one uses the B-spline basis: the same space of functions, but each basis function lives on only four neighbouring intervals, so the matrix is banded and well conditioned.

A **natural** cubic spline is, in addition, linear beyond the outer knots. This costs four conditions and calms the edges, where data are scarce.

---

## 50.2 Smoothing splines

Where should the knots be, and how many? The smoothing spline avoids the question. Among *all* twice differentiable functions minimise

$$
\sum_{i=1}^n\big(y_i-f(x_i)\big)^2+\lambda\int f''(t)^2\,dt .
$$

The first term wants to hit the points, the second one punishes bending. For $\lambda=0$ any interpolating curve is optimal; for $\lambda\to\infty$ only straight lines are left, and you get least squares.

**Theorem.** The minimiser is a natural cubic spline with knots at the data points.

*Proof.* Let $g$ be any candidate and $f$ the natural cubic spline that passes through the same values $g(x_i)$. Put $h=g-f$, so $h(x_i)=0$. Integrate by parts:

$$
\int f''h''=\big[f''h'\big]-\int f'''h' .
$$

The bracket vanishes, because $f''=0$ at the outer knots. $f'''$ is constant between two knots, say $c_i$, so $\int f'''h'=\sum_ic_i\big(h(x_{i+1})-h(x_i)\big)=0$. Hence

$$
\int g''^2=\int f''^2+\int h''^2\ge\int f''^2 .
$$

$f$ fits equally well and bends less. So nobody beats a natural spline. $\square$

With a natural-spline basis matrix $\mathbf N$ and $\Omega_{jk}=\int N_j''N_k''$ the problem is a generalised ridge regression (Chapter 8), and the fitted values are

$$
\hat{\mathbf f}=\mathbf N(\mathbf N^\top\mathbf N+\lambda\boldsymbol\Omega)^{-1}\mathbf N^\top\mathbf y=\mathbf S_\lambda\mathbf y .
$$

$\mathbf S_\lambda$ is a **linear smoother**. For a projection, the trace counts the parameters. In the same way define the **effective degrees of freedom** $\mathrm{df}(\lambda)=\operatorname{tr}\mathbf S_\lambda$. It falls from $n$ to 2 when $\lambda$ grows from 0 to infinity. "A curve with 7 degrees of freedom" says more than "$\lambda=0.0031$".

**Choosing $\lambda$.** For linear smoothers leave-one-out cross-validation needs only one fit (Chapter 8): $\mathrm{CV}=\frac1n\sum_i\big(\frac{y_i-\hat f_i}{1-S_{ii}}\big)^2$. **Generalised cross-validation** replaces $S_{ii}$ by its average:

$$
\mathrm{GCV}(\lambda)=\frac{\frac1n\sum_i(y_i-\hat f_i)^2}{\big(1-\mathrm{df}/n\big)^2} .
$$

**P-splines** (Eilers and Marx, 1996) are the practical compromise: take 20 to 40 equally spaced B-splines, and punish the squared second differences of neighbouring *coefficients*. The code lab uses them.

---

## 50.3 Local regression

Another idea: to predict at $x_0$, look only at the neighbourhood. The **Nadaraya–Watson** estimate is a weighted average with a kernel $K$ of width $h$:

$$
\hat f(x_0)=\frac{\sum_iK\big(\frac{x_i-x_0}h\big)y_i}{\sum_iK\big(\frac{x_i-x_0}h\big)} .
$$

At the edge all the neighbours lie on one side. If the curve rises there, the average is systematically wrong: *boundary bias*. The cure is to fit a straight **line** in the neighbourhood instead of a constant, and to read it off at $x_0$ (*local linear regression*, LOESS). Then the bias from the slope vanishes, at the edges and everywhere else.

**The curse of dimensionality.** In $d$ dimensions, a cube that contains 10 % of uniformly distributed points has the side length $0.1^{1/d}$. For $d=10$ that's 0.79: "local" covers four fifths of every axis. Methods that rely on neighbours need either few dimensions or structure. Structure is the subject of the next section.

---

## 50.4 Generalised additive models

An **additive model** adds one curve for each variable:

$$
\mathbb E[y\mid\mathbf x]=\alpha+f_1(x_1)+f_2(x_2)+\dots+f_d(x_d),\qquad \sum_if_j(x_{ij})=0 .
$$

(The side condition fixes the constants, which could otherwise be moved from one curve to another.) With a link function, as in Chapter 9, it's called a **generalised** additive model, GAM. For classification: $\log\frac{p}{1-p}=\alpha+\sum_jf_j(x_j)$.

**Backfitting.** If all the curves except $f_j$ were known, $f_j$ would be a one-dimensional smoothing problem for the *partial residuals*. So go round in circles:

$$
f_j\leftarrow\mathcal S_j\Big(\mathbf y-\alpha-\sum_{k\ne j}f_k\Big),\qquad f_j\leftarrow f_j-\operatorname{mean}(f_j),
$$

until nothing changes. This is the Gauss–Seidel method for the normal equations of the penalised problem, and for symmetric smoothers with eigenvalues in $[0,1]$ it converges.

**Why bother, if boosted trees predict better?** Because you can *look* at a GAM. Each curve can be printed, checked by an expert and, if necessary, corrected. A famous case from medicine: a model for pneumonia learned that asthma lowers the risk of dying, since asthma patients were treated in intensive care straight away. In a GAM one sees the wrong curve at once. In a neural network it would have remained hidden. **Explainable boosting machines** combine both: boosted trees that are allowed to use only one variable (or one pair) at a time.

**What a GAM can't do.** It knows no interactions. If the effect of $x_1$ depends on $x_2$, add a surface $f_{12}(x_1,x_2)$ for this pair, or use a tree model to find out which pairs matter.

---

## 50.5 Code lab

P-splines, GCV and backfitting from scratch.

```python
import numpy as np
from scipy.interpolate import BSpline

rng = np.random.default_rng(0)

def bspline_basis(x, lo, hi, m=24):
    """m equally spaced cubic B-splines on [lo, hi]."""
    h = (hi - lo) / (m - 3)
    knots = lo + h * np.arange(-3, m + 1)
    return BSpline.design_matrix(np.clip(x, lo, hi - 1e-9), knots, 3).toarray()

def smoother(x, lam, m=24):
    B = bspline_basis(x, x.min(), x.max() + 1e-6, m)
    D = np.diff(np.eye(m), 2, axis=0)                        # second differences of the coefficients
    return B @ np.linalg.solve(B.T @ B + lam * D.T @ D + 1e-9 * np.eye(m), B.T)

# 1) one curve: polynomial against P-spline
n = 120
x = np.sort(rng.uniform(0, 1, n))
truth = np.sin(12 * (x + 0.2)) / (x + 0.2)
y = truth + rng.normal(0, 1, n)
rmse = lambda f: np.sqrt(np.mean((f - truth) ** 2))
for d in (3, 10, 25):
    P = np.polynomial.chebyshev.chebvander(2 * x - 1, d)
    print(f"polynomial of degree {d:2d}: error {rmse(P @ np.linalg.lstsq(P, y, rcond=None)[0]):.3f}")
best = None
for lam in 10.0 ** np.arange(-4, 5):
    S = smoother(x, lam)
    fit, df = S @ y, np.trace(S)
    gcv = np.mean((y - fit) ** 2) / (1 - df / n) ** 2
    if best is None or gcv < best[0]:
        best = (gcv, lam, df, rmse(fit))
print(f"P-spline chosen by GCV: lambda {best[1]:g}, {best[2]:.1f} degrees of freedom, error {best[3]:.3f}")

# 2) boundary bias
x2 = np.linspace(0, 1, 200); y2 = 3 * x2 + rng.normal(0, 0.1, 200)
w = np.exp(-0.5 * (x2 / 0.1) ** 2)                            # neighbourhood of the left edge
constant = (w @ y2) / w.sum()
A = np.stack([np.ones_like(x2), x2], 1)
line = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * y2))[0]
print(f"value at the left edge (true 0): local average {constant:.3f}, local line {line:.3f}")

# 3) an additive model by backfitting
n = 400
X = rng.uniform(-1, 1, (n, 4))
parts = [np.sin(3 * X[:, 0]), 2 * X[:, 1] ** 2, -1.5 * X[:, 2], np.zeros(n)]
y3 = 1 + sum(parts) + rng.normal(0, 0.3, n)
order = [np.argsort(X[:, j]) for j in range(4)]
S = [smoother(X[:, j], 10.0) for j in range(4)]
f = np.zeros((4, n)); alpha = y3.mean()
for sweep in range(100):
    old = f.copy()
    for j in range(4):
        f[j] = S[j] @ (y3 - alpha - f.sum(0) + f[j])
        f[j] -= f[j].mean()
    if np.abs(f - old).max() < 1e-8:
        break
print(f"backfitting converged after {sweep + 1} rounds")
for j in range(4):
    t = parts[j] - parts[j].mean()
    print(f"  curve {j + 1}: size {f[j].std():.3f} (true {t.std():.3f}), error {np.sqrt(np.mean((f[j] - t) ** 2)):.3f}")
L = np.c_[np.ones(n), X]
print(f"residual: additive {np.std(y3 - alpha - f.sum(0)):.3f}, linear {np.std(y3 - L @ np.linalg.lstsq(L, y3, rcond=None)[0]):.3f}, noise 0.3")
```

**What you should see.** Degree 3 is too stiff and degree 25 follows the noise, while the P-spline finds its smoothness by itself. The local average misses the value at the edge by a wide margin, and the local line doesn't. The additive model recovers the four curves, and it reports the fourth variable as nearly irrelevant, which is true.

---

## 50.6 Worked problems

**P1.** *How many effective degrees of freedom does ridge regression with $\lambda$ have, for a matrix with the singular values $d_j$?*
With the SVD, $\mathbf S=\sum_j\frac{d_j^2}{d_j^2+\lambda}\mathbf u_j\mathbf u_j^\top$. The trace is $\sum_j\frac{d_j^2}{d_j^2+\lambda}$. Every direction counts as a fraction of a parameter: directions with $d_j^2\gg\lambda$ as a whole one, weak ones hardly at all. A smoothing spline behaves in the same way, with rough curves as the weak directions.

**P2.** *Show the boundary bias.* Let $f(x)=a+bx$ near the edge $x_0=0$, with uniformly distributed points $x\ge0$. The average estimates $\int_0^\infty K(u/h)(a+bu)\,du\big/\int_0^\infty K(u/h)\,du=a+b\,h\,\kappa$ with $\kappa=\int_0^\infty uK(u)du/\int_0^\infty K(u)du>0$. The error is of the order $h$. In the interior the positive and negative $u$ cancel, and only an error of the order $h^2$ from the curvature remains. For the Gaussian kernel $\kappa=\sqrt{2/\pi}\approx0.8$, and with $b=3$, $h=0.1$ the bias is 0.24. That's what the lab shows.

**P3.** *When are the curves of an additive model not unique, even with the side condition?* If one variable is a function of another one, for example $x_2=x_1^2$. Then $f_1(x)=x^2$ and $f_2(x)=x$ describe the same model. This is called *concurvity*, the counterpart of collinearity. Backfitting still converges, but the split between the two curves depends on the starting point. Look at the prediction, not at the single curves.

---

## 50.7 Quiz

**Q1 (single).** A cubic spline with 5 interior knots has how many free parameters?

- (A) 5 (B) 9 (C) 20 (D) 24

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $K+4=9$. Six intervals with four coefficients are 24, minus three conditions at each of the five knots.
</details>

**Q2 (single).** For $\lambda\to\infty$ the smoothing spline becomes

- (A) the interpolating curve (B) a constant (C) the least-squares line (D) a parabola

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Only functions with $f''=0$ escape an infinite penalty: straight lines. Among them the first term chooses the best.
</details>

**Q3 (multiple).** Which statements about the effective degrees of freedom of a linear smoother are true?

- (A) It's the trace of $\mathbf S_\lambda$. (B) It must be a whole number. (C) It decreases as $\lambda$ grows. (D) For ordinary least squares it equals the number of parameters.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.** (B) is wrong: each direction contributes a fraction between 0 and 1.
</details>

**Q4 (single).** Why does local *linear* regression have less bias at the edge than a local average?

- (A) It uses more points (B) It removes the first-order effect of the slope (C) It has a smaller bandwidth (D) It isn't a linear smoother

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The slope is part of the fit. Only the curvature is left as a source of bias.
</details>

**Q5 (multiple).** A GAM without interaction terms

- (A) can represent $\sin(x_1)+x_2^2$ (B) can represent $x_1x_2$ (C) can be read curve by curve (D) can be combined with a logistic link

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.** The product $x_1x_2$ isn't a sum of functions of one variable each.
</details>

**Q6 (single).** GCV needs

- (A) $n$ fits (B) one fit for each value of $\lambda$ (C) a separate test set (D) the noise variance

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The formula uses only the residuals and the trace of $\mathbf S_\lambda$. The noise variance would be needed for Mallows' $C_p$.
</details>

---

## 50.8 Projects

!!! example "Project 50.1 — A GAM that an expert can correct"
    Take a public tabular data set with a yes/no outcome. Fit a logistic GAM (backfitting inside iteratively reweighted least squares, Chapter 9) and gradient boosting. Report the loss of both with confidence intervals, print all the curves, and find at least one that reflects how the data were collected rather than how the world works.

!!! example "Project 50.2 — Signals on a background"
    Many measurements (X-ray diffraction, Raman spectra) consist of narrow peaks on a smooth background. Estimate the background with a P-spline that punishes positive residuals less than negative ones (*asymmetric* least squares). Test it with synthetic spectra: how does the error of the peak areas depend on $\lambda$ and on the asymmetry?

---

## 50.9 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Neural additive models** that are accurate and honest | Smoothness penalties, automatic selection of pairs, uncertainty bands | NeurIPS, KDD |
| **Concurvity** in modern glass-box models | Orthogonal decompositions (functional ANOVA), regularisation towards unique splits | JMLR, AISTATS |
| **Smooth models with shape rules** (monotone, convex) for science | Constrained splines, monotone networks | Technometrics, ICML |

---

## 50.10 Summary

* Splines are piecewise cubic and smooth. Natural splines calm the edges.
* The smoothing spline is ridge regression in disguise; $\operatorname{tr}\mathbf S_\lambda$ counts its degrees of freedom; GCV chooses $\lambda$.
* Local lines beat local averages at the edges. In many dimensions there are no neighbours.
* Additive models trade interactions for curves that people can read.
