# Chapter 15 — Gaussian processes and Bayesian optimisation

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Define a Gaussian process and derive the GP regression posterior from Gaussian conditioning, line by line.
    2. Derive the log marginal likelihood and its gradient, and fit kernel hyperparameters.
    3. Build kernels for physical problems (periodicity, symmetry, derivatives, composition).
    4. Scale GPs with inducing points and explain the sparse ELBO.
    5. Derive expected improvement and run Bayesian optimisation for experiments and simulations.

**Prerequisites:** Chapters 2, 4, 10, 14.

---

## 15.1 Definition

A **Gaussian process** $f\sim\mathcal{GP}(m,k)$ is a collection of random variables, any finite subset of which is jointly Gaussian: $(f(\mathbf{x}_1),\dots,f(\mathbf{x}_n))\sim\mathcal{N}(\mathbf{m},\mathbf{K})$ with $m_i=m(\mathbf{x}_i)$, $K_{ij}=k(\mathbf{x}_i,\mathbf{x}_j)$. The kernel must be positive semi-definite (Chapter 10) so every $\mathbf{K}$ is a valid covariance.

**Weight-space view.** Bayesian linear regression $f(\mathbf{x})=\boldsymbol\phi(\mathbf{x})^\top\mathbf{w}$, $\mathbf{w}\sim\mathcal{N}(0,\boldsymbol\Sigma_p)$, is a GP with $k(\mathbf{x},\mathbf{x}')=\boldsymbol\phi(\mathbf{x})^\top\boldsymbol\Sigma_p\boldsymbol\phi(\mathbf{x}')$, because $\mathrm{Cov}(f(\mathbf{x}),f(\mathbf{x}'))=\boldsymbol\phi(\mathbf{x})^\top\mathbb{E}[\mathbf{w}\mathbf{w}^\top]\boldsymbol\phi(\mathbf{x}')$. A GP with an RBF kernel corresponds to infinitely many basis functions; a wide random neural network also converges to a GP (Chapter 28).

---

## 15.2 GP regression

Data $y_i=f(\mathbf{x}_i)+\epsilon_i$, $\epsilon_i\sim\mathcal{N}(0,\sigma^2)$, prior mean 0. Test inputs $\mathbf{X}_\ast$.

1. **Joint prior.** $\begin{pmatrix}\mathbf{y}\\\mathbf{f}_\ast\end{pmatrix}\sim\mathcal{N}\left(\mathbf{0},\begin{pmatrix}\mathbf{K}+\sigma^2\mathbf{I}&\mathbf{K}_\ast\\\mathbf{K}_\ast^\top&\mathbf{K}_{\ast\ast}\end{pmatrix}\right)$ with $\mathbf{K}_\ast=k(\mathbf{X},\mathbf{X}_\ast)$.
2. **Condition** using the Gaussian conditioning formula (Chapter 4: $\boldsymbol\mu_{a|b}=\boldsymbol\Sigma_{ab}\boldsymbol\Sigma_{bb}^{-1}\mathbf{b}$, $\boldsymbol\Sigma_{a|b}=\boldsymbol\Sigma_{aa}-\boldsymbol\Sigma_{ab}\boldsymbol\Sigma_{bb}^{-1}\boldsymbol\Sigma_{ba}$):
$$
\bar{\mathbf{f}}_\ast=\mathbf{K}_\ast^\top(\mathbf{K}+\sigma^2\mathbf{I})^{-1}\mathbf{y},\qquad
\mathrm{Cov}(\mathbf{f}_\ast)=\mathbf{K}_{\ast\ast}-\mathbf{K}_\ast^\top(\mathbf{K}+\sigma^2\mathbf{I})^{-1}\mathbf{K}_\ast.
$$
3. **Reading the formulas.** The mean is $\sum_i\alpha_ik(\mathbf{x}_i,\mathbf{x}_\ast)$ with $\boldsymbol\alpha=(\mathbf{K}+\sigma^2\mathbf{I})^{-1}\mathbf{y}$ — identical to kernel ridge regression with $\lambda=\sigma^2$ (Chapter 10). The variance does not depend on $\mathbf{y}$: it is prior variance minus what the data explain, and it grows away from data.
4. **Predicting noisy observations** adds $\sigma^2$ to the diagonal.

**Numerics.** Never invert. Compute the Cholesky factor $\mathbf{L}\mathbf{L}^\top=\mathbf{K}+\sigma^2\mathbf{I}$ ($O(n^3)$ once), then $\boldsymbol\alpha=\mathbf{L}^{-\top}(\mathbf{L}^{-1}\mathbf{y})$ by triangular solves, $\mathbf{v}=\mathbf{L}^{-1}\mathbf{K}_\ast$, variance $=\mathrm{diag}(\mathbf{K}_{\ast\ast})-\sum\mathbf{v}^2$. Add a small jitter ($10^{-8}$–$10^{-6}$) when $\sigma$ is tiny.

---

## 15.3 Hyperparameters by marginal likelihood

Marginalising $f$: $\mathbf{y}\sim\mathcal{N}(\mathbf{0},\mathbf{K}_y)$ with $\mathbf{K}_y=\mathbf{K}_\theta+\sigma^2\mathbf{I}$. Hence
$$
\log p(\mathbf{y}\mid\theta)=-\tfrac12\mathbf{y}^\top\mathbf{K}_y^{-1}\mathbf{y}-\tfrac12\log|\mathbf{K}_y|-\tfrac n2\log2\pi.
$$
* The first term rewards fit; the second penalises complexity (a "wide" prior spreads probability over many datasets, so $|\mathbf{K}_y|$ is large) — the Occam factor of Chapter 14 in closed form.
* With Cholesky: $\log|\mathbf{K}_y|=2\sum_i\log L_{ii}$.

**Gradient.** Using $\partial\mathbf{K}^{-1}=-\mathbf{K}^{-1}(\partial\mathbf{K})\mathbf{K}^{-1}$ and $\partial\log|\mathbf{K}|=\mathrm{tr}(\mathbf{K}^{-1}\partial\mathbf{K})$ (Chapter 2):
$$
\frac{\partial}{\partial\theta_j}\log p=\tfrac12\mathbf{y}^\top\mathbf{K}_y^{-1}\frac{\partial\mathbf{K}_y}{\partial\theta_j}\mathbf{K}_y^{-1}\mathbf{y}-\tfrac12\mathrm{tr}\left(\mathbf{K}_y^{-1}\frac{\partial\mathbf{K}_y}{\partial\theta_j}\right)=\tfrac12\mathrm{tr}\left((\boldsymbol\alpha\boldsymbol\alpha^\top-\mathbf{K}_y^{-1})\frac{\partial\mathbf{K}_y}{\partial\theta_j}\right).
$$
Optimise log-hyperparameters with L-BFGS and several restarts (the surface is multimodal: "short lengthscale + small noise" vs "long lengthscale + large noise" are competing explanations).

---

## 15.4 Kernels as modelling language

| Kernel | Formula | Encodes |
|---|---|---|
| RBF / squared exponential | $s^2\exp(-r^2/2\ell^2)$ | infinitely smooth functions |
| Matérn-$\nu$ | $s^2\frac{2^{1-\nu}}{\Gamma(\nu)}(\sqrt{2\nu}r/\ell)^\nu K_\nu(\cdot)$ | $\lceil\nu\rceil-1$ times differentiable; $\nu=3/2,5/2$ common in BO |
| Periodic | $s^2\exp(-2\sin^2(\pi r/p)/\ell^2)$ | exact periodicity $p$ |
| Linear | $s^2\mathbf{x}^\top\mathbf{x}'$ | Bayesian linear regression |
| ARD | separate $\ell_j$ per input | automatic relevance (large $\ell_j$ ⇒ input $j$ ignored) |

**Composition rules** (Chapter 10): sums model additive structure, products model interactions (periodic × RBF = locally periodic). **Invariances:** averaging a kernel over a symmetry group, $k_G(\mathbf{x},\mathbf{x}')=\frac{1}{|G|^2}\sum_{g,g'}k(g\mathbf{x},g'\mathbf{x}')$, gives an invariant GP — used for permutation-invariant atomic descriptors (SOAP-GAP potentials, Chapter 36).

**Derivative observations.** Differentiation is linear, so $\partial f/\partial x$ is also a GP with $\mathrm{Cov}(\partial_xf(\mathbf{x}),f(\mathbf{x}'))=\partial_xk(\mathbf{x},\mathbf{x}')$ and $\mathrm{Cov}(\partial_xf,\partial_{x'}f)=\partial_x\partial_{x'}k$. Training on energies *and forces* (negative gradients) is how GP interatomic potentials gain accuracy cheaply; forces give $3N$ labels per configuration.

---

## 15.5 Scaling: sparse GPs

Exact GPs cost $O(n^3)$ time and $O(n^2)$ memory. Choose $m\ll n$ **inducing inputs** $\mathbf{Z}$ with values $\mathbf{u}=f(\mathbf{Z})$.

**Nyström / DTC idea.** Approximate $\mathbf{K}\approx\mathbf{Q}=\mathbf{K}_{nm}\mathbf{K}_{mm}^{-1}\mathbf{K}_{mn}$ (rank $m$). With Woodbury, solves cost $O(nm^2)$.

**Titsias' variational bound.** Treat $\mathbf{Z}$ as variational parameters. Lower-bounding the marginal likelihood gives
$$
\log p(\mathbf{y})\ge\log\mathcal{N}(\mathbf{y}\mid\mathbf{0},\mathbf{Q}+\sigma^2\mathbf{I})-\frac{1}{2\sigma^2}\mathrm{tr}(\mathbf{K}-\mathbf{Q}).
$$
The trace term is the total conditional variance of $f$ at the data given $\mathbf{u}$; it penalises inducing points that explain the function poorly, so optimising $\mathbf{Z}$ can only improve the approximation (unlike the older FITC, which can overfit). **SVGP** (Hensman et al.) further allows minibatch SGD with $O(m^3)$ per step and non-Gaussian likelihoods. Other routes: random Fourier features (Chapter 10), structured kernel interpolation (KISS-GP), conjugate-gradient GPs on GPUs (GPyTorch) with exact inference for $n\sim10^6$.

---

## 15.6 Bayesian optimisation

Goal: minimise an expensive black-box $g(\mathbf{x})$ (an experiment, a DFT calculation, a training run) in few evaluations.

Loop: fit GP to observations → maximise an **acquisition function** $a(\mathbf{x})$ (cheap) → evaluate $g$ at the maximiser → repeat.

**Expected improvement (EI).** Let $f^+$ be the best value so far (minimisation), posterior $f(\mathbf{x})\sim\mathcal{N}(\mu,s^2)$, $I=\max(f^+-f,0)$. Derivation:
1. $\mathrm{EI}=\int_{-\infty}^{f^+}(f^+-f)\,\mathcal{N}(f;\mu,s^2)\,df$.
2. Substitute $z=(f-\mu)/s$, $z_0=(f^+-\mu)/s$: $\mathrm{EI}=\int_{-\infty}^{z_0}(f^+-\mu-sz)\varphi(z)\,dz$.
3. Split: $(f^+-\mu)\int_{-\infty}^{z_0}\varphi=(f^+-\mu)\Phi(z_0)$, and $-s\int_{-\infty}^{z_0}z\varphi(z)dz=-s[-\varphi(z)]_{-\infty}^{z_0}=s\varphi(z_0)$ (since $\varphi'(z)=-z\varphi(z)$).
4. So $\boxed{\mathrm{EI}=(f^+-\mu)\Phi(z_0)+s\,\varphi(z_0)}$. The first term rewards low predicted mean (exploitation), the second rewards uncertainty (exploration).

**Other acquisitions.** GP-UCB $\mu-\beta^{1/2}s$ (for minimisation, take the lowest confidence bound) has regret bounds: cumulative regret grows like $\sqrt{T\beta_T\gamma_T}$ where $\gamma_T$ is the maximum information gain of the kernel (logarithmic-power in $T$ for RBF), so average regret → 0. Thompson sampling (sample a function, minimise it), knowledge gradient, entropy search, and q-EI for parallel batches. Multi-fidelity BO uses cheap approximations (coarse DFT, short MD) to guide expensive ones; constrained and multi-objective BO (expected hypervolume improvement) handle real lab objectives.

**Practicalities.** Normalise inputs to $[0,1]^d$ and standardise outputs; use Matérn-5/2 with ARD; refit hyperparameters each iteration; BO works best for $d\lesssim20$ (beyond that use trust regions, e.g. TuRBO, or embeddings).

---

## 15.7 Code lab

```python
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.linalg import cho_factor, cho_solve
rng = np.random.default_rng(1)

def rbf(A, B, ell, s):
    d2 = ((A[:, None, :] - B[None, :, :])**2).sum(-1)
    return s**2 * np.exp(-0.5 * d2 / ell**2)

def nlml(logp, X, y):                       # negative log marginal likelihood
    ell, s, sn = np.exp(logp)
    K = rbf(X, X, ell, s) + (sn**2 + 1e-8) * np.eye(len(X))
    c = cho_factor(K, lower=True)
    a = cho_solve(c, y)
    return 0.5 * y @ a + np.log(np.diag(c[0])).sum() + 0.5 * len(X) * np.log(2 * np.pi)

def fit(X, y):
    best = None
    for init in [[-1, 0, -2], [0, 0, -1], [1, 0, -3]]:
        r = minimize(nlml, init, args=(X, y), method="L-BFGS-B", bounds=[(-5, 3), (-3, 3), (-7, 1)])
        if best is None or r.fun < best.fun:
            best = r
    return np.exp(best.x)

def predict(X, y, Xs, ell, s, sn):
    K = rbf(X, X, ell, s) + (sn**2 + 1e-8) * np.eye(len(X))
    c = cho_factor(K, lower=True)
    Ks = rbf(X, Xs, ell, s)
    mu = Ks.T @ cho_solve(c, y)
    v = cho_solve(c, Ks)
    var = s**2 - (Ks * v).sum(0)
    return mu, np.sqrt(np.maximum(var, 1e-12))

# 1) regression and calibration check
f = lambda x: np.sin(3 * x) + 0.3 * x**2
X = rng.uniform(-3, 3, (30, 1)); y = f(X[:, 0]) + 0.1 * rng.normal(size=30)
ell, s, sn = fit(X, y)
Xs = np.linspace(-3, 3, 400)[:, None]
mu, sd = predict(X, y, Xs, ell, s, sn)
yt = f(Xs[:, 0]) + sn * rng.normal(size=400)
cover = np.mean(np.abs(yt - mu) < 1.96 * np.sqrt(sd**2 + sn**2))
print(f"learned ell={ell:.2f} s={s:.2f} noise={sn:.3f} (true 0.1); 95% interval coverage {cover:.2f}")

# 2) Bayesian optimisation with expected improvement on a 1-D test function
g = lambda x: np.sin(3 * x) + 0.3 * x**2 - 0.2 * x  # minimise on [-3, 3]
grid = np.linspace(-3, 3, 2000)[:, None]
Xo = rng.uniform(-3, 3, (3, 1)); yo = g(Xo[:, 0])
for it in range(12):
    ym, ysd = yo.mean(), yo.std() + 1e-9
    yn = (yo - ym) / ysd
    ell, s, sn = fit(Xo, yn)
    mu, sd = predict(Xo, yn, grid, ell, s, max(sn, 1e-3))
    z = (yn.min() - mu) / sd
    ei = (yn.min() - mu) * norm.cdf(z) + sd * norm.pdf(z)
    xn = grid[np.argmax(ei)]
    Xo = np.vstack([Xo, xn]); yo = np.append(yo, g(xn[0]))
print("BO best:", round(yo.min(), 4), " true min on grid:", round(g(grid[:, 0]).min(), 4), " evaluations:", len(yo))
```

---

## 15.8 Worked problems

**Problem 1.** With one observation $y_1$ at $x_1$ and RBF kernel (signal variance $s^2$, noise $\sigma^2$), give the posterior mean and variance at $x_\ast$.
*Solution.* $k_\ast=s^2e^{-(x_\ast-x_1)^2/2\ell^2}$. Mean $\frac{k_\ast}{s^2+\sigma^2}y_1$, variance $s^2-\frac{k_\ast^2}{s^2+\sigma^2}$. At $x_\ast=x_1$ with $\sigma\to0$: mean $y_1$, variance 0 (interpolation). Far away: mean 0, variance $s^2$ (back to the prior).

**Problem 2.** Show EI is always $\ge0$ and increases with $s$ at fixed $\mu$.
*Solution.* $I\ge0$ pointwise so its expectation is $\ge0$. $\partial\mathrm{EI}/\partial s$: with $z_0=(f^+-\mu)/s$, $\partial z_0/\partial s=-z_0/s$. Then $\partial_s\mathrm{EI}=(f^+-\mu)\varphi(z_0)(-z_0/s)+\varphi(z_0)+s\varphi'(z_0)(-z_0/s)=-z_0^2\varphi+\varphi+z_0^2\varphi=\varphi(z_0)>0$.

**Problem 3.** Why can the marginal likelihood prefer a smaller lengthscale even though it adds no parameters?
*Solution.* A shorter lengthscale makes the prior cover more wiggly functions: better fit (first term) but larger $\log|\mathbf{K}_y|$. The optimum balances data fit against how many datasets the prior could explain.

---

## 15.9 Quiz

**Q1 (single).** The GP posterior mean equals the prediction of

- (A) ordinary least squares (B) kernel ridge regression with $\lambda=\sigma^2$ (C) $k$-nearest neighbours (D) a linear SVM

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Both are $\mathbf{k}_\ast^\top(\mathbf{K}+\sigma^2\mathbf{I})^{-1}\mathbf{y}$. The GP additionally provides a variance.
</details>

**Q2 (single).** The GP posterior variance at a test point depends on

- (A) the observed $y$ values (B) only the input locations, kernel and noise (C) the posterior mean (D) the number of test points

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $k_{\ast\ast}-\mathbf{k}_\ast^\top(\mathbf{K}+\sigma^2\mathbf{I})^{-1}\mathbf{k}_\ast$ contains no $\mathbf{y}$ (with hyperparameters fixed). Hyperparameters fitted to $\mathbf{y}$ bring in dependence indirectly.
</details>

**Q3 (single).** In a GP with ARD, a very large learned lengthscale for input $j$ suggests

- (A) input $j$ is the most important (B) input $j$ is nearly irrelevant (C) overfitting (D) numerical failure

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** As $\ell_j\to\infty$, $(x_j-x'_j)^2/\ell_j^2\to0$: the kernel ignores input $j$.
</details>

**Q4 (single).** The cost of exact GP training on $n$ points is dominated by

- (A) $O(n)$ (B) $O(n\log n)$ (C) $O(n^2)$ kernel evaluations (D) $O(n^3)$ Cholesky factorisation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.** Building $\mathbf{K}$ is $O(n^2d)$, but factorising it is $O(n^3)$, which dominates for large $n$.
</details>

**Q5 (single).** EI at a point with $\mu=f^+$ (mean equals the current best) and $s>0$ equals

- (A) 0 (B) $s\varphi(0)=s/\sqrt{2\pi}$ (C) $s/2$ (D) $\mu$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $z_0=0$: $\mathrm{EI}=0\cdot\Phi(0)+s\varphi(0)=s/\sqrt{2\pi}\approx0.399s$. Uncertainty alone gives positive EI.
</details>

**Q6 (multiple).** Valid kernels include

- (A) $k_1+k_2$ for valid $k_1,k_2$ (B) $k_1k_2$ (C) $k_1-k_2$ (D) $\exp(k_1)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Sums of PSD matrices are PSD; products by the Schur product theorem; $\exp(k)=\sum_m k^m/m!$ is a limit of non-negative combinations of products. (C) can fail: $k-2k=-k$ has negative eigenvalues.
</details>

**Q7 (multiple).** Including force observations in a GP potential

- (A) requires derivative kernels $\partial k$ and $\partial\partial'k$
- (B) adds $3N$ labels per configuration
- (C) is invalid because forces are not Gaussian
- (D) gives an energy model consistent with the forces it predicts

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Derivatives of a GP are jointly Gaussian with the GP (differentiation is linear), so (C) is false. Predicted forces are exact derivatives of the predicted energy, so the model is conservative (D).
</details>

**Q8 (multiple).** Titsias' sparse variational GP bound

- (A) is a lower bound on the exact log marginal likelihood
- (B) contains a trace penalty $\mathrm{tr}(\mathbf{K}-\mathbf{Q})/2\sigma^2$
- (C) treats inducing inputs as variational parameters, so moving them can only tighten the bound
- (D) costs $O(n^3)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Cost is $O(nm^2)$, not $O(n^3)$. Because $\mathbf{Z}$ parameterises $q$, optimising it reduces the KL gap to the true posterior.
</details>

---

## 15.10 Projects

!!! example "Project 15.1 — Closed-loop materials discovery (simulated)"
    Use a public materials dataset (e.g. band gaps or formation energies from Materials Project / Matbench) as an "oracle". Starting from 20 random compounds, run BO with a GP on composition descriptors to find the compound with the target property in as few queries as possible. Compare EI, UCB, Thompson sampling and random search over 20 seeds; report mean ± standard error of the number of queries to success.

!!! example "Project 15.2 — A GP interatomic potential with forces"
    For a small system (e.g. a Lennard-Jones cluster or a molecule with a cheap force field), fit a GP to energies only vs energies + forces using a permutation-invariant descriptor. Show the learning curves (force error vs number of configurations) and run a short MD with the GP potential to test energy conservation.

---

## 15.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **High-dimensional BO** (d > 100, e.g. molecules, protocols) | Trust regions, learned latent spaces (VAE + BO), additive/sparse structure, kernels on graphs and strings | NeurIPS, ICML, Digital Discovery |
| **BO for self-driving labs** with noise, constraints, batch and cost | Multi-fidelity, cost-aware and constrained acquisitions; real lab demonstrations | Nature, Science Advances, Nat. Commun. |
| **Uncertainty-aware ML potentials** for active learning | GP-like uncertainty in neural potentials (ensembles, last-layer GPs); stopping rules for active learning | npj Comput. Mater., J. Chem. Phys. |
| **Calibrated uncertainty under distribution shift** | Kernel choice, heteroscedastic noise, conformal wrappers for GPs (Chapter 30) | AISTATS, JMLR |

---

## 15.12 Summary

* A GP is a distribution over functions specified by a kernel; regression posteriors come from Gaussian conditioning.
* Fit hyperparameters by maximising the marginal likelihood (fit vs complexity in closed form).
* Kernels encode smoothness, periodicity, invariances and derivative information.
* Sparse/variational GPs scale; Bayesian optimisation turns GP uncertainty into efficient experiments.
