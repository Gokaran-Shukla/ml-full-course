# Chapter 28 — Deep learning theory

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Derive the neural tangent kernel (NTK), compute it in closed form for a two-layer ReLU network, and prove that wide networks train like kernel regression.
    2. Distinguish the lazy (kernel) regime from the feature-learning (mean-field / $\mu$P) regime and explain why parameterisation matters.
    3. Prove that gradient descent on underdetermined least squares converges to the minimum-norm solution, and explain implicit bias more generally.
    4. Derive and reproduce double descent with random-features regression.
    5. Describe loss-landscape facts (saddles, mode connectivity, edge of stability) and grokking, and know which questions remain open.

**Prerequisites:** Chapters 6, 10, 15, 16, 17, 27.

---

## 28.1 The neural tangent kernel

Let $f(\mathbf{x};\boldsymbol\theta)$ be a network trained by gradient flow on squared loss $L=\frac12\sum_i(f(\mathbf{x}_i)-y_i)^2$: $\dot{\boldsymbol\theta}=-\nabla_{\boldsymbol\theta}L=-\sum_i(f(\mathbf{x}_i)-y_i)\nabla_{\boldsymbol\theta}f(\mathbf{x}_i)$.

**Function-space dynamics.** By the chain rule, for any input $\mathbf{x}$:
$$
\frac{d}{dt}f(\mathbf{x})=\nabla_{\boldsymbol\theta}f(\mathbf{x})^\top\dot{\boldsymbol\theta}=-\sum_i\underbrace{\nabla_{\boldsymbol\theta}f(\mathbf{x})^\top\nabla_{\boldsymbol\theta}f(\mathbf{x}_i)}_{\Theta_t(\mathbf{x},\mathbf{x}_i)}(f(\mathbf{x}_i)-y_i).
$$
$\Theta_t$ is the **neural tangent kernel**. In general it changes during training. Jacot et al. (2018) proved that, in the infinite-width limit with **NTK parameterisation** (each layer's output scaled by $1/\sqrt{\text{width}}$), $\Theta_t$ (i) is deterministic at initialisation and (ii) stays constant during training.

**Consequence.** With $\Theta$ fixed and $\mathbf{u}(t)=f(X)-\mathbf{y}$ on the training set: $\dot{\mathbf{u}}=-\Theta(X,X)\mathbf{u}$, so $\mathbf{u}(t)=e^{-\Theta t}\mathbf{u}(0)$. Each eigen-direction of $\Theta(X,X)$ with eigenvalue $\lambda_k$ decays at rate $\lambda_k$: **spectral bias** — top-eigenvalue (smooth) functions are learned first. At $t\to\infty$ (if $\Theta(X,X)\succ0$), integrating the test-point equation gives
$$
f_\infty(\mathbf{x})=f_0(\mathbf{x})+\Theta(\mathbf{x},X)\Theta(X,X)^{-1}(\mathbf{y}-f_0(X)),
$$
i.e. **kernel regression with the NTK** (Chapter 15's GP mean with zero noise), plus the initial function.

**Why the kernel freezes (two-layer sketch).** $f(\mathbf{x})=\frac{1}{\sqrt m}\sum_{j=1}^ma_j\sigma(\mathbf{w}_j^\top\mathbf{x})$.
1. $\partial f/\partial a_j=\sigma(\mathbf{w}_j^\top\mathbf{x})/\sqrt m$ and $\partial f/\partial\mathbf{w}_j=a_j\sigma'(\mathbf{w}_j^\top\mathbf{x})\mathbf{x}/\sqrt m$: each is $O(1/\sqrt m)$.
2. $\Theta$ is a sum of $m$ terms each $O(1/m)$: by the law of large numbers it concentrates on its expectation, with fluctuations $O(1/\sqrt m)$.
3. Training moves $f$ by $O(1)$. Since each gradient is $O(1/\sqrt m)$, each individual weight moves by $O(1/\sqrt m)$; the relative change $\|\Delta\boldsymbol\theta\|/\|\boldsymbol\theta\|\to0$ and so does the change of $\Theta$. The network is effectively linear in its parameters: $f(\boldsymbol\theta)\approx f(\boldsymbol\theta_0)+\nabla f(\boldsymbol\theta_0)^\top(\boldsymbol\theta-\boldsymbol\theta_0)$.

**Closed form for ReLU, two layers** ($\mathbf{w}_j\sim\mathcal{N}(0,\mathbf{I})$, $a_j\sim\mathcal{N}(0,1)$). Let $\theta$ be the angle between $\mathbf{x},\mathbf{x}'$. $(u,v)=(\mathbf{w}^\top\mathbf{x},\mathbf{w}^\top\mathbf{x}')$ is a bivariate Gaussian. Two standard integrals (arc-cosine kernels, Cho & Saul 2009):
* $\mathbb{E}[\mathbb{1}(u>0)\mathbb{1}(v>0)]=\frac{\pi-\theta}{2\pi}$. *Proof:* by rotational symmetry, $\mathbf{w}$'s projection onto the plane of $\mathbf{x},\mathbf{x}'$ has uniform direction; both inner products are positive iff that direction lies in the intersection of two half-planes, an arc of angle $\pi-\theta$ out of $2\pi$.
* $\mathbb{E}[\mathrm{relu}(u)\mathrm{relu}(v)]=\frac{\|\mathbf{x}\|\|\mathbf{x}'\|}{2\pi}(\sin\theta+(\pi-\theta)\cos\theta)$ (integrate $r^2\cos\phi\cos(\phi-\theta)$ in polar coordinates over the same arc with the radial density of a 2D Gaussian; $\mathbb{E}r^2=2$).
Summing the two parameter groups:
$$
\Theta(\mathbf{x},\mathbf{x}')=\frac{\|\mathbf{x}\|\|\mathbf{x}'\|}{2\pi}\big(\sin\theta+(\pi-\theta)\cos\theta\big)+\mathbf{x}^\top\mathbf{x}'\,\frac{\pi-\theta}{2\pi}\cdot\mathbb{E}a^2 .
$$
The lab checks this against finite-width empirical NTKs.

---

## 28.2 Lazy versus feature learning

The NTK limit is a kernel method: features are frozen at initialisation, so the network **cannot learn representations**. Yet representation learning is why deep learning works (transfer, Chapter 24). Chizat & Bach called the NTK regime **lazy training**: it arises whenever the output scale is large relative to how much weights must move.

**Mean-field parameterisation.** Use $f=\frac1m\sum_ja_j\sigma(\mathbf{w}_j^\top\mathbf{x})$ (scale $1/m$, not $1/\sqrt m$). Then the network is an average over a distribution $\rho$ of neurons: $f=\int a\,\sigma(\mathbf{w}^\top\mathbf{x})\,d\rho(a,\mathbf{w})$, and gradient flow becomes a **Wasserstein gradient flow** on $\rho$ (Mei–Montanari–Nguyen, Chizat–Bach, Rotskoff–Vanden-Eijnden). Neurons move by $O(1)$ and features are learned; global convergence holds under conditions for two layers.

**$\mu$P (maximal update parameterisation).** Yang & Hu classified parameterisations by how updates scale with width and identified the unique one in which every layer learns features maximally and stably as width $\to\infty$. Practical payoff: **hyperparameter transfer** — tune learning rates on a small model and reuse them at large width (μTransfer). This is now standard in LLM pretraining.

**How to tell which regime you are in.** Measure the relative weight change $\|\boldsymbol\theta_T-\boldsymbol\theta_0\|/\|\boldsymbol\theta_0\|$ and the change of the empirical NTK during training; in the lazy regime both shrink like $1/\sqrt m$ (lab).

---

## 28.3 Implicit bias of gradient descent

Overparameterised models have many zero-training-loss solutions. **Which one** optimisation finds determines generalisation.

**Theorem (least squares).** Let $X\in\mathbb{R}^{n\times d}$, $d>n$, rank $n$. Gradient descent on $\frac12\|X\mathbf{w}-\mathbf{y}\|^2$ from $\mathbf{w}_0=0$ with small enough step converges to the minimum-norm interpolant $\mathbf{w}^\dagger=X^\top(XX^\top)^{-1}\mathbf{y}$.
*Proof.*
1. Every gradient $X^\top(X\mathbf{w}-\mathbf{y})$ lies in the row space $\mathcal{R}=\mathrm{range}(X^\top)$. Starting at $0\in\mathcal{R}$, all iterates stay in $\mathcal{R}$.
2. Restricted to $\mathcal{R}$, the problem is strongly convex (the Hessian $X^\top X$ is positive definite on $\mathcal{R}$), so GD with step $<2/\lambda_{\max}$ converges to the unique minimiser in $\mathcal{R}$, which interpolates since $X$ has full row rank.
3. Any interpolant is $\mathbf{w}^\dagger+\mathbf{v}$ with $\mathbf{v}\in\ker X=\mathcal{R}^\perp$; $\|\mathbf{w}^\dagger+\mathbf{v}\|^2=\|\mathbf{w}^\dagger\|^2+\|\mathbf{v}\|^2$, minimised at $\mathbf{v}=0$. The unique interpolant in $\mathcal{R}$ is $\mathbf{w}^\dagger$ (check: $X\mathbf{w}^\dagger=\mathbf{y}$ and $\mathbf{w}^\dagger\in\mathcal{R}$). ∎
Starting from $\mathbf{w}_0\neq0$ gives the interpolant closest to $\mathbf{w}_0$ — exactly the NTK's "$f_0$ plus correction".

**Other implicit biases.**
* Logistic loss on separable data: GD direction converges to the **max-margin** (hard SVM) solution, at rate $1/\log t$ (Soudry et al. 2018).
* Diagonal linear networks $\mathbf{w}=\mathbf{u}\odot\mathbf{u}-\mathbf{v}\odot\mathbf{v}$ with small initialisation: GD approximates the **minimum-$\ell_1$** (sparse) interpolant; large initialisation gives $\ell_2$ — the lazy/rich transition in miniature (Woodworth et al. 2020).
* Matrix factorisation: small init biases toward **low rank** (nuclear-norm-like).
* SGD noise and large learning rates bias toward **flat** minima (linked to PAC-Bayes, Chapter 27).

---

## 28.4 Double descent

Classical theory predicts a U-shaped test error vs model size. Modern models show **double descent**: error rises to a peak at the **interpolation threshold** (parameters ≈ samples) and then falls again (Belkin et al. 2019).

**Random features model.** Features $\boldsymbol\phi(\mathbf{x})=\mathrm{relu}(W\mathbf{x})\in\mathbb{R}^p$ with random fixed $W$; fit the min-norm least-squares solution $\boldsymbol\beta=\Phi^+\mathbf{y}$.
* $p<n$: ordinary least squares. As $p\uparrow n$, $\Phi$ becomes square and its smallest singular value $s_{\min}\to0$ (random matrix theory: for an $n\times p$ matrix with iid entries, $s_{\min}\approx\sqrt n-\sqrt p$).
* Variance of the estimate scales like $\sigma^2\sum_k1/s_k^2$: it **blows up** near $p=n$ because the model must fit noise exactly using an ill-conditioned basis.
* $p>n$: many interpolants; min-norm picks the smallest, and as $p$ grows $s_{\min}\approx\sqrt p-\sqrt n$ grows again, the norm shrinks, and variance falls. Extra parameters act as implicit regularisation.
Exact asymptotic formulas exist (Hastie, Montanari, Rosset & Tibshirani 2022; Mei & Montanari) — derived with random matrix theory and statistical-physics replica methods. Ridge regularisation with tuned $\lambda$ removes the peak — a practical lesson: double descent is a symptom of under-regularised interpolation.

**Benign overfitting.** Interpolating noisy data can still be near-optimal if the data covariance has many small directions that absorb the noise harmlessly (Bartlett et al. 2020).

---

## 28.5 Loss landscapes, edge of stability, grokking

* **Saddles, not bad minima.** In high dimension most critical points with high loss are saddles (a random Hessian has mixed signs); for some overparameterised models (e.g. deep linear networks, wide networks) all local minima are global.
* **Mode connectivity.** Independently trained solutions can be joined by low-loss curves; after permutation alignment, often by straight lines (linear mode connectivity), which enables weight averaging and model merging.
* **Edge of stability.** For GD with step $\eta$ on a quadratic, stability requires sharpness $\lambda_{\max}(\nabla^2L)<2/\eta$ (Chapter 6). In practice, sharpness rises during training until it hovers at $2/\eta$ while loss still decreases non-monotonically (Cohen et al. 2021): training self-stabilises — classical step-size theory does not describe it.
* **Grokking.** On small algorithmic tasks (e.g. modular addition) networks first memorise (train acc 100%, test at chance) and much later, under weight decay, suddenly generalise. Mechanistic analyses show the network gradually builds a Fourier-feature circuit while weight decay erodes the memorising solution (Nanda et al. 2023); it is a slow transition from lazy to rich learning.
* **Scaling laws** (Chapter 26) are empirical power laws; theories link exponents to the spectrum of the data (kernel learning curves) and to the intrinsic dimension of the data manifold — an active, physics-flavoured research area.

---

## 28.6 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

# 1) Empirical NTK of a 2-layer ReLU net (NTK scaling) vs the analytic arc-cosine formula
def ntk_analytic(x, xp):
    nx, nxp = np.linalg.norm(x), np.linalg.norm(xp)
    c = np.clip(x @ xp / (nx * nxp), -1, 1); th = np.arccos(c)
    return nx * nxp / (2 * np.pi) * (np.sin(th) + (np.pi - th) * c) + (x @ xp) * (np.pi - th) / (2 * np.pi)

def ntk_empirical(x, xp, m, rng):
    W = rng.normal(size=(m, len(x))); a = rng.normal(size=m)
    u, v = W @ x, W @ xp
    grad_a = (np.maximum(u, 0) * np.maximum(v, 0)).sum() / m
    grad_w = (a ** 2 * (u > 0) * (v > 0)).sum() * (x @ xp) / m
    return grad_a + grad_w

x = np.array([1.0, 0.0, 0.5]); xp = np.array([0.3, 1.0, -0.2])
print(f"analytic NTK: {ntk_analytic(x, xp):.4f}")
for m in [10, 100, 1000, 10000, 100000]:
    vals = [ntk_empirical(x, xp, m, rng) for _ in range(50)]
    print(f"m={m:6d}: mean {np.mean(vals):.4f}  std {np.std(vals):.4f}")

# 2) Lazy training: relative weight change shrinks like 1/sqrt(m)
n, d = 20, 3
X = rng.normal(size=(n, d)); X /= np.linalg.norm(X, axis=1, keepdims=True); y = np.sin(3 * X[:, 0])
for m in [50, 200, 800, 3200]:
    W = rng.normal(size=(m, d)); a = rng.normal(size=m); W0, a0 = W.copy(), a.copy()
    lr = 0.5
    for _ in range(2000):
        H = X @ W.T; A = np.maximum(H, 0)
        f = A @ a / np.sqrt(m); r = f - y
        ga = A.T @ r / np.sqrt(m)
        gW = ((r[:, None] * (H > 0)) * a[None, :]).T @ X / np.sqrt(m)
        a -= lr * ga / n; W -= lr * gW / n
    rel = np.sqrt(np.sum((W - W0) ** 2) + np.sum((a - a0) ** 2)) / np.sqrt(np.sum(W0 ** 2) + np.sum(a0 ** 2))
    print(f"m={m:5d}: train MSE {np.mean(r ** 2):.2e}  relative weight change {rel:.4f}  x sqrt(m) = {rel * np.sqrt(m):.2f}")
# rel * sqrt(m) settles to a constant (about 3) as m grows: the 1/sqrt(m) law; small widths are not yet lazy.

# 3) Implicit bias: GD from zero on underdetermined least squares -> minimum-norm solution
A = rng.normal(size=(10, 50)); b = rng.normal(size=10)
w = np.zeros(50)
for _ in range(20000):
    w -= 0.01 * A.T @ (A @ w - b)
w_dag = np.linalg.pinv(A) @ b
print(f"GD residual {np.linalg.norm(A @ w - b):.1e}, distance to min-norm {np.linalg.norm(w - w_dag):.1e}")

# 4) Double descent with random ReLU features (min-norm least squares), n = 100 training points
n_tr, n_te, d = 100, 2000, 10
beta_true = rng.normal(size=d) / np.sqrt(d)
Xtr = rng.normal(size=(n_tr, d)); Xte = rng.normal(size=(n_te, d))
ytr = Xtr @ beta_true + 0.5 * rng.normal(size=n_tr); yte = Xte @ beta_true
for p in [20, 50, 80, 95, 100, 105, 120, 200, 400, 1600]:
    errs = []
    for _ in range(20):
        Wf = rng.normal(size=(p, d)) / np.sqrt(d)
        Ftr, Fte = np.maximum(Xtr @ Wf.T, 0), np.maximum(Xte @ Wf.T, 0)
        coef = np.linalg.pinv(Ftr) @ ytr
        errs.append(np.mean((Fte @ coef - yte) ** 2))
    print(f"p={p:5d}: median test MSE {np.median(errs):8.3f}")
```

---

## 28.7 Worked problems

**Problem 1.** Show that for a model linear in its parameters, $f=\boldsymbol\phi(\mathbf{x})^\top\boldsymbol\theta$, the NTK is constant and equals $\boldsymbol\phi(\mathbf{x})^\top\boldsymbol\phi(\mathbf{x}')$.
*Solution.* $\nabla_{\boldsymbol\theta}f=\boldsymbol\phi(\mathbf{x})$, independent of $\boldsymbol\theta$, so $\Theta=\boldsymbol\phi(\mathbf{x})^\top\boldsymbol\phi(\mathbf{x}')$ at all times. Wide networks in NTK scaling behave like this model with $\boldsymbol\phi=\nabla_{\boldsymbol\theta}f(\cdot;\boldsymbol\theta_0)$.

**Problem 2.** Under gradient flow with constant NTK, how long does it take to reduce the training error component along an eigenvector with eigenvalue $\lambda$ by a factor $e$?
*Solution.* $u_k(t)=e^{-\lambda t}u_k(0)$, so time $1/\lambda$. Small-eigenvalue (high-frequency) components take longest — spectral bias explains why networks fit smooth functions first and noise last, which is why early stopping helps.

**Problem 3.** Why does ridge regression with optimal $\lambda$ have no double-descent peak?
*Solution.* Ridge replaces $1/s_k$ by $s_k/(s_k^2+\lambda)\le1/(2\sqrt\lambda)$; small singular values near the threshold no longer amplify noise, so the variance stays bounded and the test error curve becomes monotone in $p$ for well-tuned $\lambda$ (proved for isotropic settings by Nakkiran et al. 2021).

---

## 28.8 Quiz

**Q1 (single).** In the infinite-width NTK limit, training a network by gradient flow on squared loss is equivalent to

- (A) training only the last layer (B) kernel regression with a fixed kernel (the NTK), started from $f_0$ (C) a Bayesian posterior over weights (D) PCA of the data

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The kernel stays constant, the function-space ODE is linear and its solution at $t\to\infty$ is $f_0+\Theta(\mathbf{x},X)\Theta(X,X)^{-1}(\mathbf{y}-f_0(X))$. (A) would give the NNGP/conjugate kernel, not the NTK; (C) holds only for the NNGP with Bayesian inference.
</details>

**Q2 (single).** With NTK parameterisation, as width $m$ grows the relative change of the weights during training

- (A) grows like $\sqrt m$ (B) stays constant (C) shrinks like $1/\sqrt m$ (D) is exactly zero for all $m$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Each gradient entry is $O(1/\sqrt m)$; the lab shows $\text{rel}\times\sqrt m$ roughly constant.
</details>

**Q3 (single).** Gradient descent from zero on underdetermined least squares converges to

- (A) a random interpolant (B) the minimum-$\ell_1$ interpolant (C) the minimum-$\ell_2$ interpolant (D) the ridge solution with $\lambda=1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Iterates stay in the row space, and the unique interpolant there is $X^\top(XX^\top)^{-1}\mathbf{y}$.
</details>

**Q4 (single).** The double-descent peak in min-norm random-features regression occurs when

- (A) $p\ll n$ (B) $p\approx n$ (C) $p\gg n$ (D) the noise is zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The feature matrix is square and ill-conditioned, so the smallest singular values amplify label noise. With zero noise (D) the peak largely disappears.
</details>

**Q5 (single).** The main reason the NTK regime cannot fully explain deep learning is that

- (A) the NTK is not positive definite (B) features do not change, so no representation learning occurs (C) wide networks cannot interpolate (D) the NTK cannot be computed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Lazy networks are kernel machines; transfer learning and the success of finite-width networks over their NTKs point to feature learning.
</details>

**Q6 (multiple).** Which are known implicit biases?

- (A) logistic loss on separable data → max-margin direction (B) diagonal linear networks with small init → sparse solutions (C) matrix factorisation with small init → low rank (D) GD always finds the maximum-norm solution

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (D) is the opposite of the least-squares result.
</details>

**Q7 (multiple).** About $\mu$P and mean-field parameterisation

- (A) neurons move by $O(1)$ so features are learned (B) they enable hyperparameter transfer across widths (C) they are identical to NTK parameterisation (D) the two-layer mean-field limit is a Wasserstein gradient flow over neuron distributions

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** They differ from NTK scaling precisely in how outputs and learning rates scale with width.
</details>

**Q8 (multiple).** True statements about loss landscapes and training dynamics

- (A) Sharpness during full-batch GD often rises to about $2/\eta$ and hovers there. (B) In high dimensions, most high-loss critical points are saddles. (C) Grokking is delayed generalisation after memorisation, often aided by weight decay. (D) Mode connectivity shows that all minima have identical weights.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Connected minima have different weights joined by low-loss paths.
</details>

---

## 28.9 Projects

!!! example "Project 28.1 — Lazy-to-rich transition in a physics model"
    Train two-layer networks on a physical regression task (e.g. a 1D potential energy surface) with a scale parameter $\alpha$ multiplying the output ($f=\alpha\,g(\boldsymbol\theta)$, learning rate $\propto1/\alpha^2$). For several widths and $\alpha$, measure kernel change, weight change, learned features (first-layer weight histograms) and test error. Map the phase diagram and compare with the NTK prediction.

!!! example "Project 28.2 — Double descent and its cure"
    Reproduce double descent in (a) random features, (b) small MLPs as a function of width, and (c) as a function of training epochs. Show how label noise, ridge regularisation and early stopping change the peak. Fit the asymptotic random-features formula (from Mei & Montanari) to your curves.

---

## 28.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Theory of feature learning at finite width** | Perturbative corrections to NTK ($1/m$ expansions, Roberts–Yaida), dynamical mean-field theory, single-index models | NeurIPS, COLT, PRX |
| **Origin of scaling-law exponents** | Spectral learning curves, data manifold dimension, solvable models | ICML, PRL, JSTAT |
| **Edge of stability and adaptive optimisers** | Self-stabilisation analysis, central-flow approximations | ICLR, NeurIPS |
| **Grokking and emergence** | Phase-transition analysis, mechanistic interpretability (Chapter 31) | ICLR, NeurIPS |
| **Statistical-physics methods for learning** | Replica/cavity methods, random matrix theory for deep nets | PRE, JSTAT, NeurIPS |

---

## 28.11 Summary

* The NTK governs function-space dynamics; at infinite width with NTK scaling it is fixed and training equals kernel regression.
* Lazy training lacks feature learning; mean-field and $\mu$P scalings keep features moving and allow hyperparameter transfer.
* Optimisation picks among interpolants (min-norm, max-margin, sparse, low-rank) — implicit bias drives generalisation.
* Double descent, benign overfitting, edge of stability and grokking show where classical intuitions fail and theory is still being built.
