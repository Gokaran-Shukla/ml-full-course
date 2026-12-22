# Chapter 17 — Training deep networks in practice

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Derive Xavier and He initialisation from variance propagation.
    2. Explain vanishing/exploding gradients and why residual connections and normalisation fix them.
    3. Derive the batch-normalisation backward pass and compare BatchNorm, LayerNorm and RMSNorm.
    4. Use dropout, weight decay, data augmentation, early stopping and label smoothing, and explain each as regularisation.
    5. Choose learning-rate schedules, warm-up, batch size and mixed precision; debug a training run systematically.

**Prerequisites:** Chapters 6, 16.

---

## 17.1 Initialisation from variance propagation

Consider layer $z_i=\sum_{j=1}^{n_{\text{in}}}W_{ij}h_j$ with i.i.d. zero-mean weights of variance $v$, independent of the inputs.

**Forward.**
1. $\mathbb{E}[z_i]=\sum_j\mathbb{E}[W_{ij}]\mathbb{E}[h_j]=0$.
2. $\mathrm{Var}(z_i)=\sum_j\mathbb{E}[W_{ij}^2h_j^2]=n_{\text{in}}\,v\,\mathbb{E}[h^2]$ (independence; cross terms vanish because $\mathbb{E}[W_{ij}W_{ik}]=0$ for $j\ne k$).
3. **tanh / linear regime:** $h\approx z$ near 0, so $\mathbb{E}[h^2]\approx\mathrm{Var}(z^{\text{prev}})$. Keeping variance constant needs $n_{\text{in}}v=1$.
4. **ReLU:** if $z$ is symmetric, $\mathbb{E}[\mathrm{ReLU}(z)^2]=\frac12\mathbb{E}[z^2]$ (half the mass is zeroed, the other half unchanged). So $\mathrm{Var}(z^{(\ell)})=\frac12n_{\text{in}}v\,\mathrm{Var}(z^{(\ell-1)})$; constant variance needs $v=2/n_{\text{in}}$ — **He (Kaiming) initialisation**.

**Backward.** By the same argument on $\boldsymbol\delta^{(\ell)}=(\mathbf{W}^\top\boldsymbol\delta^{(\ell+1)})\odot\sigma'$, constant gradient variance needs $n_{\text{out}}v=1$ (linear) or $n_{\text{out}}v=2$ (ReLU). **Xavier/Glorot** compromises: $v=\frac{2}{n_{\text{in}}+n_{\text{out}}}$.

**Consequence.** With $v$ off by a factor $c$, activations scale like $c^{L/2}$ after $L$ layers: $c=1.1$ and $L=100$ gives $1.1^{50}\approx117$. Deep networks are exponentially sensitive to initialisation — the same instability as products of random matrices (Lyapunov exponents). "Dynamical isometry" (orthogonal init, all singular values of the input–output Jacobian near 1) goes further and enables training of 10,000-layer plain CNNs.

---

## 17.2 Residual connections

A residual block computes $\mathbf{h}^{(\ell+1)}=\mathbf{h}^{(\ell)}+F_\ell(\mathbf{h}^{(\ell)})$. The Jacobian is
$$
\frac{\partial\mathbf{h}^{(L)}}{\partial\mathbf{h}^{(\ell)}}=\prod_{k=\ell}^{L-1}\left(\mathbf{I}+\frac{\partial F_k}{\partial\mathbf{h}^{(k)}}\right).
$$
Expanding the product, it contains the identity term $\mathbf{I}$, so gradients have a direct path to every layer and cannot vanish multiplicatively. If each $\partial F_k$ is small (scale like $1/L$, e.g. by zero-initialising the last layer of each branch, or scaling branches by $1/L$; $1/\sqrt L$ suffices when branch outputs have zero mean), the product stays near $\mathbf{I}$ even for $L\to\infty$. A residual network is an Euler discretisation of an ODE $\dot{\mathbf{h}}=F(\mathbf{h},t)$, which motivates neural ODEs (Chapter 34).

---

## 17.3 Normalisation layers

**BatchNorm (training mode).** For a feature with minibatch values $x_1,\dots,x_B$:
$\mu=\frac1B\sum x_i$, $\sigma^2=\frac1B\sum(x_i-\mu)^2$, $\hat x_i=(x_i-\mu)/\sqrt{\sigma^2+\epsilon}$, $y_i=\gamma\hat x_i+\beta$. At test time use running averages of $\mu,\sigma^2$.

**Backward pass, derived.** Let $g_i=\partial\mathcal{L}/\partial y_i$ and $s=\sqrt{\sigma^2+\epsilon}$.
1. $\partial\mathcal{L}/\partial\gamma=\sum g_i\hat x_i$, $\partial\mathcal{L}/\partial\beta=\sum g_i$.
2. $\partial\mathcal{L}/\partial\hat x_i=\gamma g_i=:\hat g_i$.
3. $\hat x_i$ depends on $x_j$ through $x_i$, $\mu$ and $\sigma^2$: $\frac{\partial\hat x_i}{\partial x_j}=\frac1s\left(\delta_{ij}-\frac1B\right)-\frac{(x_i-\mu)}{2s^3}\frac{\partial\sigma^2}{\partial x_j}$ and $\frac{\partial\sigma^2}{\partial x_j}=\frac2B(x_j-\mu)$ (the $\mu$-derivative term sums to zero because $\sum(x_i-\mu)=0$).
4. Therefore $\frac{\partial\hat x_i}{\partial x_j}=\frac1s\left(\delta_{ij}-\frac1B-\frac1B\hat x_i\hat x_j\right)$.
5. Summing, $\boxed{\frac{\partial\mathcal{L}}{\partial x_j}=\frac{1}{s}\left(\hat g_j-\frac1B\sum_i\hat g_i-\frac{\hat x_j}{B}\sum_i\hat g_i\hat x_i\right)}$.
The gradient is projected to be orthogonal to $\mathbf{1}$ and to $\hat{\mathbf{x}}$: BatchNorm removes the components of the gradient that would only shift or rescale the batch, which it would undo anyway.

**Why it helps.** It makes the loss invariant to the scale of incoming weights, $\mathcal{L}(c\mathbf{W})=\mathcal{L}(\mathbf{W})$, which means $\nabla\mathcal{L}\perp\mathbf{W}$ and the effective learning rate is $\eta/\|\mathbf{W}\|^2$; with weight decay this reaches an equilibrium. It also smooths the loss landscape (smaller effective gradient Lipschitz constant) and permits larger learning rates.

**Drawbacks.** Depends on batch statistics: breaks for small batches, sequences, and makes examples interact (a privacy and data-leakage concern; also problematic for physics models where predictions must not depend on other systems in the batch).

**LayerNorm** normalises over features of each example (no batch dependence), the default in transformers. **RMSNorm** drops the mean subtraction: $y=\gamma\odot\mathbf{x}/\sqrt{\frac1d\sum x_j^2+\epsilon}$, cheaper and equally effective in LLMs. **GroupNorm** for small-batch vision. **Pre-norm** ($\mathbf{h}+F(\mathrm{LN}(\mathbf{h}))$) keeps a clean identity path and trains deep transformers stably; post-norm needs warm-up.

---

## 17.4 Regularisation

| Technique | Mechanism | Interpretation |
|---|---|---|
| Weight decay $\frac\lambda2\|\mathbf{w}\|^2$ | shrink weights | Gaussian prior (MAP, Chapter 8); with normalisation, controls effective LR |
| Dropout (rate $p$) | zero units at random, scale survivors by $1/(1-p)$ | approximate ensemble of $2^m$ subnetworks; in linear regression equals data-dependent ridge |
| Data augmentation | train on transformed inputs | encodes invariances; a prior on functions |
| Early stopping | stop at minimum validation loss | for GD on least squares, ≈ ridge with $\lambda\sim1/(\eta t)$ |
| Label smoothing | target $(1-\epsilon)\mathbf{y}+\epsilon/K$ | penalises over-confident logits; improves calibration |
| Mixup | train on convex combos of inputs and labels | linear behaviour between examples |

**Dropout = ridge in linear regression (proof).** Prediction $\hat y=\sum_j w_j\frac{m_j}{1-p}x_j$, $m_j\sim\mathrm{Bernoulli}(1-p)$.
1. $\mathbb{E}[\hat y]=\mathbf{w}^\top\mathbf{x}$ (the $1/(1-p)$ scaling makes it unbiased).
2. $\mathrm{Var}(\hat y)=\sum_jw_j^2x_j^2\frac{\mathrm{Var}(m_j)}{(1-p)^2}=\frac{p}{1-p}\sum_jw_j^2x_j^2$.
3. $\mathbb{E}[(y-\hat y)^2]=(y-\mathbf{w}^\top\mathbf{x})^2+\frac{p}{1-p}\sum_jw_j^2x_j^2$.
Summing over data, the penalty is $\frac{p}{1-p}\sum_jw_j^2\sum_ix_{ij}^2$: ridge scaled by each feature's energy.

**Early stopping ≈ ridge (sketch).** GD on $\frac12\|\mathbf{X}\mathbf{w}-\mathbf{y}\|^2$ from $\mathbf{w}_0=0$, in the eigenbasis of $\mathbf{X}^\top\mathbf{X}$ (eigenvalues $s_j$): $w_j(t)=(1-(1-\eta s_j)^t)w_j^{\text{OLS}}$. Ridge gives $\frac{s_j}{s_j+\lambda}w_j^{\text{OLS}}$. Both shrink small-eigenvalue directions; for $\eta s_jt\ll1$, $1-(1-\eta s_j)^t\approx\eta s_jt\approx\frac{s_j}{s_j+1/(\eta t)}$.

---

## 17.5 Learning rate, batch size, precision

**Schedules.** Warm-up (linear from ~0 over the first 1–5% of steps) prevents early divergence when Adam's second-moment estimates are poor and with post-norm. Then cosine decay $\eta_t=\eta_{\min}+\frac12(\eta_{\max}-\eta_{\min})(1+\cos(\pi t/T))$, or "warm-up–stable–decay" for open-ended training. **LR range test:** increase $\eta$ exponentially over a short run; pick a value about 10× below where loss blows up.

**Batch size.** SGD noise scale $\propto\eta/B$ (Chapter 6). Up to a **critical batch size** $B_{\text{crit}}\approx\mathrm{tr}(\boldsymbol\Sigma)/\|\nabla\mathcal{L}\|^2$ (the gradient noise scale), doubling $B$ and the LR halves the number of steps (linear scaling rule); beyond it returns diminish.

**Mixed precision.** Compute in bf16/fp16, keep a fp32 master copy of weights and accumulate reductions in fp32. fp16 has a narrow exponent range: use dynamic **loss scaling** (multiply the loss by $S$, unscale gradients, skip steps with overflow). bf16 has fp32's exponent range and rarely needs scaling. Gradient clipping by global norm ($\mathbf{g}\leftarrow\mathbf{g}\min(1,c/\|\mathbf{g}\|)$) guards against spikes.

---

## 17.6 A debugging protocol

1. **Overfit one batch.** Loss should go to ~0; if not, there is a bug (labels, loss, gradients).
2. **Check initial loss.** For $K$ balanced classes it should be $\approx\log K$; far higher means bad init or scaling.
3. **Gradient check** small models (Chapter 16).
4. **Monitor** per-layer activation and gradient norms, update/weight ratio (≈$10^{-3}$ per step is healthy), fraction of dead ReLUs, learning rate.
5. **Baselines.** Compare with a linear model and a gradient-boosted tree (Chapter 11); deep nets that lose to them on tabular data are common.
6. **Change one thing at a time**, fix seeds, report mean ± std over ≥3 seeds (Chapter 33).

---

## 17.7 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

# 1) Activation scale through 50 ReLU layers under three initialisations
def prop(L, n, v, residual=False, x=None):
    h = rng.normal(size=(256, n)) if x is None else x
    for _ in range(L):
        W = rng.normal(0, np.sqrt(v), (n, n))
        z = h @ W.T
        h = h + np.maximum(z, 0) / L if residual else np.maximum(z, 0)
    return np.sqrt((h**2).mean())
n = 256
for name, v in [("too small (1/n)", 1 / n), ("He (2/n)", 2 / n), ("too large (3/n)", 3 / n)]:
    print(f"{name:16s} RMS activation after 50 layers: {prop(50, n, v):.3e}")
print(f"residual, branches scaled by 1/L, v=2/n:     {prop(50, n, 2 / n, residual=True):.3e}")

# 2) BatchNorm backward: analytic formula vs finite differences
B = 8
x = rng.normal(size=B); g = rng.normal(size=B); gamma, eps = 1.7, 1e-5
def bn_loss(x):
    mu, var = x.mean(), x.var()
    xh = (x - mu) / np.sqrt(var + eps)
    return np.sum(g * (gamma * xh))
mu, var = x.mean(), x.var(); s = np.sqrt(var + eps); xh = (x - mu) / s
gh = gamma * g
analytic = (gh - gh.mean() - xh * (gh * xh).mean()) / s
num = np.array([(bn_loss(x + 1e-6 * np.eye(B)[j]) - bn_loss(x - 1e-6 * np.eye(B)[j])) / 2e-6 for j in range(B)])
print("BatchNorm backward max error:", np.abs(analytic - num).max())
print("gradient . 1 and gradient . x_hat (zero up to the eps term):", round(analytic.sum(), 8), round(analytic @ xh, 4))

# 3) Dropout in linear regression equals a data-dependent ridge penalty
n_, d_, p = 400, 5, 0.3
Xd = rng.normal(size=(n_, d_)) * np.array([1, 2, 0.5, 1, 3]); w = rng.normal(size=d_)
yd = Xd @ w + 0.1 * rng.normal(size=n_)
M = rng.random((20000, n_, d_)) > p   # Monte Carlo over masks (vectorised)
pred = ((Xd * M) / (1 - p)) @ w
mc = ((yd - pred)**2).sum(1).mean()
closed = ((yd - Xd @ w)**2).sum() + p / (1 - p) * (w**2 * (Xd**2).sum(0)).sum()
print(f"dropout expected loss: Monte Carlo {mc:.1f}  closed form {closed:.1f}")
```

---

## 17.8 Worked problems

**Problem 1.** A layer has $n_{\text{in}}=512$, ReLU. What standard deviation should the weights have?
*Solution.* He: $v=2/512$, std $=\sqrt{2/512}=0.0625$.

**Problem 2.** Show that if $\mathcal{L}(c\mathbf{W})=\mathcal{L}(\mathbf{W})$ for all $c>0$, then $\mathbf{W}\cdot\nabla\mathcal{L}=0$.
*Solution.* Differentiate $\mathcal{L}(c\mathbf{W})$ with respect to $c$ at $c=1$: $\frac{d}{dc}\mathcal{L}(c\mathbf{W})=\nabla\mathcal{L}(c\mathbf{W})\cdot\mathbf{W}$; the left side is 0 because the function of $c$ is constant. Hence GD without weight decay only grows $\|\mathbf{W}\|$: $\|\mathbf{W}-\eta\mathbf{g}\|^2=\|\mathbf{W}\|^2+\eta^2\|\mathbf{g}\|^2$.

**Problem 3.** Loss at initialisation is 9.2 for a 10-class classifier. What is wrong?
*Solution.* Expected $\log10\approx2.30$. Logits are far too large (bad init, missing normalisation, or input not scaled); the model is confidently wrong at start.

---

## 17.9 Quiz

**Q1 (single).** He initialisation sets weight variance to

- (A) $1/n_{\text{in}}$ (B) $2/n_{\text{in}}$ (C) $2/(n_{\text{in}}+n_{\text{out}})$ (D) $1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** ReLU halves the second moment, so $n_{\text{in}}v/2=1$. (A) is LeCun for linear/SELU, (C) Xavier.
</details>

**Q2 (single).** Residual connections prevent vanishing gradients because the layer Jacobian is

- (A) zero (B) $\mathbf{I}+\partial F/\partial\mathbf{h}$, containing an identity path (C) orthogonal (D) diagonal

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Expanding the product of $(\mathbf{I}+\mathbf{J}_k)$ yields $\mathbf{I}$ plus higher-order terms; the identity term carries gradient undiminished.
</details>

**Q3 (single).** The BatchNorm input gradient is orthogonal to

- (A) the weights (B) the all-ones vector and the normalised activations (C) the labels (D) nothing in particular

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** From the boxed formula, $\sum_j\partial\mathcal{L}/\partial x_j=0$ and $\sum_j\hat x_j\partial\mathcal{L}/\partial x_j=0$ (using $\sum\hat x_j=0$, $\sum\hat x_j^2=B$). Verified numerically in the lab.
</details>

**Q4 (single).** Which normalisation does not depend on other examples in the batch?

- (A) BatchNorm (B) LayerNorm (C) both (D) neither

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** LayerNorm (and RMSNorm, GroupNorm) normalise within one example.
</details>

**Q5 (single).** For linear regression, dropout with rate $p$ adds a penalty

- (A) $p\|\mathbf{w}\|_1$ (B) $\frac{p}{1-p}\sum_jw_j^2\sum_ix_{ij}^2$ (C) $p\|\mathbf{w}\|^2$ (D) none

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Derived in 17.4 (variance of the masked prediction).
</details>

**Q6 (multiple).** Useful first checks when a new model does not learn:

- (A) overfit a single batch (B) verify initial loss ≈ $\log K$ (C) immediately try a bigger model (D) look at per-layer gradient norms

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** These isolate bugs cheaply. A bigger model (C) adds confounds before the pipeline is known to work.
</details>

**Q7 (multiple).** Mixed-precision training

- (A) keeps a fp32 copy of weights (B) in fp16 often needs loss scaling (C) in bf16 usually does not need loss scaling (D) always changes the final accuracy substantially

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** bf16 has 8 exponent bits like fp32 so small gradients rarely underflow. Done correctly, accuracy usually matches fp32 (D false).
</details>

**Q8 (multiple).** Learning-rate warm-up helps because

- (A) Adam's second-moment estimate is noisy early (B) early large updates in post-norm transformers can diverge (C) it reduces the number of parameters (D) the initial loss landscape has high curvature directions

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Warm-up lets the optimiser state and the network move into flatter regions before full-size steps. It has nothing to do with parameter count.
</details>

---

## 17.10 Projects

!!! example "Project 17.1 — Initialisation and depth phase diagram"
    For plain (non-residual) tanh MLPs of depth 10–200 on a simple task, scan weight variance $\sigma_w^2$ and bias variance $\sigma_b^2$. Map where training succeeds. Compare with the "edge of chaos" prediction from mean-field theory (the line where the Jacobian's mean squared singular value equals 1; derive it from the variance recursion). This reproduces a known physics-style result; extend it to a new activation or to residual scaling.

!!! example "Project 17.2 — A minimal reproducible training recipe study"
    Pick a modest benchmark (CIFAR-10 with a ResNet-18, or a tabular dataset with an MLP). Ablate: warm-up, cosine vs step schedule, weight decay, label smoothing, mixup, BatchNorm vs GroupNorm, batch size 64 → 2048 with linear LR scaling. Use 3 seeds each and report confidence intervals. Write the result as a reproducibility report.

---

## 17.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Hyperparameter transfer across scale** (width, depth) | Maximal-update parameterisation (μP), depth-μP; verify on new architectures and science models | ICML, NeurIPS, ICLR |
| **Training instabilities** (loss spikes, attention entropy collapse) | Spectral analysis of updates, QK-norm, optimiser state diagnostics | ICLR, TMLR |
| **Why does normalisation help?** Beyond heuristics | Scale invariance + weight decay dynamics, effective learning-rate theory | NeurIPS, COLT |
| **Training ML force fields stably** (energy/force weighting, smoothness) | Loss balancing, curriculum on forces, Lipschitz constraints | J. Chem. Theory Comput., npj Comput. Mater. |

---

## 17.12 Summary

* Variance propagation gives Xavier ($2/(n_{\text{in}}+n_{\text{out}})$) and He ($2/n_{\text{in}}$) initialisation.
* Residual paths and normalisation keep signals and gradients at healthy scales in very deep nets.
* Regularisers have precise interpretations: weight decay = Gaussian prior, dropout ≈ data-dependent ridge, early stopping ≈ ridge.
* Warm-up + cosine, careful batch sizing, mixed precision with fp32 master weights, and a disciplined debugging protocol.
