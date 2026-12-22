# Chapter 6 — Optimisation algorithms

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Prove convergence rates of gradient descent for smooth convex and strongly convex functions.
    2. Analyse stochastic gradient descent and explain the role of step size, batch size and noise.
    3. Derive momentum, Nesterov acceleration and adaptive methods (AdaGrad, RMSProp, Adam, AdamW).
    4. Use Newton, quasi-Newton and proximal methods, and know when each is appropriate.
    5. Diagnose optimisation failures from learning curves.

**Prerequisites:** Chapters 2–4.

---

## 6.1 Gradient descent

$$
\mathbf{x}_{t+1}=\mathbf{x}_t-\eta\nabla f(\mathbf{x}_t).
$$

### Lemma (descent lemma). If $f$ is $L$-smooth, then $f(\mathbf{y})\le f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})+\frac L2\|\mathbf{y}-\mathbf{x}\|^2$.

*Proof.* $f(\mathbf{y})-f(\mathbf{x})=\int_0^1\nabla f(\mathbf{x}+t(\mathbf{y}-\mathbf{x}))^\top(\mathbf{y}-\mathbf{x})\,dt$ (fundamental theorem of calculus along the segment). Subtract $\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$ and bound the integrand by Cauchy–Schwarz and smoothness: $|(\nabla f(\mathbf{x}+t\mathbf{d})-\nabla f(\mathbf{x}))^\top\mathbf{d}|\le Lt\|\mathbf{d}\|^2$. Integrate $\int_0^1Lt\,dt=L/2$. $\square$

**Sufficient decrease.** Put $\mathbf{y}=\mathbf{x}-\eta\nabla f(\mathbf{x})$:
$$
f(\mathbf{x}_{t+1})\le f(\mathbf{x}_t)-\eta\Big(1-\frac{L\eta}{2}\Big)\|\nabla f(\mathbf{x}_t)\|^2 .
$$
With $\eta=1/L$ the decrease is $\frac{1}{2L}\|\nabla f\|^2$. Any $\eta<2/L$ decreases $f$; $\eta>2/L$ can diverge. This holds **without convexity**, so summing over $T$ steps gives $\min_{t<T}\|\nabla f(\mathbf{x}_t)\|^2\le\frac{2L(f(\mathbf{x}_0)-f^*)}{T}$: GD finds an $\epsilon$-stationary point in $O(1/\epsilon^2)$ steps on non-convex smooth functions.

### Theorem (convex, $L$-smooth). With $\eta=1/L$, $f(\mathbf{x}_T)-f^*\le\frac{L\|\mathbf{x}_0-\mathbf{x}^*\|^2}{2T}$.

*Proof.*
1. Convexity: $f(\mathbf{x}_t)\le f^*+\nabla f(\mathbf{x}_t)^\top(\mathbf{x}_t-\mathbf{x}^*)$.
2. Combine with sufficient decrease ($\mathbf{g}_t=\nabla f(\mathbf{x}_t)$): $f(\mathbf{x}_{t+1})\le f^*+\mathbf{g}_t^\top(\mathbf{x}_t-\mathbf{x}^*)-\frac{1}{2L}\|\mathbf{g}_t\|^2$.
3. Complete the square using $\mathbf{x}_{t+1}=\mathbf{x}_t-\mathbf{g}_t/L$: $\mathbf{g}_t^\top(\mathbf{x}_t-\mathbf{x}^*)-\frac1{2L}\|\mathbf{g}_t\|^2=\frac L2\left(\|\mathbf{x}_t-\mathbf{x}^*\|^2-\|\mathbf{x}_{t+1}-\mathbf{x}^*\|^2\right)$. (Check by expanding $\|\mathbf{x}_t-\mathbf{x}^*-\mathbf{g}_t/L\|^2$.)
4. So $f(\mathbf{x}_{t+1})-f^*\le\frac L2(\|\mathbf{x}_t-\mathbf{x}^*\|^2-\|\mathbf{x}_{t+1}-\mathbf{x}^*\|^2)$. Sum over $t=0,\dots,T-1$: the right side telescopes to at most $\frac L2\|\mathbf{x}_0-\mathbf{x}^*\|^2$.
5. $f(\mathbf{x}_t)$ is non-increasing, so $T(f(\mathbf{x}_T)-f^*)\le\sum_{t=1}^T(f(\mathbf{x}_t)-f^*)$. Divide by $T$. $\square$

### Theorem ($\mu$-strongly convex, $L$-smooth). With $\eta=1/L$, $f(\mathbf{x}_T)-f^*\le(1-\mu/L)^T(f(\mathbf{x}_0)-f^*)$.

*Proof.*
1. Strong convexity implies the **Polyak–Łojasiewicz (PL) inequality** $\|\nabla f(\mathbf{x})\|^2\ge2\mu(f(\mathbf{x})-f^*)$: minimise both sides of $f(\mathbf{y})\ge f(\mathbf{x})+\mathbf{g}^\top(\mathbf{y}-\mathbf{x})+\frac\mu2\|\mathbf{y}-\mathbf{x}\|^2$ over $\mathbf{y}$; the right side's minimum is at $\mathbf{y}=\mathbf{x}-\mathbf{g}/\mu$, giving $f^*\ge f(\mathbf{x})-\frac{1}{2\mu}\|\mathbf{g}\|^2$.
2. Sufficient decrease: $f(\mathbf{x}_{t+1})-f^*\le f(\mathbf{x}_t)-f^*-\frac1{2L}\|\mathbf{g}_t\|^2\le(1-\frac{\mu}{L})(f(\mathbf{x}_t)-f^*)$.
3. Iterate. $\square$

The number of steps to accuracy $\epsilon$ is $O(\kappa\log(1/\epsilon))$ with **condition number** $\kappa=L/\mu$. The PL inequality alone (without convexity) suffices; over-parameterised networks satisfy PL-like conditions locally, one explanation for why they train to zero loss (Chapter 28).

**Quadratic picture.** On $f=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, in the eigenbasis each coordinate evolves as $c_i\leftarrow(1-\eta\lambda_i)c_i$. Stability needs $|1-\eta\lambda_i|<1$ for all $i$, i.e. $\eta<2/\lambda_{\max}$; the slowest direction shrinks by $1-\lambda_{\min}/\lambda_{\max}$ per step when $\eta=1/\lambda_{\max}$. Ill-conditioning = long narrow valleys = zig-zagging.

---

## 6.2 Stochastic gradient descent

For $f(\mathbf{x})=\frac1n\sum_if_i(\mathbf{x})$, SGD uses an unbiased estimate $\mathbf{g}_t=\nabla f_{i_t}(\mathbf{x}_t)$ (or a mini-batch average) with $\mathbb{E}\mathbf{g}_t=\nabla f(\mathbf{x}_t)$ and variance $\sigma^2/B$ for batch size $B$.

### Theorem (SGD, strongly convex, constant step). If $\mathbb{E}\|\mathbf{g}_t\|^2\le G^2$, then with step $\eta$,
$$
\mathbb{E}\|\mathbf{x}_{t}-\mathbf{x}^*\|^2\le(1-2\eta\mu)^t\|\mathbf{x}_0-\mathbf{x}^*\|^2+\frac{\eta G^2}{2\mu}.
$$
*Proof.*
1. $\|\mathbf{x}_{t+1}-\mathbf{x}^*\|^2=\|\mathbf{x}_t-\mathbf{x}^*\|^2-2\eta\mathbf{g}_t^\top(\mathbf{x}_t-\mathbf{x}^*)+\eta^2\|\mathbf{g}_t\|^2$.
2. Take expectation conditional on $\mathbf{x}_t$: $\mathbb{E}\mathbf{g}_t=\nabla f(\mathbf{x}_t)$.
3. Strong convexity gives $\nabla f(\mathbf{x}_t)^\top(\mathbf{x}_t-\mathbf{x}^*)\ge\mu\|\mathbf{x}_t-\mathbf{x}^*\|^2$ (add the strong-convexity inequalities at $\mathbf{x}_t$ and $\mathbf{x}^*$, using $\nabla f(\mathbf{x}^*)=0$).
4. So $e_{t+1}\le(1-2\eta\mu)e_t+\eta^2G^2$ for $e_t=\mathbb{E}\|\mathbf{x}_t-\mathbf{x}^*\|^2$.
5. Unroll: $e_t\le(1-2\eta\mu)^te_0+\eta^2G^2\sum_{k\ge0}(1-2\eta\mu)^k=(1-2\eta\mu)^te_0+\frac{\eta G^2}{2\mu}$. $\square$

**Interpretation.** Constant-step SGD converges fast to a **noise ball** of radius $\propto\eta$. Decreasing $\eta_t\propto1/t$ gives $O(1/t)$ convergence to the exact optimum; this is why **learning-rate decay** works. The ratio $\eta/B$ sets the noise scale: doubling the batch size has an effect similar to halving the learning rate (the **linear scaling rule**, valid up to a critical batch size). In deep learning, SGD noise is also believed to bias training towards flat, well-generalising minima.

---

## 6.3 Momentum and acceleration

**Heavy-ball momentum:**
$$
\mathbf{v}_{t+1}=\beta\mathbf{v}_t+\nabla f(\mathbf{x}_t),\qquad\mathbf{x}_{t+1}=\mathbf{x}_t-\eta\mathbf{v}_{t+1}.
$$
Unrolling, $\mathbf{v}_{t+1}=\sum_k\beta^k\nabla f(\mathbf{x}_{t-k})$: an exponentially weighted sum of past gradients. In a consistent direction the effective step is $\eta/(1-\beta)$ (10× for $\beta=0.9$); oscillating components cancel.

**Optimal rate on quadratics.** For $\mathbf{x}^\top\mathbf{A}\mathbf{x}/2$ with eigenvalues in $[\mu,L]$, tuning $\eta=\frac{4}{(\sqrt L+\sqrt\mu)^2}$, $\beta=\left(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\right)^2$ gives contraction $\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\approx1-2/\sqrt\kappa$ per step: $O(\sqrt\kappa\log(1/\epsilon))$ steps instead of $O(\kappa\log(1/\epsilon))$. For $\kappa=10^4$, that is 100× fewer iterations. *Sketch:* each eigen-coordinate obeys a 2-term linear recurrence; the parameters place both roots of its characteristic polynomial on a circle of radius $\sqrt\beta$ for every $\lambda\in[\mu,L]$.

**Nesterov's accelerated gradient** evaluates the gradient at the look-ahead point $\mathbf{x}_t-\eta\beta\mathbf{v}_t$; it achieves $O(1/T^2)$ for smooth convex functions (vs $O(1/T)$ for GD), which is optimal among first-order methods (Nesterov's lower bound).

---

## 6.4 Adaptive methods

**AdaGrad:** $\mathbf{s}_t=\mathbf{s}_{t-1}+\mathbf{g}_t^2$ (elementwise), $\mathbf{x}_{t+1}=\mathbf{x}_t-\eta\mathbf{g}_t/(\sqrt{\mathbf{s}_t}+\epsilon)$. Rare features with small accumulated gradients get large steps; good for sparse problems, but the step shrinks forever.

**RMSProp:** replace the sum by an exponential moving average $\mathbf{s}_t=\rho\mathbf{s}_{t-1}+(1-\rho)\mathbf{g}_t^2$.

**Adam** combines momentum and RMSProp with bias correction:
$$
\begin{aligned}
\mathbf{m}_t&=\beta_1\mathbf{m}_{t-1}+(1-\beta_1)\mathbf{g}_t, & \hat{\mathbf{m}}_t&=\mathbf{m}_t/(1-\beta_1^t),\\
\mathbf{v}_t&=\beta_2\mathbf{v}_{t-1}+(1-\beta_2)\mathbf{g}_t^2, & \hat{\mathbf{v}}_t&=\mathbf{v}_t/(1-\beta_2^t),\\
\mathbf{x}_{t+1}&=\mathbf{x}_t-\eta\,\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t}+\epsilon).
\end{aligned}
$$
**Why bias correction?** With $\mathbf{m}_0=0$, $\mathbf{m}_t=(1-\beta_1)\sum_{k=1}^t\beta_1^{t-k}\mathbf{g}_k$. If the gradients have constant mean $\mathbf{g}$: $\mathbb{E}\mathbf{m}_t=(1-\beta_1)\mathbf{g}\sum_{j=0}^{t-1}\beta_1^j=(1-\beta_1^t)\mathbf{g}$. Dividing by $1-\beta_1^t$ removes the initial bias towards zero. Same for $\mathbf{v}$.

**Scale invariance.** Multiplying the loss by $c$ multiplies $\hat{\mathbf{m}}$ by $c$ and $\sqrt{\hat{\mathbf{v}}}$ by $|c|$: the update is unchanged (ignoring $\epsilon$). The per-coordinate step size is roughly $\eta$ regardless of gradient scale, making Adam robust to poorly scaled parameters (embeddings vs layer-norm gains).

**AdamW: decoupled weight decay.** Adding $\lambda\|\mathbf{x}\|^2/2$ to the loss under Adam makes the decay pass through the $1/\sqrt{\hat{\mathbf{v}}}$ scaling, so parameters with large gradients are decayed less. AdamW instead applies $\mathbf{x}\leftarrow\mathbf{x}-\eta\lambda\mathbf{x}$ directly. For SGD the two are equivalent; for Adam they are not, and AdamW generalises better. It is the default for transformers.

**Known caveat.** Adam can fail to converge on some convex problems (the AMSGrad counter-example), because $\hat{\mathbf{v}}$ can decrease and enlarge steps; in practice with decaying learning rates this rarely matters.

---

## 6.5 Second-order and proximal methods

**Newton's method:** $\mathbf{x}_{t+1}=\mathbf{x}_t-[\nabla^2f(\mathbf{x}_t)]^{-1}\nabla f(\mathbf{x}_t)$ minimises the local quadratic model. Near a minimum with positive-definite Hessian it converges **quadratically**: $\|\mathbf{x}_{t+1}-\mathbf{x}^*\|\le C\|\mathbf{x}_t-\mathbf{x}^*\|^2$ (the number of correct digits doubles each step). It is affine-invariant, so conditioning does not matter. Cost: $O(d^3)$ per step; impractical for millions of parameters, standard for logistic regression (IRLS, Chapter 9) and GP hyperparameters.

**Quasi-Newton (BFGS, L-BFGS)** builds a Hessian approximation from gradient differences $\mathbf{y}_t=\mathbf{g}_{t+1}-\mathbf{g}_t$ along steps $\mathbf{s}_t$, enforcing the secant condition $\mathbf{B}_{t+1}\mathbf{s}_t=\mathbf{y}_t$. L-BFGS stores the last $m$ pairs: $O(md)$ memory. Excellent for deterministic, smooth, medium-size problems (e.g. fitting ML potentials or PINNs after an Adam warm-up, Chapter 34).

**Proximal gradient** for $f(\mathbf{x})+g(\mathbf{x})$ with smooth $f$ and simple non-smooth $g$:
$$
\mathbf{x}_{t+1}=\mathrm{prox}_{\eta g}(\mathbf{x}_t-\eta\nabla f(\mathbf{x}_t)),\qquad\mathrm{prox}_{\eta g}(\mathbf{z})=\arg\min_{\mathbf{x}}\tfrac12\|\mathbf{x}-\mathbf{z}\|^2+\eta g(\mathbf{x}).
$$
For $g=\lambda\|\mathbf{x}\|_1$ the prox is **soft-thresholding**, coordinate-wise $\mathrm{sign}(z)\max(|z|-\eta\lambda,0)$. *Derivation:* minimise $\tfrac12(x-z)^2+\eta\lambda|x|$. For $x>0$ the derivative $x-z+\eta\lambda=0$ gives $x=z-\eta\lambda$, valid if $z>\eta\lambda$; symmetric for $x<0$; otherwise $x=0$ (zero lies in the subdifferential $z\in[-\eta\lambda,\eta\lambda]$). This is ISTA for the lasso (Chapter 8).

---

## 6.6 Practical recipe and diagnostics

| Symptom | Likely cause | Fix |
|---|---|---|
| Loss explodes to NaN early | step too large, bad initialisation, no gradient clipping | lower $\eta$, warm-up, clip gradient norm |
| Loss plateaus high from the start | step too small, dead units, bug in labels | LR range test, check data pipeline, overfit one batch |
| Training loss falls, validation rises | overfitting | regularise, more data, early stop |
| Noisy curve that stops improving | noise ball of constant-step SGD | decay the learning rate |
| Very different results across seeds | sharp landscape or too-high LR | lower LR, average seeds, report variance |

**The single most useful sanity check:** make the model overfit a single small batch to near-zero loss. If it cannot, there is a bug.

---

## 6.7 Code lab: optimisers on an ill-conditioned problem

```python
import numpy as np
rng = np.random.default_rng(0)
d, kappa = 50, 1000.0
lam = np.logspace(0, np.log10(kappa), d)            # eigenvalues from 1 to 1000
Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
A = Q @ np.diag(lam) @ Q.T; b = rng.normal(size=d)
xstar = np.linalg.solve(A, b)
f = lambda x: 0.5 * x @ A @ x - b @ x
fstar = f(xstar); grad = lambda x: A @ x - b
L, mu = lam.max(), lam.min()

def run(update, T=2000):
    x, state = np.zeros(d), {}
    for t in range(1, T + 1):
        x = update(x, grad(x), state, t)
    return f(x) - fstar

def gd(x, g, s, t):        return x - g / L
def heavy_ball(x, g, s, t):
    eta = 4 / (np.sqrt(L) + np.sqrt(mu))**2
    beta = ((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1))**2
    s["v"] = beta * s.get("v", 0) + g
    return x - eta * s["v"]
def adam(x, g, s, t, eta=0.05, b1=0.9, b2=0.999, eps=1e-8):
    s["m"] = b1 * s.get("m", 0) + (1 - b1) * g
    s["v"] = b2 * s.get("v", 0) + (1 - b2) * g * g
    mh, vh = s["m"] / (1 - b1**t), s["v"] / (1 - b2**t)
    return x - eta * mh / (np.sqrt(vh) + eps)

for name, u in [("GD", gd), ("heavy ball", heavy_ball), ("Adam", adam)]:
    print(f"{name:10s} f - f* after 2000 steps: {run(u):.3e}")
print("theory GD factor per step:", 1 - mu / L, "  heavy-ball:", (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1))
```

Expect heavy-ball to reach machine precision while GD is still far away, matching $1-1/\kappa$ vs $1-2/\sqrt\kappa$. Adam's diagonal preconditioning helps less here because the problem is rotated (its curvature is not axis-aligned): a useful lesson about what "adaptive" means.

---

## 6.8 Worked problems

**Problem 1.** For $f(x)=\frac{\lambda}{2}x^2$, find the step sizes for which GD converges, and the fastest.
*Solution.* $x_{t+1}=(1-\eta\lambda)x_t$. Converges iff $|1-\eta\lambda|<1\iff0<\eta<2/\lambda$; fastest at $\eta=1/\lambda$ (one step).

**Problem 2.** Show that AdamW with $\beta_1=\beta_2=0$ and $\epsilon=0$ is sign descent plus decay.
*Solution.* $\hat m_t=g_t$, $\hat v_t=g_t^2$, so the step is $\eta g_t/|g_t|=\eta\,\mathrm{sign}(g_t)$; decoupled decay adds $-\eta\lambda x$. This connects Adam to signSGD and the recently studied Lion optimiser.

**Problem 3.** With batch size 32 and learning rate 0.1 training is stable. By the linear scaling rule, what learning rate would you try for batch size 512, and what extra trick is usually needed?
*Solution.* $0.1\times512/32=1.6$, combined with a warm-up of a few epochs because early gradients are large and the curvature changes quickly.

---

## 6.9 Quiz

**Q1 (single).** For an $L$-smooth function, which step size guarantees monotone decrease of GD?

- (A) any $\eta>0$ (B) $\eta<2/L$ (C) $\eta<1/\mu$ (D) $\eta=L$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** From the descent lemma, $f(\mathbf{x}_{t+1})\le f(\mathbf{x}_t)-\eta(1-L\eta/2)\|\nabla f\|^2$; the bracket is positive iff $\eta<2/L$. (C) involves $\mu$, which controls the *rate*, not stability. (D) is far too large for $L>\sqrt2$.
</details>

**Q2 (single).** On a strongly convex quadratic with condition number $\kappa=100$, the *order-of-magnitude* iteration bounds are $O(\kappa)$ for GD and $O(\sqrt\kappa)$ for optimally tuned heavy-ball momentum. By what factor does the bound improve?

- (A) 1 (B) 2 (C) 10 (D) 100

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The ratio of the bounds is $\kappa/\sqrt\kappa=\sqrt\kappa=\sqrt{100}=10$. With exact constants: per-step contraction factors are $1-1/\kappa=0.99$ (GD) and $\frac{\sqrt\kappa-1}{\sqrt\kappa+1}=\frac{9}{11}\approx0.818$ (heavy ball), so reducing the error by a factor $e$ takes $-1/\ln0.99\approx99.5$ vs $-1/\ln0.818\approx5$ steps; the constant 2 in $1-2/\sqrt\kappa$ makes the real gain about 20, but the scaling law is $\sqrt\kappa$.
</details>

**Q3 (single).** Constant-step SGD on a strongly convex problem

- (A) converges exactly to $\mathbf{x}^*$ (B) converges to a neighbourhood whose size scales with $\eta$ (C) diverges (D) converges at rate $O(1/T^2)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The bound $e_t\le(1-2\eta\mu)^te_0+\eta G^2/(2\mu)$ shows a residual term linear in $\eta$. Exact convergence needs decaying steps.
</details>

**Q4 (single).** In Adam, bias correction divides $\mathbf{m}_t$ by $1-\beta_1^t$ because

- (A) it makes the update scale-invariant (B) $\mathbf{m}$ is initialised at zero so early averages are biased towards zero (C) it implements weight decay (D) it guarantees convergence on convex problems

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\mathbb{E}\mathbf{m}_t=(1-\beta_1^t)\mathbf{g}$ for stationary gradients (derived above). The scale invariance comes from the ratio $\hat{\mathbf{m}}/\sqrt{\hat{\mathbf{v}}}$, not from bias correction.
</details>

**Q5 (single).** The proximal operator of $\eta\lambda|x|$ applied to $z=0.3$ with $\eta\lambda=0.5$ returns

- (A) 0.3 (B) $-0.2$ (C) 0 (D) 0.8

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Soft-thresholding: $|z|=0.3\le0.5$, so the output is 0. This is how the lasso produces exact zeros.
</details>

**Q6 (multiple).** Which statements about Newton's method are correct?

- (A) It converges quadratically near a non-degenerate minimum.
- (B) Its iterates are invariant to linear reparameterisation $\mathbf{x}=\mathbf{M}\mathbf{y}$.
- (C) Each step costs $O(d)$.
- (D) Far from a minimum, a pure Newton step can increase the function or move towards a saddle.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** (A) standard result. (B) In $\mathbf{y}$-coordinates the gradient is $\mathbf{M}^\top\nabla f$ and Hessian $\mathbf{M}^\top\nabla^2f\mathbf{M}$, so the step is $\mathbf{M}^{-1}(\nabla^2f)^{-1}\nabla f$, the same step mapped back. (C) False: forming and solving with the Hessian is $O(d^2)$ memory and $O(d^3)$ time. (D) With an indefinite Hessian, Newton jumps to the stationary point of the quadratic model, which may be a saddle or maximum; line search or damping is needed.
</details>

**Q7 (multiple).** AdamW differs from Adam + L2 penalty in that

- (A) the decay term is not rescaled by $1/\sqrt{\hat{\mathbf{v}}}$
- (B) all parameters are decayed at the same relative rate $\eta\lambda$ per step
- (C) for plain SGD the two would be equivalent
- (D) AdamW never uses momentum

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** In Adam+L2 the gradient $\nabla f+\lambda\mathbf{x}$ is divided by $\sqrt{\hat{\mathbf{v}}}$, so decay is weaker where gradients are large. AdamW subtracts $\eta\lambda\mathbf{x}$ directly: uniform relative decay. With SGD the L2 gradient $\lambda\mathbf{x}$ is just multiplied by $\eta$: identical to decoupled decay. (D) false: AdamW keeps the first moment.
</details>

**Q8 (multiple).** Your training loss is NaN after 50 steps. Reasonable first actions:

- (A) reduce the learning rate or add warm-up
- (B) enable gradient-norm clipping
- (C) check inputs and labels for NaN/inf values and check the loss uses log-sum-exp
- (D) increase the learning rate to escape the bad region

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** NaNs usually come from divergence (step too large for the local curvature, $\eta>2/L$), exploding gradients, or numerically unstable loss computation (Chapter 1). Increasing the step makes divergence worse.
</details>

---

## 6.10 Projects

!!! example "Project 6.1 — Optimiser zoo with honest benchmarking"
    Implement SGD, momentum, Nesterov, AdaGrad, RMSProp, Adam, AdamW and L-BFGS. Benchmark them on (i) convex logistic regression, (ii) a small MLP, (iii) a small CNN, each with a learning-rate sweep over 3 orders of magnitude and 5 seeds. Report best-tuned performance *and* sensitivity to the learning rate. Which conclusions in the literature survive fair tuning?

!!! example "Project 6.2 — Critical batch size"
    For a fixed model, measure steps-to-target-loss as a function of batch size (with LR scaled linearly up to a point). Identify the critical batch size beyond which larger batches stop reducing steps. Estimate the gradient noise scale $\mathrm{tr}(\boldsymbol\Sigma)/\|\nabla f\|^2$ and test whether it predicts the critical batch size.

!!! example "Project 6.3 — Natural gradient for a small model"
    Implement natural gradient descent ($\mathbf{x}\leftarrow\mathbf{x}-\eta\mathbf{F}^{-1}\nabla f$ with Fisher matrix $\mathbf{F}$, Chapter 4) for logistic regression and a tiny MLP, and compare to Adam and Newton. Then implement K-FAC's Kronecker approximation for a two-layer network.

---

## 6.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Why does Adam beat SGD on transformers but not always on CNNs?** Hypotheses: heavy-tailed gradient noise, heterogeneous curvature across parameter blocks | Measure block-wise Hessian spectra; construct minimal models reproducing the gap; test optimisers with block-wise preconditioning | ICML, NeurIPS, ICLR |
| **New optimisers with theory and scale evidence** (Shampoo, SOAP, Muon, Lion, schedule-free methods) | Derive the update as steepest descent under a specific norm (e.g. spectral norm for Muon); scale comparisons with careful tuning | ICLR, MLSys, JMLR |
| **Learning-rate schedules**: why warm-up + cosine/linear decay works, and how to transfer hyperparameters across scale ($\mu$P) | Theory of SGD on quadratics with varying noise; empirical scaling studies | NeurIPS, ICML |
| **Optimisation for scientific ML** (PINNs, neural quantum states, ML potentials) is often ill-conditioned | Natural-gradient / Gauss–Newton methods adapted to physics losses; show orders-of-magnitude accuracy gains on benchmark PDEs | J. Comput. Phys., NeurIPS, Phys. Rev. Res. |

**Publishing tip:** optimiser papers are frequently rejected for unfair baselines. Always give baselines the same tuning budget, report wall-clock as well as steps, and release code.

---

## 6.12 Summary

* Smoothness gives sufficient decrease; convexity gives $O(1/T)$; strong convexity gives linear rate $1-1/\kappa$.
* SGD converges to a noise ball of size $\propto\eta$; decay the LR.
* Momentum improves $\kappa$ to $\sqrt\kappa$; Adam rescales coordinates and needs decoupled weight decay.
* Newton is fast but costly; proximal methods handle L1 and constraints.
