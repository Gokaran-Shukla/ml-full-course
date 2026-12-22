# Chapter 3 — Calculus and the geometry of optimisation

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Compute gradients, Jacobians and Hessians, and use multivariate Taylor expansions.
    2. Apply the chain rule as a product of Jacobians, the mathematical core of backpropagation.
    3. Characterise minima with first- and second-order conditions.
    4. Prove the basic properties of convex functions and recognise convex ML problems.
    5. Solve constrained problems with Lagrange multipliers and KKT conditions.

**Prerequisites:** Chapter 2.

---

## 3.1 Derivatives in many dimensions

For $f:\mathbb{R}^n\to\mathbb{R}^m$, the **Jacobian** $\mathbf{J}_f(\mathbf{x})\in\mathbb{R}^{m\times n}$ is the matrix of the best linear approximation:
$$
f(\mathbf{x}+\mathbf{h})=f(\mathbf{x})+\mathbf{J}_f(\mathbf{x})\mathbf{h}+o(\|\mathbf{h}\|),\qquad (\mathbf{J}_f)_{ij}=\frac{\partial f_i}{\partial x_j}.
$$
For scalar $f$ ($m=1$) the Jacobian is the row vector $\nabla f^\top$. The **Hessian** $\mathbf{H}_f=\nabla^2f$ has entries $\partial^2 f/\partial x_i\partial x_j$; it is symmetric when $f$ is twice continuously differentiable (Schwarz's theorem).

**Directional derivative.** $D_{\mathbf{u}}f(\mathbf{x})=\lim_{t\to0}\frac{f(\mathbf{x}+t\mathbf{u})-f(\mathbf{x})}{t}=\nabla f^\top\mathbf{u}$.

**Steepest ascent.** Among unit $\mathbf{u}$, $\nabla f^\top\mathbf{u}$ is maximised by $\mathbf{u}=\nabla f/\|\nabla f\|$ (Cauchy–Schwarz, Chapter 2). So $-\nabla f$ is the direction of steepest *descent*, motivating gradient descent. Note that "steepest" depends on the norm: under the norm $\|\mathbf{u}\|_{\mathbf{M}}=\sqrt{\mathbf{u}^\top\mathbf{M}\mathbf{u}}$, the steepest direction is $-\mathbf{M}^{-1}\nabla f$, the idea behind Newton's method and natural gradient (Chapters 6 and 35).

### Taylor's theorem (second order)

$$
f(\mathbf{x}+\mathbf{h})=f(\mathbf{x})+\nabla f(\mathbf{x})^\top\mathbf{h}+\tfrac12\mathbf{h}^\top\nabla^2f(\mathbf{x}+\theta\mathbf{h})\mathbf{h},\quad\theta\in(0,1).
$$

*Derivation.* Apply the one-dimensional Taylor theorem with Lagrange remainder to $g(t)=f(\mathbf{x}+t\mathbf{h})$: $g(1)=g(0)+g'(0)+\tfrac12g''(\theta)$. By the chain rule $g'(t)=\nabla f(\mathbf{x}+t\mathbf{h})^\top\mathbf{h}$ and $g''(t)=\mathbf{h}^\top\nabla^2f(\mathbf{x}+t\mathbf{h})\mathbf{h}$. Substitute. $\square$

---

## 3.2 The chain rule as matrix multiplication

If $\mathbf{y}=g(\mathbf{x})$ and $\mathbf{z}=f(\mathbf{y})$ then $\mathbf{J}_{f\circ g}(\mathbf{x})=\mathbf{J}_f(g(\mathbf{x}))\,\mathbf{J}_g(\mathbf{x})$.

*Proof.* $g(\mathbf{x}+\mathbf{h})=g(\mathbf{x})+\mathbf{J}_g\mathbf{h}+o(\|\mathbf{h}\|)=:\mathbf{y}+\mathbf{k}$ with $\mathbf{k}=\mathbf{J}_g\mathbf{h}+o(\|\mathbf{h}\|)$. Then $f(\mathbf{y}+\mathbf{k})=f(\mathbf{y})+\mathbf{J}_f\mathbf{k}+o(\|\mathbf{k}\|)=f(\mathbf{y})+\mathbf{J}_f\mathbf{J}_g\mathbf{h}+o(\|\mathbf{h}\|)$, since $\|\mathbf{k}\|=O(\|\mathbf{h}\|)$. Read off the linear term. $\square$

For a deep network $L=\ell(f_K(\dots f_1(\mathbf{x})))$ the gradient with respect to the input is the row vector
$$
\nabla_{\mathbf{x}}L^\top=\underbrace{\nabla\ell^\top}_{1\times d_K}\mathbf{J}_{f_K}\cdots\mathbf{J}_{f_1}.
$$
**Order matters for cost.** Multiplying left to right (vector × matrix each step) costs $O(\sum d_k d_{k-1})$; right to left (matrix × matrix) costs $O(\sum d_k d_{k-1}d_0)$. Left-to-right is **reverse mode** (backpropagation): one backward pass gives the gradient with respect to *all* inputs for a scalar output. Right-to-left is **forward mode**, efficient when inputs are few and outputs many. Chapter 16 builds this.

---

## 3.3 Optimality conditions

Let $f$ be twice differentiable.

* **First-order necessary:** if $\mathbf{x}^*$ is a local minimum then $\nabla f(\mathbf{x}^*)=0$. *Proof:* otherwise $f(\mathbf{x}^*-t\nabla f)=f(\mathbf{x}^*)-t\|\nabla f\|^2+o(t)<f(\mathbf{x}^*)$ for small $t>0$.
* **Second-order necessary:** $\nabla^2f(\mathbf{x}^*)\succeq0$. *Proof:* with $\nabla f=0$, Taylor gives $f(\mathbf{x}^*+t\mathbf{h})=f(\mathbf{x}^*)+\tfrac{t^2}{2}\mathbf{h}^\top\nabla^2f\,\mathbf{h}+o(t^2)$; a negative curvature direction would decrease $f$.
* **Second-order sufficient:** $\nabla f=0$ and $\nabla^2f\succ0$ imply a strict local minimum (continuity keeps the Hessian positive definite nearby; apply Taylor with remainder).

A point with $\nabla f=0$ and an indefinite Hessian is a **saddle**. In high-dimensional neural-network losses, most critical points with high loss are saddles rather than bad local minima, and noise in SGD helps escape them (Chapter 28).

---

## 3.4 Convexity

A set $C$ is convex if $\lambda\mathbf{x}+(1-\lambda)\mathbf{y}\in C$ for all $\mathbf{x},\mathbf{y}\in C$, $\lambda\in[0,1]$. A function is convex if
$$
f(\lambda\mathbf{x}+(1-\lambda)\mathbf{y})\le\lambda f(\mathbf{x})+(1-\lambda)f(\mathbf{y}).
$$

### Theorem (first-order characterisation). Differentiable $f$ is convex iff $f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$ for all $\mathbf{x},\mathbf{y}$.

*Proof.* (⇒) From the definition, $f(\mathbf{x}+\lambda(\mathbf{y}-\mathbf{x}))\le f(\mathbf{x})+\lambda(f(\mathbf{y})-f(\mathbf{x}))$. Rearrange: $\frac{f(\mathbf{x}+\lambda(\mathbf{y}-\mathbf{x}))-f(\mathbf{x})}{\lambda}\le f(\mathbf{y})-f(\mathbf{x})$. Let $\lambda\to0^+$: the left side tends to $\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$.
(⇐) Let $\mathbf{z}=\lambda\mathbf{x}+(1-\lambda)\mathbf{y}$. Apply the inequality at $\mathbf{z}$ twice: $f(\mathbf{x})\ge f(\mathbf{z})+\nabla f(\mathbf{z})^\top(\mathbf{x}-\mathbf{z})$ and $f(\mathbf{y})\ge f(\mathbf{z})+\nabla f(\mathbf{z})^\top(\mathbf{y}-\mathbf{z})$. Multiply by $\lambda$ and $1-\lambda$ and add; the gradient terms cancel because $\lambda(\mathbf{x}-\mathbf{z})+(1-\lambda)(\mathbf{y}-\mathbf{z})=0$. $\square$

**Corollary (the reason convexity matters).** If $\nabla f(\mathbf{x}^*)=0$ then $f(\mathbf{y})\ge f(\mathbf{x}^*)$ for all $\mathbf{y}$: **every stationary point is a global minimum.**

**Second-order test.** Twice-differentiable $f$ is convex iff $\nabla^2f\succeq0$ everywhere.

**Strong convexity** with parameter $\mu>0$: $f(\mathbf{y})\ge f(\mathbf{x})+\nabla f^\top(\mathbf{y}-\mathbf{x})+\frac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$, equivalently $\nabla^2f\succeq\mu\mathbf{I}$. **$L$-smoothness:** $\|\nabla f(\mathbf{x})-\nabla f(\mathbf{y})\|\le L\|\mathbf{x}-\mathbf{y}\|$, equivalently (for twice-differentiable $f$) $\nabla^2 f\preceq L\mathbf{I}$. The ratio $\kappa=L/\mu$ controls optimisation speed (Chapter 6).

**Operations preserving convexity:** non-negative sums; composition with affine maps $f(\mathbf{A}\mathbf{x}+\mathbf{b})$; pointwise maximum; $\log\sum\exp$. Hence least squares, logistic regression, SVMs and lasso are convex; deep networks are not.

### Proof that log-sum-exp is convex

1. $f(\mathbf{z})=\log\sum_ie^{z_i}$. Gradient: $\partial f/\partial z_i=e^{z_i}/\sum_je^{z_j}=p_i$ (the softmax).
2. Hessian: $\partial p_i/\partial z_k=p_i\delta_{ik}-p_ip_k$, so $\nabla^2f=\mathrm{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$.
3. For any $\mathbf{v}$: $\mathbf{v}^\top\nabla^2f\,\mathbf{v}=\sum_ip_iv_i^2-(\sum_ip_iv_i)^2=\mathrm{Var}_{\mathbf{p}}(v)\ge0$, the variance of $v$ under the distribution $\mathbf{p}$. $\square$

This one computation shows that multiclass logistic regression (softmax + cross-entropy) is convex in the logits.

---

## 3.5 Constrained optimisation: Lagrange and KKT

**Equality constraints.** Minimise $f(\mathbf{x})$ subject to $h(\mathbf{x})=0$. At a constrained optimum the gradient of $f$ must be perpendicular to the constraint surface, i.e. parallel to $\nabla h$: $\nabla f+\nu\nabla h=0$. Equivalently, $\mathbf{x}^*$ is a stationary point of the Lagrangian $\mathcal{L}(\mathbf{x},\nu)=f(\mathbf{x})+\nu h(\mathbf{x})$.

*Why perpendicular?* Any feasible direction $\mathbf{d}$ (tangent to the surface) satisfies $\nabla h^\top\mathbf{d}=0$. If $\nabla f$ had a component along such a $\mathbf{d}$, moving along $-\mathbf{d}$ would stay (to first order) feasible and decrease $f$. So $\nabla f\perp\{\mathbf{d}:\nabla h^\top\mathbf{d}=0\}$, i.e. $\nabla f\in\mathrm{span}(\nabla h)$.

**Example (maximum entropy, used in Chapter 5).** Maximise $-\sum p_i\log p_i$ subject to $\sum p_i=1$.
1. $\mathcal{L}=-\sum p_i\log p_i+\nu(\sum p_i-1)$.
2. $\partial\mathcal{L}/\partial p_i=-\log p_i-1+\nu=0\Rightarrow p_i=e^{\nu-1}$, the same for all $i$.
3. Normalisation gives $p_i=1/n$: the uniform distribution has maximum entropy.

**Inequality constraints: KKT conditions.** Minimise $f(\mathbf{x})$ s.t. $g_i(\mathbf{x})\le0$, $h_j(\mathbf{x})=0$. With $\mathcal{L}=f+\sum_i\lambda_ig_i+\sum_j\nu_jh_j$, under mild regularity (e.g. Slater's condition for convex problems) an optimum satisfies

1. stationarity: $\nabla f+\sum\lambda_i\nabla g_i+\sum\nu_j\nabla h_j=0$;
2. primal feasibility: $g_i\le0$, $h_j=0$;
3. dual feasibility: $\lambda_i\ge0$;
4. complementary slackness: $\lambda_ig_i(\mathbf{x}^*)=0$.

Complementary slackness says a constraint either binds ($g_i=0$) or its multiplier is zero. For SVMs (Chapter 10) this explains why only the "support vectors" matter.

**Duality.** The dual function $q(\boldsymbol\lambda,\boldsymbol\nu)=\inf_{\mathbf{x}}\mathcal{L}$ is concave and gives a lower bound $q\le f(\mathbf{x}^*)$ for $\boldsymbol\lambda\ge0$ (weak duality): for feasible $\mathbf{x}$, $\mathcal{L}(\mathbf{x},\boldsymbol\lambda,\boldsymbol\nu)=f+\sum\lambda_ig_i\le f$ since $\lambda_i\ge0,g_i\le0$, and the infimum is below any value. For convex problems satisfying Slater's condition the bound is tight (strong duality).

---

## 3.6 Code lab: checking gradients and visualising curvature

Gradient checking is the single most useful debugging tool for hand-written derivatives. The central difference $\frac{f(x+h)-f(x-h)}{2h}$ has truncation error $O(h^2)$ (Taylor: the even terms cancel) and round-off error $O(\varepsilon/h)$; balancing gives $h\approx\varepsilon^{1/3}\approx6\times10^{-6}$ in float64.

```python
import numpy as np
rng = np.random.default_rng(0)

def num_grad(f, x, h=6e-6):
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x); e.flat[i] = h
        g.flat[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g

# logistic loss with analytic gradient
X = rng.normal(size=(100, 5)); y = rng.integers(0, 2, 100) * 2 - 1   # labels ±1
def loss(w):  return np.mean(np.logaddexp(0, -y * (X @ w)))
def grad(w):
    s = 1 / (1 + np.exp(y * (X @ w)))         # = sigma(-y w.x)
    return -(X * (y * s)[:, None]).mean(0)

w = rng.normal(size=5)
g_a, g_n = grad(w), num_grad(loss, w)
print("relative error:", np.linalg.norm(g_a - g_n) / np.linalg.norm(g_a + g_n))   # ~1e-10

# Hessian eigenvalues reveal curvature: logistic loss is convex -> all >= 0
def hess(w):
    p = 1 / (1 + np.exp(-(X @ w)))
    return (X.T * (p * (1 - p))) @ X / len(X)
print("Hessian eigenvalues:", np.round(np.linalg.eigvalsh(hess(w)), 4))
```

---

## 3.7 Worked problems

**Problem 1.** Find the minimiser of $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}-\mathbf{b}^\top\mathbf{x}$ for $\mathbf{A}\succ0$, and show it is global.
*Solution.* $\nabla f=\mathbf{A}\mathbf{x}-\mathbf{b}=0\Rightarrow\mathbf{x}^*=\mathbf{A}^{-1}\mathbf{b}$. $\nabla^2f=\mathbf{A}\succ0$ everywhere so $f$ is (strongly) convex and the stationary point is the unique global minimum. Completing the square shows it directly: $f(\mathbf{x})=\tfrac12(\mathbf{x}-\mathbf{x}^*)^\top\mathbf{A}(\mathbf{x}-\mathbf{x}^*)-\tfrac12\mathbf{b}^\top\mathbf{A}^{-1}\mathbf{b}$.

**Problem 2.** Project a point $\mathbf{y}$ onto the unit ball $\{\|\mathbf{x}\|\le1\}$ using KKT.
*Solution.* Minimise $\tfrac12\|\mathbf{x}-\mathbf{y}\|^2$ s.t. $\|\mathbf{x}\|^2-1\le0$. Stationarity: $\mathbf{x}-\mathbf{y}+2\lambda\mathbf{x}=0\Rightarrow\mathbf{x}=\mathbf{y}/(1+2\lambda)$. If $\|\mathbf{y}\|\le1$, take $\lambda=0$, $\mathbf{x}=\mathbf{y}$ (constraint inactive). Otherwise the constraint binds: $\|\mathbf{x}\|=1\Rightarrow1+2\lambda=\|\mathbf{y}\|$, $\lambda=(\|\mathbf{y}\|-1)/2\ge0$ ✓, and $\mathbf{x}=\mathbf{y}/\|\mathbf{y}\|$. This is the projection step used in projected gradient descent and in PGD adversarial attacks (Chapter 45, with an $\ell_\infty$ ball, where the projection is clipping).

**Problem 3.** Show that the Hessian of the mean-squared loss of a linear model is constant and PSD.
*Solution.* $L(\mathbf{w})=\frac1{2n}\|\mathbf{X}\mathbf{w}-\mathbf{y}\|^2$, $\nabla L=\frac1n\mathbf{X}^\top(\mathbf{X}\mathbf{w}-\mathbf{y})$, $\nabla^2L=\frac1n\mathbf{X}^\top\mathbf{X}$, independent of $\mathbf{w}$ and PSD (Chapter 2, Q2).

---

## 3.8 Quiz

**Q1 (single).** For $f(\mathbf{x})=\|\mathbf{x}\|^2$, the directional derivative at $\mathbf{x}=(1,2)$ along $\mathbf{u}=(0.6,0.8)$ is

- (A) 2.2 (B) 4.4 (C) 5 (D) 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\nabla f=2\mathbf{x}=(2,4)$. $D_{\mathbf{u}}f=\nabla f^\top\mathbf{u}=2(0.6)+4(0.8)=1.2+3.2=4.4$. (A) forgets the factor 2 of the gradient. Check: $\mathbf{u}$ is a unit vector ($0.36+0.64=1$), so no normalisation is needed.
</details>

**Q2 (single).** At a critical point the Hessian has eigenvalues $(3,0.5,-0.1)$. The point is

- (A) a local minimum (B) a local maximum (C) a saddle point (D) undetermined

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Mixed signs → indefinite Hessian. Along the eigenvector with $\lambda=-0.1$, $f$ decreases quadratically ($\tfrac12t^2\lambda<0$); along the others it increases. That is the definition of a saddle. "Undetermined" would apply only if some eigenvalue were zero and the rest had one sign.
</details>

**Q3 (single).** Which function is **not** convex on its domain?

- (A) $e^{x}$ (B) $-\log x$ on $x>0$ (C) $x^3$ on $\mathbb{R}$ (D) $\max(0,1-x)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $(x^3)''=6x<0$ for $x<0$, so it fails the second-order test. (A) $e^x>0$; (B) $1/x^2>0$; (D) the hinge loss is a maximum of two affine functions, hence convex.
</details>

**Q4 (single).** The central finite difference with step $h$ has total error roughly $c_1h^2+c_2\varepsilon/h$. The error-minimising $h$ scales as

- (A) $\varepsilon$ (B) $\varepsilon^{1/2}$ (C) $\varepsilon^{1/3}$ (D) $\varepsilon^{1/4}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Minimise $E(h)=c_1h^2+c_2\varepsilon h^{-1}$: $E'(h)=2c_1h-c_2\varepsilon h^{-2}=0\Rightarrow h^3=\frac{c_2\varepsilon}{2c_1}\Rightarrow h\propto\varepsilon^{1/3}$. (B) is the optimum for the *forward* difference, whose truncation error is $O(h)$.
</details>

**Q5 (single).** Complementary slackness $\lambda_ig_i(\mathbf{x}^*)=0$ implies that

- (A) every constraint is active (B) inactive constraints have zero multipliers (C) all multipliers are positive (D) the problem is convex

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** If $g_i(\mathbf{x}^*)<0$ (inactive) the product can only vanish if $\lambda_i=0$. Active constraints may have positive or zero multipliers, so (A) and (C) are false; (D) is unrelated: KKT conditions are necessary for non-convex problems too (under regularity).
</details>

**Q6 (multiple).** Which statements about convex differentiable $f$ are true?

- (A) Every local minimum is a global minimum.
- (B) $f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$.
- (C) The minimiser is always unique.
- (D) The sum of $f$ and $\lambda\|\mathbf{x}\|^2$ with $\lambda>0$ is strongly convex.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**
1. (B) is the first-order characterisation; (A) follows from it (a local minimum of a differentiable function has zero gradient, then (B) gives global optimality).
2. (C) False: $f(x)=0$ or $f(x)=\max(0,|x|-1)$ have many minimisers. Uniqueness needs *strict* convexity.
3. (D) $\nabla^2(f+\lambda\|\mathbf{x}\|^2)=\nabla^2 f+2\lambda\mathbf{I}\succeq2\lambda\mathbf{I}$: strongly convex with $\mu=2\lambda$. This is why ridge regression always has a unique solution.
</details>

**Q7 (multiple).** For a composition $L=\ell(f_3(f_2(f_1(\mathbf{x}))))$ with scalar $\ell$, which are true?

- (A) $\nabla_{\mathbf{x}}L^\top=\nabla\ell^\top\mathbf{J}_3\mathbf{J}_2\mathbf{J}_1$.
- (B) Evaluating the product left to right needs only vector–matrix products.
- (C) Forward mode computes the full gradient in one pass regardless of input dimension.
- (D) Reverse mode needs the intermediate activations stored from the forward pass.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**
1. (A) Chain rule as Jacobian product.
2. (B) Starting from the row vector $\nabla\ell^\top$, each multiplication by a Jacobian gives another row vector.
3. (C) False: forward mode propagates one tangent direction per pass, so the full gradient needs $n$ passes (one per input coordinate).
4. (D) True: each $\mathbf{J}_k$ is evaluated at the forward-pass value $f_{k-1}(\dots)$, which must be stored (or recomputed: gradient checkpointing, Chapter 32).
</details>

**Q8 (multiple).** Consider $\min_x x^2$ subject to $x\ge1$. Which are true?

- (A) The optimum is $x^*=1$.
- (B) The KKT multiplier is $\lambda^*=2$.
- (C) The constraint is inactive at the optimum.
- (D) Strong duality holds.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**
1. Write the constraint as $g(x)=1-x\le0$. $\mathcal{L}=x^2+\lambda(1-x)$.
2. Stationarity: $2x-\lambda=0$. The unconstrained minimiser $x=0$ is infeasible, so the constraint binds: $x^*=1$, then $\lambda^*=2\ge0$ ✓. (A), (B) true; (C) false.
3. Dual function: $q(\lambda)=\min_x x^2+\lambda(1-x)$, minimised at $x=\lambda/2$: $q=\lambda-\lambda^2/4$, maximised at $\lambda=2$ with $q=1=f(x^*)$. Strong duality holds (convex problem, Slater point $x=2$ exists). (D) true.
</details>

---

## 3.9 Projects

!!! example "Project 3.1 — Forward- and reverse-mode autodiff in 200 lines"
    Implement dual numbers for forward mode and a tape for reverse mode. Differentiate a 10-layer MLP with respect to its inputs and its weights, verify against finite differences, and measure time as a function of input and output dimension. Confirm experimentally the cost asymmetry of Section 3.2.

!!! example "Project 3.2 — Loss-landscape cartography"
    For a small neural network, compute the Hessian (exactly via autodiff of the gradient, or via Hessian–vector products and Lanczos) at initialisation, mid-training and convergence. Track the top eigenvalue (sharpness) and the fraction of negative eigenvalues. Test the "edge of stability" phenomenon: does the sharpness rise until about $2/\eta$ for learning rate $\eta$?

!!! example "Project 3.3 — A small convex solver"
    Implement a primal–dual interior-point method for linear and quadratic programs, using KKT conditions and Newton steps on a log-barrier. Solve an SVM dual and compare to scikit-learn.

---

## 3.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Edge of stability**: full-batch GD on neural networks drives the top Hessian eigenvalue to $\approx2/\eta$ and still decreases the loss non-monotonically. Why? | Analyse a minimal model (e.g. two-layer linear network) where self-stabilisation can be proved; test predictions on transformers | ICLR, NeurIPS, COLT |
| **Non-smooth, non-convex optimisation theory** for ReLU networks, where gradients are generalised (Clarke subgradients) | Use tools from variational analysis; study whether autodiff's "derivative" of ReLU at 0 affects training | Math. Programming, SIAM J. Optim., COLT |
| **Efficient second-order information at scale** (Hessian–vector products, K-FAC, Shampoo) | Derive structured approximations to curvature with provable error and test on large models | ICML, NeurIPS |
| **Differentiable optimisation layers** (solving an optimisation problem inside a network and differentiating through KKT conditions) | Implicit function theorem applied to KKT systems; applications to physics-constrained models | NeurIPS, ICML, J. Comput. Phys. |

---

## 3.11 Summary

* Jacobians compose by multiplication; reverse mode is left-to-right multiplication.
* $\nabla f=0$ plus positive-definite Hessian means a strict local minimum; in convex problems every stationary point is global.
* Log-sum-exp, least squares, logistic and hinge losses are convex.
* Lagrange multipliers turn constraints into stationarity; KKT adds sign and complementary-slackness conditions.
