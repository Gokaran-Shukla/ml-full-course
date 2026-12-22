# Chapter 9 — Linear classification and generalised linear models

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Derive logistic and softmax regression from maximum likelihood, including their gradients and Hessians.
    2. Train them with gradient methods and Newton/IRLS.
    3. Place them inside the exponential family / GLM framework (Poisson, Gamma regression).
    4. Contrast discriminative and generative classifiers (LDA, QDA, naive Bayes).
    5. Prove the perceptron convergence theorem.

**Prerequisites:** Chapters 3–8.

---

## 9.1 Logistic regression

Binary labels $y\in\{0,1\}$. Model $p(y=1\mid\mathbf{x})=\sigma(\mathbf{w}^\top\mathbf{x})$ with $\sigma(z)=\frac{1}{1+e^{-z}}$.

**Why the sigmoid?** The log-odds $\log\frac{p}{1-p}$ is modelled as linear; solving $\log\frac{p}{1-p}=z$ gives $p=\sigma(z)$. Also, if the class-conditionals are Gaussians with shared covariance, Bayes' rule gives exactly this form (Section 9.4).

**Useful identities.** $\sigma(-z)=1-\sigma(z)$; $\sigma'(z)=\sigma(z)(1-\sigma(z))$. *Proof of the second:* $\sigma'=\frac{e^{-z}}{(1+e^{-z})^2}=\frac{1}{1+e^{-z}}\cdot\frac{e^{-z}}{1+e^{-z}}=\sigma(1-\sigma)$.

**Loss.** Negative log-likelihood (binary cross-entropy), with $p_i=\sigma(\mathbf{w}^\top\mathbf{x}_i)$:
$$
L(\mathbf{w})=-\sum_i\big[y_i\log p_i+(1-y_i)\log(1-p_i)\big].
$$

**Gradient (line by line).**
1. $\frac{\partial}{\partial z}[-y\log\sigma(z)-(1-y)\log(1-\sigma(z))]=-y\frac{\sigma'}{\sigma}+(1-y)\frac{\sigma'}{1-\sigma}$.
2. Substitute $\sigma'=\sigma(1-\sigma)$: $=-y(1-\sigma)+(1-y)\sigma=\sigma-y$.
3. Chain rule with $z=\mathbf{w}^\top\mathbf{x}$: $\nabla_{\mathbf{w}}=(\sigma(z)-y)\mathbf{x}$.
4. Summing: $\nabla L=\mathbf{X}^\top(\mathbf{p}-\mathbf{y})$. "Prediction minus target, times input" — the same form as linear regression.

**Hessian.** $\nabla^2L=\mathbf{X}^\top\mathbf{S}\mathbf{X}$ with $\mathbf{S}=\mathrm{diag}(p_i(1-p_i))$. It is PSD, so the loss is convex. (Differentiate $\sum_i(p_i-y_i)\mathbf{x}_i$: $\nabla p_i=p_i(1-p_i)\mathbf{x}_i$.)

**Separable data.** If a hyperplane separates the classes perfectly, scaling $\mathbf{w}\to c\mathbf{w}$ with $c\to\infty$ drives the loss to 0: the MLE does not exist and $\|\mathbf{w}\|$ diverges. Regularisation (L2) fixes it. Remarkably, gradient descent on separable logistic regression converges *in direction* to the maximum-margin (SVM) separator — an implicit-bias result (Chapter 28).

### Newton's method = IRLS

Newton step: $\mathbf{w}\leftarrow\mathbf{w}-(\mathbf{X}^\top\mathbf{S}\mathbf{X})^{-1}\mathbf{X}^\top(\mathbf{p}-\mathbf{y})$. Rewrite as
$$
\mathbf{w}_{\text{new}}=(\mathbf{X}^\top\mathbf{S}\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{S}\mathbf{z},\qquad\mathbf{z}=\mathbf{X}\mathbf{w}+\mathbf{S}^{-1}(\mathbf{y}-\mathbf{p}),
$$
a weighted least-squares problem with "working response" $\mathbf{z}$ — **iteratively reweighted least squares**. *Check:* $(\mathbf{X}^\top\mathbf{S}\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{S}\mathbf{X}\mathbf{w}=\mathbf{w}$ and the remaining term is $(\mathbf{X}^\top\mathbf{S}\mathbf{X})^{-1}\mathbf{X}^\top(\mathbf{y}-\mathbf{p})$, matching the Newton step.

---

## 9.2 Softmax regression

$K$ classes, logits $z_k=\mathbf{w}_k^\top\mathbf{x}$, $p_k=\frac{e^{z_k}}{\sum_je^{z_j}}$. Loss for one example with one-hot $\mathbf{y}$: $\ell=-\sum_ky_k\log p_k=-z_y+\log\sum_je^{z_j}$.

**Gradient.** $\frac{\partial\ell}{\partial z_k}=-y_k+\frac{e^{z_k}}{\sum_j e^{z_j}}=p_k-y_k$, so $\nabla_{\mathbf{W}}\ell=(\mathbf{p}-\mathbf{y})\mathbf{x}^\top$. Convex in $\mathbf{W}$ because log-sum-exp is convex (Chapter 3).

**Over-parameterisation.** Adding the same vector to every $\mathbf{w}_k$ leaves $\mathbf{p}$ unchanged (shift invariance of softmax), so one class's weights can be fixed to zero, recovering logistic regression for $K=2$.

**Temperature.** $p_k\propto e^{z_k/T}$: $T\to0$ gives argmax, $T\to\infty$ uniform. Used in calibration (Chapter 30), distillation and sampling from language models (Chapter 26).

---

## 9.3 Generalised linear models

The **exponential family**: $p(y\mid\eta)=h(y)\exp(\eta T(y)-A(\eta))$, with natural parameter $\eta$ and log-partition $A$. Key property: $A'(\eta)=\mathbb{E}[T(y)]$ and $A''(\eta)=\mathrm{Var}[T(y)]\ge0$.

*Proof of the first:* $1=\int h e^{\eta T-A}\Rightarrow A(\eta)=\log\int he^{\eta T}$. Differentiate: $A'=\frac{\int hTe^{\eta T}}{\int he^{\eta T}}=\mathbb{E}[T]$. Differentiating again gives the variance, so $A$ is convex and the negative log-likelihood is convex in $\eta$.

A **GLM** sets $\eta=\mathbf{w}^\top\mathbf{x}$ (canonical link). Then the gradient of the NLL is always $\sum_i(A'(\eta_i)-T(y_i))\mathbf{x}_i=\sum(\hat\mu_i-y_i)\mathbf{x}_i$.

| Response | Distribution | Canonical link | Use |
|---|---|---|---|
| real | Gaussian | identity | regression |
| binary | Bernoulli | logit | classification |
| counts | Poisson | log: $\mu=e^{\mathbf{w}^\top\mathbf{x}}$ | event counts, photon counts |
| categories | categorical | softmax | multiclass |

---

## 9.4 Generative classifiers

Model $p(\mathbf{x}\mid y)p(y)$ and classify by Bayes' rule.

**LDA.** $p(\mathbf{x}\mid y=k)=\mathcal{N}(\boldsymbol\mu_k,\boldsymbol\Sigma)$ with *shared* covariance. Log-posterior ratio:
$$
\log\frac{p(y=1|\mathbf{x})}{p(y=0|\mathbf{x})}=(\boldsymbol\mu_1-\boldsymbol\mu_0)^\top\boldsymbol\Sigma^{-1}\mathbf{x}-\tfrac12(\boldsymbol\mu_1^\top\boldsymbol\Sigma^{-1}\boldsymbol\mu_1-\boldsymbol\mu_0^\top\boldsymbol\Sigma^{-1}\boldsymbol\mu_0)+\log\frac{\pi_1}{\pi_0}.
$$
*Derivation:* the quadratic terms $-\frac12\mathbf{x}^\top\boldsymbol\Sigma^{-1}\mathbf{x}$ are identical for both classes and cancel, leaving a linear function. So the posterior is $\sigma(\text{linear})$: logistic form. **QDA** (class-specific covariances) gives quadratic boundaries. **Naive Bayes** assumes features independent given the class.

**Discriminative vs generative.** Generative models use more assumptions, converge faster with little data (they are more efficient if the assumptions hold), handle missing features, and can generate data; discriminative models are more robust to misspecification and usually win with plenty of data.

---

## 9.5 The perceptron

Labels $y\in\{-1,+1\}$. Update on a mistake: $\mathbf{w}\leftarrow\mathbf{w}+y_i\mathbf{x}_i$.

### Theorem (Novikoff). If $\|\mathbf{x}_i\|\le R$ and some unit $\mathbf{w}^*$ separates the data with margin $\gamma$ ($y_i\mathbf{w}^{*\top}\mathbf{x}_i\ge\gamma$), the perceptron makes at most $(R/\gamma)^2$ mistakes.

*Proof.* Let $\mathbf{w}_k$ be the weights after $k$ mistakes, $\mathbf{w}_0=0$.
1. Progress: $\mathbf{w}_{k}^\top\mathbf{w}^*=\mathbf{w}_{k-1}^\top\mathbf{w}^*+y\mathbf{x}^\top\mathbf{w}^*\ge\mathbf{w}_{k-1}^\top\mathbf{w}^*+\gamma$, so $\mathbf{w}_k^\top\mathbf{w}^*\ge k\gamma$.
2. Growth: $\|\mathbf{w}_k\|^2=\|\mathbf{w}_{k-1}\|^2+2y\mathbf{w}_{k-1}^\top\mathbf{x}+\|\mathbf{x}\|^2\le\|\mathbf{w}_{k-1}\|^2+R^2$, because a mistake means $y\mathbf{w}_{k-1}^\top\mathbf{x}\le0$. So $\|\mathbf{w}_k\|^2\le kR^2$.
3. Cauchy–Schwarz: $k\gamma\le\mathbf{w}_k^\top\mathbf{w}^*\le\|\mathbf{w}_k\|\le\sqrt kR$.
4. Hence $\sqrt k\le R/\gamma$, i.e. $k\le(R/\gamma)^2$. $\square$

The bound depends on the margin, not the dimension: a first glimpse of margin-based generalisation (Chapters 10, 27).

---

## 9.6 Code lab: logistic regression three ways

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
X = (X - X.mean(0)) / X.std(0); X = np.c_[np.ones(len(X)), X]
lam = 1.0                                         # L2 strength (not on intercept)
R = np.eye(X.shape[1]) * lam; R[0, 0] = 0

def nll(w):
    z = X @ w
    return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * w @ R @ w   # stable BCE

def grad(w):
    p = 1 / (1 + np.exp(-(X @ w)))
    return X.T @ (p - y) + R @ w

# 1) Gradient descent
w = np.zeros(X.shape[1]); L = 0.25 * np.linalg.eigvalsh(X.T @ X).max() + lam
for _ in range(5000): w -= grad(w) / L
print("GD     NLL:", round(nll(w), 6))

# 2) Newton / IRLS
w = np.zeros(X.shape[1])
for it in range(10):
    p = 1 / (1 + np.exp(-(X @ w)))
    H = X.T @ (X * (p * (1 - p))[:, None]) + R
    w -= np.linalg.solve(H, grad(w))
print("Newton NLL:", round(nll(w), 6), "after 10 iterations")

# 3) scikit-learn (C = 1/lam, no penalty on intercept)
sk = LogisticRegression(C=1 / lam, max_iter=10000, tol=1e-10).fit(X[:, 1:], y)
w_sk = np.r_[sk.intercept_, sk.coef_.ravel()]
print("sklearn NLL:", round(nll(w_sk), 6), " max |w - w_sk|:", np.abs(w - w_sk).max().round(5))
```

The smoothness constant $L=\frac14\lambda_{\max}(\mathbf{X}^\top\mathbf{X})+\lambda$ comes from $p(1-p)\le\frac14$ in the Hessian. Newton reaches the optimum in a handful of iterations — quadratic convergence in action.

---

## 9.7 Worked problems

**Problem 1.** A logistic model has $\mathbf{w}^\top\mathbf{x}=2$. What is $p(y=1)$, and how does the odds ratio change if one feature with weight 0.7 increases by 1?
*Solution.* $\sigma(2)=0.881$. Log-odds increase by 0.7, so odds multiply by $e^{0.7}=2.01$.

**Problem 2.** Derive the Poisson regression gradient.
*Solution.* $-\log p(y\mid\mu)=\mu-y\log\mu+\log y!$ with $\mu=e^{\eta}$, $\eta=\mathbf{w}^\top\mathbf{x}$. $\partial/\partial\eta=e^\eta-y=\mu-y$. Gradient $\sum(\mu_i-y_i)\mathbf{x}_i$ — the GLM pattern.

**Problem 3.** Why does the cross-entropy loss give larger gradients than squared loss for confidently wrong predictions with a sigmoid output?
*Solution.* Squared loss $\frac12(\sigma(z)-y)^2$ has $\partial/\partial z=(\sigma-y)\sigma(1-\sigma)$; if $y=1$ and $z\ll0$, $\sigma\approx0$ so the gradient $\approx0$ (saturation). Cross-entropy gives $\sigma-y\approx-1$: a strong signal. This is why classification uses cross-entropy.

---

## 9.8 Quiz

**Q1 (single).** The gradient of the binary cross-entropy with respect to the logit $z$ is

- (A) $\sigma(z)(1-\sigma(z))$ (B) $\sigma(z)-y$ (C) $y-\sigma(z)$ (D) $-y/\sigma(z)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Derived in steps 1–2 of Section 9.1. (C) is the negative (the direction of gradient *ascent* on the likelihood). (A) is $\sigma'$, which cancels.
</details>

**Q2 (single).** On linearly separable data, unregularised logistic regression trained by GD

- (A) converges to a finite MLE (B) has weights whose norm grows without bound (C) diverges in loss (D) always matches the perceptron solution

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Loss decreases towards 0 as $\|\mathbf{w}\|\to\infty$ along a separating direction; no finite minimiser exists. The loss does not diverge — it goes to 0. The direction converges to the max-margin separator, not to the perceptron's arbitrary separator.
</details>

**Q3 (single).** LDA yields a linear decision boundary because

- (A) the class priors are equal (B) the shared covariance makes the quadratic terms cancel (C) features are independent (D) it uses gradient descent

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The log-density ratio contains $-\tfrac12\mathbf{x}^\top\boldsymbol\Sigma_1^{-1}\mathbf{x}+\tfrac12\mathbf{x}^\top\boldsymbol\Sigma_0^{-1}\mathbf{x}$, which vanishes when $\boldsymbol\Sigma_1=\boldsymbol\Sigma_0$. Unequal priors only shift the intercept.
</details>

**Q4 (single).** Data with $R=10$ and margin $\gamma=0.5$: the perceptron makes at most

- (A) 20 mistakes (B) 200 mistakes (C) 400 mistakes (D) unboundedly many

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $(R/\gamma)^2=(10/0.5)^2=20^2=400$.
</details>

**Q5 (single).** For Poisson regression with the canonical link, the model's prediction is

- (A) $\mathbf{w}^\top\mathbf{x}$ (B) $e^{\mathbf{w}^\top\mathbf{x}}$ (C) $\sigma(\mathbf{w}^\top\mathbf{x})$ (D) $\log(\mathbf{w}^\top\mathbf{x})$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Poisson in exponential-family form: $\log p=y\log\mu-\mu-\log y!$, so $\eta=\log\mu$ and $\mu=e^\eta$. This keeps predicted rates positive.
</details>

**Q6 (multiple).** Which are true for softmax regression?

- (A) The NLL is convex in the weights.
- (B) Adding a constant vector to all class weight vectors leaves predictions unchanged.
- (C) The gradient with respect to logits is $\mathbf{p}-\mathbf{y}$.
- (D) It cannot represent the binary logistic model.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (A) log-sum-exp minus a linear term, composed with a linear map. (B) $e^{(\mathbf{w}_k+\mathbf{c})^\top\mathbf{x}}$ multiplies every numerator and the denominator by $e^{\mathbf{c}^\top\mathbf{x}}$. (C) derived in Section 9.2. (D) false: with $K=2$ and $\mathbf{w}_0=0$, $p_1=\sigma(\mathbf{w}_1^\top\mathbf{x})$.
</details>

**Q7 (multiple).** In IRLS for logistic regression,

- (A) each iteration solves a weighted least-squares problem
- (B) the weights are $p_i(1-p_i)$
- (C) it equals Newton's method
- (D) it converges linearly with rate $1-1/\kappa$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Shown in Section 9.1. Being Newton, its local convergence is quadratic, not linear (D).
</details>

**Q8 (multiple).** When might a generative classifier beat logistic regression?

- (A) Very few training examples and the generative assumptions roughly hold.
- (B) Many missing feature values at test time.
- (C) Huge data sets with strongly misspecified class-conditional densities.
- (D) When you also need to sample synthetic inputs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** (A) generative models reach their (higher) asymptotic error faster. (B) marginalise missing features under the joint model. (D) by construction. (C) is the regime where discriminative models win.
</details>

---

## 9.9 Projects

!!! example "Project 9.1 — Calibrated classifiers for imbalanced scientific data"
    Build logistic, LDA and naive-Bayes classifiers for a rare-event problem (e.g. predicting stable vs unstable compounds, or fraud). Compare discrimination (PR-AUC) and calibration (reliability diagrams, Brier score). Apply class weights and threshold tuning, and explain the effect of each on calibration.

!!! example "Project 9.2 — Poisson GLM for photon-counting or event data"
    Simulate counts from a detector with known rates depending on covariates; fit Poisson GLMs with and without an exposure offset; diagnose overdispersion and fit a negative-binomial model. Connect to likelihood-based fitting in particle physics (Chapter 37).

---

## 9.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Implicit bias of GD on classification losses beyond linear models** (convergence to margin maximisers in homogeneous networks) | Extend the separable logistic analysis to two-layer networks; test predictions on real networks | COLT, NeurIPS |
| **Calibration of linear probes on foundation-model features** | Study when linear heads on frozen embeddings are calibrated under shift; propose shift-aware recalibration | ICML, TMLR |
| **Interpretable GLMs with learned representations for science** | Hybrid models where a neural network produces a few physically meaningful features fed into a GLM; evaluate OOD | Nature Commun., NeurIPS |

---

## 9.11 Summary

* Logistic/softmax regression: convex NLL, gradient "prediction − target times input", Hessian $\mathbf{X}^\top\mathbf{S}\mathbf{X}$.
* GLMs generalise this to any exponential-family response.
* Generative (LDA/QDA/NB) vs discriminative trade-off: assumptions vs robustness.
* The perceptron's mistake bound depends on the margin, not the dimension.
