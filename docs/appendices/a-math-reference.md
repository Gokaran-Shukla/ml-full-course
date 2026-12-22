# Appendix A — Mathematical reference

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

Everything here is used somewhere in the course. Each entry is stated so it can be applied, with the derivation either sketched or pointed to the chapter that proves it.

---

## A.1 Matrix calculus

With $x\in\mathbb R^n$, $A$ constant and all gradients laid out as column vectors ("denominator layout"):

| Function | Gradient / Jacobian |
|---|---|
| $a^\top x$ | $\nabla_x = a$ |
| $x^\top A x$ | $\nabla_x = (A+A^\top)x$; $=2Ax$ for symmetric $A$ |
| $\|x\|_2^2$ | $\nabla_x = 2x$ |
| $\|Ax-b\|_2^2$ | $\nabla_x = 2A^\top(Ax-b)$ |
| $\log\det X$ | $\nabla_X = X^{-\top}$ |
| $\mathrm{tr}(AX)$ | $\nabla_X = A^\top$ |
| $\mathrm{tr}(X^\top A X)$ | $\nabla_X = (A+A^\top)X$ |
| $X^{-1}$ | $\mathrm d(X^{-1}) = -X^{-1}(\mathrm dX)X^{-1}$ |
| $\mathrm{softmax}(z)_i$ | $\partial_j = s_i(\delta_{ij}-s_j)$, i.e. $J=\mathrm{diag}(s)-ss^\top$ |
| $\mathrm{logsumexp}(z)$ | $\nabla_z = \mathrm{softmax}(z)$ |
| cross-entropy $-\log s_y$ | $\nabla_z = s - e_y$ (the identity behind every classifier in this course) |
| $\sigma(z)=1/(1+e^{-z})$ | $\sigma' = \sigma(1-\sigma)$ |
| $\tanh z$ | $1-\tanh^2 z$ |

**Chain rule for a layer** $y=Wx+b$, with upstream gradient $g=\partial L/\partial y$: $\partial L/\partial W=g\,x^\top$, $\partial L/\partial b=g$, $\partial L/\partial x=W^\top g$. The rank-one structure of $\partial L/\partial W$ is what makes gradient inversion exact in Chapter 46.

---

## A.2 Linear algebra

* **Spectral theorem.** Symmetric $A=Q\Lambda Q^\top$ with orthonormal $Q$; $A\succeq0$ iff all $\lambda_i\ge0$.
* **SVD.** $A=U\Sigma V^\top$ for any $A\in\mathbb R^{m\times n}$; the best rank-$k$ approximation in Frobenius and spectral norm is $U_k\Sigma_kV_k^\top$ (Eckart–Young, Chapter 13).
* **Pseudoinverse.** $A^+=V\Sigma^+U^\top$; the minimum-norm least-squares solution is $x=A^+b$.
* **Woodbury identity.** $(A+UCV)^{-1}=A^{-1}-A^{-1}U(C^{-1}+VA^{-1}U)^{-1}VA^{-1}$. Special case used in Gaussian processes and Kalman filters: $(A+uu^\top)^{-1}=A^{-1}-\frac{A^{-1}uu^\top A^{-1}}{1+u^\top A^{-1}u}$.
* **Schur complement.** For $M=\begin{pmatrix}A&B\\B^\top&C\end{pmatrix}$, $M\succ0$ iff $A\succ0$ and $C-B^\top A^{-1}B\succ0$. The second term is the conditional covariance of a Gaussian.
* **Norms.** $\|x\|_\infty\le\|x\|_2\le\|x\|_1\le\sqrt n\|x\|_2\le n\|x\|_\infty$; dual pairs $(\ell_1,\ell_\infty)$ and $(\ell_2,\ell_2)$ — the reason FGSM uses $\mathrm{sign}$ (Chapter 45).
* **Trace tricks.** $\mathrm{tr}(ABC)=\mathrm{tr}(BCA)$; $x^\top Ax=\mathrm{tr}(Axx^\top)$; $\mathbb E[x^\top Ax]=\mathrm{tr}(A\Sigma)+\mu^\top A\mu$.
* **Condition number** $\kappa(A)=\sigma_{\max}/\sigma_{\min}$ bounds gradient-descent convergence (Chapter 6) and error amplification in solves.

---

## A.3 Probability and Gaussian identities

**Gaussian.** For $x\sim\mathcal N(\mu,\Sigma)$ in $\mathbb R^d$:
$$
p(x)=(2\pi)^{-d/2}|\Sigma|^{-1/2}\exp\!\big(-\tfrac12(x-\mu)^\top\Sigma^{-1}(x-\mu)\big).
$$
Partition $x=(x_1,x_2)$ with blocks $\Sigma_{ij}$. Then

* marginal: $x_1\sim\mathcal N(\mu_1,\Sigma_{11})$;
* conditional: $x_1\mid x_2\sim\mathcal N\big(\mu_1+\Sigma_{12}\Sigma_{22}^{-1}(x_2-\mu_2),\ \Sigma_{11}-\Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}\big)$ — the GP predictive equations of Chapter 15;
* linear map: $Ax+b\sim\mathcal N(A\mu+b,A\Sigma A^\top)$;
* precision zeros: $(\Sigma^{-1})_{ij}=0$ iff $x_i\perp x_j\mid x_{\text{rest}}$ — the basis of DCA contact prediction (Chapter 42);
* KL: $\mathrm{KL}(\mathcal N_0\|\mathcal N_1)=\tfrac12\big[\mathrm{tr}(\Sigma_1^{-1}\Sigma_0)+(\mu_1-\mu_0)^\top\Sigma_1^{-1}(\mu_1-\mu_0)-d+\ln\frac{|\Sigma_1|}{|\Sigma_0|}\big]$, which for $\mathcal N(\mu,\sigma^2)$ against $\mathcal N(0,1)$ reduces to $\tfrac12(\sigma^2+\mu^2-1-\ln\sigma^2)$ (the VAE term, Chapter 22).

**Exponential family.** $p(x\mid\eta)=h(x)\exp(\eta^\top T(x)-A(\eta))$ with $\nabla A=\mathbb E[T]$ and $\nabla^2A=\mathrm{Cov}[T]$, so $A$ is convex and the MLE sets empirical equal to model moments.

| Likelihood | Conjugate prior |
|---|---|
| Bernoulli / binomial | Beta |
| Categorical / multinomial | Dirichlet |
| Poisson | Gamma |
| Gaussian (known $\sigma^2$) | Gaussian |
| Gaussian (unknown $\mu,\sigma^2$) | Normal-inverse-gamma |
| Gaussian precision matrix | Wishart |

**Moments.** $\mathrm{Var}(x)=\mathbb E[x^2]-\mathbb E[x]^2$; law of total variance $\mathrm{Var}(Y)=\mathbb E[\mathrm{Var}(Y\mid X)]+\mathrm{Var}(\mathbb E[Y\mid X])$ (the bias–variance and aleatoric–epistemic decompositions, Chapters 7 and 30). Negative binomial as a Gamma–Poisson mixture: mean $\mu$, variance $\mu+\mu^2/r$ — the overdispersion model for count data in Chapter 41.

---

## A.4 Inequalities and concentration

| Name | Statement | Used in |
|---|---|---|
| Jensen | $\varphi$ convex $\Rightarrow\varphi(\mathbb E X)\le\mathbb E\varphi(X)$ | ELBO (22), EM (12) |
| Cauchy–Schwarz | $\|\langle u,v\rangle\|\le\|u\|\|v\|$ | $\ell_2$ attacks (45) |
| Hölder | $\|u^\top v\|\le\|u\|_p\|v\|_q$, $1/p+1/q=1$ | FGSM (45) |
| Markov | $\Pr[X\ge t]\le\mathbb E X/t$, $X\ge0$ | RDP conversion (46) |
| Chebyshev | $\Pr[\|X-\mu\|\ge t]\le\sigma^2/t^2$ | sample complexity |
| Hoeffding | $\Pr\big[\|\bar X-\mu\|\ge t\big]\le2e^{-2nt^2/(b-a)^2}$ | generalisation (27) |
| Bernstein | $\Pr[\bar X-\mu\ge t]\le\exp\big(\frac{-nt^2}{2\sigma^2+2bt/3}\big)$ | low-variance bounds |
| McDiarmid | bounded differences $c_i$: $\Pr[f-\mathbb Ef\ge t]\le e^{-2t^2/\sum c_i^2}$ | stability (27) |
| Union bound | $\Pr[\cup A_i]\le\sum\Pr[A_i]$ | finite hypothesis classes (27) |
| Clopper–Pearson | exact binomial confidence interval | certified radii (45), audits (46) |

**Generalisation templates.** Finite class: with probability $1-\delta$, $R(h)\le\hat R(h)+\sqrt{\frac{\ln|\mathcal H|+\ln(1/\delta)}{2n}}$. VC class of dimension $d$: $R\le\hat R+O\big(\sqrt{(d\ln(n/d)+\ln(1/\delta))/n}\big)$. Rademacher: $R\le\hat R+2\mathfrak R_n(\mathcal H)+\sqrt{\ln(1/\delta)/2n}$ (Chapter 27).

---

## A.5 Optimisation

* **Convexity.** $f$ convex iff $f(\theta x+(1-\theta)y)\le\theta f(x)+(1-\theta)f(y)$; twice differentiable: $\nabla^2f\succeq0$. $\mu$-strong convexity: $\nabla^2f\succeq\mu I$. $L$-smoothness: $\|\nabla f(x)-\nabla f(y)\|\le L\|x-y\|$.
* **Rates** (Chapter 6): gradient descent on convex $L$-smooth $f$, $O(1/t)$; strongly convex, linear $O((1-\mu/L)^t)$; accelerated, $O(1/t^2)$; SGD with decaying step, $O(1/\sqrt t)$ convex and $O(1/t)$ strongly convex.
* **KKT.** For $\min f$ s.t. $g_i\le0$, $h_j=0$: stationarity $\nabla f+\sum\lambda_i\nabla g_i+\sum\nu_j\nabla h_j=0$, primal and dual feasibility ($\lambda_i\ge0$), complementary slackness $\lambda_ig_i=0$. Necessary at a regular optimum; sufficient under convexity. The SVM dual and its support vectors follow (Chapter 10).
* **Duality.** Weak duality always: $d^\star\le p^\star$. Slater's condition (a strictly feasible point for a convex problem) gives strong duality.
* **Danskin.** $\phi(\theta)=\max_{\delta\in\mathcal S}\ell(\theta,\delta)$ has $\nabla\phi(\theta)=\nabla_\theta\ell(\theta,\delta^\star)$ at a maximiser $\delta^\star$ — the justification for adversarial training (Chapter 45).
* **Proximal and projection.** $\mathrm{prox}_{\lambda\|\cdot\|_1}(v)=\mathrm{sign}(v)\max(|v|-\lambda,0)$ (soft threshold, Chapter 8); projection onto the $\ell_\infty$ ball is coordinatewise clipping (Chapter 45).

---

## A.6 Information theory

$H(X)=-\sum p\log p$; $H(X\mid Y)=H(X,Y)-H(Y)$; $I(X;Y)=H(X)-H(X\mid Y)=\mathrm{KL}(p_{XY}\|p_Xp_Y)\ge0$.

* **Cross-entropy and KL.** $\mathbb E_p[-\log q]=H(p)+\mathrm{KL}(p\|q)$, so minimising cross-entropy minimises KL to the data distribution (Chapter 5).
* **Data processing.** $X\to Y\to Z$ implies $I(X;Z)\le I(X;Y)$: post-processing cannot create information — the same argument as DP post-processing invariance (Chapter 46).
* **Fano.** $H(P_e)+P_e\log(|\mathcal X|-1)\ge H(X\mid Y)$, giving lower bounds on error from limited information.
* **Rényi divergence.** $D_\alpha(P\|Q)=\frac{1}{\alpha-1}\log\sum p^\alpha q^{1-\alpha}$; $\alpha\to1$ gives KL; the basis of RDP accounting (Chapter 46).
* **Code length.** Optimal expected length is $H(X)$ bits (Shannon); the MDL view of regularisation follows (Chapter 27).

---

## A.7 Distributions at a glance

| Distribution | Support | Mean | Variance | Appears in |
|---|---|---|---|---|
| Bernoulli$(p)$ | $\{0,1\}$ | $p$ | $p(1-p)$ | classification |
| Binomial$(n,p)$ | $0..n$ | $np$ | $np(1-p)$ | audits, certification |
| Categorical$(\pi)$ | $1..K$ | — | — | softmax models |
| Poisson$(\lambda)$ | $\mathbb N$ | $\lambda$ | $\lambda$ | counts, events |
| Negative binomial$(r,p)$ | $\mathbb N$ | $\mu$ | $\mu+\mu^2/r$ | RNA-seq counts (41) |
| Gaussian$(\mu,\sigma^2)$ | $\mathbb R$ | $\mu$ | $\sigma^2$ | everywhere |
| Laplace$(\mu,b)$ | $\mathbb R$ | $\mu$ | $2b^2$ | $\ell_1$ prior, DP |
| Exponential$(\lambda)$ | $\mathbb R_+$ | $1/\lambda$ | $1/\lambda^2$ | survival (43) |
| Gamma$(k,\theta)$ | $\mathbb R_+$ | $k\theta$ | $k\theta^2$ | conjugate priors |
| Beta$(a,b)$ | $[0,1]$ | $a/(a+b)$ | — | Bayesian rates |
| Dirichlet$(\alpha)$ | simplex | $\alpha/\alpha_0$ | — | topic models |
| Student-$t_\nu$ | $\mathbb R$ | 0 ($\nu>1$) | $\nu/(\nu-2)$ | robust regression |

---

## A.8 Estimators and tests

* **MLE** is consistent and asymptotically normal: $\sqrt n(\hat\theta-\theta)\to\mathcal N(0,I(\theta)^{-1})$ with Fisher information $I(\theta)=-\mathbb E[\nabla^2\log p]$; the Cramér–Rao bound makes $I^{-1}/n$ the variance floor for unbiased estimators.
* **Bootstrap.** Percentile interval from resampling; paired bootstrap for model comparison (Chapter 49).
* **Permutation tests.** Exchangeability under the null; sign-flipping for paired differences.
* **Multiplicity.** Holm–Bonferroni controls family-wise error; Benjamini–Hochberg controls the false discovery rate.
* **Power.** For a paired test, the minimum detectable effect is $(z_{1-\alpha/2}+z_{\text{power}})\,\sigma/\sqrt n$ — compute it before spending compute.
* **Calibration.** Expected calibration error, reliability diagrams, isotonic and Platt scaling, and proper scoring rules (Brier, log loss) decompose into calibration plus refinement (Chapter 30).

---

## A.9 Useful constants and conversions

$\ln 2\approx0.693$; 1 nat $=\log_2e\approx1.443$ bits. $\Phi^{-1}(0.975)\approx1.960$, $\Phi^{-1}(0.99)\approx2.326$, $\Phi^{-1}(0.8)\approx0.842$. Stirling: $\ln n!\approx n\ln n-n+\tfrac12\ln(2\pi n)$. Softmax temperature $T$: $\mathrm{softmax}(z/T)$ tends to uniform as $T\to\infty$ and to argmax as $T\to0$.
