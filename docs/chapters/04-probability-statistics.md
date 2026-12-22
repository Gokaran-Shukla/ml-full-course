# Chapter 4 — Probability and statistics

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Manipulate random variables, expectations, variances and covariances, including conditional expectation.
    2. Derive marginals and conditionals of multivariate Gaussians.
    3. Prove the weak law of large numbers and state and use the central limit theorem and concentration inequalities.
    4. Derive maximum-likelihood and MAP estimators and analyse their bias and variance.
    5. Use conjugate priors, the bootstrap and hypothesis tests correctly in ML experiments.

**Prerequisites:** Chapters 2–3.

---

## 4.1 Probability spaces and random variables

A probability space is $(\Omega,\mathcal{F},P)$: outcomes, events, and a measure with $P(\Omega)=1$ that adds over disjoint events. A random variable $X$ is a (measurable) function of the outcome. We use densities $p(x)$ for continuous variables and mass functions for discrete ones, and write both as $p$.

**Rules.** Sum rule $p(x)=\int p(x,y)\,dy$. Product rule $p(x,y)=p(y\mid x)p(x)$. Together they give **Bayes' theorem**
$$
p(\theta\mid\mathcal{D})=\frac{p(\mathcal{D}\mid\theta)\,p(\theta)}{p(\mathcal{D})},\qquad p(\mathcal{D})=\int p(\mathcal{D}\mid\theta)p(\theta)\,d\theta .
$$
*Derivation:* write the joint both ways, $p(\theta,\mathcal{D})=p(\theta\mid\mathcal{D})p(\mathcal{D})=p(\mathcal{D}\mid\theta)p(\theta)$, and divide by $p(\mathcal{D})$.

**Expectation and variance.** $\mathbb{E}[g(X)]=\int g(x)p(x)dx$; linearity $\mathbb{E}[aX+bY]=a\mathbb{E}X+b\mathbb{E}Y$ holds always (no independence needed). $\mathrm{Var}X=\mathbb{E}[(X-\mathbb{E}X)^2]=\mathbb{E}X^2-(\mathbb{E}X)^2$ (expand the square and use linearity). For a random vector, $\mathrm{Cov}(\mathbf{X})=\mathbb{E}[(\mathbf{X}-\boldsymbol\mu)(\mathbf{X}-\boldsymbol\mu)^\top]$, which is PSD because $\mathbf{v}^\top\mathrm{Cov}\,\mathbf{v}=\mathrm{Var}(\mathbf{v}^\top\mathbf{X})\ge0$. Under a linear map, $\mathrm{Cov}(\mathbf{A}\mathbf{X})=\mathbf{A}\,\mathrm{Cov}(\mathbf{X})\mathbf{A}^\top$.

**Tower property and law of total variance.**
$$
\mathbb{E}[X]=\mathbb{E}[\mathbb{E}[X\mid Y]],\qquad \mathrm{Var}X=\mathbb{E}[\mathrm{Var}(X\mid Y)]+\mathrm{Var}(\mathbb{E}[X\mid Y]).
$$
*Proof of the second.* $\mathbb{E}[\mathrm{Var}(X|Y)]=\mathbb{E}[\mathbb{E}[X^2|Y]-\mathbb{E}[X|Y]^2]=\mathbb{E}X^2-\mathbb{E}[\mathbb{E}[X|Y]^2]$. $\mathrm{Var}(\mathbb{E}[X|Y])=\mathbb{E}[\mathbb{E}[X|Y]^2]-(\mathbb{E}X)^2$. Adding, the middle terms cancel and give $\mathbb{E}X^2-(\mathbb{E}X)^2=\mathrm{Var}X$. $\square$
In uncertainty quantification (Chapter 30) the first term is **aleatoric** (noise) and the second **epistemic** (model uncertainty) when $Y$ indexes models.

---

## 4.2 Distributions you must know

| Distribution | Density / mass | Mean | Variance | ML use |
|---|---|---|---|---|
| Bernoulli$(p)$ | $p^x(1-p)^{1-x}$ | $p$ | $p(1-p)$ | binary labels |
| Categorical$(\boldsymbol\pi)$ | $\prod\pi_k^{x_k}$ | $\boldsymbol\pi$ | $\mathrm{diag}\boldsymbol\pi-\boldsymbol\pi\boldsymbol\pi^\top$ | class labels, tokens |
| Poisson$(\lambda)$ | $\lambda^xe^{-\lambda}/x!$ | $\lambda$ | $\lambda$ | counts |
| Gaussian $\mathcal{N}(\mu,\sigma^2)$ | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/2\sigma^2}$ | $\mu$ | $\sigma^2$ | noise, priors |
| Beta$(a,b)$ | $\propto x^{a-1}(1-x)^{b-1}$ | $\frac{a}{a+b}$ | $\frac{ab}{(a+b)^2(a+b+1)}$ | prior on probabilities |
| Gamma$(a,b)$ | $\propto x^{a-1}e^{-bx}$ | $a/b$ | $a/b^2$ | prior on precisions |
| Dirichlet$(\boldsymbol\alpha)$ | $\propto\prod x_k^{\alpha_k-1}$ | $\boldsymbol\alpha/\sum\alpha$ | | prior on categorical |

### The multivariate Gaussian

$$
\mathcal{N}(\mathbf{x}\mid\boldsymbol\mu,\boldsymbol\Sigma)=\frac{1}{(2\pi)^{d/2}|\boldsymbol\Sigma|^{1/2}}\exp\!\left(-\tfrac12(\mathbf{x}-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)\right).
$$

**Theorem (conditioning).** Partition $\mathbf{x}=(\mathbf{x}_a,\mathbf{x}_b)$ with blocks $\boldsymbol\mu_a,\boldsymbol\mu_b$, $\boldsymbol\Sigma_{aa},\boldsymbol\Sigma_{ab},\boldsymbol\Sigma_{bb}$. Then
$$
\mathbf{x}_a\mid\mathbf{x}_b\sim\mathcal{N}\big(\boldsymbol\mu_a+\boldsymbol\Sigma_{ab}\boldsymbol\Sigma_{bb}^{-1}(\mathbf{x}_b-\boldsymbol\mu_b),\;\boldsymbol\Sigma_{aa}-\boldsymbol\Sigma_{ab}\boldsymbol\Sigma_{bb}^{-1}\boldsymbol\Sigma_{ba}\big).
$$

*Proof (by decorrelation, avoiding block inverses).*
1. Define $\mathbf{z}=\mathbf{x}_a-\mathbf{K}\mathbf{x}_b$ with $\mathbf{K}=\boldsymbol\Sigma_{ab}\boldsymbol\Sigma_{bb}^{-1}$.
2. $\mathrm{Cov}(\mathbf{z},\mathbf{x}_b)=\boldsymbol\Sigma_{ab}-\mathbf{K}\boldsymbol\Sigma_{bb}=0$.
3. $(\mathbf{z},\mathbf{x}_b)$ is a linear function of a Gaussian, hence jointly Gaussian; for jointly Gaussian variables zero covariance implies independence (the joint density factorises because the covariance is block-diagonal).
4. Therefore the distribution of $\mathbf{z}$ given $\mathbf{x}_b$ equals its marginal: mean $\boldsymbol\mu_a-\mathbf{K}\boldsymbol\mu_b$ and covariance $\mathrm{Cov}(\mathbf{x}_a-\mathbf{K}\mathbf{x}_b)=\boldsymbol\Sigma_{aa}-\mathbf{K}\boldsymbol\Sigma_{ba}-\boldsymbol\Sigma_{ab}\mathbf{K}^\top+\mathbf{K}\boldsymbol\Sigma_{bb}\mathbf{K}^\top=\boldsymbol\Sigma_{aa}-\boldsymbol\Sigma_{ab}\boldsymbol\Sigma_{bb}^{-1}\boldsymbol\Sigma_{ba}$.
5. Since $\mathbf{x}_a=\mathbf{z}+\mathbf{K}\mathbf{x}_b$ and $\mathbf{x}_b$ is fixed by conditioning, add $\mathbf{K}\mathbf{x}_b$ to the mean. $\square$

This single formula *is* Gaussian-process regression (Chapter 15) and the Kalman filter. Marginals are even easier: drop the other block.

---

## 4.3 Limits and concentration

**Markov:** for $X\ge0$, $P(X\ge a)\le\mathbb{E}X/a$. *Proof:* $\mathbb{E}X\ge\mathbb{E}[X\mathbb{1}_{X\ge a}]\ge a\,P(X\ge a)$.

**Chebyshev:** $P(|X-\mu|\ge k)\le\sigma^2/k^2$. *Proof:* Markov applied to $(X-\mu)^2$ with $a=k^2$.

**Weak law of large numbers.** For i.i.d. $X_i$ with mean $\mu$, variance $\sigma^2$: $\bar X_n\to\mu$ in probability. *Proof:* $\mathrm{Var}\bar X_n=\sigma^2/n$ (variances of independent terms add, and scaling by $1/n$ divides variance by $n^2$); Chebyshev gives $P(|\bar X_n-\mu|\ge\epsilon)\le\sigma^2/(n\epsilon^2)\to0$. $\square$

**Central limit theorem.** $\sqrt n(\bar X_n-\mu)/\sigma\to\mathcal{N}(0,1)$ in distribution. (Proof idea: the characteristic function of the standardised sum is $(1-t^2/2n+o(1/n))^n\to e^{-t^2/2}$.) It justifies error bars of the form $\pm1.96\,s/\sqrt n$.

**Hoeffding's inequality.** If $X_i\in[a,b]$ i.i.d., $P(|\bar X_n-\mu|\ge\epsilon)\le2\exp\!\big(-2n\epsilon^2/(b-a)^2\big)$. This exponential (not polynomial) tail is the engine of learning theory (Chapter 27): it says the test accuracy of a *fixed* classifier on $n$ fresh samples is within $\sqrt{\log(2/\delta)/(2n)}$ of the truth with probability $1-\delta$. For $n=10{,}000$, $\delta=0.05$: $\pm0.0136$.

---

## 4.4 Estimation: MLE and MAP

Given i.i.d. data $\mathcal{D}=\{x_i\}_{i=1}^n$ and a model $p(x\mid\theta)$, the **maximum likelihood estimator** is $\hat\theta_{\text{MLE}}=\arg\max_\theta\sum_i\log p(x_i\mid\theta)$. We maximise the log because it turns products into sums and is monotone.

**Example 1: Gaussian.** $\ell(\mu,\sigma^2)=-\frac n2\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\sum(x_i-\mu)^2$.
1. $\partial\ell/\partial\mu=\frac1{\sigma^2}\sum(x_i-\mu)=0\Rightarrow\hat\mu=\bar x$.
2. $\partial\ell/\partial\sigma^2=-\frac{n}{2\sigma^2}+\frac{1}{2\sigma^4}\sum(x_i-\mu)^2=0\Rightarrow\hat\sigma^2=\frac1n\sum(x_i-\bar x)^2$.

**Bias of $\hat\sigma^2$.** Compute $\mathbb{E}\sum(x_i-\bar x)^2$:
1. $\sum(x_i-\bar x)^2=\sum(x_i-\mu)^2-n(\bar x-\mu)^2$ (expand $x_i-\bar x=(x_i-\mu)-(\bar x-\mu)$; the cross term is $-2(\bar x-\mu)\sum(x_i-\mu)=-2n(\bar x-\mu)^2$).
2. Expectations: $\mathbb{E}\sum(x_i-\mu)^2=n\sigma^2$ and $\mathbb{E}\,n(\bar x-\mu)^2=n\cdot\sigma^2/n=\sigma^2$.
3. So $\mathbb{E}\hat\sigma^2=\frac{n-1}{n}\sigma^2$: biased low. Dividing by $n-1$ (Bessel's correction) removes the bias. One degree of freedom is "used up" estimating the mean.

**Example 2: Bernoulli.** $\ell(p)=k\log p+(n-k)\log(1-p)$ with $k$ successes. $\ell'(p)=k/p-(n-k)/(1-p)=0\Rightarrow\hat p=k/n$. With $n=3$ coin flips all heads, $\hat p=1$: overconfident. Priors fix this.

**MAP estimation.** $\hat\theta_{\text{MAP}}=\arg\max_\theta[\log p(\mathcal{D}\mid\theta)+\log p(\theta)]$. With a Beta$(a,b)$ prior on $p$:
$\log p(\mathcal{D}|p)+\log p(p)=(k+a-1)\log p+(n-k+b-1)\log(1-p)+\text{const}$, so $\hat p_{\text{MAP}}=\frac{k+a-1}{n+a+b-2}$. With $a=b=2$, three heads give $4/5$ instead of 1. A Gaussian prior $\mathcal{N}(0,\tau^2\mathbf{I})$ on weights adds $-\|\mathbf{w}\|^2/(2\tau^2)$: **MAP with a Gaussian prior is L2 regularisation**; a Laplace prior gives L1 (Chapter 8).

**Conjugacy.** The posterior is in the same family as the prior. Beta prior + Bernoulli likelihood: $p(p\mid\mathcal{D})\propto p^{k+a-1}(1-p)^{n-k+b-1}$, i.e. Beta$(a+k,b+n-k)$. The prior acts like $a-1$ and $b-1$ pseudo-observations.

**Properties of the MLE (regularity conditions).** Consistent ($\hat\theta\to\theta^*$); asymptotically normal with covariance $\mathbf{I}(\theta^*)^{-1}/n$, where the **Fisher information** is $\mathbf{I}(\theta)=\mathbb{E}[\nabla\log p\,\nabla\log p^\top]=-\mathbb{E}[\nabla^2\log p]$. **Cramér–Rao:** any unbiased estimator has covariance $\succeq\mathbf{I}^{-1}/n$. Fisher information reappears as the metric of natural gradient (Chapter 35).

*Proof that the two forms of Fisher information agree.* Differentiate $\int p(x|\theta)dx=1$: $\int\nabla p=0$, i.e. $\mathbb{E}[\nabla\log p]=0$ (since $\nabla p=p\nabla\log p$). Differentiate again: $\int\nabla(p\nabla\log p)^\top=\int p\,\nabla\log p\nabla\log p^\top+\int p\,\nabla^2\log p=0$. Rearranging gives the identity. $\square$

---

## 4.5 Statistics for ML experiments

**Bootstrap.** To estimate the uncertainty of any statistic $T(\mathcal{D})$ (accuracy, AUC, a median), resample $\mathcal{D}$ with replacement $B$ times, recompute $T$, and use the spread of the $T^{*b}$. It approximates the sampling distribution by sampling from the empirical distribution.

**Comparing two models.** Evaluate both on the *same* test examples and analyse paired differences. For accuracy use McNemar's test, which looks only at examples where the models disagree: with $n_{01}$ (A right, B wrong) and $n_{10}$, the statistic $(|n_{01}-n_{10}|-1)^2/(n_{01}+n_{10})$ is approximately $\chi^2_1$. Across random seeds use a paired $t$-test or, better, report the mean and a confidence interval over at least 5 seeds.

**Multiple comparisons.** Testing 20 hypotheses at $\alpha=0.05$ gives about one false positive by chance. Bonferroni: use $\alpha/m$. Benjamini–Hochberg controls the false discovery rate. Hyperparameter search on the test set is the ML version of this error.

---

## 4.6 Code lab: MLE, MAP, CLT and the bootstrap

```python
import numpy as np
rng = np.random.default_rng(0)

# Bias of the MLE variance: E[sigma2_mle] = (n-1)/n * sigma2
n, sigma2, reps = 5, 4.0, 200_000
x = rng.normal(0, np.sqrt(sigma2), size=(reps, n))
print("mean of MLE var :", x.var(axis=1, ddof=0).mean(), " theory", (n - 1) / n * sigma2)
print("mean of unbiased:", x.var(axis=1, ddof=1).mean(), " theory", sigma2)

# Beta-Bernoulli posterior after 3 heads with a Beta(2,2) prior
a, b, k, m = 2, 2, 3, 3
print("MLE", k / m, " MAP", (k + a - 1) / (m + a + b - 2), " posterior mean", (a + k) / (a + b + m))

# CLT: standardised means of exponential(1) variables approach N(0,1)
for n in (2, 10, 100):
    z = (rng.exponential(1.0, size=(100_000, n)).mean(1) - 1.0) * np.sqrt(n)
    print(f"n={n:3d}: skewness {((z - z.mean())**3).mean() / z.std()**3:+.3f}  (N(0,1) has 0)")

# Bootstrap CI for test accuracy of a classifier
correct = rng.random(500) < 0.83          # 500 test predictions, true acc 0.83
boot = np.array([rng.choice(correct, size=correct.size, replace=True).mean() for _ in range(5000)])
print("accuracy %.3f, 95%% bootstrap CI [%.3f, %.3f]" % (correct.mean(), *np.percentile(boot, [2.5, 97.5])))
```

The skewness of the exponential mean decays like $2/\sqrt n$, showing how fast the CLT kicks in for a skewed distribution.

---

## 4.7 Worked problems

**Problem 1.** A test for a condition has sensitivity 99% and specificity 95%; prevalence is 1%. Given a positive test, what is the probability of the condition?
*Solution.* $P(C\mid+)=\frac{P(+\mid C)P(C)}{P(+\mid C)P(C)+P(+\mid\neg C)P(\neg C)}=\frac{0.99\cdot0.01}{0.99\cdot0.01+0.05\cdot0.99}=\frac{0.0099}{0.0099+0.0495}=0.1667$. Low base rates dominate: this is why anomaly detectors in security (Chapter 48) drown analysts in false alarms.

**Problem 2.** Derive the MLE of the rate $\lambda$ of an exponential distribution $p(x)=\lambda e^{-\lambda x}$.
*Solution.* $\ell=n\log\lambda-\lambda\sum x_i$; $\ell'=n/\lambda-\sum x_i=0\Rightarrow\hat\lambda=1/\bar x$. $\ell''=-n/\lambda^2<0$ confirms a maximum.

**Problem 3.** How many test examples do you need so that, with 95% confidence, measured accuracy is within 1% of the true accuracy (by Hoeffding)?
*Solution.* Need $2e^{-2n\epsilon^2}\le0.05$ with $\epsilon=0.01$: $n\ge\frac{\log(40)}{2\cdot10^{-4}}=\frac{3.689}{0.0002}\approx18{,}445$. (The CLT gives a smaller $\approx 9{,}604$ at $p=0.5$ because it uses the actual variance $\le1/4$; Hoeffding is distribution-free and slightly conservative.)

---

## 4.8 Quiz

**Q1 (single).** If $X$ and $Y$ are independent with variances 4 and 9, $\mathrm{Var}(2X-Y)$ equals

- (A) $-1$ (B) $7$ (C) $25$ (D) $17$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $\mathrm{Var}(aX+bY)=a^2\mathrm{Var}X+b^2\mathrm{Var}Y+2ab\,\mathrm{Cov}(X,Y)$. Independence gives Cov $=0$. So $4\cdot4+1\cdot9=16+9=25$. Variances never subtract: the minus sign is squared away.
</details>

**Q2 (single).** For a bivariate Gaussian with $\sigma_a^2=4$, $\sigma_b^2=1$, $\mathrm{Cov}=1.5$, the conditional variance $\mathrm{Var}(x_a\mid x_b)$ is

- (A) 4 (B) 1.75 (C) 2.5 (D) 1.5

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\Sigma_{aa}-\Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba}=4-1.5\cdot1\cdot1.5=4-2.25=1.75$. Observing a correlated variable reduces variance; it never increases it for Gaussians, and it does not depend on the observed value.
</details>

**Q3 (single).** The MLE of the variance of a Gaussian divides by $n$. Its expectation is

- (A) $\sigma^2$ (B) $\frac{n-1}{n}\sigma^2$ (C) $\frac{n}{n-1}\sigma^2$ (D) $\sigma^2/n$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Derived in Section 4.4: $\mathbb{E}\sum(x_i-\bar x)^2=n\sigma^2-\sigma^2=(n-1)\sigma^2$; dividing by $n$ gives (B). (D) is the variance of $\bar x$, a different quantity.
</details>

**Q4 (single).** MAP estimation of linear-regression weights with a zero-mean isotropic Gaussian prior is equivalent to

- (A) lasso (B) ridge regression (C) ordinary least squares (D) early stopping

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**
1. Gaussian noise: $-\log p(\mathbf{y}\mid\mathbf{w})=\frac{1}{2\sigma^2}\|\mathbf{y}-\mathbf{X}\mathbf{w}\|^2+c$.
2. Prior $\mathcal{N}(0,\tau^2\mathbf{I})$: $-\log p(\mathbf{w})=\frac{1}{2\tau^2}\|\mathbf{w}\|^2+c$.
3. MAP minimises the sum; multiplying by $2\sigma^2$ gives $\|\mathbf{y}-\mathbf{X}\mathbf{w}\|^2+\lambda\|\mathbf{w}\|^2$ with $\lambda=\sigma^2/\tau^2$: ridge. Lasso corresponds to a Laplace prior. (Early stopping is *approximately* ridge for linear models, but not equivalent.)
</details>

**Q5 (single).** With $n=2{,}500$ test examples, a 95% Hoeffding interval for accuracy has half-width about

- (A) 0.0027 (B) 0.0136 (C) 0.027 (D) 0.05

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $\epsilon=\sqrt{\log(2/\delta)/(2n)}=\sqrt{\log 40/5000}=\sqrt{3.689/5000}=\sqrt{0.000738}\approx0.0272$. (B) is the value for $n=10{,}000$: the width scales as $1/\sqrt n$, so 4× fewer samples doubles it.
</details>

**Q6 (multiple).** Which are true for the Fisher information $\mathbf{I}(\theta)$?

- (A) $\mathbb{E}[\nabla_\theta\log p(x\mid\theta)]=0$.
- (B) $\mathbf{I}(\theta)=-\mathbb{E}[\nabla^2_\theta\log p(x\mid\theta)]$ under regularity conditions.
- (C) $\mathbf{I}(\theta)$ is always positive semi-definite.
- (D) Larger Fisher information means the MLE has larger asymptotic variance.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (A) and (B) are proved in Section 4.4. (C) $\mathbf{I}=\mathbb{E}[\mathbf{s}\mathbf{s}^\top]$ for the score $\mathbf{s}$, and $\mathbf{v}^\top\mathbf{I}\mathbf{v}=\mathbb{E}[(\mathbf{v}^\top\mathbf{s})^2]\ge0$. (D) is reversed: the asymptotic covariance is $\mathbf{I}^{-1}/n$, so more information means *smaller* variance.
</details>

**Q7 (multiple).** You compare two models on the same 1,000 test images. Which practices are sound?

- (A) A paired test such as McNemar's, using only the disagreements.
- (B) Treating the two accuracies as independent samples and running an unpaired test.
- (C) Reporting results over several random seeds with confidence intervals.
- (D) Tuning hyperparameters on the test set and reporting the best test number.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.** (A) Pairing removes example-difficulty variance and is far more powerful. (B) Ignores the strong positive correlation between the two models' errors on the same images, inflating the variance of the difference. (C) Training randomness is a major source of variation. (D) Uses test data for selection: the reported number is optimistically biased (a multiple-comparisons error).
</details>

**Q8 (multiple).** Which statements about conjugate priors are correct?

- (A) A Beta prior is conjugate to a Bernoulli likelihood.
- (B) A Gaussian prior on the mean is conjugate to a Gaussian likelihood with known variance.
- (C) Conjugacy is required for Bayesian inference to be valid.
- (D) A Dirichlet prior is conjugate to a categorical likelihood.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** (A) shown above. (B) the log posterior is a sum of two quadratics in $\mu$, hence quadratic → Gaussian. (D) $\prod\pi_k^{\alpha_k-1}\cdot\prod\pi_k^{n_k}=\prod\pi_k^{\alpha_k+n_k-1}$. (C) is false: conjugacy is a convenience giving closed forms; non-conjugate models are handled by MCMC or variational inference (Chapter 14).
</details>

---

## 4.9 Projects

!!! example "Project 4.1 — How reliable are leaderboards?"
    Take a public benchmark with per-example predictions from several models (or create them with scikit-learn models on a data set). Compute bootstrap and McNemar confidence intervals on pairwise differences. How many reported "improvements" are statistically indistinguishable? Write it up as a short reproducibility study.

!!! example "Project 4.2 — Concentration in practice"
    Empirically compare Markov, Chebyshev, Hoeffding and Bernstein bounds with the true tail probability of sample means for Bernoulli, uniform and heavy-tailed (Pareto) variables. When does Hoeffding fail and why?

!!! example "Project 4.3 — Fisher information of a neural network"
    For a small classifier, estimate the empirical Fisher (outer products of per-example gradients) and the true Fisher (sampling labels from the model). Compare their spectra, and test whether the top eigenvalue tracks the top Hessian eigenvalue during training.

---

## 4.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Statistically sound evaluation of large models**, where each evaluation is expensive and benchmarks are contaminated | Develop sequential testing and active evaluation methods that pick which test items to label; quantify contamination effects with held-out canaries | NeurIPS Datasets & Benchmarks, ICML, JASA |
| **Uncertainty for heavy-tailed and dependent data** (time series, graphs, scientific simulations) | Concentration inequalities for mixing processes; block bootstrap for correlated simulation outputs (e.g. molecular dynamics trajectories) | Annals of Statistics, JMLR, J. Chem. Theory Comput. |
| **Empirical vs true Fisher** in deep learning: when are curvature estimates trustworthy? | Analyse the gap theoretically for softmax models; design better estimators for natural-gradient methods | ICML, ICLR |
| **Bayesian inference at scale** for scientific inverse problems | Combine simulation-based inference (Chapter 37) with amortised posteriors; calibrate against exact posteriors on toy physics problems | NeurIPS, PNAS, Phys. Rev. Lett. |

---

## 4.11 Summary

* Bayes = product rule twice. Linearity of expectation needs no independence.
* Gaussian conditioning: mean shifts by $\boldsymbol\Sigma_{ab}\boldsymbol\Sigma_{bb}^{-1}(\mathbf{x}_b-\boldsymbol\mu_b)$, covariance shrinks by the Schur complement.
* LLN, CLT and Hoeffding quantify how averages concentrate; they set test-set sizes.
* MLE maximises likelihood; MAP adds a log-prior, which is regularisation.
* Evaluate models with paired tests, several seeds, and an untouched test set.
