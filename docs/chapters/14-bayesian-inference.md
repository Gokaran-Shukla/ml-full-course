# Chapter 14 — Bayesian inference and probabilistic programming

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Write down a Bayesian model, derive conjugate posteriors and posterior predictives line by line.
    2. Explain the evidence (marginal likelihood) and Bayesian model comparison, including the automatic Occam factor.
    3. Derive and implement the Laplace approximation, Metropolis–Hastings, Gibbs sampling and Hamiltonian Monte Carlo, and prove detailed balance.
    4. Derive variational inference, mean-field CAVI and the reparameterisation gradient.
    5. Diagnose samplers ($\hat R$, effective sample size) and check models (posterior predictive checks).

**Prerequisites:** Chapters 4, 5, 6, 8.

---

## 14.1 The Bayesian recipe

1. **Model:** prior $p(\theta)$, likelihood $p(\mathcal{D}\mid\theta)$.
2. **Posterior:** $p(\theta\mid\mathcal{D})=\dfrac{p(\mathcal{D}\mid\theta)p(\theta)}{p(\mathcal{D})}$, with evidence $p(\mathcal{D})=\int p(\mathcal{D}\mid\theta)p(\theta)\,d\theta$.
3. **Predict** by averaging over the posterior: $p(x^\ast\mid\mathcal{D})=\int p(x^\ast\mid\theta)p(\theta\mid\mathcal{D})\,d\theta$.
4. **Decide** by minimising posterior expected loss: the posterior mean minimises squared loss, the median absolute loss, the mode 0–1 loss (in the discrete case).

Everything hard in Bayesian ML is the integral in step 2–3. The rest of the chapter is about computing or approximating it.

---

## 14.2 Conjugate models (exact posteriors)

**Beta–Bernoulli.** Prior $\theta\sim\mathrm{Beta}(a,b)$, data: $k$ successes in $n$ trials.
1. Likelihood $\propto\theta^k(1-\theta)^{n-k}$; prior $\propto\theta^{a-1}(1-\theta)^{b-1}$.
2. Product $\propto\theta^{a+k-1}(1-\theta)^{b+n-k-1}$, the kernel of $\mathrm{Beta}(a+k,\,b+n-k)$.
3. Posterior mean $\frac{a+k}{a+b+n}$: a weighted average of the prior mean $\frac{a}{a+b}$ and the MLE $\frac kn$ with weights $\frac{a+b}{a+b+n}$ and $\frac{n}{a+b+n}$. So $a+b$ acts as a "prior sample size".
4. **Predictive** $P(x^\ast=1\mid\mathcal{D})=\int\theta\,p(\theta\mid\mathcal{D})d\theta=\frac{a+k}{a+b+n}$. With $a=b=1$ this is Laplace's rule of succession $\frac{k+1}{n+2}$: after 3 successes in 3 trials it predicts $0.8$, not $1$.

**Gaussian with known variance.** Prior $\mu\sim\mathcal{N}(\mu_0,\tau_0^2)$, data $x_i\sim\mathcal{N}(\mu,\sigma^2)$.
1. Log-posterior $=-\frac{1}{2\sigma^2}\sum(x_i-\mu)^2-\frac{1}{2\tau_0^2}(\mu-\mu_0)^2+c$.
2. Collect $\mu^2$ terms: coefficient $-\frac12\left(\frac{n}{\sigma^2}+\frac{1}{\tau_0^2}\right)$, so posterior precision $\frac{1}{\tau_n^2}=\frac{n}{\sigma^2}+\frac{1}{\tau_0^2}$ (**precisions add**).
3. Collect linear terms: $\mu\left(\frac{\sum x_i}{\sigma^2}+\frac{\mu_0}{\tau_0^2}\right)$; for a Gaussian $-\frac{1}{2\tau_n^2}(\mu-\mu_n)^2$ the linear coefficient is $\mu_n/\tau_n^2$. Hence $\mu_n=\tau_n^2\left(\frac{n\bar x}{\sigma^2}+\frac{\mu_0}{\tau_0^2}\right)$: a precision-weighted average.
4. Predictive: $x^\ast=\mu+\epsilon$ with independent Gaussians, so $x^\ast\mid\mathcal{D}\sim\mathcal{N}(\mu_n,\tau_n^2+\sigma^2)$ — parameter uncertainty plus noise.

**Other conjugate pairs** (same algebra): Gamma–Poisson, Dirichlet–Categorical (counts add to pseudo-counts), Normal–Inverse-Gamma for unknown mean and variance (predictive is Student-$t$), Gaussian–Gaussian linear regression (Chapter 8).

**Exponential families** $p(x\mid\eta)=h(x)\exp(\eta^\top T(x)-A(\eta))$ always have conjugate priors $p(\eta)\propto\exp(\eta^\top\chi-\nu A(\eta))$; the posterior updates $\chi\to\chi+\sum T(x_i)$, $\nu\to\nu+n$. Sufficient statistics are all you need.

---

## 14.3 The evidence and Bayesian model comparison

For models $M_1,M_2$: $\frac{p(M_1\mid\mathcal{D})}{p(M_2\mid\mathcal{D})}=\frac{p(\mathcal{D}\mid M_1)}{p(\mathcal{D}\mid M_2)}\frac{p(M_1)}{p(M_2)}$. The ratio of evidences is the **Bayes factor**.

**Why the evidence penalises complexity (Occam factor).** Suppose the posterior is sharply peaked with width $\Delta_{\text{post}}$ and the prior is flat with width $\Delta_{\text{prior}}$ (one parameter). Then
$$
p(\mathcal{D})=\int p(\mathcal{D}\mid\theta)p(\theta)d\theta\approx p(\mathcal{D}\mid\hat\theta)\cdot\frac{\Delta_{\text{post}}}{\Delta_{\text{prior}}}.
$$
The second factor is $<1$ and shrinks as the prior becomes broader (a more flexible model). With $k$ parameters it is roughly a product of $k$ such factors. The evidence trades best fit against the volume of parameter space wasted.

**BIC.** Applying the Laplace approximation (next section) and keeping terms growing with $n$: $\log p(\mathcal{D})\approx\log p(\mathcal{D}\mid\hat\theta)-\frac k2\log n$. Proof sketch: the Hessian of the log-likelihood grows linearly in $n$, $\mathbf{H}=n\bar{\mathbf{H}}$, so $\log|\mathbf{H}|=k\log n+\log|\bar{\mathbf{H}}|$, and the $O(1)$ terms are dropped.

**Caveats.** The evidence is sensitive to prior widths (an improper prior gives an undefined evidence). For predictive model comparison prefer cross-validation or its Bayesian versions (PSIS-LOO, WAIC).

---

## 14.4 Laplace approximation

Approximate the posterior by a Gaussian at the mode.
1. Let $\Psi(\theta)=\log p(\mathcal{D}\mid\theta)+\log p(\theta)$ and $\hat\theta=\arg\max\Psi$ (the MAP).
2. Taylor expand: $\Psi(\theta)\approx\Psi(\hat\theta)-\frac12(\theta-\hat\theta)^\top\mathbf{A}(\theta-\hat\theta)$ with $\mathbf{A}=-\nabla^2\Psi(\hat\theta)$ (the gradient vanishes at the maximum).
3. Exponentiate: $p(\theta\mid\mathcal{D})\approx\mathcal{N}(\hat\theta,\mathbf{A}^{-1})$.
4. Evidence: $p(\mathcal{D})=\int e^{\Psi}\approx e^{\Psi(\hat\theta)}\int e^{-\frac12\delta^\top\mathbf{A}\delta}d\delta=e^{\Psi(\hat\theta)}(2\pi)^{k/2}|\mathbf{A}|^{-1/2}$.

It is accurate when the posterior is close to Gaussian (large $n$, Bernstein–von Mises). It is the basis of "Laplace redux" for Bayesian neural networks (Chapter 30).

---

## 14.5 Markov chain Monte Carlo

Goal: samples $\theta^{(t)}$ whose distribution converges to $\pi(\theta)\propto p(\mathcal{D}\mid\theta)p(\theta)$, using only the **unnormalised** density.

**Detailed balance.** If a transition kernel satisfies $\pi(\theta)T(\theta\to\theta')=\pi(\theta')T(\theta'\to\theta)$ for all pairs, then $\pi$ is stationary.
*Proof.* $\int\pi(\theta)T(\theta\to\theta')d\theta=\int\pi(\theta')T(\theta'\to\theta)d\theta=\pi(\theta')\int T(\theta'\to\theta)d\theta=\pi(\theta')$, since the kernel integrates to one. Plus irreducibility and aperiodicity, the chain converges to $\pi$ from any start.

**Metropolis–Hastings.** Propose $\theta'\sim q(\theta'\mid\theta)$, accept with $\alpha=\min\left(1,\frac{\pi(\theta')q(\theta\mid\theta')}{\pi(\theta)q(\theta'\mid\theta)}\right)$.
*Detailed balance proof.* For $\theta'\neq\theta$, $T(\theta\to\theta')=q(\theta'\mid\theta)\alpha(\theta,\theta')$. Then
$\pi(\theta)q(\theta'\mid\theta)\min\left(1,\frac{\pi(\theta')q(\theta\mid\theta')}{\pi(\theta)q(\theta'\mid\theta)}\right)=\min\big(\pi(\theta)q(\theta'\mid\theta),\,\pi(\theta')q(\theta\mid\theta')\big)$,
which is symmetric in $(\theta,\theta')$. The normalising constant cancels in the ratio, which is why MH only needs $\pi$ up to a constant. For random-walk proposals in $d$ dimensions, the optimal acceptance rate is about 0.234 and step size must shrink like $d^{-1/2}$: random walk is slow in high dimensions.

**Gibbs sampling.** Update one block at a time from its full conditional $\pi(\theta_j\mid\theta_{-j})$. It is MH with acceptance 1: plug $q(\theta'\mid\theta)=\pi(\theta'_j\mid\theta_{-j})$ (with $\theta'_{-j}=\theta_{-j}$) into the ratio: $\frac{\pi(\theta')\pi(\theta_j\mid\theta_{-j})}{\pi(\theta)\pi(\theta'_j\mid\theta_{-j})}=\frac{\pi(\theta_{-j})}{\pi(\theta_{-j})}=1$ using $\pi(\theta)=\pi(\theta_j\mid\theta_{-j})\pi(\theta_{-j})$. Gibbs is natural for conjugate hierarchical models and the Ising model (Chapter 37); it mixes slowly when variables are strongly correlated.

**Hamiltonian Monte Carlo (HMC).** Physics to the rescue. Add momentum $\mathbf{p}\sim\mathcal{N}(0,\mathbf{M})$ and define $H(\theta,\mathbf{p})=U(\theta)+\frac12\mathbf{p}^\top\mathbf{M}^{-1}\mathbf{p}$ with $U=-\log\pi$. The joint density $\propto e^{-H}$ has $\theta$-marginal $\pi$.
1. Hamilton's equations $\dot\theta=\mathbf{M}^{-1}\mathbf{p}$, $\dot{\mathbf{p}}=-\nabla U$ conserve $H$ and volume (Liouville), so an exact trajectory is an acceptance-1 proposal.
2. Discretise with the **leapfrog** integrator: $\mathbf{p}\leftarrow\mathbf{p}-\frac\epsilon2\nabla U$; $\theta\leftarrow\theta+\epsilon\mathbf{M}^{-1}\mathbf{p}$; $\mathbf{p}\leftarrow\mathbf{p}-\frac\epsilon2\nabla U$. It is symplectic (volume-preserving) and time-reversible, so the Jacobian term in MH is 1.
3. Energy error is $O(\epsilon^2)$ and bounded over long trajectories, so accept with $\min(1,e^{-\Delta H})$ and stay at high acceptance while moving far.
4. Cost per independent sample scales roughly as $d^{1/4}$ vs $d$ for random walk. **NUTS** chooses trajectory length automatically (used in Stan, PyMC, NumPyro).

**Diagnostics.** Run $\ge4$ chains from dispersed starts. $\hat R=\sqrt{\widehat{\mathrm{Var}}^+/W}$ compares between-chain and within-chain variance; want $\hat R<1.01$. Effective sample size $\mathrm{ESS}=N/(1+2\sum_{t\ge1}\rho_t)$ accounts for autocorrelation $\rho_t$: the Monte Carlo standard error of a posterior mean is $\mathrm{sd}/\sqrt{\mathrm{ESS}}$. HMC divergences signal regions of high curvature (reparameterise, e.g. non-centred hierarchical models).

---

## 14.6 Variational inference

Choose a family $q_\phi(\theta)$ and maximise the ELBO (derived in Chapter 12):
$$
\log p(\mathcal{D})=\underbrace{\mathbb{E}_q[\log p(\mathcal{D},\theta)]-\mathbb{E}_q[\log q(\theta)]}_{\mathcal{L}(\phi)}+D_{\mathrm{KL}}\big(q\,\|\,p(\theta\mid\mathcal{D})\big).
$$
Maximising $\mathcal{L}$ minimises the **reverse** KL, which is mode-seeking and tends to **underestimate** posterior variance (Chapter 5).

**Mean-field CAVI.** With $q(\theta)=\prod_jq_j(\theta_j)$, the optimal factor holding others fixed is
$$
\log q_j^\ast(\theta_j)=\mathbb{E}_{-j}[\log p(\mathcal{D},\theta)]+\text{const}.
$$
*Derivation.* Write $\mathcal{L}=\int q_j\,\mathbb{E}_{-j}[\log p]\,d\theta_j-\int q_j\log q_j\,d\theta_j+c=-D_{\mathrm{KL}}(q_j\,\|\,\tilde p_j)+c'$ with $\tilde p_j\propto\exp\mathbb{E}_{-j}[\log p]$. KL is minimised (zero) at $q_j=\tilde p_j$.

**Stochastic VI with the reparameterisation trick.** For $q_\phi=\mathcal{N}(\mathbf{m},\mathrm{diag}(\mathbf{s}^2))$ write $\theta=\mathbf{m}+\mathbf{s}\odot\boldsymbol\epsilon$, $\boldsymbol\epsilon\sim\mathcal{N}(0,\mathbf{I})$. Then
$$
\nabla_\phi\mathbb{E}_{q_\phi}[f(\theta)]=\mathbb{E}_{\boldsymbol\epsilon}[\nabla_\phi f(\mathbf{m}+\mathbf{s}\odot\boldsymbol\epsilon)],
$$
because the distribution of $\boldsymbol\epsilon$ does not depend on $\phi$, so the gradient moves inside the expectation. This is low-variance and is the engine of VAEs (Chapter 22) and Bayesian deep learning. When $\theta$ is discrete, use the score-function (REINFORCE) estimator $\mathbb{E}[f\nabla\log q_\phi]$ with baselines.

---

## 14.7 Hierarchical models and probabilistic programming

**Partial pooling.** Groups $j$ with means $\theta_j\sim\mathcal{N}(\mu,\tau^2)$, data $y_{ij}\sim\mathcal{N}(\theta_j,\sigma^2)$. The posterior mean of $\theta_j$ (given $\mu,\tau$) is a precision-weighted average of the group mean $\bar y_j$ and $\mu$ (Section 14.2): small groups shrink more. This "borrowing strength" beats both no pooling and complete pooling in expected squared error (related to the James–Stein phenomenon).

**Probabilistic programming languages** (Stan, PyMC, NumPyro, Turing.jl) let you write the generative model as code; inference (NUTS, ADVI) is automatic. Typical workflow: prior predictive check → fit → diagnostics → posterior predictive check → model expansion.

**Posterior predictive check.** Simulate replicated data $\mathbf{y}^{\text{rep}}\sim p(\mathbf{y}^{\text{rep}}\mid\mathcal{D})$ and compare a test statistic $T(\mathbf{y}^{\text{rep}})$ with $T(\mathbf{y})$. A tail probability near 0 or 1 flags misfit in the aspect $T$ measures.

---

## 14.8 Code lab: MH, HMC and VI on Bayesian logistic regression

```python
import numpy as np
rng = np.random.default_rng(0)

# data
n, d = 200, 2
X = np.c_[np.ones(n), rng.normal(size=(n, d - 1))]
w_true = np.array([-0.5, 1.5])
y = (rng.random(n) < 1 / (1 + np.exp(-X @ w_true))).astype(float)
alpha = 1.0  # prior w ~ N(0, I/alpha)

def U(w):     # negative log posterior (up to a constant)
    z = X @ w
    return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * alpha * w @ w
def gradU(w):
    p = 1 / (1 + np.exp(-X @ w))
    return X.T @ (p - y) + alpha * w

# Laplace: Newton to the MAP, then Hessian
w = np.zeros(d)
for _ in range(25):
    p = 1 / (1 + np.exp(-X @ w))
    H = X.T @ (X * (p * (1 - p))[:, None]) + alpha * np.eye(d)
    w -= np.linalg.solve(H, gradU(w))
w_map, cov_lap = w, np.linalg.inv(H)

# random-walk Metropolis
def rwm(T=20000, step=0.25):
    w, out, acc = np.zeros(d), [], 0
    for _ in range(T):
        prop = w + step * rng.normal(size=d)
        if np.log(rng.random()) < U(w) - U(prop):
            w, acc = prop, acc + 1
        out.append(w)
    return np.array(out[T // 4:]), acc / T

# HMC with leapfrog
def hmc(T=3000, eps=0.08, L=20):
    w, out, acc = np.zeros(d), [], 0
    for _ in range(T):
        p0 = rng.normal(size=d)
        wn, p = w.copy(), p0 - 0.5 * eps * gradU(w)
        for l in range(L):
            wn = wn + eps * p
            if l < L - 1:
                p = p - eps * gradU(wn)
        p = p - 0.5 * eps * gradU(wn)
        dH = U(wn) + 0.5 * p @ p - U(w) - 0.5 * p0 @ p0
        if np.log(rng.random()) < -dH:
            w, acc = wn, acc + 1
        out.append(w)
    return np.array(out[T // 4:]), acc / T

def ess(x):   # simple ESS from autocorrelations (first-negative truncation)
    x = x - x.mean(); n = len(x)
    ac = np.correlate(x, x, "full")[n - 1:] / (x @ x)
    s = 0
    for r in ac[1:]:
        if r < 0: break
        s += r
    return n / (1 + 2 * s)

S_rw, a_rw = rwm()
S_h, a_h = hmc()
print("MAP / Laplace mean:", w_map.round(3), " sd:", np.sqrt(np.diag(cov_lap)).round(3))
print("RWM  mean:", S_rw.mean(0).round(3), "sd:", S_rw.std(0).round(3), "acc", round(a_rw, 2), "ESS/draw", round(ess(S_rw[:, 1]) / len(S_rw), 3))
print("HMC  mean:", S_h.mean(0).round(3), "sd:", S_h.std(0).round(3), "acc", round(a_h, 2), "ESS/draw", round(ess(S_h[:, 1]) / len(S_h), 3))

# mean-field Gaussian VI with the reparameterisation trick
m, logs = np.zeros(d), np.full(d, -1.0)
for t in range(3000):
    eps_ = rng.normal(size=(16, d))
    W = m + np.exp(logs) * eps_
    G = np.array([gradU(wi) for wi in W])          # grad of -log p
    gm = G.mean(0)
    gs = (G * eps_ * np.exp(logs)).mean(0) - 1.0   # d(-ELBO)/d log s ; entropy term gives -1
    lr = 0.01
    m -= lr * gm; logs -= lr * gs
print("VI   mean:", m.round(3), "sd:", np.exp(logs).round(3), "(mean-field VI typically underestimates sd)")
```

---

## 14.9 Worked problems

**Problem 1.** A coin with prior $\mathrm{Beta}(2,2)$ shows 7 heads in 10 tosses. Posterior, posterior mean, and the probability the next toss is heads?
*Solution.* $\mathrm{Beta}(9,5)$; mean $9/14\approx0.643$; predictive equals the posterior mean, $0.643$.

**Problem 2.** Derive the entropy-term gradient used in the VI lab.
*Solution.* For a diagonal Gaussian, $H[q]=\sum_j\log s_j+\frac d2(1+\log2\pi)$. We minimise $-\mathrm{ELBO}=\mathbb{E}_q[U(\theta)]-H[q]$, so $\partial(-H)/\partial\log s_j=-1$. The expectation term by reparameterisation: $\partial_{\log s_j}\mathbb{E}[U(\mathbf{m}+\mathbf{s}\odot\boldsymbol\epsilon)]=\mathbb{E}[\partial_jU\cdot\epsilon_js_j]$. Adding gives the code's `gs`.

**Problem 3.** Show that the posterior predictive of Bayesian linear regression has variance $\sigma^2+\mathbf{x}^{\ast\top}\mathbf{S}_n\mathbf{x}^\ast$.
*Solution.* $y^\ast=\mathbf{w}^\top\mathbf{x}^\ast+\epsilon$ with $\mathbf{w}\sim\mathcal{N}(\mathbf{m}_n,\mathbf{S}_n)$ independent of $\epsilon$; variance of a linear function $\mathbf{x}^{\ast\top}\mathbf{S}_n\mathbf{x}^\ast$ plus $\sigma^2$.

---

## 14.10 Quiz

**Q1 (single).** With prior $\mathrm{Beta}(1,1)$ and 0 successes in 4 trials, the predictive probability of success is

- (A) 0 (B) 1/6 (C) 1/5 (D) 1/4

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\frac{a+k}{a+b+n}=\frac{1+0}{2+4}=\frac16$. Bayesian averaging never gives exactly 0 from finite data under this prior.
</details>

**Q2 (single).** In Metropolis–Hastings the normalising constant of the target

- (A) must be known (B) cancels in the acceptance ratio (C) is estimated by the sampler (D) sets the step size

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\alpha$ uses the ratio $\pi(\theta')/\pi(\theta)$, so any constant factor cancels. MH does *not* estimate the evidence (C).
</details>

**Q3 (single).** The leapfrog integrator is used in HMC mainly because it is

- (A) exact (B) volume-preserving and time-reversible (C) first-order accurate (D) cheaper than Euler

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** These properties make the proposal's Jacobian 1 and the reverse move valid, so the simple $\min(1,e^{-\Delta H})$ acceptance is correct. It is second-order (C wrong) and not exact (A wrong); its cost per step is similar to Euler.
</details>

**Q4 (single).** Mean-field VI minimising $D_{\mathrm{KL}}(q\|p)$ on a correlated Gaussian posterior typically gives marginal variances that are

- (A) too large (B) correct (C) too small (D) infinite

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** For a Gaussian target with precision $\boldsymbol\Lambda$, the optimal mean-field factor has variance $1/\Lambda_{jj}$, the *conditional* variance, which is $\le\Sigma_{jj}$, the marginal variance (equality only without correlation). Proof: $\Sigma_{jj}=1/(\Lambda_{jj}-\boldsymbol\Lambda_{j,-j}\boldsymbol\Lambda_{-j,-j}^{-1}\boldsymbol\Lambda_{-j,j})\ge1/\Lambda_{jj}$ by the Schur complement, as the subtracted term is non-negative.
</details>

**Q5 (single).** BIC approximates the log-evidence by the maximised log-likelihood minus

- (A) $k$ (B) $\frac{k}{2}\log n$ (C) $k\log n$ (D) $\frac{n}{2}\log k$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** From the Laplace approximation, $-\frac12\log|\mathbf{A}|\approx-\frac k2\log n$ as the Hessian scales with $n$. AIC uses $k$ (A).
</details>

**Q6 (multiple).** Which statements about Gibbs sampling are true?

- (A) It is a special case of MH with acceptance probability 1.
- (B) It requires the full conditional distributions.
- (C) It mixes well regardless of correlations.
- (D) It can be applied to discrete variables.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** (A) proven in 14.5; (B) by construction; (D) e.g. Ising spins. (C) is false: with strong correlation, coordinate moves are tiny and mixing is slow.
</details>

**Q7 (multiple).** Which indicate an MCMC problem?

- (A) $\hat R=1.15$ (B) ESS of 40 out of 4000 draws (C) HMC divergences (D) Acceptance 0.65 for HMC

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (A) chains disagree; (B) strong autocorrelation means few effective samples; (C) divergences mean the integrator failed in high-curvature regions, biasing results. (D) is a typical healthy HMC acceptance (targets around 0.65–0.9).
</details>

**Q8 (multiple).** The reparameterisation trick

- (A) gives lower-variance gradients than the score-function estimator in typical continuous problems
- (B) requires $\theta$ to be a differentiable function of $\phi$ and parameter-free noise
- (C) works directly for discrete latent variables
- (D) is used to train VAEs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** (C) is false: a discrete sample is not differentiable in $\phi$; use score-function estimators or continuous relaxations (Gumbel–softmax).
</details>

---

## 14.11 Projects

!!! example "Project 14.1 — Bayesian calibration of a physical model"
    Take a model with a few parameters (e.g. a Debye or Einstein heat-capacity fit, or a reaction rate law) and noisy synthetic data. Fit with NUTS (PyMC or NumPyro) and with Laplace. Report posterior correlations, a posterior predictive check, and how the evidence chooses between two competing physical models. Write it up as a 4-page short paper.

!!! example "Project 14.2 — Build your own NUTS-lite"
    Extend the lab's HMC with dual-averaging step-size adaptation and a diagonal mass matrix estimated in warm-up. Benchmark ESS per gradient evaluation against random-walk Metropolis on a 50-dimensional correlated Gaussian and on Neal's funnel; show and fix the funnel's divergences by non-centred parameterisation.

---

## 14.12 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Scalable, accurate posteriors for large models** (beyond mean-field) | Normalising-flow VI, Laplace on subnetworks, SG-MCMC with control variates; measure calibration, not just accuracy | NeurIPS, ICML, JMLR |
| **Simulation-based (likelihood-free) inference** for physics/biology simulators | Neural posterior/likelihood/ratio estimation with coverage tests (Chapter 37) | PNAS, PRD, NeurIPS |
| **Robust Bayes under model misspecification** | Generalised (Gibbs) posteriors, power posteriors, safe-Bayes learning rates | JRSS-B, Bayesian Analysis |
| **Amortised inference** across many datasets | Neural processes, transformer-based posterior estimators, meta-learned samplers | ICLR, AISTATS |

---

## 14.13 Summary

* Posterior ∝ likelihood × prior; predict by averaging; conjugacy gives closed forms (precisions add).
* The evidence carries an automatic Occam factor; BIC is its large-$n$ approximation.
* MCMC: detailed balance ⇒ correctness; HMC uses gradients and Hamiltonian dynamics to scale.
* VI: optimise the ELBO; mean-field underestimates variance; reparameterisation gives low-variance gradients.
