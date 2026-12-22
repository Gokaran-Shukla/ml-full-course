# Chapter 22 — Variational autoencoders and normalising flows

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Derive the VAE objective (ELBO) for a deep latent-variable model, including the closed-form Gaussian KL and the reparameterised gradient.
    2. Explain posterior collapse, the β-VAE trade-off and the importance-weighted bound, and prove that IWAE is tighter.
    3. Derive the change-of-variables formula and build coupling and autoregressive flows with tractable Jacobians.
    4. Explain continuous flows (neural ODEs) and the instantaneous change of variables.
    5. Use latent-variable and flow models in science: Boltzmann generators, latent spaces for molecules and materials, likelihood-based anomaly detection.

**Prerequisites:** Chapters 5, 12, 13, 14, 16.

---

## 22.1 Deep latent-variable models

Generative model: $\mathbf{z}\sim p(\mathbf{z})=\mathcal{N}(0,\mathbf{I})$, $\mathbf{x}\sim p_\theta(\mathbf{x}\mid\mathbf{z})$, where a neural network (the **decoder**) outputs the parameters of $p_\theta(\mathbf{x}\mid\mathbf{z})$. The marginal likelihood $p_\theta(\mathbf{x})=\int p_\theta(\mathbf{x}\mid\mathbf{z})p(\mathbf{z})d\mathbf{z}$ is intractable, and so is the posterior. With a linear decoder and Gaussian noise this is probabilistic PCA (Chapter 13); the VAE is its non-linear generalisation.

---

## 22.2 The VAE objective

Introduce an **encoder** (inference network) $q_\phi(\mathbf{z}\mid\mathbf{x})=\mathcal{N}(\boldsymbol\mu_\phi(\mathbf{x}),\mathrm{diag}(\boldsymbol\sigma_\phi^2(\mathbf{x})))$, shared across data points (**amortised** inference).

**ELBO derivation.**
1. $\log p_\theta(\mathbf{x})=\log\int q_\phi(\mathbf{z}\mid\mathbf{x})\frac{p_\theta(\mathbf{x},\mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})}d\mathbf{z}$.
2. By Jensen ($\log$ concave): $\ge\mathbb{E}_q\left[\log\frac{p_\theta(\mathbf{x},\mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})}\right]=:\mathcal{L}(\theta,\phi;\mathbf{x})$.
3. Split $p_\theta(\mathbf{x},\mathbf{z})=p_\theta(\mathbf{x}\mid\mathbf{z})p(\mathbf{z})$:
$$
\mathcal{L}=\underbrace{\mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}[\log p_\theta(\mathbf{x}\mid\mathbf{z})]}_{\text{reconstruction}}-\underbrace{D_{\mathrm{KL}}\big(q_\phi(\mathbf{z}\mid\mathbf{x})\,\|\,p(\mathbf{z})\big)}_{\text{regulariser}}.
$$
4. The gap is exactly $\log p_\theta(\mathbf{x})-\mathcal{L}=D_{\mathrm{KL}}(q_\phi(\mathbf{z}\mid\mathbf{x})\|p_\theta(\mathbf{z}\mid\mathbf{x}))\ge0$ (Chapter 12). Maximising $\mathcal{L}$ over $\theta$ and $\phi$ jointly fits the model and improves the posterior approximation.

**Closed-form KL** for $q=\mathcal{N}(\boldsymbol\mu,\mathrm{diag}\,\boldsymbol\sigma^2)$, $p=\mathcal{N}(0,\mathbf{I})$ (from the general Gaussian KL, Chapter 5, with $\boldsymbol\Sigma_1=\mathrm{diag}\,\boldsymbol\sigma^2$, $\boldsymbol\Sigma_2=\mathbf{I}$):
$$
D_{\mathrm{KL}}=\frac12\sum_{j=1}^{k}\left(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2\right).
$$
Each term is $\ge0$: $\sigma^2-1-\log\sigma^2\ge0$ because $\log u\le u-1$, and it vanishes iff $\mu_j=0,\sigma_j=1$.

**Reparameterised gradient.** $\mathbf{z}=\boldsymbol\mu_\phi(\mathbf{x})+\boldsymbol\sigma_\phi(\mathbf{x})\odot\boldsymbol\epsilon$, $\boldsymbol\epsilon\sim\mathcal{N}(0,\mathbf{I})$ (Chapter 14). One sample per data point usually suffices.

**Decoder likelihoods.** Gaussian with fixed variance $\sigma^2$: reconstruction $=-\frac{1}{2\sigma^2}\|\mathbf{x}-\hat{\mathbf{x}}\|^2+c$, so $\sigma^2$ sets the trade-off between sharpness and KL; Bernoulli for binary pixels; categorical for tokens.

---

## 22.3 Pathologies and refinements

**Posterior collapse.** If the decoder is powerful (e.g. autoregressive), it can model $\mathbf{x}$ without $\mathbf{z}$; then the optimum sets $q_\phi(\mathbf{z}\mid\mathbf{x})=p(\mathbf{z})$ (KL = 0) and latents are ignored. Remedies: KL annealing (warm-up of the KL weight), free bits (only penalise KL above a floor per dimension), weaker decoders, $\delta$-VAE constraints.

**β-VAE.** Maximise $\mathbb{E}[\log p(\mathbf{x}\mid\mathbf{z})]-\beta D_{\mathrm{KL}}$. $\beta>1$ pushes towards factorised, sometimes more interpretable ("disentangled") latents at the cost of reconstruction; this traces a rate–distortion curve, with rate $=\mathbb{E}[D_{\mathrm{KL}}]$ (an upper bound on the mutual information $I(\mathbf{x};\mathbf{z})$). Note: unsupervised disentanglement is not identifiable without inductive biases (Locatello et al.).

**Importance-weighted bound (IWAE).** With $K$ samples $\mathbf{z}_k\sim q$ and weights $w_k=p(\mathbf{x},\mathbf{z}_k)/q(\mathbf{z}_k\mid\mathbf{x})$,
$$
\mathcal{L}_K=\mathbb{E}\left[\log\frac1K\sum_{k=1}^Kw_k\right].
$$
**Theorem.** $\mathcal{L}_1\le\mathcal{L}_K\le\mathcal{L}_{K+1}\le\log p(\mathbf{x})$, and $\mathcal{L}_K\to\log p(\mathbf{x})$ as $K\to\infty$ under bounded weights.
*Proof of monotonicity.* For any subset $I$ of size $m<K$ drawn uniformly, $\frac1K\sum_{k=1}^Kw_k=\mathbb{E}_I\left[\frac1m\sum_{i\in I}w_i\right]$ (each index appears in a fraction $m/K$ of subsets). By Jensen, $\log\mathbb{E}_I[\cdot]\ge\mathbb{E}_I[\log\cdot]$. Taking expectations over the $w$'s, the terms on the right all have the distribution of an $m$-sample bound, so $\mathcal{L}_K\ge\mathcal{L}_m$. Upper bound: $\mathbb{E}[\frac1K\sum w_k]=p(\mathbf{x})$ and Jensen. Convergence: by the law of large numbers the average converges to $p(\mathbf{x})$. ∎
IWAE also gives practical estimates of $\log p(\mathbf{x})$ for model comparison.

**Discrete latents.** VQ-VAE replaces the Gaussian latent with a learned codebook (nearest-neighbour quantisation, straight-through gradients) — the tokenizer behind many image and audio generators and latent diffusion (Chapter 23).

---

## 22.4 Normalising flows

A flow is an invertible, differentiable map $\mathbf{x}=f(\mathbf{z})$ with $\mathbf{z}\sim p_Z$ simple. Exact likelihoods follow from the **change-of-variables formula**.

**Derivation (1-D, then general).** For monotone $f$, $P(X\le x)=P(Z\le f^{-1}(x))$; differentiating, $p_X(x)=p_Z(f^{-1}(x))\left|\frac{d f^{-1}}{dx}\right|$. In $d$ dimensions, a small volume element $d\mathbf{z}$ maps to a volume $|\det\mathbf{J}_f|\,d\mathbf{z}$, and probability mass is conserved:
$$
\log p_X(\mathbf{x})=\log p_Z(\mathbf{z})-\log\left|\det\frac{\partial f}{\partial\mathbf{z}}\right|,\qquad\mathbf{z}=f^{-1}(\mathbf{x}).
$$
For a composition $f=f_K\circ\cdots\circ f_1$, log-determinants add. Training maximises exact log-likelihood (Chapter 5: minimises forward KL from data to model).

**Making determinants cheap.** A general $d\times d$ determinant costs $O(d^3)$. Use triangular Jacobians:

* **Affine coupling (RealNVP).** Split $\mathbf{z}=(\mathbf{z}_a,\mathbf{z}_b)$: $\mathbf{x}_a=\mathbf{z}_a$, $\mathbf{x}_b=\mathbf{z}_b\odot\exp(s(\mathbf{z}_a))+t(\mathbf{z}_a)$ with arbitrary networks $s,t$. The Jacobian is block lower-triangular with diagonal blocks $\mathbf{I}$ and $\mathrm{diag}(e^{s(\mathbf{z}_a)})$, so $\log|\det\mathbf{J}|=\sum_js_j(\mathbf{z}_a)$. Inverse: $\mathbf{z}_b=(\mathbf{x}_b-t(\mathbf{x}_a))\odot e^{-s(\mathbf{x}_a)}$ — no need to invert $s$ or $t$. Alternate which half is transformed; add invertible $1\times1$ convolutions or permutations (Glow).
* **Autoregressive flows.** $x_i=z_i\,e^{\alpha_i(\mathbf{x}_{<i})}+\mu_i(\mathbf{x}_{<i})$: triangular Jacobian, $\log|\det|=\sum_i\alpha_i$. MAF: fast density evaluation, slow sampling; IAF: the reverse.
* **Spline flows:** monotone rational-quadratic splines per dimension inside coupling layers — very expressive.

**Continuous normalising flows.** $\dot{\mathbf{z}}(t)=\mathbf{v}_\theta(\mathbf{z}(t),t)$. The log-density evolves by the **instantaneous change of variables** $\frac{d\log p(\mathbf{z}(t))}{dt}=-\nabla\cdot\mathbf{v}_\theta$ (the continuity equation along trajectories). *Derivation:* the continuity equation $\partial_tp+\nabla\cdot(p\mathbf{v})=0$ gives, along a trajectory, $\frac{d}{dt}p=\partial_tp+\mathbf{v}\cdot\nabla p=-p\nabla\cdot\mathbf{v}$; divide by $p$. The divergence can be estimated with Hutchinson's trace estimator $\mathbb{E}[\boldsymbol\epsilon^\top\mathbf{J}\boldsymbol\epsilon]$. **Flow matching** (Chapter 23) trains such vector fields by regression without simulating the ODE.

---

## 22.5 Science applications

* **Boltzmann generators (Noé et al.).** Train a flow to sample $p(\mathbf{x})\propto e^{-U(\mathbf{x})/k_BT}$ by minimising the reverse KL $\mathbb{E}_{q}[U(\mathbf{x})/k_BT+\log q(\mathbf{x})]$ (needs only the energy, not samples) and/or forward KL on MD data. Exact likelihoods allow **reweighting**: $w=e^{-U/k_BT}/q$, giving unbiased equilibrium averages and free-energy differences. Equivariant flows respect molecular symmetries.
* **Lattice field theory.** Flows sample lattice configurations (e.g. $\phi^4$, U(1) and SU(N) gauge theories) to beat critical slowing down; gauge-equivariant flows preserve local symmetry (Chapter 37).
* **Latent spaces for discovery.** VAEs on molecules (SMILES/graphs) or crystal structures give continuous spaces in which to optimise properties with BO (Chapters 15, 40); beware of decoding invalid structures and of "holes" in the latent space.
* **Anomaly detection** in particle physics and astronomy via likelihoods — with the caveat that likelihood models can assign higher density to out-of-distribution data (Nalisnick et al.); use likelihood ratios or typicality tests.

---

## 22.6 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

# 1) Closed-form Gaussian KL vs Monte Carlo
mu, sig = np.array([0.5, -1.0, 2.0]), np.array([0.3, 1.5, 0.8])
kl_closed = 0.5 * np.sum(mu**2 + sig**2 - 1 - np.log(sig**2))
z = mu + sig * rng.normal(size=(400000, 3))
logq = -0.5 * (((z - mu) / sig) ** 2 + np.log(2 * np.pi * sig**2)).sum(1)
logp = -0.5 * (z**2 + np.log(2 * np.pi)).sum(1)
print(f"KL closed {kl_closed:.4f}  Monte Carlo {np.mean(logq - logp):.4f}")

# 2) Affine coupling layer: invertibility and log|det J| vs numerical Jacobian
d = 6; da = 3
Ws = rng.normal(0, 0.5, (da, d - da)); Wt = rng.normal(0, 0.5, (da, d - da))
s_net = lambda za: np.tanh(za @ Ws); t_net = lambda za: za @ Wt
def fwd(zv):
    za, zb = zv[:da], zv[da:]
    return np.concatenate([za, zb * np.exp(s_net(za)) + t_net(za)])
def inv(xv):
    xa, xb = xv[:da], xv[da:]
    return np.concatenate([xa, (xb - t_net(xa)) * np.exp(-s_net(xa))])
z0 = rng.normal(size=d); x0 = fwd(z0)
J = np.array([(fwd(z0 + 1e-6 * e) - fwd(z0 - 1e-6 * e)) / 2e-6 for e in np.eye(d)]).T
print("inverse exact:", np.allclose(inv(x0), z0), "| logdet analytic", round(s_net(z0[:da]).sum(), 6),
      "numerical", round(np.log(abs(np.linalg.det(J))), 6))

# 3) IWAE bounds tighten with K on a linear-Gaussian model with known log p(x)
#    z ~ N(0,1), x | z ~ N(a z, s^2)  =>  x ~ N(0, a^2 + s^2); use a deliberately poor q(z|x)
a, s = 2.0, 0.5; x = 1.3
logpx = -0.5 * (x**2 / (a**2 + s**2) + np.log(2 * np.pi * (a**2 + s**2)))
qm, qs = 0.3, 0.6            # true posterior: mean a x/(a^2+s^2)=0.612, sd s/sqrt(a^2+s^2)=0.243
def bound(K, reps=20000):
    zz = qm + qs * rng.normal(size=(reps, K))
    logw = (-0.5 * (zz**2 + np.log(2 * np.pi)) - 0.5 * ((x - a * zz)**2 / s**2 + np.log(2 * np.pi * s**2))
            + 0.5 * (((zz - qm) / qs)**2 + np.log(2 * np.pi * qs**2)))
    m = logw.max(1, keepdims=True)
    return np.mean(m[:, 0] + np.log(np.mean(np.exp(logw - m), 1)))
print("log p(x) =", round(logpx, 4), "| IWAE bounds K=1,5,50,500:", [round(float(bound(K)), 4) for K in (1, 5, 50, 500)])

# 4) A 1-D flow fitted by maximum likelihood: x = mu + exp(a) * sinh-arcsinh transform of z
from scipy.optimize import minimize
data = np.concatenate([rng.gamma(2.0, 1.0, 3000)])      # skewed target
def nll(p):
    m, la, eps, ld = p; dlt = np.exp(ld)
    # forward: x = m + e^la * sinh((asinh(z) + eps) / dlt)  ; invert for z
    u = (data - m) / np.exp(la)
    zz = np.sinh(dlt * np.arcsinh(u) - eps)
    # log |dz/dx| = log(dlt) + log cosh(dlt*asinh(u) - eps) - 0.5 log(1+u^2) - la
    logjac = ld + np.log(np.cosh(dlt * np.arcsinh(u) - eps)) - 0.5 * np.log1p(u**2) - la
    return -np.mean(-0.5 * zz**2 - 0.5 * np.log(2 * np.pi) + logjac)
res = minimize(nll, [2.0, 0.0, 0.0, 0.0], method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
gauss_nll = 0.5 * np.log(2 * np.pi * np.e * data.var())
print(f"flow NLL {res.fun:.4f} vs best single Gaussian NLL {gauss_nll:.4f} (lower is better)")
```

---

## 22.7 Worked problems

**Problem 1.** A VAE encoder outputs $\mu=(0,0)$, $\log\sigma^2=(0,0)$ for every input. What is the KL term and what does it mean?
*Solution.* $\frac12\sum(0+1-1-0)=0$. The posterior equals the prior for every $\mathbf{x}$: the latent carries no information (posterior collapse).

**Problem 2.** Compute $\log|\det\mathbf{J}|$ of the linear flow $\mathbf{x}=\mathbf{L}\mathbf{z}+\mathbf{b}$ with lower-triangular $\mathbf{L}$.
*Solution.* $\log|\det\mathbf{L}|=\sum_i\log|L_{ii}|$; $O(d)$ after the triangular structure is enforced.

**Problem 3.** Show the reverse-KL objective of a Boltzmann generator equals a free-energy bound.
*Solution.* $D_{\mathrm{KL}}(q\|p)=\mathbb{E}_q[\log q+U/k_BT]+\log Z$. Since KL $\ge0$: $-\log Z\le\mathbb{E}_q[U/k_BT+\log q]$, i.e. $F=-k_BT\log Z\le\mathbb{E}_q[U]-k_BT\,H[q]$: the Gibbs–Bogoliubov variational free energy. Minimising the loss tightens this upper bound on the free energy.

---

## 22.8 Quiz

**Q1 (single).** The KL term for $q=\mathcal{N}(1,1)$ (1-D) against $\mathcal{N}(0,1)$ is

- (A) 0 (B) 0.5 (C) 1 (D) 2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\frac12(\mu^2+\sigma^2-1-\log\sigma^2)=\frac12(1+1-1-0)=0.5$.
</details>

**Q2 (single).** The gap between $\log p(\mathbf{x})$ and the ELBO equals

- (A) $D_{\mathrm{KL}}(q(\mathbf{z}\mid\mathbf{x})\|p(\mathbf{z}))$ (B) $D_{\mathrm{KL}}(q(\mathbf{z}\mid\mathbf{x})\|p(\mathbf{z}\mid\mathbf{x}))$ (C) the reconstruction error (D) zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The posterior KL (22.2 step 4). (A) is the regulariser inside the ELBO, a different quantity.
</details>

**Q3 (single).** The log-determinant of an affine coupling layer is

- (A) $\sum_jt_j(\mathbf{z}_a)$ (B) $\sum_js_j(\mathbf{z}_a)$ (C) $\prod_je^{s_j}$ (D) zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Triangular Jacobian with diagonal $e^{s_j}$; the log of the product is $\sum s_j$. (C) is $|\det|$ itself, not its log.
</details>

**Q4 (single).** For IWAE with $K$ samples, increasing $K$

- (A) loosens the bound (B) tightens it towards $\log p(\mathbf{x})$ (C) leaves it unchanged (D) makes it exceed $\log p(\mathbf{x})$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Proven in 22.3 and visible in the lab.
</details>

**Q5 (single).** In a continuous normalising flow, $\frac{d}{dt}\log p(\mathbf{z}(t))$ equals

- (A) $\nabla\cdot\mathbf{v}$ (B) $-\nabla\cdot\mathbf{v}$ (C) $\|\mathbf{v}\|^2$ (D) $\det\nabla\mathbf{v}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** From the continuity equation along characteristics (22.4). Expanding flows ($\nabla\cdot\mathbf{v}>0$) dilute density.
</details>

**Q6 (multiple).** Posterior collapse is encouraged by

- (A) very powerful autoregressive decoders (B) a large β (C) free-bits constraints (D) KL annealing from 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.** Free bits and KL annealing are remedies (C, D).
</details>

**Q7 (multiple).** Normalising flows

- (A) give exact log-likelihoods (B) require invertible transformations with tractable Jacobians (C) must have latent dimension smaller than data dimension (D) allow reweighting samples to an unnormalised target

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Invertibility forces equal dimensions (C false; this is a known limitation for data on low-dimensional manifolds).
</details>

**Q8 (multiple).** Which are valid uses or properties of Boltzmann generators?

- (A) training with reverse KL needs only $U(\mathbf{x})$ (B) importance weights correct sampling bias (C) they guarantee samples are independent of the flow's quality (D) reverse KL can miss metastable states (mode-seeking)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Sample quality depends on the flow; poor overlap gives huge weight variance (C false). Reverse KL is mode-seeking (Chapter 5), hence (D).
</details>

---

## 22.9 Projects

!!! example "Project 22.1 — A Boltzmann generator for a 2-D double well and for alanine dipeptide"
    Train a RealNVP flow on a 2-D double-well potential with reverse KL, forward KL and their mixture. Measure mode coverage, effective sample size of importance weights, and the free-energy difference between wells vs ground truth from numerical integration. Then scale to alanine dipeptide in internal coordinates using MD data.

!!! example "Project 22.2 — A crystal-structure VAE with property-guided search"
    Build a VAE on a materials representation (e.g. composition + lattice + fractional coordinates, or a voxel/graph encoding). Train a property predictor on the latent space and run Bayesian optimisation in the latent space. Validate candidates with a cheap physics model (e.g. a universal ML potential) and report validity, novelty and uniqueness.

---

## 22.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Scalable Boltzmann generators for proteins and materials** | Equivariant/transferable flows, flow matching, combination with MD and annealed importance sampling | Science, Nature Comms, ICML |
| **Flows on manifolds and with symmetries** (tori, SO(3), gauge groups) | Riemannian CNFs, gauge-equivariant flows, symmetric coupling layers | NeurIPS, PRL, PRD |
| **Reliable likelihood-based OOD detection** | Likelihood ratios, typicality, density of features rather than pixels | ICLR, AISTATS |
| **Identifiable latent variables** for science | Identifiability with auxiliary variables/time; causal representation learning (Chapter 29) | JMLR, NeurIPS |

---

## 22.11 Summary

* VAE: maximise ELBO = reconstruction − KL; closed-form Gaussian KL; reparameterisation for gradients.
* Watch for posterior collapse; IWAE bounds tighten with more samples.
* Flows: exact likelihood via change of variables; coupling/autoregressive designs keep Jacobians triangular.
* Boltzmann generators, lattice flows and latent-space optimisation are major scientific uses.
