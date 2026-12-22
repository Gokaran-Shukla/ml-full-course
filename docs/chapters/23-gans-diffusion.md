# Chapter 23 — GANs, diffusion models and flow matching

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Derive the GAN optimal discriminator and show the generator minimises a Jensen–Shannon divergence; explain mode collapse and Wasserstein GANs.
    2. Derive the DDPM forward process in closed form, the noise-prediction loss, and its link to denoising score matching and Tweedie's formula.
    3. Write diffusion as SDEs, derive the reverse-time SDE and probability-flow ODE, and implement samplers.
    4. Explain classifier and classifier-free guidance, latent diffusion and conditional generation.
    5. Derive flow matching with straight conditional paths, and apply generative models to molecules, materials and physics.

**Prerequisites:** Chapters 5, 14, 22.

---

## 23.1 Generative adversarial networks

A generator $G_\theta(\mathbf{z})$ maps noise to samples; a discriminator $D_\psi(\mathbf{x})\in(0,1)$ tells real from fake. The minimax game:
$$
\min_G\max_D\;V(D,G)=\mathbb{E}_{p_{\text{data}}}[\log D(\mathbf{x})]+\mathbb{E}_{p_G}[\log(1-D(\mathbf{x}))].
$$

**Optimal discriminator.** For fixed $G$, $V=\int\big(p_{\text{data}}(\mathbf{x})\log D(\mathbf{x})+p_G(\mathbf{x})\log(1-D(\mathbf{x}))\big)d\mathbf{x}$. Maximise pointwise: $f(D)=a\log D+b\log(1-D)$ has $f'(D)=a/D-b/(1-D)=0\Rightarrow D=\frac{a}{a+b}$, a maximum since $f''<0$. So
$$
D^\ast(\mathbf{x})=\frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x})+p_G(\mathbf{x})}.
$$

**Generator objective at $D^\ast$.** Let $m=\frac12(p_{\text{data}}+p_G)$.
$$
V(D^\ast,G)=\mathbb{E}_{p_{\text{data}}}\left[\log\frac{p_{\text{data}}}{2m}\right]+\mathbb{E}_{p_G}\left[\log\frac{p_G}{2m}\right]=-\log4+2\,\mathrm{JS}(p_{\text{data}}\|p_G),
$$
with $\mathrm{JS}=\frac12D_{\mathrm{KL}}(p_{\text{data}}\|m)+\frac12D_{\mathrm{KL}}(p_G\|m)\ge0$, zero iff $p_G=p_{\text{data}}$. So the global optimum is $p_G=p_{\text{data}}$, $D^\ast=\frac12$.

**Practical issues.** (1) *Saturation:* early on $D$ easily rejects fakes and $\log(1-D(G(\mathbf{z})))$ has vanishing gradient; use the non-saturating loss $-\log D(G(\mathbf{z}))$. (2) *Disjoint supports:* real data lies on low-dimensional manifolds, so JS is constant ($\log2$) when supports do not overlap and gives no gradient. (3) *Mode collapse:* $G$ maps many $\mathbf{z}$ to a few modes. (4) Minimax optimisation can cycle rather than converge.

**Wasserstein GAN.** Use the earth-mover distance via Kantorovich–Rubinstein duality $W_1(p,q)=\sup_{\|f\|_L\le1}\mathbb{E}_p[f]-\mathbb{E}_q[f]$; a 1-Lipschitz critic (gradient penalty or spectral normalisation) gives useful gradients even for disjoint supports, because $W_1$ varies continuously as distributions move apart. GANs remain strong for fast one-step sampling and super-resolution, but diffusion models now dominate quality and coverage.

---

## 23.2 Denoising diffusion probabilistic models (DDPM)

**Forward process.** $q(\mathbf{x}_t\mid\mathbf{x}_{t-1})=\mathcal{N}(\sqrt{1-\beta_t}\,\mathbf{x}_{t-1},\beta_t\mathbf{I})$, $t=1..T$, with a small increasing schedule $\beta_t$.

**Closed form for any $t$.** Let $\alpha_t=1-\beta_t$, $\bar\alpha_t=\prod_{s\le t}\alpha_s$.
1. $\mathbf{x}_1=\sqrt{\alpha_1}\mathbf{x}_0+\sqrt{1-\alpha_1}\boldsymbol\epsilon_1$.
2. $\mathbf{x}_2=\sqrt{\alpha_2}\mathbf{x}_1+\sqrt{1-\alpha_2}\boldsymbol\epsilon_2=\sqrt{\alpha_1\alpha_2}\mathbf{x}_0+\sqrt{\alpha_2(1-\alpha_1)}\boldsymbol\epsilon_1+\sqrt{1-\alpha_2}\boldsymbol\epsilon_2$.
3. The two noise terms are independent Gaussians; variances add: $\alpha_2(1-\alpha_1)+(1-\alpha_2)=1-\alpha_1\alpha_2$.
4. By induction, $\boxed{\mathbf{x}_t=\sqrt{\bar\alpha_t}\,\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon}$, $\boldsymbol\epsilon\sim\mathcal{N}(0,\mathbf{I})$. As $\bar\alpha_T\to0$, $\mathbf{x}_T\approx\mathcal{N}(0,\mathbf{I})$.

**Reverse process.** Learn $p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t)=\mathcal{N}(\boldsymbol\mu_\theta(\mathbf{x}_t,t),\sigma_t^2\mathbf{I})$. The true posterior given $\mathbf{x}_0$ is Gaussian (product of Gaussians, Chapter 14):
$$
q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)=\mathcal{N}(\tilde{\boldsymbol\mu}_t,\tilde\beta_t\mathbf{I}),\quad\tilde{\boldsymbol\mu}_t=\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}\mathbf{x}_0+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\mathbf{x}_t,\quad\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t.
$$
Substituting $\mathbf{x}_0=(\mathbf{x}_t-\sqrt{1-\bar\alpha_t}\boldsymbol\epsilon)/\sqrt{\bar\alpha_t}$ gives $\tilde{\boldsymbol\mu}_t=\frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\boldsymbol\epsilon\right)$. So parameterise $\boldsymbol\mu_\theta$ through a **noise predictor** $\boldsymbol\epsilon_\theta(\mathbf{x}_t,t)$.

**Training loss.** The ELBO decomposes into KL terms between Gaussians with equal variances, each $\propto\|\tilde{\boldsymbol\mu}_t-\boldsymbol\mu_\theta\|^2\propto\|\boldsymbol\epsilon-\boldsymbol\epsilon_\theta\|^2$. Dropping the weights (Ho et al.'s "simple" loss):
$$
\mathcal{L}=\mathbb{E}_{t,\mathbf{x}_0,\boldsymbol\epsilon}\left\|\boldsymbol\epsilon-\boldsymbol\epsilon_\theta(\sqrt{\bar\alpha_t}\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\boldsymbol\epsilon,\,t)\right\|^2.
$$
A regression problem: no adversary, stable training, full mode coverage.

---

## 23.3 Scores, Tweedie and the SDE view

**Score.** $\mathbf{s}(\mathbf{x},t)=\nabla_\mathbf{x}\log p_t(\mathbf{x})$, where $p_t$ is the marginal of $\mathbf{x}_t$.

**Tweedie's formula.** If $\mathbf{x}_t=\sqrt{\bar\alpha}\mathbf{x}_0+\sigma\boldsymbol\epsilon$ with $\sigma^2=1-\bar\alpha$, then $\mathbb{E}[\boldsymbol\epsilon\mid\mathbf{x}_t]=-\sigma\nabla\log p_t(\mathbf{x}_t)$.
*Proof.* $p_t(\mathbf{x})=\int p_0(\mathbf{x}_0)\mathcal{N}(\mathbf{x};\sqrt{\bar\alpha}\mathbf{x}_0,\sigma^2\mathbf{I})d\mathbf{x}_0$. Differentiate under the integral: $\nabla p_t=\int p_0(\mathbf{x}_0)\mathcal{N}(\cdot)\left(-\frac{\mathbf{x}-\sqrt{\bar\alpha}\mathbf{x}_0}{\sigma^2}\right)d\mathbf{x}_0$. Divide by $p_t$: $\nabla\log p_t(\mathbf{x})=-\frac{1}{\sigma^2}\mathbb{E}[\mathbf{x}-\sqrt{\bar\alpha}\mathbf{x}_0\mid\mathbf{x}_t=\mathbf{x}]=-\frac1\sigma\mathbb{E}[\boldsymbol\epsilon\mid\mathbf{x}_t=\mathbf{x}]$. ∎
The minimiser of the squared-error loss is the conditional mean $\mathbb{E}[\boldsymbol\epsilon\mid\mathbf{x}_t]$ (Chapter 7), so a perfectly trained noise predictor gives the score: $\mathbf{s}_\theta=-\boldsymbol\epsilon_\theta/\sigma$. DDPM training **is** denoising score matching.

**SDE formulation (Song et al.).** Forward: $d\mathbf{x}=\mathbf{f}(\mathbf{x},t)dt+g(t)d\mathbf{w}$ (variance-preserving: $\mathbf{f}=-\frac12\beta(t)\mathbf{x}$, $g=\sqrt{\beta(t)}$). **Reverse-time SDE** (Anderson 1982):
$$
d\mathbf{x}=\big[\mathbf{f}(\mathbf{x},t)-g(t)^2\nabla\log p_t(\mathbf{x})\big]dt+g(t)\,d\bar{\mathbf{w}},
$$
integrated from $t=T$ to 0. **Probability-flow ODE** with the same marginals:
$$
\frac{d\mathbf{x}}{dt}=\mathbf{f}(\mathbf{x},t)-\tfrac12g(t)^2\nabla\log p_t(\mathbf{x}).
$$
*Why same marginals:* the Fokker–Planck equation $\partial_tp=-\nabla\cdot(\mathbf{f}p)+\frac12g^2\Delta p$ can be rewritten as $\partial_tp=-\nabla\cdot\big[(\mathbf{f}-\frac12g^2\nabla\log p)p\big]$ using $\Delta p=\nabla\cdot(p\nabla\log p)$ — a pure continuity equation, i.e. deterministic transport with that velocity. The ODE is a continuous normalising flow (Chapter 22): it gives exact likelihoods and deterministic encodings, and fast samplers (DDIM, DPM-Solver) integrate it in 10–50 steps.

**Physics.** The forward process is an Ornstein–Uhlenbeck process; denoising is Langevin dynamics with a learned force field $\nabla\log p_t$. Score-based models were inspired by non-equilibrium thermodynamics (Sohl-Dickstein et al.).

---

## 23.4 Conditioning and guidance

* **Conditional models** $\boldsymbol\epsilon_\theta(\mathbf{x}_t,t,\mathbf{c})$ with labels, text, protein pockets, target properties.
* **Classifier guidance:** $\nabla\log p_t(\mathbf{x}\mid\mathbf{c})=\nabla\log p_t(\mathbf{x})+\nabla\log p_t(\mathbf{c}\mid\mathbf{x})$ (Bayes; the evidence term has zero gradient in $\mathbf{x}$). Scale the classifier term by $w>1$ to sharpen.
* **Classifier-free guidance:** train with the condition randomly dropped, then use $\tilde{\boldsymbol\epsilon}=(1+w)\boldsymbol\epsilon_\theta(\mathbf{x},\mathbf{c})-w\,\boldsymbol\epsilon_\theta(\mathbf{x},\varnothing)$, corresponding to $p(\mathbf{x})p(\mathbf{c}\mid\mathbf{x})^{1+w}$: higher fidelity to $\mathbf{c}$, lower diversity.
* **Latent diffusion:** diffuse in the latent space of a pre-trained autoencoder (VQ/KL-VAE), cutting cost dramatically (Stable Diffusion).
* **Inverse problems:** posterior sampling $p(\mathbf{x}\mid\mathbf{y})$ by adding a likelihood gradient for measurements $\mathbf{y}=\mathcal{A}(\mathbf{x})+\text{noise}$ (MRI, astronomical deblurring, cryo-EM).

---

## 23.5 Flow matching

Choose a path between noise $\mathbf{x}_0\sim\mathcal{N}(0,\mathbf{I})$ and data $\mathbf{x}_1$: $\mathbf{x}_t=(1-t)\mathbf{x}_0+t\mathbf{x}_1$, with conditional velocity $\mathbf{u}_t=\mathbf{x}_1-\mathbf{x}_0$. **Conditional flow matching** regresses a network onto it:
$$
\mathcal{L}_{\text{CFM}}=\mathbb{E}_{t,\mathbf{x}_0,\mathbf{x}_1}\big\|\mathbf{v}_\theta(\mathbf{x}_t,t)-(\mathbf{x}_1-\mathbf{x}_0)\big\|^2.
$$
**Theorem.** $\nabla_\theta\mathcal{L}_{\text{CFM}}=\nabla_\theta\mathcal{L}_{\text{FM}}$, where $\mathcal{L}_{\text{FM}}$ regresses onto the (intractable) marginal velocity $\mathbf{u}_t(\mathbf{x})=\mathbb{E}[\mathbf{x}_1-\mathbf{x}_0\mid\mathbf{x}_t=\mathbf{x}]$, which generates the marginal path.
*Proof.* Expand both squares. The $\|\mathbf{v}_\theta\|^2$ terms are identical. Cross terms: $\mathbb{E}[\mathbf{v}_\theta(\mathbf{x}_t)^\top(\mathbf{x}_1-\mathbf{x}_0)]=\mathbb{E}_{\mathbf{x}_t}\big[\mathbf{v}_\theta(\mathbf{x}_t)^\top\mathbb{E}[\mathbf{x}_1-\mathbf{x}_0\mid\mathbf{x}_t]\big]=\mathbb{E}[\mathbf{v}_\theta^\top\mathbf{u}_t]$ (tower property). The remaining terms do not depend on $\theta$. ∎
Sampling integrates $\dot{\mathbf{x}}=\mathbf{v}_\theta$ from $t=0$ to 1. Straighter paths (optimal-transport couplings, rectified flow) need fewer steps. Flow matching generalises to manifolds (SO(3), tori) — the basis of recent protein-backbone and crystal generators.

---

## 23.6 Generative models in science

* **Molecules:** equivariant diffusion over atom types and 3-D coordinates (EDM, GeoDiff), conditional generation in protein pockets, conformer generation (Chapter 40).
* **Proteins:** RFdiffusion, Chroma, FrameDiff/FrameFlow generate backbones on SE(3); sequence design follows (Chapter 42).
* **Materials:** DiffCSP, MatterGen generate crystals (lattice + fractional coordinates + species) with symmetry-aware noise on the torus of fractional coordinates (Chapter 36).
* **Physics:** fast surrogate simulators for calorimeter showers, cosmological fields, turbulence super-resolution; posterior sampling for inverse problems.

**Evaluation is hard.** FID/precision–recall for images; for science use *validity* (chemical/physical), *stability* (energy after relaxation), *novelty*, *uniqueness*, and *property* distributions, verified by independent physics calculations — not by the model's own predictor.

---

## 23.7 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

# Data: 2-D Gaussian mixture. With a Gaussian-mixture p0, the noised marginal p_t is also a
# mixture with known parameters, so we can use the EXACT score to isolate sampler behaviour.
means = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]]); w = np.array([0.3, 0.5, 0.2]); s0 = 0.3
def sample_data(n):
    k = rng.choice(3, n, p=w)
    return means[k] + s0 * rng.normal(size=(n, 2))

T = 1000
beta = np.linspace(1e-4, 0.02, T); alpha = 1 - beta; abar = np.cumprod(alpha)

# 1) closed-form forward marginal vs iterating the chain
x0 = sample_data(20000)
x = x0.copy()
for t in range(300):
    x = np.sqrt(alpha[t]) * x + np.sqrt(beta[t]) * rng.normal(size=x.shape)
direct = np.sqrt(abar[299]) * x0 + np.sqrt(1 - abar[299]) * rng.normal(size=x0.shape)
print("t=300 covariance, chain vs closed form:\n", np.cov(x.T).round(3), "\n", np.cov(direct.T).round(3))

def score(x, t):
    # p_t = sum_k w_k N(sqrt(abar) mu_k, (abar s0^2 + 1 - abar) I)
    m = np.sqrt(abar[t]) * means; v = abar[t] * s0**2 + 1 - abar[t]
    d2 = ((x[:, None, :] - m[None]) ** 2).sum(-1)
    logr = np.log(w) - 0.5 * d2 / v
    r = np.exp(logr - logr.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    return (r[:, :, None] * (m[None] - x[:, None, :])).sum(1) / v

# 2) Tweedie: E[eps | x_t] = -sigma * score, checked by binning around a point
t = 400; sig = np.sqrt(1 - abar[t])
eps = rng.normal(size=(3000000, 2)); x0b = sample_data(3000000)
xt = np.sqrt(abar[t]) * x0b + sig * eps
pt = np.array([0.5, 0.3]); near = np.linalg.norm(xt - pt, axis=1) < 0.05
se = eps[near].std(0) / np.sqrt(near.sum())
print("E[eps|x_t] (Monte Carlo):", eps[near].mean(0).round(3), "+/-", se.round(3), " -sigma*score:", (-sig * score(pt[None], t))[0].round(3))

# 3) DDPM ancestral sampling with the exact score (eps_hat = -sigma*score)
xs = rng.normal(size=(5000, 2))
for t in range(T - 1, -1, -1):
    eps_hat = -np.sqrt(1 - abar[t]) * score(xs, t)
    mean = (xs - beta[t] / np.sqrt(1 - abar[t]) * eps_hat) / np.sqrt(alpha[t])
    xs = mean + (np.sqrt(beta[t]) * rng.normal(size=xs.shape) if t > 0 else 0)
assign = np.argmin(((xs[:, None] - means[None]) ** 2).sum(-1), 1)
print("DDPM mode weights:", np.bincount(assign, minlength=3) / len(xs), " target:", w)

# 4) probability-flow ODE (deterministic) with 100 Euler steps in continuous time
bfun = lambda tt: 1e-4 * T + (0.02 - 1e-4) * T * tt          # beta(t) for t in [0,1]
def abar_c(tt): return np.exp(-(1e-4 * T * tt + 0.5 * (0.02 - 1e-4) * T * tt**2))
def score_c(x, tt):
    a = abar_c(tt); m = np.sqrt(a) * means; v = a * s0**2 + 1 - a
    d2 = ((x[:, None, :] - m[None]) ** 2).sum(-1); logr = np.log(w) - 0.5 * d2 / v
    r = np.exp(logr - logr.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    return (r[:, :, None] * (m[None] - x[:, None, :])).sum(1) / v
xo = rng.normal(size=(5000, 2)); ts = np.linspace(1, 1e-3, 101)
for i in range(100):
    tt, dt = ts[i], ts[i + 1] - ts[i]
    drift = -0.5 * bfun(tt) * xo - 0.5 * bfun(tt) * score_c(xo, tt)
    xo = xo + drift * dt
assign = np.argmin(((xo[:, None] - means[None]) ** 2).sum(-1), 1)
print("ODE mode weights:", np.bincount(assign, minlength=3) / len(xo), " within-mode std:", xo[assign == 1].std(0).round(3), "target", s0)

# 5) GAN optimal discriminator value: V(D*, G) = -log 4 + 2 JS, numerically on a grid
g = np.linspace(-8, 8, 20001); dx = g[1] - g[0]
pd = np.exp(-0.5 * (g - 1) ** 2) / np.sqrt(2 * np.pi); pg = np.exp(-0.5 * (g + 1) ** 2 / 1.5**2) / (1.5 * np.sqrt(2 * np.pi))
D = pd / (pd + pg); m = 0.5 * (pd + pg)
V = np.sum(pd * np.log(D) + pg * np.log(1 - D)) * dx
JS = 0.5 * np.sum(pd * np.log(pd / m)) * dx + 0.5 * np.sum(pg * np.log(pg / m)) * dx
print(f"V(D*,G) = {V:.5f};  -log4 + 2 JS = {-np.log(4) + 2 * JS:.5f}")
```

---

## 23.8 Worked problems

**Problem 1.** With $\beta_t$ linear from $10^{-4}$ to $0.02$ over $T=1000$, estimate $\bar\alpha_T$.
*Solution.* $\log\bar\alpha_T=\sum\log(1-\beta_t)\approx-\sum\beta_t=-1000\cdot\frac{10^{-4}+0.02}{2}\approx-10.05$, so $\bar\alpha_T\approx4\times10^{-5}$: essentially pure noise.

**Problem 2.** Show that for data $\mathbf{x}_0\sim\mathcal{N}(0,s^2\mathbf{I})$ the optimal noise predictor is linear.
*Solution.* $\mathbf{x}_t\sim\mathcal{N}(0,(\bar\alpha s^2+1-\bar\alpha)\mathbf{I})$; the score is $-\mathbf{x}/v$, so $\boldsymbol\epsilon^\ast=\sigma\mathbf{x}/v=\frac{\sqrt{1-\bar\alpha}}{\bar\alpha s^2+1-\bar\alpha}\mathbf{x}$.

**Problem 3.** Why does classifier-free guidance with large $w$ reduce diversity?
*Solution.* It samples approximately from $p(\mathbf{x})p(\mathbf{c}\mid\mathbf{x})^{1+w}$, concentrating mass where the condition is most certain; tails and atypical-but-valid samples get suppressed.

---

## 23.9 Quiz

**Q1 (single).** The optimal GAN discriminator is

- (A) $p_G/(p_{\text{data}}+p_G)$ (B) $p_{\text{data}}/(p_{\text{data}}+p_G)$ (C) $1/2$ always (D) $p_{\text{data}}/p_G$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Pointwise maximisation of $a\log D+b\log(1-D)$ (23.1). It equals $1/2$ only when $p_G=p_{\text{data}}$.
</details>

**Q2 (single).** In DDPM, $\mathbf{x}_t$ given $\mathbf{x}_0$ is

- (A) $\mathcal{N}(\sqrt{\bar\alpha_t}\mathbf{x}_0,(1-\bar\alpha_t)\mathbf{I})$ (B) $\mathcal{N}(\mathbf{x}_0,\beta_t\mathbf{I})$ (C) $\mathcal{N}(0,\mathbf{I})$ (D) $\mathcal{N}(\bar\alpha_t\mathbf{x}_0,\bar\alpha_t\mathbf{I})$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Derived by induction in 23.2; confirmed numerically in the lab.
</details>

**Q3 (single).** A perfectly trained noise predictor $\boldsymbol\epsilon_\theta$ relates to the score by

- (A) $\mathbf{s}=\boldsymbol\epsilon/\sigma$ (B) $\mathbf{s}=-\boldsymbol\epsilon_\theta/\sigma$ (C) $\mathbf{s}=\sigma\boldsymbol\epsilon$ (D) no relation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Tweedie's formula: $\mathbb{E}[\boldsymbol\epsilon\mid\mathbf{x}_t]=-\sigma\nabla\log p_t$.
</details>

**Q4 (single).** The probability-flow ODE

- (A) has different marginals from the SDE (B) has the same marginals and allows exact likelihoods (C) requires a discriminator (D) only works for Gaussian data

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Rewriting Fokker–Planck as a continuity equation (23.3) shows identical marginals; it is a CNF, so likelihoods are exact via the divergence.
</details>

**Q5 (single).** Conditional flow matching with linear paths regresses $\mathbf{v}_\theta(\mathbf{x}_t,t)$ onto

- (A) $\mathbf{x}_t$ (B) $\mathbf{x}_1-\mathbf{x}_0$ (C) the score (D) $\boldsymbol\epsilon$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The derivative of $(1-t)\mathbf{x}_0+t\mathbf{x}_1$ in $t$.
</details>

**Q6 (multiple).** Problems of the original GAN objective include

- (A) vanishing generator gradients when $D$ is strong (B) constant JS for disjoint supports (C) mode collapse (D) inability to generate sharp samples

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** GANs are known for sharp samples (D false).
</details>

**Q7 (multiple).** Classifier-free guidance

- (A) needs a separately trained classifier (B) combines conditional and unconditional predictions (C) trades diversity for fidelity as $w$ grows (D) requires dropping the condition during training

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.** No separate classifier is needed (A false).
</details>

**Q8 (multiple).** Good evaluation of a generative model for crystals includes

- (A) validity and stability checked by independent DFT or ML potentials (B) novelty against training data (C) the model's own property predictor only (D) uniqueness of generated structures

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Using only the model's own predictor (C) risks circular, overconfident evaluation.
</details>

---

## 23.10 Projects

!!! example "Project 23.1 — Train a diffusion model and a flow-matching model on 2-D and molecular data"
    Replace the lab's exact score with a small neural network trained by the simple DDPM loss on the 2-D mixture; compare sample quality vs number of sampling steps for DDPM, DDIM/probability-flow ODE and flow matching. Then train an equivariant diffusion model on QM9 coordinates (with a library such as PyTorch Geometric) and report validity/stability.

!!! example "Project 23.2 — Diffusion posterior sampling for an inverse problem"
    Pick a physics inverse problem (deconvolution of a spectrum, sparse-view tomography, or reconstructing a 2-D field from sparse sensors). Train a diffusion prior on simulated fields and implement posterior sampling with measurement guidance. Evaluate calibration of the posterior (coverage of credible intervals) against MCMC on a small case.

---

## 23.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Physically valid generation** (symmetries, constraints, energies) | Equivariant/manifold flow matching, energy-guided diffusion, constrained sampling | ICML, NeurIPS, Nature Comput. Sci. |
| **Few-step, high-fidelity samplers** | Consistency models, distillation, optimal-transport couplings; error analysis of ODE solvers | ICLR, NeurIPS |
| **Calibrated posterior sampling for scientific inverse problems** | Diffusion posterior sampling with coverage guarantees; comparison with MCMC | PNAS, IEEE TMI, ApJ |
| **Theory of generalisation vs memorisation** in diffusion | Analyses of score estimation error, data replication, mode coverage | COLT, JMLR, NeurIPS |

---

## 23.12 Summary

* GANs: optimal $D$ gives a JS objective; training is unstable; WGANs use Wasserstein distance.
* DDPM: closed-form noising, noise-prediction loss = denoising score matching (Tweedie).
* SDE view: reverse SDE and probability-flow ODE share marginals; ODE samplers are fast and give likelihoods.
* Guidance controls conditioning; flow matching regresses straight velocities; science needs symmetry-aware models and independent validation.
