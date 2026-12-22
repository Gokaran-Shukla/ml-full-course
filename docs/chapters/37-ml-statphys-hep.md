# Chapter 37 — ML in statistical, particle and astrophysics

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Detect phases and phase transitions with unsupervised (PCA, autoencoders) and supervised/confusion methods, and interpret what the models learn.
    2. Explain the analogy and the differences between the renormalisation group and deep learning, and use ML to accelerate Monte Carlo sampling.
    3. Derive simulation-based inference (SBI): neural ratio, likelihood and posterior estimation, and prove that a classifier between joint and marginal samples gives the likelihood ratio.
    4. Apply ML in particle physics: jet tagging with symmetries, weakly supervised and anomaly searches (CWoLa), and unfolding.
    5. Discover equations with symbolic regression (SINDy, genetic programming) and know the pitfalls for astrophysics and cosmology data.

**Prerequisites:** Chapters 12–14, 21, 22, 34; statistical mechanics.

---

## 37.1 Phases from data

Configurations sampled at temperature $T$ (from Monte Carlo or experiment) carry the signature of their phase. ML can locate transitions without being told the order parameter.

**Unsupervised: PCA.** For the 2D Ising model, flatten $L\times L$ spin configurations. Above $T_c$ spins are nearly uncorrelated; below, configurations are near $\pm$ fully magnetised. The covariance matrix of configurations at low $T$ is dominated by the uniform mode $\mathbf{u}=\mathbf{1}/L$: its variance is $L^2\langle m^2\rangle$. Hence the **first principal component is the magnetisation** (Wang 2016), and the PC1 amplitude vs $T$ traces the order parameter. The lab finds a correlation of 0.99999 between PC1 and $m$. For transitions without a local order parameter (Kosterlitz–Thouless, topological phases), linear PCA fails; use nonlinear methods (kernel PCA, autoencoders on vortex features, diffusion maps) or physically motivated inputs (loops, Wilson loops, entanglement spectra).

**Supervised (Carrasquilla & Melko 2017).** Train a classifier on configurations deep in each phase; apply it across $T$; the transition is where the predicted probability crosses 1/2. With finite-size scaling of the crossing point one recovers $T_c$ and critical exponents. Caveat: the network can learn simple statistics (here the magnetisation); interpret before claiming discovery.

**Learning by confusion** (van Nieuwenburg et al. 2017). Guess a transition point $T'$; label all $T<T'$ as A and $T>T'$ as B; train; plot accuracy vs $T'$. Accuracy is high at the trivial ends and at the **true** $T_c$ (W-shape), because only there do the labels agree with real structure. No phase labels needed.

**Symmetry matters.** The Ising Hamiltonian is invariant under global spin flip. Use symmetry-invariant inputs or augmentations (flip each configuration), or the classifier wastes capacity. The lab multiplies each configuration by the sign of its magnetisation.

---

## 37.2 Renormalisation group and ML

**RG recap.** Coarse-grain degrees of freedom (block spins), rescale, and follow the flow of couplings; fixed points describe critical behaviour; relevant directions determine exponents.

**Analogy.** Deep networks build hierarchical, increasingly coarse representations. Mehta & Schwab (2014) built an exact mapping between variational RG and stacked RBMs for specific constructions. However, the analogy is limited: generic networks do not discard information in the RG sense, and training objectives differ (RG preserves long-distance physics; classifiers preserve label information).

**Information-theoretic RG.** Choose a coarse-graining that maximises mutual information between the block variable and the distant environment (Koch-Janusz & Ringel 2018, "RSMI"): this recovers relevant degrees of freedom (e.g. the correct block spin for dimer models) without prior knowledge — a principled use of ML for physics discovery.

**Normalising flows for lattice field theory.** Train a flow $q_\theta(\phi)$ to approximate $p(\phi)\propto e^{-S(\phi)}$ (Chapter 22: reverse KL needs only the action), then correct exactly with independence Metropolis or importance weights. Gauge-equivariant flows for $U(1)$ and $SU(N)$ theories reduce critical slowing down near the continuum limit (Albergo, Kanwar, Shanahan et al.). The same logic underlies Boltzmann generators in chemistry.

**Self-learning Monte Carlo.** Fit an effective Hamiltonian to configurations, use it to propose cluster updates, accept with the exact Metropolis ratio — faster sampling with no bias.

---

## 37.3 Simulation-based inference

Many physics models are simulators: we can sample $\mathbf{x}\sim p(\mathbf{x}\mid\boldsymbol\theta)$ but cannot evaluate the likelihood (detector simulations, cosmological N-body codes, gravitational-wave waveforms with noise). SBI performs Bayesian inference with only samples.

**Approximate Bayesian computation (ABC).** Keep $\boldsymbol\theta$ if summaries of simulated $\mathbf{x}$ fall within $\epsilon$ of observed ones. Simple, but inefficient in high dimensions and sensitive to summary choice.

**Neural ratio estimation (NRE).** Draw pairs from the joint $(\boldsymbol\theta,\mathbf{x})\sim p(\boldsymbol\theta)p(\mathbf{x}\mid\boldsymbol\theta)$ (label 1) and from the product of marginals $(\boldsymbol\theta',\mathbf{x})$ with $\boldsymbol\theta'$ shuffled (label 0). Train a classifier $d(\boldsymbol\theta,\mathbf{x})$ with cross-entropy.
**Theorem.** The optimal classifier satisfies $\frac{d}{1-d}=\frac{p(\boldsymbol\theta,\mathbf{x})}{p(\boldsymbol\theta)p(\mathbf{x})}=\frac{p(\mathbf{x}\mid\boldsymbol\theta)}{p(\mathbf{x})}=r(\boldsymbol\theta,\mathbf{x})$.
*Proof.* With equal class proportions, the cross-entropy population objective is $-\frac12\int[p_1\log d+p_0\log(1-d)]$, where $p_1=p(\boldsymbol\theta,\mathbf{x})$ and $p_0=p(\boldsymbol\theta)p(\mathbf{x})$. Pointwise in $(\boldsymbol\theta,\mathbf{x})$, minimise $-p_1\log d-p_0\log(1-d)$ over $d\in(0,1)$: derivative $-p_1/d+p_0/(1-d)=0$ gives $d^\ast=\frac{p_1}{p_1+p_0}$, so $\frac{d^\ast}{1-d^\ast}=\frac{p_1}{p_0}$. ∎ (The same calculation gave the optimal GAN discriminator in Chapter 23.)
Then the posterior is $p(\boldsymbol\theta\mid\mathbf{x}_o)=r(\boldsymbol\theta,\mathbf{x}_o)p(\boldsymbol\theta)$, i.e. the classifier's logit is the log posterior-to-prior ratio. The lab recovers an analytic Gaussian posterior.

**Neural posterior/likelihood estimation (NPE/NLE).** Fit a conditional density estimator (normalising flow) $q_\phi(\boldsymbol\theta\mid\mathbf{x})$ on simulated pairs by maximum likelihood — it converges to the posterior because $\mathbb{E}_{p(\boldsymbol\theta,\mathbf{x})}[-\log q(\boldsymbol\theta\mid\mathbf{x})]$ is minimised (over all $q$) by the true posterior (expected KL). **Amortised:** once trained, inference for new observations is instant — used for gravitational-wave parameter estimation (DINGO) and strong lensing.

**Validation.** Simulation-based calibration (SBC): for $\boldsymbol\theta^\ast\sim p(\boldsymbol\theta)$, $\mathbf{x}\sim p(\mathbf{x}\mid\boldsymbol\theta^\ast)$, the rank of $\theta^\ast$ among posterior samples must be uniform; coverage tests; and checks for **model misspecification** (real data outside the simulator's support), the main danger in cosmology and particle physics.

---

## 37.4 Particle physics

**Jet tagging.** Jets are sprays of particles from quarks/gluons; identify their origin (top, W/Z, Higgs vs QCD background). Representations: jet images (CNNs), particle sets (Deep Sets/Energy Flow Networks — permutation invariant), point clouds and graphs (ParticleNet), transformers with pairwise physics features (ParT). **Infrared and collinear (IRC) safety** — observables unchanged by soft emissions or collinear splittings — can be built in: Energy Flow Networks $\sum_iz_i\Phi(\hat p_i)$ with energy fractions $z_i$ entering linearly are IRC-safe by construction. Lorentz-equivariant networks (LorentzNet, PELICAN) use Minkowski inner products as invariants.

**Weak supervision and anomaly detection.** New-physics signals are unknown, so supervised training is impossible. **CWoLa** (Classification Without Labels; Metodiev, Nachman & Thaler 2017): given two mixed samples with different signal fractions $f_1>f_2$ but identical background shape (e.g. a signal region and sidebands of an invariant-mass window), a classifier trained to separate sample 1 from sample 2 is optimal for signal vs background.
*Proof.* The likelihood ratio of the two mixtures is $\frac{f_1p_S+(1-f_1)p_B}{f_2p_S+(1-f_2)p_B}=\frac{f_1L+(1-f_1)}{f_2L+(1-f_2)}$ with $L=p_S/p_B$; its derivative in $L$ is $\frac{f_1(1-f_2)-f_2(1-f_1)}{(\cdot)^2}=\frac{f_1-f_2}{(\cdot)^2}>0$, so it is a monotone function of $L$, and by Neyman–Pearson the optimal mixture classifier ranks events exactly like the optimal signal/background classifier. ∎
Other methods: autoencoder reconstruction error, density estimation in sidebands (ANODE, CATHODE), and the LHC Olympics benchmarks.

**Fast simulation and unfolding.** Generative models (GANs, flows, diffusion; CaloGAN, CaloFlow) emulate calorimeter showers $10^3$–$10^5\times$ faster than Geant4; validate on physics distributions, not only images. **Unfolding** (correcting detector effects) with OmniFold uses iterative classifier-based reweighting, an ML generalisation of iterative Bayesian unfolding that works unbinned in high dimensions.

**Triggering and reconstruction.** Low-latency networks on FPGAs (hls4ml) for microsecond trigger decisions; GNN tracking for high pile-up.

---

## 37.5 Astrophysics and cosmology

* **Cosmological inference:** field-level SBI from maps (weak lensing, galaxy clustering) extracts more information than power spectra; emulators of N-body simulations speed up likelihoods; equivariant networks on the sphere (HEALPix CNNs).
* **Gravitational waves:** matched filtering is optimal for known templates; ML accelerates detection and enables amortised parameter estimation (NPE with flows) in seconds rather than hours.
* **Surveys:** galaxy morphology classification, photometric redshift estimation with calibrated uncertainties, transient classification for real-time alerts, strong-lens finding.
* **Pitfalls:** simulation-to-real domain shift, selection effects (Malmquist bias, a collider-like selection; Chapter 29), and unmodelled systematics. Report results under alternative simulators.

---

## 37.6 Discovering equations

**SINDy** (sparse identification of nonlinear dynamics; Brunton, Proctor & Kutz 2016). Measure $\mathbf{x}(t)$, estimate $\dot{\mathbf{x}}$, build a library $\Theta(\mathbf{x})=[1,\mathbf{x},\mathbf{x}^2,\sin\mathbf{x},\dots]$, and solve $\dot{\mathbf{x}}\approx\Theta(\mathbf{x})\Xi$ with sparsity (sequentially thresholded least squares, or LASSO). The few nonzero coefficients form an interpretable equation. Requirements: the right library terms, good derivative estimates (noise is the main enemy; use weak/integral formulations), and enough excitation of the dynamics.

**Genetic-programming symbolic regression** (PySR, Eureqa): search over expression trees balancing accuracy and complexity (Pareto front). **AI Feynman** uses dimensional analysis, symmetry and separability tests to recursively simplify the search. **Distillation:** train a structured network (e.g. GNN with low-dimensional messages), then fit symbolic expressions to its components (Cranmer et al. 2020 recovered Newtonian gravity from simulated orbits and a new formula for dark-matter halo concentration).

**Dimensional analysis first.** Buckingham-π reduces variables to dimensionless groups; restricting the search to dimensionally consistent expressions shrinks it enormously.

---

## 37.7 Code lab

```python
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

# 1) 2D Ising model by checkerboard Metropolis; PCA finds the order parameter; a classifier finds T_c
L = 16
def ising_samples(T, nsamp=200, therm=500, gap=10):
    s = rng.choice([-1, 1], (L, L)); mask = (np.add.outer(np.arange(L), np.arange(L)) % 2 == 0)
    out = []
    for sweep in range(therm + nsamp * gap):
        for m in (mask, ~mask):
            nb = np.roll(s, 1, 0) + np.roll(s, -1, 0) + np.roll(s, 1, 1) + np.roll(s, -1, 1)
            flip = (rng.random((L, L)) < np.exp(-2 * s * nb / T)) & m
            s = np.where(flip, -s, s)
        if sweep >= therm and (sweep - therm) % gap == 0: out.append(s.ravel().copy())
    return np.array(out)
Ts = np.linspace(1.5, 3.5, 11)
X = np.vstack([ising_samples(T) for T in Ts]); Tl = np.repeat(Ts, 200)
pc1 = PCA(1).fit_transform(X)[:, 0]; mag = X.mean(1)
print(f"correlation of first principal component with magnetisation: {np.corrcoef(pc1, mag)[0, 1]:.5f}")
Xs = X * np.sign(X.sum(1) + 1e-9)[:, None]                       # remove the global spin-flip symmetry
train = (Tl < 2.0) | (Tl > 3.0)
clf = LogisticRegression(max_iter=2000).fit(Xs[train], (Tl[train] < 2.27).astype(int))
p_ordered = np.array([clf.predict_proba(Xs[Tl == T])[:, 1].mean() for T in Ts])
for T, pm, mm in zip(Ts, p_ordered, [np.abs(mag[Tl == T]).mean() for T in Ts]):
    print(f"T={T:.1f}: <|m|>={mm:.3f}  P(ordered)={pm:.3f}")
i = np.where(p_ordered < 0.5)[0][0]
Tc_est = Ts[i - 1] + (0.5 - p_ordered[i - 1]) * (Ts[i] - Ts[i - 1]) / (p_ordered[i] - p_ordered[i - 1])
print(f"classifier crossing T_c(L=16) ~ {Tc_est:.3f}  (infinite-lattice Onsager value 2.269; finite size shifts it)")

# 2) Neural ratio estimation: classifier between joint and shuffled pairs recovers the posterior
n, M = 10, 40000
theta = rng.uniform(-3, 3, M); xbar = theta + rng.normal(size=M) / np.sqrt(n)     # simulator summary: sample mean
feats = lambda t, x: np.c_[t, x, t ** 2, x ** 2, t * x]
Xc = np.vstack([feats(theta, xbar), feats(rng.permutation(theta), xbar)]); yc = np.r_[np.ones(M), np.zeros(M)]
ratio_clf = LogisticRegression(max_iter=5000).fit(Xc, yc)
x_obs = 0.7; grid = np.linspace(-3, 3, 2001)
log_r = ratio_clf.decision_function(feats(grid, np.full_like(grid, x_obs)))        # log posterior/prior (uniform prior)
post = np.exp(log_r - log_r.max()); post /= post.sum()
mean = post @ grid; sd = np.sqrt(post @ (grid - mean) ** 2)
print(f"NRE posterior mean {mean:.3f}, sd {sd:.3f};  exact {x_obs:.3f}, {1 / np.sqrt(n):.3f}")

# 3) SINDy: recover a damped oscillator x'' = -4 x - 0.3 x' from a trajectory
dt = 0.01; t = np.arange(0, 20, dt); x = np.zeros_like(t); v = np.zeros_like(t); x[0] = 1.5
for k in range(len(t) - 1):                                        # simulate (semi-implicit Euler)
    v[k + 1] = v[k] + dt * (-4.0 * x[k] - 0.3 * v[k]); x[k + 1] = x[k] + dt * v[k + 1]
acc = np.gradient(v, dt)
lib = np.c_[x, v, x ** 2, x * v, v ** 2, x ** 3, np.sin(x)]; names = ["x", "v", "x^2", "xv", "v^2", "x^3", "sin x"]
xi = np.linalg.lstsq(lib, acc, rcond=None)[0]
for _ in range(10):                                                # sequentially thresholded least squares
    small = np.abs(xi) < 0.05; xi[small] = 0
    xi[~small] = np.linalg.lstsq(lib[:, ~small], acc, rcond=None)[0]
print("SINDy: x'' =", " + ".join(f"({c:.3f}) {nm}" for c, nm in zip(xi, names) if c != 0),
      "  (true -4 x - 0.3 v; the small damping bias comes from the discretisation)")

# 4) CWoLa: separating two mixtures with different signal fractions learns signal vs background
d = 5; mu = np.array([1.5, 1.5, 0, 0, 0])
def mixture(N, f):
    s = rng.random(N) < f
    return np.where(s[:, None], mu + 0.5 * rng.normal(size=(N, d)), rng.normal(size=(N, d))), s
X1, _ = mixture(20000, 0.20); X2, _ = mixture(20000, 0.05)      # "signal region" and "sideband": no truth labels used
cw = HistGradientBoostingClassifier(random_state=0).fit(np.vstack([X1, X2]), np.r_[np.ones(20000), np.zeros(20000)])
Xt, st = mixture(20000, 0.5)
sup = HistGradientBoostingClassifier(random_state=0).fit(Xt[:10000], st[:10000])
print(f"signal-vs-background AUC: CWoLa (no labels) {roc_auc_score(st[10000:], cw.predict_proba(Xt[10000:])[:, 1]):.3f}, "
      f"fully supervised {roc_auc_score(st[10000:], sup.predict_proba(Xt[10000:])[:, 1]):.3f}")
```

---

## 37.8 Worked problems

**Problem 1.** Show that for perfectly ordered configurations $\pm\mathbf{1}$ (equal probability) the first principal direction is the uniform vector $\mathbf{1}/L$ (normalised over the $L^2$ sites).
*Solution.* The mean is 0; covariance $C=\mathbb{E}[\mathbf{s}\mathbf{s}^\top]=\mathbf{1}\mathbf{1}^\top$ (every pair of sites is perfectly correlated). This rank-1 matrix has eigenvector $\mathbf{1}/L$ with eigenvalue $\mathbf{1}^\top\mathbf{1}=L^2$; all other eigenvalues are 0. So PC1 $=\mathbf{s}\cdot\mathbf{1}/L=Lm$ — the magnetisation up to scale.

**Problem 2.** In CWoLa, what goes wrong if the background shapes differ between the two samples?
*Solution.* The proof needs $p_B$ identical in both mixtures. If backgrounds differ (e.g. the sideband has different kinematics correlated with the classifier inputs), the classifier learns background differences instead of signal — producing fake "anomalies". Use inputs decorrelated from the mass variable, or interpolate the background density (CATHODE).

**Problem 3.** Why must you validate an amortised posterior with simulation-based calibration rather than only on the observed data?
*Solution.* There is no ground truth for the real observation. SBC checks, over many simulated truths, that posterior quantiles are uniformly distributed — i.e. credible intervals have their nominal coverage. It does not detect misspecification of the simulator, which must be checked separately (posterior predictive checks, alternative simulators).

---

## 37.9 Quiz

**Q1 (single).** For the 2D Ising model, the first principal component of spin configurations corresponds to

- (A) the energy (B) the magnetisation (C) the temperature (D) the correlation length

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The covariance is dominated by the uniform mode; the lab shows correlation ≈1.
</details>

**Q2 (single).** In neural ratio estimation, the optimal classifier between joint and marginal pairs outputs $d$ with $d/(1-d)$ equal to

- (A) the prior (B) $p(\mathbf{x}\mid\boldsymbol\theta)/p(\mathbf{x})$ (C) the evidence (D) a constant

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Pointwise minimisation of cross-entropy gives $d^\ast=p_1/(p_1+p_0)$.
</details>

**Q3 (single).** CWoLa works because

- (A) it uses simulated signal labels (B) the mixture likelihood ratio is a monotone function of the signal/background ratio when backgrounds are identical (C) signal fractions are equal (D) the classifier is linear

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Neyman–Pearson then makes the mixture classifier optimal; the lab gets AUC close to the supervised one.
</details>

**Q4 (single).** Energy Flow Networks are IRC-safe because

- (A) they use CNNs (B) energy fractions enter linearly in $\sum_iz_i\Phi(\hat p_i)$ (C) they ignore soft particles by a cut (D) they use transformers

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A soft particle ($z\to0$) contributes nothing, and a collinear split preserves the sum.
</details>

**Q5 (single).** SINDy identifies dynamics by

- (A) training a deep network end to end (B) sparse regression of derivatives on a library of candidate functions (C) Fourier transforms only (D) Monte Carlo

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**
</details>

**Q6 (multiple).** Valid uses of normalising flows in lattice field theory

- (A) proposals for independence Metropolis with exact acceptance (B) training by reverse KL using only the action (C) gauge-equivariant architectures for gauge theories (D) replacing the action with the flow density without correction

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Without reweighting/accept–reject, results are biased.
</details>

**Q7 (multiple).** Risks in SBI for real data

- (A) simulator misspecification (B) poorly calibrated posteriors (C) summary statistics that discard information (D) exchangeability of parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
</details>

**Q8 (multiple).** Learning by confusion

- (A) needs no phase labels (B) gives a W-shaped accuracy curve with a peak at the true transition (C) requires knowing the order parameter (D) trains classifiers for many proposed transition points

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**
</details>

---

## 37.10 Projects

!!! example "Project 37.1 — Finding a topological transition"
    Simulate the 2D XY model across the BKT transition for several lattice sizes. Show that PCA on raw angles fails, then design inputs (vortex maps, or local winding) and use an autoencoder or learning by confusion to locate $T_{BKT}$. Perform finite-size scaling and compare with the known $T_{BKT}\approx0.893$. Discuss what the network learned via interpretability tools (Chapter 31).

!!! example "Project 37.2 — Amortised inference for a physics simulator"
    Choose a simulator relevant to you (e.g. a spin model with unknown couplings measured via correlation functions, a cosmological toy model, or a damped driven oscillator with noise). Implement ABC, NRE and NPE; compare posterior accuracy, simulation budget and calibration (SBC rank histograms). Then introduce a controlled misspecification and test whether posterior predictive checks detect it.

---

## 37.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Discovering unknown phases and order parameters** | Unsupervised/contrastive learning on experimental snapshots (quantum gas microscopes), interpretable features | PRL, Nature Physics, PRX |
| **Sampling near criticality and continuum limits** | Gauge-equivariant flows, diffusion samplers, multilevel methods | PRL, PRD, NeurIPS |
| **Robust SBI under misspecification** | Robust/generalised Bayes, domain adaptation, model criticism | NeurIPS, JRSSB, MNRAS |
| **Model-agnostic new-physics searches** | Weak supervision, density estimation, anomaly detection with calibrated significance | PRL, JHEP, PRD |
| **Reliable equation discovery from noisy data** | Weak-form SINDy, Bayesian symbolic regression, dimensional constraints | PNAS, PRX, Nature Comms |

---

## 37.12 Summary

* PCA finds the Ising order parameter; supervised and confusion methods locate transitions; symmetry-aware inputs matter.
* RG and deep learning are analogous but not identical; information-theoretic RG and flows for lattice theories are productive bridges.
* SBI turns simulators into posteriors: classifiers estimate likelihood ratios, flows estimate posteriors; calibrate and check misspecification.
* Particle physics uses symmetry-aware taggers, weak supervision (CWoLa) and generative fast simulation; symbolic regression turns data into equations.
