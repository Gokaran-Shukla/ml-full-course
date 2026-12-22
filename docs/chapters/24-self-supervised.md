# Chapter 24 — Self-supervised and representation learning

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Explain pretext tasks, contrastive, non-contrastive and masked-modelling objectives, and evaluate representations properly (linear probe, k-NN, fine-tuning, few-shot).
    2. Derive InfoNCE and prove it lower-bounds mutual information with a ceiling of $\log K$.
    3. Explain representational collapse and how negatives, stop-gradients, predictors, centring and variance–covariance regularisation prevent it.
    4. Describe CLIP-style multimodal alignment and transfer.
    5. Design pre-training for scientific data (spectra, micrographs, molecules, crystals, sequences) where labels are scarce.

**Prerequisites:** Chapters 5, 17, 18, 20.

---

## 24.1 Why self-supervision

Labels are expensive (a DFT calculation, a wet-lab assay, an expert annotation); unlabelled data are cheap (simulations, raw micrographs, sequences). Self-supervised learning (SSL) designs a **pretext task** whose labels come from the data itself, learns an encoder $f_\theta$, then transfers $f_\theta$ to downstream tasks with few labels. Success means: a simple model (linear) on top of $f_\theta(\mathbf{x})$ performs well with little data.

**Families.**

| Family | Objective | Examples |
|---|---|---|
| Generative / masked | reconstruct masked parts | BERT, MAE, masked atom/residue prediction, ESM |
| Contrastive | pull positives together, push negatives apart | SimCLR, MoCo, CLIP, InfoGraph |
| Non-contrastive (self-distillation) | match a teacher's output on another view without negatives | BYOL, SimSiam, DINO |
| Redundancy reduction | decorrelate embedding dimensions | Barlow Twins, VICReg |
| Predictive in latent space | predict embeddings of masked regions | I-JEPA, data2vec |

---

## 24.2 Contrastive learning and InfoNCE

Draw a positive pair $(\mathbf{x},\mathbf{y})\sim p(\mathbf{x},\mathbf{y})$ (two augmentations of one image, a molecule and its spectrum, an image and its caption) and $K-1$ negatives $\mathbf{y}_j\sim p(\mathbf{y})$. With a critic $s(\mathbf{x},\mathbf{y})$ (e.g. cosine similarity of embeddings divided by a temperature $\tau$):
$$
\mathcal{L}_{\text{InfoNCE}}=-\mathbb{E}\left[\log\frac{e^{s(\mathbf{x},\mathbf{y}_1)}}{\sum_{j=1}^Ke^{s(\mathbf{x},\mathbf{y}_j)}}\right],\quad\mathbf{y}_1\text{ the positive}.
$$
It is a $K$-way classification: "which candidate is the true partner?".

**Theorem.** $I(\mathbf{X};\mathbf{Y})\ge\log K-\mathcal{L}_{\text{InfoNCE}}$ for any critic $s$.

*Step 1 — a variational bound on KL (Nguyen–Wainwright–Jordan).* Let $f(u)=u\log u$. Its convex conjugate is $f^\ast(v)=\sup_u(uv-u\log u)$; setting the derivative $v-\log u-1=0$ gives $u=e^{v-1}$ and $f^\ast(v)=e^{v-1}$. By definition of the conjugate, $f(u)\ge uv-f^\ast(v)$ for all $u,v$ (Fenchel–Young). For distributions $P,Q$ with ratio $r=dP/dQ$ and any function $g$, put $u=r(\omega)$, $v=g(\omega)$ and take $\mathbb{E}_Q$:
$$
D_{\mathrm{KL}}(P\|Q)=\mathbb{E}_Q[r\log r]\ge\mathbb{E}_Q[rg]-\mathbb{E}_Q[e^{g-1}]=\mathbb{E}_P[g]-\mathbb{E}_Q[e^{g-1}].
$$

*Step 2 — augment the variables.* Let $\mathbf{A}=(\mathbf{x},\mathbf{y}_2,\dots,\mathbf{y}_K)$ and $\mathbf{B}=\mathbf{y}_1$. The negatives are independent of $(\mathbf{x},\mathbf{y}_1)$, so $I(\mathbf{A};\mathbf{B})=I(\mathbf{X};\mathbf{Y})$ (adding independent variables does not change mutual information: the chain rule gives $I(\mathbf{x},\mathbf{y}_{2:K};\mathbf{y}_1)=I(\mathbf{x};\mathbf{y}_1)+I(\mathbf{y}_{2:K};\mathbf{y}_1\mid\mathbf{x})$ and the second term is 0). Apply Step 1 with $P$ = joint of $(\mathbf{A},\mathbf{B})$ and $Q$ = product of marginals, so $D_{\mathrm{KL}}(P\|Q)=I(\mathbf{A};\mathbf{B})$.

*Step 3 — choose $g$.* Let $m=\frac1K\sum_{k=1}^Ke^{s(\mathbf{x},\mathbf{y}_k)}$ and $g=1+\log\dfrac{e^{s(\mathbf{x},\mathbf{y}_1)}}{m}$. Then $\mathbb{E}_P[g]=1+\mathbb{E}\left[\log\frac{e^{s_1}}{\sum_ke^{s_k}}\right]+\log K=1+\log K-\mathcal{L}_{\text{InfoNCE}}$.

*Step 4 — evaluate $\mathbb{E}_Q[e^{g-1}]=\mathbb{E}_Q[e^{s_1}/m]$.* Under $Q$, $\mathbf{y}_1$ is independent of $\mathbf{x}$, so given $\mathbf{x}$ all $K$ candidates are i.i.d. from $p(\mathbf{y})$ and exchangeable. Hence $\mathbb{E}_Q[e^{s_1}/m]=\mathbb{E}_Q[e^{s_i}/m]$ for every $i$, and averaging over $i$: $\mathbb{E}_Q[e^{s_1}/m]=\mathbb{E}_Q\left[\frac{\frac1K\sum_ie^{s_i}}{m}\right]=1$.

*Step 5 — combine.* $I(\mathbf{X};\mathbf{Y})\ge(1+\log K-\mathcal{L})-1=\log K-\mathcal{L}$. ∎

**Consequences.** (i) Since $\mathcal{L}\ge0$, **the certified MI can never exceed $\log K$**: estimating large MI needs very large batches. (ii) The bound is tightest when the critic is the optimal $K$-way classifier, which by Bayes' rule with a uniform prior over the positive's index is $P(i\mid\mathbf{x},\mathbf{y}_{1:K})=r(\mathbf{x},\mathbf{y}_i)/\sum_kr(\mathbf{x},\mathbf{y}_k)$ with $r=p(\mathbf{y}\mid\mathbf{x})/p(\mathbf{y})$; so the optimal critic is $s^\ast=\log r+c(\mathbf{x})$. The lab checks both facts on Gaussians with known MI.

**Temperature.** Small $\tau$ sharpens the softmax, focusing the loss on hard negatives; too small makes training unstable. **Alignment and uniformity** (Wang & Isola): on the unit sphere, InfoNCE asymptotically rewards positives being close (alignment) and the embedding distribution being uniform (uniformity) — the uniformity term prevents collapse.

**The augmentations define the invariances.** SimCLR's strength came from strong crops + colour jitter: the representation becomes invariant to exactly what you augment. In science, augmentations must be physically meaningful (rotate a crystal, not change its stoichiometry; add realistic detector noise to spectra; mask atoms, not bonds that define the molecule).

---

## 24.3 Collapse and how to avoid it without negatives

If two views are simply mapped to the same embedding with no repulsion, the trivial solution $f_\theta(\mathbf{x})=\mathbf{c}$ minimises the loss: **complete collapse**. A subtler failure is **dimensional collapse**: embeddings occupy a low-dimensional subspace.

* **BYOL/SimSiam:** an online network with a *predictor* head matches a target network (EMA of online weights in BYOL; same weights with **stop-gradient** in SimSiam). Analysis of linear models shows the predictor and stop-gradient create dynamics in which the collapsed solution is unstable, and the predictor aligns with the eigenbasis of the data correlation.
* **DINO:** student matches a centred and sharpened teacher distribution over prototypes (centring prevents one prototype dominating; sharpening prevents uniform output).
* **VICReg:** explicit terms: invariance (MSE between views) + **variance** (hinge keeping each dimension's std ≥ 1) + **covariance** (penalise off-diagonal covariance). Barlow Twins makes the cross-correlation matrix of the two views' embeddings close to identity.

**Diagnosing collapse:** monitor the singular-value spectrum (or effective rank $\exp(H(\bar{\boldsymbol\sigma}))$ with normalised singular values) of the embedding matrix on a batch.

---

## 24.4 Masked modelling

**Masked language/atom modelling.** Mask a fraction of tokens and predict them from context with cross-entropy (BERT; protein language models ESM; masked atom-type prediction for molecules). **MAE** masks 75% of image patches; an asymmetric encoder sees only visible patches (cheap) and a light decoder reconstructs pixels. High masking ratios force semantic rather than local-interpolation features.

**Why does reconstruction give good features?** Predicting missing parts requires modelling dependencies between parts — the conditional distributions encode structure (co-evolution in proteins, chemical valence, crystal symmetry). For protein language models, attention maps of masked-LM-trained models contain residue contact information: unsupervised structure learning from sequence statistics.

---

## 24.5 Multimodal alignment: CLIP

Two encoders (image $f$, text $g$) are trained with a symmetric InfoNCE over a batch of $N$ pairs: the $N\times N$ similarity matrix $S_{ij}=\langle f(\mathbf{x}_i),g(\mathbf{t}_j)\rangle/\tau$ should be diagonal-dominant, cross-entropy over rows and over columns. Zero-shot classification: embed class prompts ("a photo of a {class}") and pick the most similar. Scientific analogues align **molecules with spectra** (IR/NMR/MS ↔ structure retrieval), **crystal structures with diffraction patterns**, **proteins with text descriptions**, **cells' images with gene expression**.

---

## 24.6 Evaluating representations

1. **Linear probe:** freeze $f$, train logistic regression on labels; measures linear separability.
2. **k-NN** in embedding space: no training; sensitive to embedding geometry.
3. **Fine-tuning** all weights: best accuracy, but less diagnostic of representation quality.
4. **Few-shot / label-efficiency curves:** performance vs number of labels — the most relevant for science.
5. **Out-of-distribution transfer:** different instruments, chemistries, organisms.

Always compare against strong baselines: supervised training from scratch with good augmentation, and domain descriptors (e.g. SOAP, ECFP fingerprints, hand-crafted spectral features). Many SSL gains on science benchmarks vanish against well-tuned baselines; publishable work shows *where* and *why* pre-training helps.

---

## 24.7 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

# 1) InfoNCE with the optimal critic on correlated Gaussians, where I(X;Y) is known.
#    X, Y in R^d, each coordinate pair correlated with rho: I = -d/2 log(1 - rho^2)
d, rho = 5, 0.9
I_true = -0.5 * d * np.log(1 - rho**2)
def log_ratio(x, y):  # log p(y|x) - log p(y), exact
    v = 1 - rho**2
    return (-0.5 * ((y - rho * x) ** 2).sum(-1) / v - 0.5 * d * np.log(v)) - (-0.5 * (y**2).sum(-1))
for K in [2, 16, 128, 1024]:
    est = []
    for _ in range(200):
        x = rng.normal(size=(K, d))
        y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=(K, d))    # row i is the positive for x_i
        S = log_ratio(x[:, None, :], y[None, :, :])                     # K x K critic matrix
        S = S - S.max(1, keepdims=True)
        loss = -np.mean(np.diag(S) - np.log(np.exp(S).sum(1)))
        est.append(np.log(K) - loss)
    print(f"K={K:5d}: InfoNCE bound {np.mean(est):.3f}  (log K = {np.log(K):.3f}, true I = {I_true:.3f})")

# 2) Collapse diagnostics: effective rank of embeddings
def eff_rank(Z):
    s = np.linalg.svd(Z - Z.mean(0), compute_uv=False); p = s / s.sum()
    return np.exp(-(p * np.log(p + 1e-12)).sum())
Z_good = rng.normal(size=(512, 64))
Z_dimcol = rng.normal(size=(512, 3)) @ rng.normal(size=(3, 64)) + 1e-3 * rng.normal(size=(512, 64))
print("effective rank: healthy", round(eff_rank(Z_good), 1), "| dimensional collapse", round(eff_rank(Z_dimcol), 1))

# 3) Label efficiency: features learned without labels (PCA as a stand-in for SSL) vs raw pixels.
#    Expect little or no gain here: PCA encodes no useful invariance. This is the honest-baseline
#    lesson of 24.6; replace PCA by a real SSL encoder in Project 24.2 and measure the difference.
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
X, y = load_digits(return_X_y=True); X = X / 16
pre = PCA(20, random_state=0).fit(X[:1200])          # "pre-training" on unlabelled data
Xte, yte = X[1200:], y[1200:]
for n in [20, 50, 200]:
    accs_raw, accs_rep = [], []
    for seed in range(10):
        idx = np.random.default_rng(seed).choice(1200, n, replace=False)
        accs_raw.append(LogisticRegression(max_iter=2000).fit(X[idx], y[idx]).score(Xte, yte))
        accs_rep.append(LogisticRegression(max_iter=2000).fit(pre.transform(X[idx]), y[idx]).score(pre.transform(Xte), yte))
    print(f"{n:4d} labels: raw {np.mean(accs_raw):.3f}+/-{np.std(accs_raw):.3f} | pre-trained features {np.mean(accs_rep):.3f}+/-{np.std(accs_rep):.3f}")
```

---

## 24.8 Worked problems

**Problem 1.** With batch size 256 (so $K=256$ candidates per anchor), what is the largest mutual information InfoNCE can certify?
*Solution.* $\log256\approx5.55$ nats ($8$ bits).

**Problem 2.** Show complete collapse minimises the invariance loss $\|f(\mathbf{x}')-f(\mathbf{x}'')\|^2$ and how VICReg's variance term excludes it.
*Solution.* A constant $f$ gives zero invariance loss. VICReg adds $\sum_j\max(0,1-\mathrm{std}(z_j))$; a constant embedding has std 0 in every dimension, incurring penalty $D$ (the dimension), so it is no longer optimal.

**Problem 3.** Why is a linear probe a fairer comparison of representations than fine-tuning?
*Solution.* Fine-tuning changes the representation, so differences reflect optimisation and capacity as much as pre-training; a frozen-feature linear probe isolates what the representation already encodes linearly.

---

## 24.9 Quiz

**Q1 (single).** InfoNCE with $K$ candidates provides a mutual-information lower bound that cannot exceed

- (A) $K$ (B) $\log K$ (C) $1/K$ (D) $\sqrt K$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $I\ge\log K-\mathcal{L}$ and $\mathcal{L}\ge0$. The lab shows the bound saturating at $\log K$ for small $K$.
</details>

**Q2 (single).** The optimal InfoNCE critic is (up to a function of $\mathbf{x}$)

- (A) $p(\mathbf{x},\mathbf{y})$ (B) $\log\frac{p(\mathbf{y}\mid\mathbf{x})}{p(\mathbf{y})}$ (C) $p(\mathbf{y})$ (D) the cosine similarity

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The Bayes-optimal $K$-way classifier uses the density ratio (proof step 1).
</details>

**Q3 (single).** In SimSiam, removing the stop-gradient typically causes

- (A) faster convergence (B) collapse to a constant representation (C) better linear-probe accuracy (D) no change

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Empirically and in linear analyses, without stop-gradient the collapsed solution is reached.
</details>

**Q4 (single).** MAE uses a high masking ratio (≈75%) mainly because

- (A) it reduces memory only (B) low ratios let the model interpolate locally without learning semantics (C) it is required by transformers (D) pixels are redundant only at 75%

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Images are spatially redundant; heavy masking makes the task require global understanding (and also lowers cost, a secondary benefit).
</details>

**Q5 (single).** In contrastive learning, augmentations determine

- (A) the batch size (B) which nuisance variations the representation becomes invariant to (C) the temperature (D) the number of parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Positives differ only by the augmentation, so the encoder is trained to ignore those differences.
</details>

**Q6 (multiple).** Which mechanisms prevent collapse?

- (A) negative samples (B) variance and covariance regularisation (C) teacher centring and sharpening (D) a bigger learning rate

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** These are the mechanisms of contrastive, VICReg/Barlow and DINO methods respectively. Learning rate does not address the degenerate optimum.
</details>

**Q7 (multiple).** Physically sensible augmentations for crystal structures include

- (A) rigid rotations (B) choosing a different but equivalent unit cell / origin shift (C) swapping elements randomly (D) small thermal displacements when the target is robust to them

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Swapping elements (C) changes the material and its properties.
</details>

**Q8 (multiple).** Good practice when claiming SSL helps a scientific task

- (A) compare with tuned supervised baselines and domain descriptors (B) report label-efficiency curves with error bars (C) evaluate only on the pre-training distribution (D) test transfer across instruments or chemistries

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Evaluating only in-distribution (C) overstates generality.
</details>

---

## 24.10 Projects

!!! example "Project 24.1 — Contrastive structure–spectrum retrieval"
    Simulate or collect paired data (e.g. molecules and computed IR spectra, or crystal structures and simulated XRD patterns). Train a CLIP-style model aligning a GNN encoder and a 1-D CNN/transformer spectral encoder. Report top-k retrieval accuracy, the effect of batch size (via the $\log K$ ceiling), and robustness to experimental-like noise. Discuss chemical failure cases.

!!! example "Project 24.2 — Does pre-training help for materials properties?"
    Pre-train a crystal GNN with a self-supervised objective (masked atom prediction, denoising of coordinates, or contrastive with symmetry augmentations) on a large unlabelled structure set. Fine-tune on small labelled tasks (Matbench). Produce label-efficiency curves with 5 seeds versus training from scratch and versus composition/structure descriptors. Write up when pre-training helps and why.

---

## 24.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Principled augmentations and objectives for scientific data** | Derive invariances from physics; learn augmentations; denoising objectives tied to force fields | ICML, NeurIPS, Digital Discovery |
| **Theory of SSL generalisation** | Spectral contrastive analysis, augmentation graphs, sample complexity of linear probes | COLT, JMLR |
| **Multimodal scientific foundation models** (structure, spectra, text, images) | Large paired datasets, retrieval benchmarks, uncertainty-aware alignment | Nature Mach. Intell., Science Advances |
| **Measuring and preventing dimensional collapse** | Spectral regularisers, projector design, rank dynamics | ICLR, NeurIPS |

---

## 24.12 Summary

* SSL learns from structure in unlabelled data; evaluate with probes and label-efficiency curves.
* InfoNCE is a $K$-way classification lower-bounding MI, capped at $\log K$; the optimal critic is the log density ratio.
* Non-contrastive methods avoid collapse with predictors/stop-gradients, centring, or variance–covariance penalties.
* Masked modelling and multimodal alignment are the workhorses of scientific foundation models.
