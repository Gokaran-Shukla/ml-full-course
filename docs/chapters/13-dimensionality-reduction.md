# Chapter 13 — Dimensionality reduction and manifold learning

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Derive PCA from both the maximum-variance and minimum-reconstruction-error views and compute it by SVD.
    2. Derive probabilistic PCA and its maximum-likelihood solution.
    3. Use kernel PCA, ICA, MDS, Isomap, t-SNE and UMAP, and explain what each preserves.
    4. Relate linear autoencoders to PCA.
    5. Avoid common misreadings of 2-D embeddings.

**Prerequisites:** Chapters 2, 4, 5, 12.

---

## 13.1 Principal component analysis

Centre the data ($\sum_i\mathbf{x}_i=0$) and let $\mathbf{C}=\frac1n\mathbf{X}^\top\mathbf{X}$ be the sample covariance.

**View 1: maximum variance.** Find a unit direction $\mathbf{u}$ maximising the variance of projections $\frac1n\sum(\mathbf{u}^\top\mathbf{x}_i)^2=\mathbf{u}^\top\mathbf{C}\mathbf{u}$. By the Rayleigh quotient (Chapter 2), the maximum is $\lambda_1$, at the top eigenvector. Successive directions, constrained orthogonal to previous ones, are the next eigenvectors. (Lagrangian $\mathbf{u}^\top\mathbf{C}\mathbf{u}-\lambda(\mathbf{u}^\top\mathbf{u}-1)$ gives $\mathbf{C}\mathbf{u}=\lambda\mathbf{u}$, and the objective equals $\lambda$.)

**View 2: minimum reconstruction error.** Project onto a $k$-dimensional subspace with orthonormal basis $\mathbf{U}_k\in\mathbb{R}^{d\times k}$; reconstruct $\hat{\mathbf{x}}=\mathbf{U}_k\mathbf{U}_k^\top\mathbf{x}$.
1. Error $\sum_i\|\mathbf{x}_i-\mathbf{U}_k\mathbf{U}_k^\top\mathbf{x}_i\|^2=\sum_i\|\mathbf{x}_i\|^2-\sum_i\|\mathbf{U}_k^\top\mathbf{x}_i\|^2$ (Pythagoras: $\mathbf{P}=\mathbf{U}_k\mathbf{U}_k^\top$ is an orthogonal projection, so $\|\mathbf{x}\|^2=\|\mathbf{P}\mathbf{x}\|^2+\|(\mathbf{I}-\mathbf{P})\mathbf{x}\|^2$, and $\|\mathbf{P}\mathbf{x}\|=\|\mathbf{U}_k^\top\mathbf{x}\|$).
2. Minimising error = maximising $\sum_i\|\mathbf{U}_k^\top\mathbf{x}_i\|^2=n\,\mathrm{tr}(\mathbf{U}_k^\top\mathbf{C}\mathbf{U}_k)$ — the captured variance. Same solution as View 1. (Equivalently, Eckart–Young on $\mathbf{X}$.)

**Computation.** SVD $\mathbf{X}=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$: principal directions are columns of $\mathbf{V}$, eigenvalues $\lambda_j=\sigma_j^2/n$, scores $\mathbf{X}\mathbf{V}_k=\mathbf{U}_k\boldsymbol\Sigma_k$. Prefer SVD of $\mathbf{X}$ over eigendecomposition of $\mathbf{C}$ (condition number squared, Chapter 2). For huge data use randomised SVD.

**Explained variance ratio** $\sum_{j\le k}\lambda_j/\sum_j\lambda_j$ guides the choice of $k$. **Whitening** $\mathbf{z}=\boldsymbol\Lambda_k^{-1/2}\mathbf{V}_k^\top\mathbf{x}$ gives identity covariance.

**Caveats.** PCA is linear, sensitive to feature scales (standardise when units differ), and sensitive to outliers (use robust PCA). Large variance is not the same as relevance for a downstream task.

---

## 13.2 Probabilistic PCA

Model: $\mathbf{z}\sim\mathcal{N}(0,\mathbf{I}_k)$, $\mathbf{x}=\mathbf{W}\mathbf{z}+\boldsymbol\mu+\boldsymbol\epsilon$, $\boldsymbol\epsilon\sim\mathcal{N}(0,\sigma^2\mathbf{I}_d)$. Marginal: $\mathbf{x}\sim\mathcal{N}(\boldsymbol\mu,\mathbf{W}\mathbf{W}^\top+\sigma^2\mathbf{I})$ (linear Gaussian: covariances add).

**MLE (Tipping–Bishop).** With the eigendecomposition of $\mathbf{C}$:
$$
\hat\sigma^2=\frac{1}{d-k}\sum_{j>k}\lambda_j,\qquad\hat{\mathbf{W}}=\mathbf{U}_k(\boldsymbol\Lambda_k-\hat\sigma^2\mathbf{I})^{1/2}\mathbf{R},
$$
for any rotation $\mathbf{R}$. *Interpretation:* noise variance is the average discarded variance; the latent space is identifiable only up to rotation (a general lesson for latent-variable models). As $\sigma^2\to0$ the posterior mean of $\mathbf{z}$ becomes the PCA projection. Benefits: a likelihood (model comparison, missing data via EM), and the bridge to factor analysis (diagonal noise) and VAEs (non-linear $\mathbf{W}$, Chapter 22).

---

## 13.3 Kernel PCA and ICA

**Kernel PCA.** Do PCA in feature space $\boldsymbol\phi(\mathbf{x})$. Eigenvectors lie in the span of the data, $\mathbf{v}=\sum_i\alpha_i\boldsymbol\phi(\mathbf{x}_i)$; substituting into $\mathbf{C}_\phi\mathbf{v}=\lambda\mathbf{v}$ gives $\tilde{\mathbf{K}}\boldsymbol\alpha=n\lambda\boldsymbol\alpha$, where $\tilde{\mathbf{K}}=\mathbf{H}\mathbf{K}\mathbf{H}$ is the centred Gram matrix with $\mathbf{H}=\mathbf{I}-\frac1n\mathbf{1}\mathbf{1}^\top$. Normalise so $\|\mathbf{v}\|=1\iff n\lambda\,\boldsymbol\alpha^\top\boldsymbol\alpha=1$. Projections of a new point: $\sum_i\alpha_ik(\mathbf{x}_i,\mathbf{x})$ (with centring).

**ICA.** Model $\mathbf{x}=\mathbf{A}\mathbf{s}$ with independent, **non-Gaussian** sources $\mathbf{s}$. After whitening, find a rotation maximising non-Gaussianity (kurtosis or negentropy) of the components. Why non-Gaussian? A rotated isotropic Gaussian is still isotropic Gaussian, so rotations are unidentifiable for Gaussian sources — the same rotational ambiguity as in PPCA. Uses: separating mixed signals (EEG, detector channels, cosmic foregrounds).

---

## 13.4 Distance-preserving and neighbour-preserving embeddings

**Classical MDS.** Given pairwise distances $D_{ij}$, recover coordinates: the double-centred matrix $\mathbf{B}=-\frac12\mathbf{H}\mathbf{D}^{(2)}\mathbf{H}$ equals the Gram matrix $\mathbf{X}\mathbf{X}^\top$ of centred coordinates. *Proof:* $D_{ij}^2=\|\mathbf{x}_i\|^2+\|\mathbf{x}_j\|^2-2\mathbf{x}_i^\top\mathbf{x}_j$; double centring removes the row- and column-only terms. Top eigenvectors of $\mathbf{B}$ give the embedding. For Euclidean distances, classical MDS = PCA.

**Isomap.** Replace Euclidean distances with graph shortest-path (geodesic) distances on a $k$-NN graph, then MDS. Unrolls curved manifolds (the Swiss roll).

**t-SNE.** Define neighbour probabilities in high dimensions, $p_{j|i}\propto\exp(-\|\mathbf{x}_i-\mathbf{x}_j\|^2/2\sigma_i^2)$ with $\sigma_i$ set by a "perplexity" (effective number of neighbours), symmetrised $p_{ij}$; and in 2-D with a heavy-tailed Student-$t$ kernel $q_{ij}\propto(1+\|\mathbf{y}_i-\mathbf{y}_j\|^2)^{-1}$. Minimise $D_{\mathrm{KL}}(P\|Q)$ by gradient descent:
$$
\frac{\partial\,\mathrm{KL}}{\partial\mathbf{y}_i}=4\sum_j(p_{ij}-q_{ij})(\mathbf{y}_i-\mathbf{y}_j)(1+\|\mathbf{y}_i-\mathbf{y}_j\|^2)^{-1}.
$$
Forward KL heavily penalises placing true neighbours far apart (large $p$, small $q$), so local structure is preserved; the heavy tail lets moderately distant points spread out, fixing the "crowding problem".

**UMAP.** Builds a fuzzy $k$-NN graph and optimises a cross-entropy between high- and low-dimensional graph memberships with negative sampling. Faster, scales to millions of points, often preserves more global structure than t-SNE (but this depends on initialisation).

!!! warning "Reading t-SNE/UMAP plots"
    Cluster sizes and inter-cluster distances in t-SNE/UMAP plots are largely meaningless; apparent clusters can appear in noise at low perplexity; different seeds give different pictures. Never draw quantitative conclusions from them — use them to generate hypotheses, then test those in the original space.

---

## 13.5 Autoencoders

An autoencoder $\hat{\mathbf{x}}=g(f(\mathbf{x}))$ with bottleneck dimension $k$ minimises reconstruction error. **Theorem (Baldi–Hornik):** a *linear* autoencoder with squared error has its global optima spanning the top-$k$ principal subspace (the weights need not be orthogonal). Non-linear autoencoders learn curved manifolds; denoising, sparse and variational versions (Chapter 22) add useful inductive biases. In science, autoencoder latent spaces are used for collective variables in molecular simulation, anomaly detection in particle physics (Chapter 37), and compression of simulation data.

---

## 13.6 Code lab

```python
import numpy as np
from sklearn.datasets import load_digits, make_swiss_roll
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import Isomap, TSNE

X, y = load_digits(return_X_y=True)
Xc = X - X.mean(0)

# PCA by SVD, and the two views agree
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
lam = s**2 / len(X)
k = 10
Z = Xc @ Vt[:k].T
recon_err = ((Xc - Z @ Vt[:k])**2).sum()
print("reconstruction error:", round(recon_err, 1), " = n * discarded variance:", round(len(X) * lam[k:].sum(), 1))
print("explained variance (10 PCs):", round(lam[:k].sum() / lam.sum(), 3))
print("matches sklearn:", np.allclose(np.abs(PCA(k).fit(X).components_), np.abs(Vt[:k]), atol=1e-6))

# PPCA noise estimate = mean discarded eigenvalue
print("PPCA sigma^2 (k=10):", round(lam[k:].mean(), 3))

# Swiss roll: PCA cannot unroll, Isomap can (measure rank correlation with the roll parameter)
Xs, t = make_swiss_roll(1500, noise=0.05, random_state=0)
from scipy.stats import spearmanr
for name, emb in [("PCA", PCA(2).fit_transform(Xs)),
                  ("kernel PCA", KernelPCA(2, kernel="rbf", gamma=0.02).fit_transform(Xs)),
                  ("Isomap", Isomap(n_neighbors=12, n_components=2).fit_transform(Xs))]:
    rho = max(abs(spearmanr(emb[:, 0], t)[0]), abs(spearmanr(emb[:, 1], t)[0]))
    print(f"{name:10s} |Spearman rho| with roll coordinate: {rho:.3f}")

# t-SNE runs in seconds on 1797 digits
E = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(X)
print("t-SNE embedding shape:", E.shape)
```

---

## 13.7 Worked problems

**Problem 1.** Eigenvalues of a covariance are $(5,3,1,0.5,0.5)$. How many components retain at least 90% of variance?
*Solution.* Total 10. Cumulative: 5 (50%), 8 (80%), 9 (90%). Three components.

**Problem 2.** Show that the principal components of standardised data are eigenvectors of the correlation matrix.
*Solution.* Standardising divides each feature by its std: $\tilde{\mathbf{X}}=\mathbf{X}\mathbf{S}^{-1}$, so $\frac1n\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}=\mathbf{S}^{-1}\mathbf{C}\mathbf{S}^{-1}$, which is the correlation matrix.

**Problem 3.** Why does PPCA's MLE subtract $\hat\sigma^2$ from the retained eigenvalues?
*Solution.* Model covariance along retained direction $\mathbf{u}_j$ is $w_j^2+\sigma^2$; matching it to $\lambda_j$ gives $w_j^2=\lambda_j-\sigma^2$: part of the observed variance is attributed to isotropic noise.

---

## 13.8 Quiz

**Q1 (single).** PCA's first principal direction is

- (A) the direction of the largest feature (B) the top eigenvector of the covariance matrix (C) the mean vector (D) the top left-singular vector of $\mathbf{X}$ (as a $d$-vector)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It maximises $\mathbf{u}^\top\mathbf{C}\mathbf{u}$. In SVD terms it is the top *right*-singular vector $\mathbf{v}_1\in\mathbb{R}^d$; left-singular vectors live in $\mathbb{R}^n$ (sample space), so (D) is wrong.
</details>

**Q2 (single).** Forgetting to centre the data before PCA typically makes the first component

- (A) unchanged (B) point roughly towards the mean (C) orthogonal to the mean (D) equal to the last component

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Without centring, $\frac1n\mathbf{X}^\top\mathbf{X}=\mathbf{C}+\boldsymbol\mu\boldsymbol\mu^\top$; if $\|\boldsymbol\mu\|^2$ is large, the rank-one term dominates and its eigenvector is $\boldsymbol\mu/\|\boldsymbol\mu\|$.
</details>

**Q3 (single).** ICA cannot separate sources that are

- (A) super-Gaussian (B) sub-Gaussian (C) Gaussian (D) discrete

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Any rotation of independent standard Gaussians is again independent standard Gaussians, so the mixing rotation is not identifiable. At most one Gaussian source is allowed.
</details>

**Q4 (single).** t-SNE uses a Student-$t$ kernel in the embedding space to

- (A) speed up computation (B) alleviate crowding by letting moderate distances stretch (C) preserve global distances exactly (D) make the objective convex

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** In 2-D there is not enough room to place all moderately distant points at moderate distances; the heavy tail lets dissimilar points sit far apart at little cost. t-SNE's objective is non-convex and does not preserve global distances.
</details>

**Q5 (single).** In PPCA with $d=10$ and $k=3$, the MLE noise variance equals

- (A) the smallest eigenvalue (B) the mean of the 7 smallest eigenvalues (C) the mean of all eigenvalues (D) zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\hat\sigma^2=\frac{1}{d-k}\sum_{j>k}\lambda_j$, the average variance in the discarded directions.
</details>

**Q6 (multiple).** Which are true for PCA via SVD $\mathbf{X}=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$ of centred data?

- (A) Principal directions are the columns of $\mathbf{V}$.
- (B) Component variances are $\sigma_j^2/n$.
- (C) Scores of the first $k$ components are $\mathbf{U}_k\boldsymbol\Sigma_k$.
- (D) SVD squares the condition number compared to eigendecomposing $\mathbf{C}$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** $\mathbf{C}=\frac1n\mathbf{V}\boldsymbol\Sigma^2\mathbf{V}^\top$ gives (A, B); $\mathbf{X}\mathbf{V}_k=\mathbf{U}_k\boldsymbol\Sigma_k$ gives (C). (D) is backwards: forming $\mathbf{C}$ squares the condition number; SVD of $\mathbf{X}$ avoids it.
</details>

**Q7 (multiple).** Which conclusions from a UMAP plot are justified without further analysis?

- (A) Two clusters far apart in the plot are more dissimilar than two nearby clusters.
- (B) A larger blob means a more variable group.
- (C) Points that are close together are likely neighbours in the original space.
- (D) None quantitatively; plots suggest hypotheses to test.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C, D.** Neighbour-preserving methods are designed to keep local neighbourhoods (C, approximately). Global distances (A) and cluster sizes (B) are distorted by the optimisation and hyperparameters.
</details>

**Q8 (multiple).** A linear autoencoder with bottleneck $k$ trained to global optimum on squared error

- (A) spans the same subspace as the top-$k$ principal components
- (B) necessarily has orthonormal encoder weights
- (C) achieves the same reconstruction error as PCA with $k$ components
- (D) can outperform PCA in reconstruction error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.** Its reconstruction is a rank-$k$ linear map, so by Eckart–Young it cannot beat PCA (D false) and the optimum achieves it (C), spanning the principal subspace (A). The weights can be any invertible mixing within that subspace (B false).
</details>

---

## 13.9 Projects

!!! example "Project 13.1 — Collective variables for molecular dynamics"
    Run (or download) a short MD trajectory of alanine dipeptide. Compare PCA, time-lagged ICA (TICA) and an autoencoder for finding slow collective variables; check whether they recover the backbone dihedral angles $\phi,\psi$. TICA solves a generalised eigenproblem with time-lagged covariances — derive it.

!!! example "Project 13.2 — An honest audit of t-SNE/UMAP"
    Generate data with known structure (Gaussian blobs of different sizes and separations, a continuum, pure noise). Show how embeddings mislead under different perplexities/neighbours and seeds. Propose and test a quantitative metric for "trustworthiness" of an embedding.

---

## 13.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Faithful visualisation with guarantees** | Define metrics of distortion; optimise embeddings that trade off local/global fidelity explicitly; theory of what 2-D can preserve | NeurIPS, JMLR, Nature Methods |
| **Learning slow/physical latent variables** from simulations (Koopman, VAMP, TICA, deep variants) | Variational principles for Markov operators; validate on systems with known kinetics | J. Chem. Phys., PNAS, ICML |
| **Intrinsic dimension of data and representations** in deep networks | Estimate intrinsic dimension across layers; relate to generalisation and to physical degrees of freedom | NeurIPS, PRX |

---

## 13.11 Summary

* PCA: max variance = min reconstruction error = truncated SVD.
* PPCA gives a likelihood; noise = average discarded variance; latents identifiable up to rotation.
* Kernel PCA, Isomap and t-SNE/UMAP capture non-linear structure; interpret embeddings cautiously.
* Linear autoencoders learn the PCA subspace; non-linear ones learn manifolds.
