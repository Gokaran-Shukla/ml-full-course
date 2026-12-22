# Chapter 12 — Clustering, mixture models and the EM algorithm

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Derive k-means as coordinate descent and prove it converges.
    2. Formulate Gaussian mixture models and derive the EM algorithm from the evidence lower bound (ELBO).
    3. Prove that EM monotonically increases the likelihood.
    4. Use spectral clustering, DBSCAN and hierarchical clustering, and know their assumptions.
    5. Validate clusterings and avoid over-interpreting them.

**Prerequisites:** Chapters 2, 4, 5.

---

## 12.1 k-means

Objective (within-cluster sum of squares), with assignments $z_i\in\{1..K\}$ and centroids $\boldsymbol\mu_k$:
$$
J(\mathbf{z},\boldsymbol\mu)=\sum_i\|\mathbf{x}_i-\boldsymbol\mu_{z_i}\|^2 .
$$
**Lloyd's algorithm** alternates:
1. *Assignment:* $z_i\leftarrow\arg\min_k\|\mathbf{x}_i-\boldsymbol\mu_k\|^2$ — minimises $J$ over $\mathbf{z}$ for fixed $\boldsymbol\mu$ (each term independently).
2. *Update:* $\boldsymbol\mu_k\leftarrow\frac{1}{|C_k|}\sum_{i\in C_k}\mathbf{x}_i$ — minimises $J$ over $\boldsymbol\mu$ for fixed $\mathbf{z}$ (gradient $-2\sum_{i\in C_k}(\mathbf{x}_i-\boldsymbol\mu_k)=0$).

**Convergence proof.** Each step does not increase $J$ (each is an exact minimisation over a block). $J\ge0$, and there are finitely many assignments ($K^n$), and an assignment cannot repeat without $J$ being equal; with a tie-breaking rule the algorithm terminates in finitely many steps at a local minimum. It is NP-hard to find the global minimum, so use multiple restarts and **k-means++** initialisation (pick each new centre with probability $\propto$ squared distance to the nearest existing centre), which is $O(\log K)$-competitive in expectation.

**Assumptions.** k-means prefers convex, isotropic, similar-sized clusters (it is the zero-variance limit of a GMM with shared spherical covariance; see 12.3). It fails on elongated or nested shapes.

---

## 12.2 Gaussian mixture models

$$
p(\mathbf{x})=\sum_{k=1}^K\pi_k\,\mathcal{N}(\mathbf{x}\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k),\qquad\pi_k\ge0,\ \sum\pi_k=1.
$$
Latent variable view: $z\sim\mathrm{Cat}(\boldsymbol\pi)$, $\mathbf{x}\mid z=k\sim\mathcal{N}(\boldsymbol\mu_k,\boldsymbol\Sigma_k)$. The log-likelihood $\sum_i\log\sum_k\pi_k\mathcal{N}(\mathbf{x}_i|\cdot)$ has a log of a sum — no closed-form maximiser. (It is also unbounded: put one $\boldsymbol\mu_k$ on a data point and shrink $\boldsymbol\Sigma_k\to0$; add a small ridge to covariances.)

---

## 12.3 The EM algorithm

### The ELBO

For any distribution $q(\mathbf{z})$ over latents and parameters $\theta$:
$$
\log p(\mathbf{x}\mid\theta)=\underbrace{\mathbb{E}_q\Big[\log\frac{p(\mathbf{x},\mathbf{z}\mid\theta)}{q(\mathbf{z})}\Big]}_{\mathcal{L}(q,\theta)\ \text{(ELBO)}}+D_{\mathrm{KL}}\big(q(\mathbf{z})\,\|\,p(\mathbf{z}\mid\mathbf{x},\theta)\big).
$$
*Derivation.*
1. $\log p(\mathbf{x}|\theta)=\mathbb{E}_q[\log p(\mathbf{x}|\theta)]$ (it does not depend on $\mathbf{z}$).
2. $p(\mathbf{x}|\theta)=\frac{p(\mathbf{x},\mathbf{z}|\theta)}{p(\mathbf{z}|\mathbf{x},\theta)}$ for every $\mathbf{z}$.
3. Multiply and divide by $q(\mathbf{z})$ inside the log: $\log p(\mathbf{x}|\theta)=\mathbb{E}_q\left[\log\frac{p(\mathbf{x},\mathbf{z}|\theta)}{q(\mathbf{z})}+\log\frac{q(\mathbf{z})}{p(\mathbf{z}|\mathbf{x},\theta)}\right]$.
4. The second expectation is the KL divergence. $\square$

Since KL $\ge0$, $\mathcal{L}$ is a lower bound on the log-likelihood, tight iff $q$ equals the posterior.

**EM = coordinate ascent on $\mathcal{L}$.**
* **E-step:** $q^{(t)}(\mathbf{z})=p(\mathbf{z}\mid\mathbf{x},\theta^{(t)})$ (makes the bound tight).
* **M-step:** $\theta^{(t+1)}=\arg\max_\theta\mathcal{L}(q^{(t)},\theta)=\arg\max_\theta\mathbb{E}_{q^{(t)}}[\log p(\mathbf{x},\mathbf{z}\mid\theta)]$ (the entropy of $q$ does not depend on $\theta$).

### Theorem (monotonicity). $\log p(\mathbf{x}\mid\theta^{(t+1)})\ge\log p(\mathbf{x}\mid\theta^{(t)})$.

*Proof.* $\log p(\mathbf{x}|\theta^{(t+1)})\ge\mathcal{L}(q^{(t)},\theta^{(t+1)})\ge\mathcal{L}(q^{(t)},\theta^{(t)})=\log p(\mathbf{x}|\theta^{(t)})$. The first inequality: ELBO is a lower bound. The second: the M-step maximises. The equality: the E-step made the bound tight. $\square$

### EM for GMMs (derived)

**E-step.** Responsibilities by Bayes' rule:
$$
r_{ik}=p(z_i=k\mid\mathbf{x}_i)=\frac{\pi_k\mathcal{N}(\mathbf{x}_i|\boldsymbol\mu_k,\boldsymbol\Sigma_k)}{\sum_j\pi_j\mathcal{N}(\mathbf{x}_i|\boldsymbol\mu_j,\boldsymbol\Sigma_j)} .
$$
**M-step.** Maximise $Q=\sum_i\sum_kr_{ik}[\log\pi_k+\log\mathcal{N}(\mathbf{x}_i|\boldsymbol\mu_k,\boldsymbol\Sigma_k)]$. Let $N_k=\sum_ir_{ik}$.
1. $\boldsymbol\mu_k$: $\nabla_{\boldsymbol\mu_k}Q=\sum_ir_{ik}\boldsymbol\Sigma_k^{-1}(\mathbf{x}_i-\boldsymbol\mu_k)=0\Rightarrow\boldsymbol\mu_k=\frac1{N_k}\sum_ir_{ik}\mathbf{x}_i$.
2. $\boldsymbol\Sigma_k$: using $\nabla_{\boldsymbol\Sigma^{-1}}[\tfrac12\log|\boldsymbol\Sigma^{-1}|-\tfrac12\mathbf{v}^\top\boldsymbol\Sigma^{-1}\mathbf{v}]=\tfrac12\boldsymbol\Sigma-\tfrac12\mathbf{v}\mathbf{v}^\top$ (Chapter 2's $\nabla\log\det$), setting $\sum_ir_{ik}(\boldsymbol\Sigma_k-\mathbf{v}_{ik}\mathbf{v}_{ik}^\top)=0$ gives $\boldsymbol\Sigma_k=\frac1{N_k}\sum_ir_{ik}(\mathbf{x}_i-\boldsymbol\mu_k)(\mathbf{x}_i-\boldsymbol\mu_k)^\top$.
3. $\pi_k$: maximise $\sum_kN_k\log\pi_k$ subject to $\sum\pi_k=1$; Lagrange gives $N_k/\pi_k=\nu$, so $\pi_k=N_k/n$.

These are weighted versions of the single-Gaussian MLEs. **k-means as a limit:** with $\boldsymbol\Sigma_k=\epsilon\mathbf{I}$ and $\epsilon\to0$, responsibilities become hard 0/1 assignments to the nearest mean, and EM becomes Lloyd's algorithm.

**Choosing $K$.** Use held-out likelihood, BIC $=-2\log\hat L+p\log n$ (penalises the number of parameters $p$), or Bayesian non-parametrics (Dirichlet-process mixtures).

---

## 12.4 Other clustering methods

**Spectral clustering.** Build a similarity graph $\mathbf{W}$ (e.g. $k$-NN with RBF weights), degree matrix $\mathbf{D}$, Laplacian $\mathbf{L}=\mathbf{D}-\mathbf{W}$. Key identity: $\mathbf{f}^\top\mathbf{L}\mathbf{f}=\frac12\sum_{ij}W_{ij}(f_i-f_j)^2$. *Proof:* expand, $\sum_{ij}W_{ij}(f_i^2-2f_if_j+f_j^2)=2\sum_iD_if_i^2-2\sum_{ij}W_{ij}f_if_j=2\mathbf{f}^\top(\mathbf{D}-\mathbf{W})\mathbf{f}$. So $\mathbf{L}\succeq0$, its null space is spanned by indicator vectors of connected components, and its smallest eigenvectors are smooth on the graph. Embed points with the first $K$ eigenvectors (of the normalised Laplacian) and run k-means there. It is a relaxation of the normalised-cut graph partitioning problem, and it finds non-convex clusters (two moons, rings).

**DBSCAN.** Points with at least `min_samples` neighbours within $\epsilon$ are core points; clusters are connected components of core points plus their neighbours; the rest is noise. Finds arbitrary shapes and outliers; struggles with varying density (HDBSCAN fixes this).

**Hierarchical (agglomerative).** Start with singletons, merge the closest pair (single, complete, average or Ward linkage), producing a dendrogram. Ward linkage merges the pair that least increases the k-means objective.

---

## 12.5 Validating clusters

Clustering always returns clusters, even for structureless data. Checks: silhouette score; stability under resampling (adjusted Rand index between clusterings of bootstrap samples); comparison with a null model (e.g. data with shuffled features); and above all, **domain validation** (do clusters correspond to physically distinct phases, cell types, attack families?).

---

## 12.6 Code lab: EM for a GMM from scratch

```python
import numpy as np
from scipy.stats import multivariate_normal as mvn
from sklearn.mixture import GaussianMixture

rng = np.random.default_rng(1)
X = np.vstack([rng.multivariate_normal([0, 0], [[1, .8], [.8, 1]], 300),
               rng.multivariate_normal([4, 0], [[.3, 0], [0, 2]], 200),
               rng.multivariate_normal([2, 4], [[.5, 0], [0, .5]], 100)])
n, d, K = len(X), 2, 3

def em_gmm(X, K, iters=200, seed=0):
    r = np.random.default_rng(seed)
    mu = X[r.choice(len(X), K, replace=False)]
    Sig = np.array([np.cov(X.T) for _ in range(K)]); pi = np.ones(K) / K
    ll_hist = []
    for _ in range(iters):
        dens = np.column_stack([pi[k] * mvn.pdf(X, mu[k], Sig[k]) for k in range(K)])
        ll_hist.append(np.log(dens.sum(1)).sum())
        R = dens / dens.sum(1, keepdims=True)                   # E-step
        Nk = R.sum(0)                                           # M-step
        mu = (R.T @ X) / Nk[:, None]
        for k in range(K):
            D = X - mu[k]
            Sig[k] = (R[:, k, None] * D).T @ D / Nk[k] + 1e-6 * np.eye(d)
        pi = Nk / len(X)
    return mu, Sig, pi, np.array(ll_hist)

mu, Sig, pi, ll = em_gmm(X, K)
print("log-likelihood never decreases:", bool(np.all(np.diff(ll) > -1e-8)))
print("weights:", np.round(np.sort(pi), 3), " (true 0.167, 0.333, 0.5)")
sk = GaussianMixture(K, n_init=5, random_state=0).fit(X)
print("ours   mean LL per point:", round(ll[-1] / n, 4))
print("sklearn mean LL per point:", round(sk.score(X), 4))
```

The first printed line verifies the monotonicity theorem numerically.

---

## 12.7 Worked problems

**Problem 1.** Show that the k-means objective equals $\sum_k\frac{1}{2|C_k|}\sum_{i,j\in C_k}\|\mathbf{x}_i-\mathbf{x}_j\|^2$.
*Solution.* For one cluster with mean $\boldsymbol\mu$: $\sum_{i,j}\|\mathbf{x}_i-\mathbf{x}_j\|^2=\sum_{i,j}\|(\mathbf{x}_i-\boldsymbol\mu)-(\mathbf{x}_j-\boldsymbol\mu)\|^2=2|C|\sum_i\|\mathbf{x}_i-\boldsymbol\mu\|^2-2\|\sum_i(\mathbf{x}_i-\boldsymbol\mu)\|^2=2|C|\sum_i\|\mathbf{x}_i-\boldsymbol\mu\|^2$. Divide by $2|C|$. So k-means minimises average within-cluster pairwise distances — and can be kernelised.

**Problem 2.** A 1-D GMM has components $\mathcal{N}(0,1)$ and $\mathcal{N}(3,1)$ with equal weights. Compute the responsibility of component 2 for $x=1$.
*Solution.* Ratio of densities $\frac{e^{-(1-3)^2/2}}{e^{-1/2}}=e^{-2+0.5}=e^{-1.5}=0.223$. $r_2=\frac{0.223}{1+0.223}=0.182$.

---

## 12.8 Quiz

**Q1 (single).** Each iteration of Lloyd's algorithm

- (A) may increase the objective (B) never increases the objective (C) finds the global optimum (D) requires gradient descent

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Both steps are exact block minimisations of $J$. Global optimality is not guaranteed (NP-hard in general).
</details>

**Q2 (single).** The E-step of EM sets $q(\mathbf{z})$ to

- (A) the prior $p(\mathbf{z})$ (B) the posterior $p(\mathbf{z}\mid\mathbf{x},\theta)$ (C) a point mass at the MAP $\mathbf{z}$ (D) the uniform distribution

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It makes KL$(q\|p(\mathbf{z}|\mathbf{x},\theta))=0$, so the ELBO touches the log-likelihood. (C) gives "hard EM" (e.g. k-means), which is not guaranteed to increase the marginal likelihood.
</details>

**Q3 (single).** In the GMM M-step, the new mixing weight $\pi_k$ equals

- (A) $1/K$ (B) $N_k/n$ with $N_k=\sum_ir_{ik}$ (C) $\max_ir_{ik}$ (D) $N_k/\sum_jN_j^2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** From the Lagrangian of $\sum_kN_k\log\pi_k$ under $\sum\pi_k=1$: $\pi_k=N_k/\nu$ and $\sum_kN_k=n$ gives $\nu=n$.
</details>

**Q4 (single).** Unregularised maximum-likelihood GMMs can have unbounded likelihood because

- (A) $K$ is too small (B) a component can collapse onto a single point with vanishing variance (C) EM is non-convex (D) responsibilities can be negative

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\mathcal{N}(\mathbf{x}_i|\mathbf{x}_i,\sigma^2\mathbf{I})=(2\pi\sigma^2)^{-d/2}\to\infty$ as $\sigma\to0$, while other components keep the remaining points' likelihood finite. Fix with a covariance floor or a prior.
</details>

**Q5 (single).** Which method naturally separates two concentric rings?

- (A) k-means (B) GMM with full covariances (C) spectral clustering with a $k$-NN graph (D) PCA followed by k-means

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The $k$-NN graph connects points within each ring but not across; the Laplacian's low eigenvectors are near-indicators of the rings. (A), (B), (D) all use Euclidean centroids or ellipsoids, which cannot represent rings.
</details>

**Q6 (multiple).** Which are true about the ELBO $\mathcal{L}(q,\theta)$?

- (A) $\mathcal{L}\le\log p(\mathbf{x}\mid\theta)$ for every $q$.
- (B) The gap equals $D_{\mathrm{KL}}(q\|p(\mathbf{z}|\mathbf{x},\theta))$.
- (C) Maximising it over $q$ and $\theta$ jointly is the basis of variational inference and VAEs.
- (D) It is always concave in $\theta$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (A) and (B) from the identity. (C) VI (Chapter 14) and VAEs (Chapter 22) maximise the ELBO with a restricted $q$. (D) false in general (e.g. neural decoders).
</details>

**Q7 (multiple).** k-means implicitly assumes clusters that are

- (A) roughly spherical (B) of similar size/variance (C) non-convex (D) separable by Voronoi boundaries

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Assigning to the nearest centroid creates Voronoi cells (D), linear boundaries that suit equal spherical clusters (A, B). It cannot represent non-convex clusters (C).
</details>

**Q8 (multiple).** Good practice when reporting a clustering of scientific data:

- (A) Report stability across random seeds and resamples.
- (B) Compare to a null model with no structure.
- (C) Choose $K$ to maximise the training log-likelihood of a GMM.
- (D) Validate clusters against independent domain knowledge.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** (C) training likelihood always increases with $K$ (nested models), so it always picks the largest $K$; use BIC, held-out likelihood or stability instead.
</details>

---

## 12.9 Projects

!!! example "Project 12.1 — Discovering phases from simulation snapshots"
    Generate configurations of the 2-D Ising model across temperatures (Metropolis Monte Carlo, Chapter 14). Cluster raw spin configurations and simple features (magnetisation, energy) with k-means, GMM and spectral clustering. Can you recover the ordered/disordered phases and estimate $T_c\approx2.269$? Compare with supervised approaches in Chapter 37.

!!! example "Project 12.2 — EM beyond Gaussians"
    Derive and implement EM for a mixture of Bernoullis (binary images) and for a hidden Markov model (Baum–Welch). Verify monotone likelihood and compare to direct gradient ascent.

---

## 12.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Clustering in learned representation spaces** (deep clustering) without collapse | Combine self-supervised embeddings (Chapter 24) with balanced assignment (Sinkhorn); theory of when it recovers true classes | ICLR, NeurIPS |
| **Unsupervised discovery in science** (new cell types, new material classes, new particle jets) with statistical guarantees | Couple clustering with selective inference and stability analysis; validate prospectively | Nature Methods, PRL, Annals of Applied Stat. |
| **Global guarantees for EM** in high dimensions | Analyse EM for well-separated mixtures; spectral initialisation with provable recovery | COLT, Annals of Stat. |

---

## 12.11 Summary

* k-means: coordinate descent on within-cluster squared distance; converges to a local optimum; use k-means++.
* EM maximises the ELBO by alternating posterior inference and expected-complete-data maximisation; likelihood never decreases.
* GMM-EM = weighted Gaussian MLEs; k-means is its hard, isotropic limit.
* Spectral clustering uses graph Laplacian eigenvectors; DBSCAN finds density-based clusters with noise.
