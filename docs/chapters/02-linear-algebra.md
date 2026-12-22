# Chapter 2 — Linear algebra for machine learning

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Work fluently with vector spaces, norms, inner products and orthogonal projections.
    2. Prove the spectral theorem for real symmetric matrices and use it to analyse quadratic forms.
    3. Derive the singular value decomposition, the Eckart–Young low-rank theorem and the pseudo-inverse.
    4. Compute gradients of scalar functions of vectors and matrices (matrix calculus).
    5. Recognise conditioning and its consequences for learning algorithms.

**Prerequisites:** Chapter 1.

---

## 2.1 Vectors, norms and inner products

A **vector space** over $\mathbb{R}$ is a set closed under addition and scalar multiplication satisfying the usual axioms. In ML the vectors are feature vectors, weights, gradients and even functions.

An **inner product** $\langle\mathbf{u},\mathbf{v}\rangle$ is symmetric, bilinear and positive definite ($\langle\mathbf{v},\mathbf{v}\rangle>0$ for $\mathbf{v}\ne0$). On $\mathbb{R}^d$ the standard one is $\mathbf{u}^\top\mathbf{v}$. It induces the norm $\|\mathbf{v}\|=\sqrt{\langle\mathbf{v},\mathbf{v}\rangle}$.

Common norms: $\|\mathbf{x}\|_1=\sum|x_i|$ (sparsity, lasso), $\|\mathbf{x}\|_2$ (Euclidean), $\|\mathbf{x}\|_\infty=\max|x_i|$ (adversarial robustness, Chapter 45). For matrices: Frobenius $\|\mathbf{A}\|_F=\sqrt{\sum_{ij}A_{ij}^2}=\sqrt{\mathrm{tr}(\mathbf{A}^\top\mathbf{A})}$ and the spectral (operator) norm $\|\mathbf{A}\|_2=\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|$.

### Theorem (Cauchy–Schwarz) $|\langle\mathbf{u},\mathbf{v}\rangle|\le\|\mathbf{u}\|\,\|\mathbf{v}\|$.

*Proof.*
1. If $\mathbf{v}=0$ both sides are 0. Assume $\mathbf{v}\ne0$.
2. For every real $t$, $0\le\|\mathbf{u}-t\mathbf{v}\|^2=\|\mathbf{u}\|^2-2t\langle\mathbf{u},\mathbf{v}\rangle+t^2\|\mathbf{v}\|^2$ (bilinearity and symmetry).
3. This quadratic in $t$ is non-negative for all $t$, so its discriminant is $\le0$: $4\langle\mathbf{u},\mathbf{v}\rangle^2-4\|\mathbf{u}\|^2\|\mathbf{v}\|^2\le0$.
4. Rearranging and taking square roots gives the claim. Equality iff $\mathbf{u}=t\mathbf{v}$ for some $t$ (the quadratic touches zero). $\square$

Consequently $\cos\theta=\frac{\langle\mathbf{u},\mathbf{v}\rangle}{\|\mathbf{u}\|\|\mathbf{v}\|}\in[-1,1]$ is well defined: **cosine similarity**, used in retrieval and contrastive learning.

---

## 2.2 Linear maps, rank and the four subspaces

A matrix $\mathbf{A}\in\mathbb{R}^{m\times n}$ is a linear map $\mathbb{R}^n\to\mathbb{R}^m$. Its four fundamental subspaces:

| Subspace | Definition | Dimension |
|---|---|---|
| Column space $\mathcal{C}(\mathbf{A})$ | $\{\mathbf{A}\mathbf{x}\}$ | $r$ |
| Null space $\mathcal{N}(\mathbf{A})$ | $\{\mathbf{x}:\mathbf{A}\mathbf{x}=0\}$ | $n-r$ |
| Row space $\mathcal{C}(\mathbf{A}^\top)$ | | $r$ |
| Left null space $\mathcal{N}(\mathbf{A}^\top)$ | | $m-r$ |

with $r=\mathrm{rank}(\mathbf{A})$. **Key fact:** $\mathcal{N}(\mathbf{A})\perp\mathcal{C}(\mathbf{A}^\top)$. Proof: if $\mathbf{A}\mathbf{x}=0$ then every row $\mathbf{a}_i^\top\mathbf{x}=0$, so $\mathbf{x}$ is orthogonal to every row and hence to their span.

**Rank–nullity:** $\dim\mathcal{N}(\mathbf{A})+\mathrm{rank}(\mathbf{A})=n$. In ML, when $n>m$ (more parameters than data), $\mathbf{A}\mathbf{x}=\mathbf{b}$ has a whole affine space of solutions: the starting point for implicit regularisation (Chapter 28).

---

## 2.3 Orthogonal projection

**Problem.** Given a subspace $\mathcal{S}=\mathcal{C}(\mathbf{A})$ with $\mathbf{A}\in\mathbb{R}^{m\times n}$ of full column rank, find the point $\hat{\mathbf{b}}\in\mathcal{S}$ closest to $\mathbf{b}$.

*Derivation.*
1. Write $\hat{\mathbf{b}}=\mathbf{A}\hat{\mathbf{x}}$. We minimise $f(\mathbf{x})=\|\mathbf{b}-\mathbf{A}\mathbf{x}\|^2$.
2. Optimality: the residual $\mathbf{r}=\mathbf{b}-\mathbf{A}\hat{\mathbf{x}}$ must be orthogonal to $\mathcal{S}$. (If it had a component along some $\mathbf{A}\mathbf{z}$, moving $\hat{\mathbf{x}}$ by a small multiple of $\mathbf{z}$ would decrease the distance; precisely, $f(\hat{\mathbf{x}}+t\mathbf{z})=\|\mathbf{r}\|^2-2t\,\mathbf{z}^\top\mathbf{A}^\top\mathbf{r}+t^2\|\mathbf{A}\mathbf{z}\|^2$, which decreases for small $t$ of the right sign unless $\mathbf{z}^\top\mathbf{A}^\top\mathbf{r}=0$.)
3. Orthogonal to every column: $\mathbf{A}^\top(\mathbf{b}-\mathbf{A}\hat{\mathbf{x}})=0$, the **normal equations** $\mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}}=\mathbf{A}^\top\mathbf{b}$.
4. $\mathbf{A}^\top\mathbf{A}$ is invertible because $\mathbf{A}^\top\mathbf{A}\mathbf{x}=0\Rightarrow\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\|\mathbf{A}\mathbf{x}\|^2=0\Rightarrow\mathbf{A}\mathbf{x}=0\Rightarrow\mathbf{x}=0$ (full column rank).
5. So $\hat{\mathbf{x}}=(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top\mathbf{b}$ and $\hat{\mathbf{b}}=\mathbf{P}\mathbf{b}$ with the **projection matrix** $\mathbf{P}=\mathbf{A}(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$.

$\mathbf{P}$ is symmetric and idempotent ($\mathbf{P}^2=\mathbf{P}$): projecting twice changes nothing. This is exactly linear regression (Chapter 8).

---

## 2.4 Eigenvalues and the spectral theorem

$\mathbf{v}\ne0$ is an eigenvector of square $\mathbf{A}$ with eigenvalue $\lambda$ if $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$; the eigenvalues are roots of $\det(\mathbf{A}-\lambda\mathbf{I})=0$.

### Theorem (spectral theorem). A real symmetric $\mathbf{A}\in\mathbb{R}^{n\times n}$ has real eigenvalues and an orthonormal basis of eigenvectors: $\mathbf{A}=\mathbf{Q}\boldsymbol\Lambda\mathbf{Q}^\top$ with $\mathbf{Q}^\top\mathbf{Q}=\mathbf{I}$.

*Proof.*
1. **Real eigenvalues.** Let $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ with possibly complex $\mathbf{v},\lambda$. Multiply by $\bar{\mathbf{v}}^\top$: $\bar{\mathbf{v}}^\top\mathbf{A}\mathbf{v}=\lambda\|\mathbf{v}\|^2$. Take the complex conjugate transpose of the scalar: $\overline{\bar{\mathbf{v}}^\top\mathbf{A}\mathbf{v}}=\mathbf{v}^\top\mathbf{A}\bar{\mathbf{v}}=\bar{\mathbf{v}}^\top\mathbf{A}^\top\mathbf{v}=\bar{\mathbf{v}}^\top\mathbf{A}\mathbf{v}$ (using $\mathbf{A}$ real and symmetric). So the scalar is real, and since $\|\mathbf{v}\|^2>0$ real, $\lambda$ is real.
2. **Orthogonality for distinct eigenvalues.** If $\mathbf{A}\mathbf{u}=\lambda\mathbf{u}$, $\mathbf{A}\mathbf{v}=\mu\mathbf{v}$, $\lambda\ne\mu$: $\lambda\mathbf{u}^\top\mathbf{v}=(\mathbf{A}\mathbf{u})^\top\mathbf{v}=\mathbf{u}^\top\mathbf{A}\mathbf{v}=\mu\mathbf{u}^\top\mathbf{v}$, so $(\lambda-\mu)\mathbf{u}^\top\mathbf{v}=0\Rightarrow\mathbf{u}^\top\mathbf{v}=0$.
3. **Full basis (induction on $n$).** $n=1$ is trivial. Take one real eigenpair $(\lambda_1,\mathbf{q}_1)$ with $\|\mathbf{q}_1\|=1$ (exists by step 1 and the fundamental theorem of algebra). Let $W=\mathbf{q}_1^\perp$. For $\mathbf{w}\in W$: $\mathbf{q}_1^\top\mathbf{A}\mathbf{w}=(\mathbf{A}\mathbf{q}_1)^\top\mathbf{w}=\lambda_1\mathbf{q}_1^\top\mathbf{w}=0$, so $\mathbf{A}W\subseteq W$. Restricted to the $(n-1)$-dimensional $W$, $\mathbf{A}$ is still symmetric, so by induction it has an orthonormal eigenbasis $\mathbf{q}_2,\dots,\mathbf{q}_n$ of $W$. Together with $\mathbf{q}_1$ these form an orthonormal eigenbasis of $\mathbb{R}^n$. $\square$

**Consequences used throughout ML.**

* **Quadratic forms.** $\mathbf{x}^\top\mathbf{A}\mathbf{x}=\sum_i\lambda_i(\mathbf{q}_i^\top\mathbf{x})^2$. So $\mathbf{A}\succeq0$ (positive semi-definite) iff all $\lambda_i\ge0$. Covariance matrices, kernel matrices and Hessians at minima are PSD.
* **Rayleigh quotient.** $\max_{\|\mathbf{x}\|=1}\mathbf{x}^\top\mathbf{A}\mathbf{x}=\lambda_{\max}$, attained at $\mathbf{q}_{\max}$. Proof: with $c_i=\mathbf{q}_i^\top\mathbf{x}$, $\sum c_i^2=1$ and $\sum\lambda_ic_i^2\le\lambda_{\max}\sum c_i^2$. This *is* PCA (Chapter 13).
* **Matrix functions.** $f(\mathbf{A})=\mathbf{Q}f(\boldsymbol\Lambda)\mathbf{Q}^\top$: e.g. $\mathbf{A}^{1/2}$, $e^{-t\mathbf{A}}$ (gradient-flow dynamics on a quadratic, Chapter 6).

---

## 2.5 Singular value decomposition

### Theorem. Any $\mathbf{A}\in\mathbb{R}^{m\times n}$ factors as $\mathbf{A}=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$, with $\mathbf{U}\in\mathbb{R}^{m\times m}$, $\mathbf{V}\in\mathbb{R}^{n\times n}$ orthogonal and $\boldsymbol\Sigma$ diagonal (rectangular) with $\sigma_1\ge\dots\ge\sigma_r>0$.

*Proof (constructive).*
1. $\mathbf{A}^\top\mathbf{A}$ is symmetric PSD ($\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\|\mathbf{A}\mathbf{x}\|^2\ge0$). By the spectral theorem, $\mathbf{A}^\top\mathbf{A}=\mathbf{V}\boldsymbol\Lambda\mathbf{V}^\top$ with $\lambda_1\ge\dots\ge\lambda_r>0=\lambda_{r+1}=\dots$.
2. Define $\sigma_i=\sqrt{\lambda_i}$ and, for $i\le r$, $\mathbf{u}_i=\mathbf{A}\mathbf{v}_i/\sigma_i$.
3. The $\mathbf{u}_i$ are orthonormal: $\mathbf{u}_i^\top\mathbf{u}_j=\frac{\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_j}{\sigma_i\sigma_j}=\frac{\lambda_j\mathbf{v}_i^\top\mathbf{v}_j}{\sigma_i\sigma_j}=\delta_{ij}$.
4. For $i>r$, $\|\mathbf{A}\mathbf{v}_i\|^2=\lambda_i=0$, so $\mathbf{A}\mathbf{v}_i=0$.
5. Complete $\{\mathbf{u}_i\}_{i\le r}$ to an orthonormal basis of $\mathbb{R}^m$. Then $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ for all $i$ (with $\sigma_i=0$ for $i>r$), i.e. $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol\Sigma$, and multiplying by $\mathbf{V}^\top$ on the right gives the claim. $\square$

Geometric reading: every linear map is *rotate* ($\mathbf{V}^\top$), *stretch along axes* ($\boldsymbol\Sigma$), *rotate* ($\mathbf{U}$). Facts: $\|\mathbf{A}\|_2=\sigma_1$, $\|\mathbf{A}\|_F^2=\sum\sigma_i^2$, condition number $\kappa(\mathbf{A})=\sigma_1/\sigma_r$.

### Theorem (Eckart–Young). The best rank-$k$ approximation of $\mathbf{A}$ in Frobenius norm is $\mathbf{A}_k=\sum_{i\le k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$, with error $\|\mathbf{A}-\mathbf{A}_k\|_F^2=\sum_{i>k}\sigma_i^2$.

*Proof (spectral-norm version, which is the cleanest; the Frobenius version follows by applying the same idea to each $\sigma_{k+j}$).*
1. $\|\mathbf{A}-\mathbf{A}_k\|_2=\|\sum_{i>k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top\|_2=\sigma_{k+1}$.
2. Let $\mathbf{B}$ have rank $\le k$. Then $\dim\mathcal{N}(\mathbf{B})\ge n-k$.
3. $W=\mathrm{span}(\mathbf{v}_1,\dots,\mathbf{v}_{k+1})$ has dimension $k+1$. Since $(n-k)+(k+1)>n$, the two subspaces intersect non-trivially: pick unit $\mathbf{x}\in\mathcal{N}(\mathbf{B})\cap W$.
4. Then $\|(\mathbf{A}-\mathbf{B})\mathbf{x}\|=\|\mathbf{A}\mathbf{x}\|$. Writing $\mathbf{x}=\sum_{i\le k+1}c_i\mathbf{v}_i$ with $\sum c_i^2=1$: $\|\mathbf{A}\mathbf{x}\|^2=\sum_{i\le k+1}\sigma_i^2c_i^2\ge\sigma_{k+1}^2$.
5. Hence $\|\mathbf{A}-\mathbf{B}\|_2\ge\sigma_{k+1}=\|\mathbf{A}-\mathbf{A}_k\|_2$. $\square$

Applications: PCA, latent semantic analysis, matrix completion and recommenders (Chapter 44), LoRA fine-tuning (Chapter 26), compressing weight matrices.

### Pseudo-inverse

$\mathbf{A}^+=\mathbf{V}\boldsymbol\Sigma^+\mathbf{U}^\top$, where $\boldsymbol\Sigma^+$ inverts the non-zero $\sigma_i$. $\mathbf{x}^+=\mathbf{A}^+\mathbf{b}$ is the **minimum-norm least-squares solution**: among all minimisers of $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|$ it has the smallest $\|\mathbf{x}\|$. *Proof sketch:* in the rotated coordinates $\tilde{\mathbf{x}}=\mathbf{V}^\top\mathbf{x}$, $\tilde{\mathbf{b}}=\mathbf{U}^\top\mathbf{b}$, the objective is $\sum_{i\le r}(\sigma_i\tilde x_i-\tilde b_i)^2+\sum_{i>r}\tilde b_i^2$; it fixes $\tilde x_i=\tilde b_i/\sigma_i$ for $i\le r$ and is independent of $\tilde x_i$ for $i>r$, which we set to 0 to minimise the norm. Gradient descent from zero on an underdetermined least-squares problem converges to exactly this solution (Chapter 28).

---

## 2.6 Matrix calculus

For $f:\mathbb{R}^n\to\mathbb{R}$ the gradient $\nabla f\in\mathbb{R}^n$ is defined by $f(\mathbf{x}+\mathbf{h})=f(\mathbf{x})+\nabla f^\top\mathbf{h}+o(\|\mathbf{h}\|)$. Read off gradients by expanding to first order. For $f:\mathbb{R}^{m\times n}\to\mathbb{R}$, $\nabla_{\mathbf{X}}f$ is defined by $f(\mathbf{X}+\mathbf{H})=f(\mathbf{X})+\mathrm{tr}(\nabla f^\top\mathbf{H})+o(\|\mathbf{H}\|)$.

| $f$ | $\nabla f$ | Derivation (first-order term) |
|---|---|---|
| $\mathbf{a}^\top\mathbf{x}$ | $\mathbf{a}$ | $\mathbf{a}^\top(\mathbf{x}+\mathbf{h})=\mathbf{a}^\top\mathbf{x}+\mathbf{a}^\top\mathbf{h}$ |
| $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ | $(\mathbf{A}+\mathbf{A}^\top)\mathbf{x}$ | $(\mathbf{x}+\mathbf{h})^\top\mathbf{A}(\mathbf{x}+\mathbf{h})=\mathbf{x}^\top\mathbf{A}\mathbf{x}+\mathbf{h}^\top\mathbf{A}\mathbf{x}+\mathbf{x}^\top\mathbf{A}\mathbf{h}+O(h^2)$, and $\mathbf{h}^\top\mathbf{A}\mathbf{x}=\mathbf{x}^\top\mathbf{A}^\top\mathbf{h}$ |
| $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$ | $2\mathbf{A}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})$ | expand, the cross term is $2(\mathbf{A}\mathbf{x}-\mathbf{b})^\top\mathbf{A}\mathbf{h}$ |
| $\mathrm{tr}(\mathbf{A}\mathbf{X})$ | $\mathbf{A}^\top$ | linear in $\mathbf{X}$ |
| $\log\det\mathbf{X}$ ($\mathbf{X}\succ0$) | $\mathbf{X}^{-1}$ | $\log\det(\mathbf{X}+\mathbf{H})=\log\det\mathbf{X}+\log\det(\mathbf{I}+\mathbf{X}^{-1}\mathbf{H})$ and $\log\det(\mathbf{I}+\mathbf{E})=\mathrm{tr}\,\mathbf{E}+O(\|\mathbf{E}\|^2)$ (eigenvalues $1+\epsilon_i$, $\log(1+\epsilon_i)\approx\epsilon_i$) |
| $\mathbf{X}^{-1}$ (matrix-valued) | $d(\mathbf{X}^{-1})=-\mathbf{X}^{-1}(d\mathbf{X})\mathbf{X}^{-1}$ | differentiate $\mathbf{X}\mathbf{X}^{-1}=\mathbf{I}$ |

The $\log\det$ and inverse rules appear in Gaussian maximum likelihood, Gaussian processes (Chapter 15) and normalising flows (Chapter 22).

---

## 2.7 Conditioning

For $\mathbf{A}\mathbf{x}=\mathbf{b}$, a relative perturbation of $\mathbf{b}$ causes a relative change in $\mathbf{x}$ of at most $\kappa(\mathbf{A})$ times as large.

*Proof.* $\mathbf{A}(\mathbf{x}+\delta\mathbf{x})=\mathbf{b}+\delta\mathbf{b}\Rightarrow\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}\Rightarrow\|\delta\mathbf{x}\|\le\|\mathbf{A}^{-1}\|\|\delta\mathbf{b}\|=\|\delta\mathbf{b}\|/\sigma_n$. Also $\|\mathbf{b}\|=\|\mathbf{A}\mathbf{x}\|\le\sigma_1\|\mathbf{x}\|$. Dividing: $\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|}\le\frac{\sigma_1}{\sigma_n}\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$. $\square$

In optimisation, the condition number of the Hessian controls how slowly gradient descent converges (Chapter 6); normalising features and normalisation layers (Chapter 17) are, at heart, conditioning tricks. Note $\kappa(\mathbf{A}^\top\mathbf{A})=\kappa(\mathbf{A})^2$: solving least squares through the normal equations squares the condition number, which is why QR or SVD solvers are preferred.

---

## 2.8 Code lab: SVD image compression and the power method

```python
import numpy as np
rng = np.random.default_rng(0)

# 1) Power iteration finds the top eigenpair of a symmetric matrix.
def power_iteration(A, iters=500, tol=1e-12):
    v = rng.normal(size=A.shape[0]); v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        w = A @ v
        lam_new = v @ w                   # Rayleigh quotient
        v = w / np.linalg.norm(w)
        if abs(lam_new - lam) < tol: break
        lam = lam_new
    return lam_new, v

M = rng.normal(size=(200, 200)); S = M @ M.T       # symmetric PSD
lam, v = power_iteration(S)
print(lam, np.linalg.eigvalsh(S)[-1])              # agree

# 2) Low-rank approximation error equals the tail of singular values (Eckart–Young).
A = rng.normal(size=(120, 80)) @ np.diag(0.9 ** np.arange(80)) @ rng.normal(size=(80, 80))
U, s, Vt = np.linalg.svd(A, full_matrices=False)
for k in (5, 10, 20, 40):
    Ak = (U[:, :k] * s[:k]) @ Vt[:k]
    err = np.linalg.norm(A - Ak, "fro")**2
    print(k, round(err, 6), round((s[k:]**2).sum(), 6))   # identical

# 3) Normal equations square the condition number.
X = np.vander(np.linspace(0, 1, 50), 12)
print(f"cond(X) = {np.linalg.cond(X):.2e}, cond(X^T X) = {np.linalg.cond(X.T @ X):.2e}")
```

**Why power iteration works.** Expand $\mathbf{v}_0=\sum c_i\mathbf{q}_i$. Then $\mathbf{A}^t\mathbf{v}_0=\sum c_i\lambda_i^t\mathbf{q}_i=\lambda_1^t\left(c_1\mathbf{q}_1+\sum_{i>1}c_i(\lambda_i/\lambda_1)^t\mathbf{q}_i\right)$; the other terms decay like $(|\lambda_2|/|\lambda_1|)^t$. The convergence rate is set by the **spectral gap**.

---

## 2.9 Worked problems

**Problem 1.** Show that a projection matrix has eigenvalues 0 or 1.
*Solution.* If $\mathbf{P}\mathbf{v}=\lambda\mathbf{v}$ then $\mathbf{P}^2\mathbf{v}=\lambda^2\mathbf{v}$. But $\mathbf{P}^2=\mathbf{P}$, so $\lambda^2\mathbf{v}=\lambda\mathbf{v}$, $(\lambda^2-\lambda)\mathbf{v}=0$, and $\mathbf{v}\ne0$ gives $\lambda\in\{0,1\}$. Moreover $\mathrm{tr}\,\mathbf{P}=\#\{\lambda=1\}=\mathrm{rank}\,\mathbf{P}$, which in regression is the number of fitted parameters ("degrees of freedom").

**Problem 2.** Prove $\|\mathbf{A}\|_2=\sigma_1$.
*Solution.* $\|\mathbf{A}\mathbf{x}\|^2=\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$; by the Rayleigh quotient its maximum over unit $\mathbf{x}$ is $\lambda_{\max}(\mathbf{A}^\top\mathbf{A})=\sigma_1^2$. Take square roots.

**Problem 3.** Compute $\nabla_{\mathbf{W}}\,\tfrac12\|\mathbf{W}\mathbf{x}-\mathbf{y}\|^2$ for $\mathbf{W}\in\mathbb{R}^{m\times n}$.
*Solution.* Let $\mathbf{r}=\mathbf{W}\mathbf{x}-\mathbf{y}$. Perturb: $\tfrac12\|\mathbf{r}+\mathbf{H}\mathbf{x}\|^2=\tfrac12\|\mathbf{r}\|^2+\mathbf{r}^\top\mathbf{H}\mathbf{x}+O(\|\mathbf{H}\|^2)$. Now $\mathbf{r}^\top\mathbf{H}\mathbf{x}=\mathrm{tr}(\mathbf{x}\mathbf{r}^\top\mathbf{H})=\mathrm{tr}((\mathbf{r}\mathbf{x}^\top)^\top\mathbf{H})$, so $\nabla_{\mathbf{W}}=\mathbf{r}\mathbf{x}^\top$: an outer product of "error" and "input". This is the core of backpropagation through a linear layer (Chapter 16).

---

## 2.10 Quiz

**Q1 (single).** If $\mathbf{A}\in\mathbb{R}^{50\times200}$ has rank 50, the dimension of its null space is

- (A) 0 (B) 50 (C) 150 (D) 200

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Rank–nullity: $\dim\mathcal{N}=n-r=200-50=150$. Here $n$ is the number of *columns* (the input dimension), not rows; choosing $m-r=0$ gives (A), which is the left null space.
</details>

**Q2 (single).** Which matrix is guaranteed to be positive semi-definite for any real $\mathbf{X}$?

- (A) $\mathbf{X}+\mathbf{X}^\top$ (B) $\mathbf{X}^\top\mathbf{X}$ (C) $\mathbf{X}^2$ (D) $\mathbf{X}-\mathbf{X}^\top$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**
1. $\mathbf{v}^\top\mathbf{X}^\top\mathbf{X}\mathbf{v}=(\mathbf{X}\mathbf{v})^\top(\mathbf{X}\mathbf{v})=\|\mathbf{X}\mathbf{v}\|^2\ge0$ for all $\mathbf{v}$.
2. (A) Symmetric but can be indefinite: $\mathbf{X}=-\mathbf{I}$ gives $-2\mathbf{I}$.
3. (C) $\mathbf{X}$ a 90° rotation gives $\mathbf{X}^2=-\mathbf{I}$.
4. (D) Antisymmetric: $\mathbf{v}^\top(\mathbf{X}-\mathbf{X}^\top)\mathbf{v}=0$ always, but the matrix is not symmetric, so PSD in the usual (symmetric) sense does not apply; its eigenvalues are imaginary.
</details>

**Q3 (single).** The singular values of $\mathbf{A}$ are $(10,5,1,0.1)$. The relative Frobenius error of the best rank-2 approximation is

- (A) $\sqrt{1.01/126.01}$ (B) $1.1/16.1$ (C) $0.1/10$ (D) $1/5$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**
1. Eckart–Young: $\|\mathbf{A}-\mathbf{A}_2\|_F^2=\sigma_3^2+\sigma_4^2=1+0.01=1.01$.
2. $\|\mathbf{A}\|_F^2=100+25+1+0.01=126.01$.
3. Relative error $=\sqrt{1.01/126.01}\approx0.0895$. (B) sums singular values instead of their squares; (C) and (D) confuse error with condition-number-like ratios.
</details>

**Q4 (single).** Gradient of $f(\mathbf{x})=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ for a non-symmetric $\mathbf{A}$:

- (A) $2\mathbf{A}\mathbf{x}$ (B) $(\mathbf{A}+\mathbf{A}^\top)\mathbf{x}$ (C) $\mathbf{A}^\top\mathbf{x}$ (D) $2\mathbf{A}^\top\mathbf{x}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** First-order term of $f(\mathbf{x}+\mathbf{h})$ is $\mathbf{h}^\top\mathbf{A}\mathbf{x}+\mathbf{x}^\top\mathbf{A}\mathbf{h}=\mathbf{x}^\top\mathbf{A}^\top\mathbf{h}+\mathbf{x}^\top\mathbf{A}\mathbf{h}=[(\mathbf{A}+\mathbf{A}^\top)\mathbf{x}]^\top\mathbf{h}$. (A) is right only when $\mathbf{A}$ is symmetric.
</details>

**Q5 (single).** Solving least squares via the normal equations $\mathbf{X}^\top\mathbf{X}\mathbf{w}=\mathbf{X}^\top\mathbf{y}$ is numerically risky mainly because

- (A) $\mathbf{X}^\top\mathbf{X}$ is not symmetric (B) it squares the condition number (C) it needs more memory than SVD (D) it gives a different answer from QR in exact arithmetic

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** With $\mathbf{X}=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$, $\mathbf{X}^\top\mathbf{X}=\mathbf{V}\boldsymbol\Sigma^2\mathbf{V}^\top$, so singular values square and $\kappa\to\kappa^2$. With $\kappa=10^8$, $\kappa^2=10^{16}\approx1/\varepsilon$: all accuracy lost in float64. (A) false (it is symmetric); (C) false ($d\times d$ is small); (D) false (same exact answer).
</details>

**Q6 (multiple).** Let $\mathbf{P}$ be the orthogonal projection onto a $k$-dimensional subspace of $\mathbb{R}^n$. Which are true?

- (A) $\mathbf{P}^\top=\mathbf{P}$ (B) $\mathrm{tr}\,\mathbf{P}=k$ (C) $\mathbf{I}-\mathbf{P}$ is also an orthogonal projection (D) $\mathbf{P}$ is invertible

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
1. (A) $\mathbf{P}=\mathbf{A}(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$ is symmetric by inspection.
2. (B) Eigenvalues are 0/1 (worked problem 1) and the number of 1s equals the rank $k$; trace = sum of eigenvalues = $k$.
3. (C) $(\mathbf{I}-\mathbf{P})^2=\mathbf{I}-2\mathbf{P}+\mathbf{P}^2=\mathbf{I}-\mathbf{P}$ and it is symmetric: projection onto the orthogonal complement.
4. (D) For $k<n$ it has eigenvalue 0, so it is singular.
</details>

**Q7 (multiple).** Which follow from the spectral theorem for real symmetric $\mathbf{A}$?

- (A) Eigenvectors for distinct eigenvalues are orthogonal.
- (B) $\mathbf{A}$ is diagonalisable by an orthogonal matrix.
- (C) $\max_{\|\mathbf{x}\|=1}\mathbf{x}^\top\mathbf{A}\mathbf{x}=\lambda_{\max}$.
- (D) All eigenvalues are positive.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (A) is step 2 of the proof, (B) is the statement, (C) the Rayleigh-quotient corollary. (D) is false: symmetric matrices can have negative eigenvalues (e.g. $\mathrm{diag}(1,-1)$); positivity requires positive-definiteness.
</details>

**Q8 (multiple).** For $\mathbf{A}=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$, which are true?

- (A) The columns of $\mathbf{V}$ are eigenvectors of $\mathbf{A}^\top\mathbf{A}$.
- (B) The columns of $\mathbf{U}$ are eigenvectors of $\mathbf{A}\mathbf{A}^\top$.
- (C) $\sigma_i^2$ are the non-zero eigenvalues of both $\mathbf{A}^\top\mathbf{A}$ and $\mathbf{A}\mathbf{A}^\top$.
- (D) $\mathbf{A}^+\mathbf{A}=\mathbf{I}$ always.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
1. $\mathbf{A}^\top\mathbf{A}=\mathbf{V}\boldsymbol\Sigma^\top\boldsymbol\Sigma\mathbf{V}^\top$ → (A) and the $\sigma_i^2$ part of (C).
2. $\mathbf{A}\mathbf{A}^\top=\mathbf{U}\boldsymbol\Sigma\boldsymbol\Sigma^\top\mathbf{U}^\top$ → (B) and the rest of (C).
3. (D) $\mathbf{A}^+\mathbf{A}=\mathbf{V}\boldsymbol\Sigma^+\boldsymbol\Sigma\mathbf{V}^\top$ is the projection onto the row space; it equals $\mathbf{I}$ only if $\mathbf{A}$ has full column rank.
</details>

---

## 2.11 Projects

!!! example "Project 2.1 — Randomised SVD with error guarantees"
    Implement the randomised range finder: draw a Gaussian $\mathbf{\Omega}\in\mathbb{R}^{n\times(k+p)}$, form $\mathbf{Y}=(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}\mathbf{\Omega}$, orthonormalise $\mathbf{Y}=\mathbf{Q}\mathbf{R}$, then take the SVD of $\mathbf{Q}^\top\mathbf{A}$. Measure error vs oversampling $p$ and power iterations $q$ against the Eckart–Young optimum on (i) random matrices with decaying spectrum and (ii) a real data matrix (e.g. a large text term–document matrix). Explain the role of $q$ using the power-method analysis of Section 2.8.

!!! example "Project 2.2 — Spectral analysis of a trained network"
    Train a small MLP on MNIST-like data (scikit-learn `MLPClassifier` is enough), then compute singular value spectra of each weight matrix during training. Does the spectrum develop a heavy tail? Fit power laws and compare to the random-matrix Marchenko–Pastur law for initialisation. Write a two-page report relating spectra to test accuracy.

!!! example "Project 2.3 — Matrix calculus engine"
    Write a small symbolic differentiator that, given expressions built from `+`, `@`, `transpose`, `trace`, `inv`, `logdet`, returns gradients using the first-order-expansion rules of Section 2.6. Verify every rule numerically by finite differences.

---

## 2.12 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Heavy-tailed self-regularisation**: why do spectra of trained weight matrices follow power laws, and can the tail exponent predict generalisation without test data? | Track spectra across training of many models; relate exponents to learning-rate/batch-size ratio; build a random-matrix model with correlated updates | JMLR, NeurIPS, Phys. Rev. E |
| **Low-rank structure of gradients and updates** (the basis of LoRA and gradient compression): what determines the effective rank? | Measure the stable rank $\|\mathbf{G}\|_F^2/\|\mathbf{G}\|_2^2$ over training; theory for linear networks; design adaptive-rank optimisers | ICML, ICLR |
| **Fast structured matrices** (Monarch, butterfly, Kronecker) as replacements for dense layers | Characterise which linear maps are expressible with $O(n\log n)$ parameters; hardware-aware benchmarks | NeurIPS, MLSys |
| **Randomised linear algebra for scientific ML** — e.g. sketching DFT Hamiltonians or kernel matrices | Combine Nyström approximations with physics structure (locality, symmetry); prove error bounds in terms of spectral decay | SIAM J. Sci. Comput., J. Comput. Phys. |

**Advice.** Linear-algebra contributions are judged on (i) a clean theorem and (ii) a convincing large-scale benchmark. Start from a toy model where the theorem is provable (e.g. deep *linear* networks) and then test whether the prediction survives in real networks.

---

## 2.13 Summary

* Inner products give angles and projections; normal equations are orthogonality conditions.
* Symmetric matrices have orthonormal eigenbases; quadratic forms are sums of $\lambda_i c_i^2$.
* SVD = rotate–stretch–rotate; truncated SVD is the optimal low-rank approximation.
* Read gradients off first-order expansions; remember $\nabla\log\det\mathbf{X}=\mathbf{X}^{-1}$.
* Condition numbers govern sensitivity and optimisation speed.
