# Chapter 10 — Kernel methods and support vector machines

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Derive the hard- and soft-margin SVM and its dual via Lagrangian duality and KKT conditions.
    2. Explain the kernel trick, Mercer's condition and reproducing-kernel Hilbert spaces.
    3. Prove the representer theorem and derive kernel ridge regression.
    4. Design kernels for structured scientific data (molecules, crystals, sequences, graphs).
    5. Scale kernel methods with Nyström and random features.

**Prerequisites:** Chapters 2, 3, 8, 9.

---

## 10.1 The maximum-margin classifier

Data $(\mathbf{x}_i,y_i)$, $y_i\in\{\pm1\}$. A hyperplane $\mathbf{w}^\top\mathbf{x}+b=0$ separates the data if $y_i(\mathbf{w}^\top\mathbf{x}_i+b)>0$. The geometric distance of $\mathbf{x}_i$ to the plane is $y_i(\mathbf{w}^\top\mathbf{x}_i+b)/\|\mathbf{w}\|$. The scale of $(\mathbf{w},b)$ is arbitrary, so fix $\min_iy_i(\mathbf{w}^\top\mathbf{x}_i+b)=1$; the margin is then $1/\|\mathbf{w}\|$. Maximising it:
$$
\min_{\mathbf{w},b}\tfrac12\|\mathbf{w}\|^2\quad\text{s.t.}\quad y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge1\ \ \forall i.
$$

**Soft margin** (non-separable data): slack $\xi_i\ge0$,
$$
\min\tfrac12\|\mathbf{w}\|^2+C\sum_i\xi_i\quad\text{s.t.}\quad y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge1-\xi_i,\ \xi_i\ge0.
$$
Eliminating $\xi_i=\max(0,1-y_if(\mathbf{x}_i))$ gives the unconstrained **hinge-loss** form $\sum_i\max(0,1-y_if(\mathbf{x}_i))+\frac{1}{2C}\|\mathbf{w}\|^2$: regularised empirical risk minimisation with a convex surrogate of 0–1 loss.

### Deriving the dual (line by line)

1. Lagrangian with multipliers $\alpha_i\ge0$ (margin constraints) and $\mu_i\ge0$ (slack positivity):
   $\mathcal{L}=\tfrac12\|\mathbf{w}\|^2+C\sum\xi_i-\sum\alpha_i[y_i(\mathbf{w}^\top\mathbf{x}_i+b)-1+\xi_i]-\sum\mu_i\xi_i$.
2. Stationarity in $\mathbf{w}$: $\mathbf{w}=\sum_i\alpha_iy_i\mathbf{x}_i$.
3. Stationarity in $b$: $\sum_i\alpha_iy_i=0$.
4. Stationarity in $\xi_i$: $C-\alpha_i-\mu_i=0\Rightarrow0\le\alpha_i\le C$ (since $\mu_i\ge0$).
5. Substitute back. The $\xi$ terms cancel by step 4; the $b$ term vanishes by step 3; $\tfrac12\|\mathbf{w}\|^2-\sum\alpha_iy_i\mathbf{w}^\top\mathbf{x}_i=\tfrac12\|\mathbf{w}\|^2-\|\mathbf{w}\|^2=-\tfrac12\|\mathbf{w}\|^2$ by step 2.
6. Dual problem:
$$
\max_{\boldsymbol\alpha}\sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,\mathbf{x}_i^\top\mathbf{x}_j\quad\text{s.t.}\ 0\le\alpha_i\le C,\ \sum\alpha_iy_i=0.
$$

**KKT interpretation.** Complementary slackness $\alpha_i[y_if(\mathbf{x}_i)-1+\xi_i]=0$ and $\mu_i\xi_i=0$:
* $\alpha_i=0$: point strictly outside the margin — irrelevant to the solution;
* $0<\alpha_i<C$: point exactly on the margin ($\xi_i=0$) — use it to compute $b$;
* $\alpha_i=C$: inside the margin or misclassified.

Points with $\alpha_i>0$ are the **support vectors**; the solution is sparse in them. The data enter the dual **only through inner products** $\mathbf{x}_i^\top\mathbf{x}_j$ — the opening for kernels.

---

## 10.2 The kernel trick

Map inputs to features $\boldsymbol\phi(\mathbf{x})$ and replace $\mathbf{x}_i^\top\mathbf{x}_j$ by $k(\mathbf{x}_i,\mathbf{x}_j)=\boldsymbol\phi(\mathbf{x}_i)^\top\boldsymbol\phi(\mathbf{x}_j)$. Predictions become $f(\mathbf{x})=\sum_i\alpha_iy_ik(\mathbf{x}_i,\mathbf{x})+b$. We never need $\boldsymbol\phi$ explicitly.

**Example.** $k(\mathbf{x},\mathbf{z})=(\mathbf{x}^\top\mathbf{z})^2$ in 2-D: $(x_1z_1+x_2z_2)^2=x_1^2z_1^2+2x_1x_2z_1z_2+x_2^2z_2^2=\boldsymbol\phi(\mathbf{x})^\top\boldsymbol\phi(\mathbf{z})$ with $\boldsymbol\phi(\mathbf{x})=(x_1^2,\sqrt2x_1x_2,x_2^2)$. The polynomial kernel of degree $p$ in $d$ dimensions has $\binom{d+p-1}{p}$ features but costs $O(d)$ to evaluate.

**Gaussian (RBF) kernel** $k(\mathbf{x},\mathbf{z})=\exp(-\|\mathbf{x}-\mathbf{z}\|^2/2\ell^2)$ corresponds to an infinite-dimensional feature map (expand $e^{\mathbf{x}^\top\mathbf{z}/\ell^2}$ as a power series).

**Mercer / positive-definiteness.** $k$ is a valid kernel (an inner product in some feature space) iff every Gram matrix $\mathbf{K}_{ij}=k(\mathbf{x}_i,\mathbf{x}_j)$ is symmetric PSD. **Closure rules:** sums, products, positive scalings, limits of kernels are kernels; $f(\mathbf{x})k(\mathbf{x},\mathbf{z})f(\mathbf{z})$ is a kernel; $\exp(k)$ is a kernel. *Proof for products:* the Gram matrix of $k_1k_2$ is the Hadamard product $\mathbf{K}_1\circ\mathbf{K}_2$, PSD by the Schur product theorem (it is a principal submatrix of $\mathbf{K}_1\otimes\mathbf{K}_2$, whose eigenvalues are products of non-negative eigenvalues).

---

## 10.3 RKHS and the representer theorem

Every PSD kernel defines a **reproducing-kernel Hilbert space** $\mathcal{H}_k$ of functions with (i) $k(\cdot,\mathbf{x})\in\mathcal{H}_k$ and (ii) the reproducing property $f(\mathbf{x})=\langle f,k(\cdot,\mathbf{x})\rangle_{\mathcal{H}}$. The norm $\|f\|_{\mathcal{H}}$ measures smoothness (for RBF kernels, high-frequency content is heavily penalised).

### Theorem (representer). For any loss $\ell$ and strictly increasing $g$, a minimiser of $\sum_i\ell(f(\mathbf{x}_i),y_i)+g(\|f\|_{\mathcal{H}})$ has the form $f=\sum_{i=1}^n\alpha_ik(\cdot,\mathbf{x}_i)$.

*Proof.*
1. Decompose any $f\in\mathcal{H}$ as $f=f_\parallel+f_\perp$, with $f_\parallel\in S=\mathrm{span}\{k(\cdot,\mathbf{x}_i)\}$ and $f_\perp\perp S$.
2. Data fit depends only on $f_\parallel$: $f(\mathbf{x}_i)=\langle f_\parallel+f_\perp,k(\cdot,\mathbf{x}_i)\rangle=\langle f_\parallel,k(\cdot,\mathbf{x}_i)\rangle+0=f_\parallel(\mathbf{x}_i)$.
3. The regulariser can only grow with $f_\perp$: $\|f\|^2=\|f_\parallel\|^2+\|f_\perp\|^2\ge\|f_\parallel\|^2$ (Pythagoras), and $g$ is increasing.
4. So replacing $f$ by $f_\parallel$ never increases the objective, and strictly decreases it if $f_\perp\ne0$. $\square$

An infinite-dimensional problem becomes an $n$-dimensional one.

### Kernel ridge regression

Minimise $\sum_i(y_i-f(\mathbf{x}_i))^2+\lambda\|f\|_{\mathcal{H}}^2$. With $f=\sum_j\alpha_jk(\cdot,\mathbf{x}_j)$: $f(\mathbf{x}_i)=(\mathbf{K}\boldsymbol\alpha)_i$ and $\|f\|^2_{\mathcal{H}}=\boldsymbol\alpha^\top\mathbf{K}\boldsymbol\alpha$ (reproducing property). Objective $\|\mathbf{y}-\mathbf{K}\boldsymbol\alpha\|^2+\lambda\boldsymbol\alpha^\top\mathbf{K}\boldsymbol\alpha$; gradient $-2\mathbf{K}(\mathbf{y}-\mathbf{K}\boldsymbol\alpha)+2\lambda\mathbf{K}\boldsymbol\alpha=0$, satisfied by
$$
\boldsymbol\alpha=(\mathbf{K}+\lambda\mathbf{I})^{-1}\mathbf{y},\qquad f(\mathbf{x}_*)=\mathbf{k}_*^\top(\mathbf{K}+\lambda\mathbf{I})^{-1}\mathbf{y}.
$$
This is exactly the posterior mean of a Gaussian process with noise variance $\lambda$ (Chapter 15). KRR with SOAP kernels (GAP, Chapter 36) and FCHL kernels is a workhorse of quantum chemistry and materials ML.

---

## 10.4 Kernels for scientific data

| Data | Kernel idea | Notes |
|---|---|---|
| Atomic environments | SOAP: overlap of smoothed neighbour densities, rotationally averaged | Invariant to rotation, translation, permutation (Chapter 36) |
| Molecules (graphs) | Weisfeiler–Lehman subtree kernels; Tanimoto on fingerprints | Tanimoto $\frac{|A\cap B|}{|A\cup B|}$ is PSD on binary vectors |
| Sequences (DNA, proteins) | Spectrum / string kernels counting shared $k$-mers | Chapter 41 |
| Functions on periodic domains | Periodic kernel $\exp(-2\sin^2(\pi|x-x'|/p)/\ell^2)$ | Crystals, time series |
| Symmetric targets | Average a base kernel over a symmetry group: $\sum_{g,g'}k(g\mathbf{x},g'\mathbf{x}')$ | Builds invariance in |

**Design principle:** the kernel is your prior over functions. Encode known invariances and smoothness; the data then only need to teach what physics did not.

---

## 10.5 Scaling kernel methods

Exact kernel methods cost $O(n^3)$ time and $O(n^2)$ memory.

* **Nyström.** Choose $m\ll n$ landmarks; $\mathbf{K}\approx\mathbf{K}_{nm}\mathbf{K}_{mm}^{-1}\mathbf{K}_{mn}$. Cost $O(nm^2)$.
* **Random Fourier features (Rahimi–Recht).** For a shift-invariant kernel $k(\mathbf{x}-\mathbf{z})$, Bochner's theorem says $k$ is the Fourier transform of a non-negative measure $p(\boldsymbol\omega)$. Then $k(\mathbf{x},\mathbf{z})=\mathbb{E}_{\boldsymbol\omega,b}[2\cos(\boldsymbol\omega^\top\mathbf{x}+b)\cos(\boldsymbol\omega^\top\mathbf{z}+b)]$ with $b\sim U[0,2\pi]$. Sampling $D$ frequencies gives explicit features $\mathbf{z}(\mathbf{x})=\sqrt{2/D}\cos(\boldsymbol\Omega\mathbf{x}+\mathbf{b})$ and a linear model in $D$ dimensions. For the RBF kernel, $\boldsymbol\omega\sim\mathcal{N}(0,\ell^{-2}\mathbf{I})$.

*Derivation of the cosine identity.* $2\cos A\cos B=\cos(A-B)+\cos(A+B)$. With $A=\boldsymbol\omega^\top\mathbf{x}+b$, $B=\boldsymbol\omega^\top\mathbf{z}+b$: $A-B=\boldsymbol\omega^\top(\mathbf{x}-\mathbf{z})$ is free of $b$, and $\mathbb{E}_b\cos(A+B)=\mathbb{E}_b\cos(\boldsymbol\omega^\top(\mathbf{x}+\mathbf{z})+2b)=0$. So the expectation is $\mathbb{E}_{\boldsymbol\omega}\cos(\boldsymbol\omega^\top(\mathbf{x}-\mathbf{z}))=k(\mathbf{x}-\mathbf{z})$ by Bochner (the imaginary part vanishes by symmetry of $p$).

---

## 10.6 Code lab

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.svm import SVC

rng = np.random.default_rng(0)
X, y = make_moons(400, noise=0.2, random_state=0); ypm = 2 * y - 1
Xtr, ytr, Xte, yte = X[:300], ypm[:300], X[300:], ypm[300:]

def rbf(A, B, ell=0.5):
    d = (A**2).sum(1)[:, None] - 2 * A @ B.T + (B**2).sum(1)[None, :]
    return np.exp(-np.maximum(d, 0) / (2 * ell**2))

# Kernel ridge "classifier" (regress on ±1, take the sign)
lam = 1e-2
alpha = np.linalg.solve(rbf(Xtr, Xtr) + lam * np.eye(len(Xtr)), ytr)
acc_krr = (np.sign(rbf(Xte, Xtr) @ alpha) == yte).mean()

# Random Fourier features approximating the same kernel
D, ell = 500, 0.5
W = rng.normal(0, 1 / ell, size=(2, D)); b = rng.uniform(0, 2 * np.pi, D)
Z = lambda A: np.sqrt(2 / D) * np.cos(A @ W + b)
print("max kernel approx error:", np.abs(Z(Xtr[:50]) @ Z(Xtr[:50]).T - rbf(Xtr[:50], Xtr[:50])).max().round(3))
Ztr = Z(Xtr); w = np.linalg.solve(Ztr.T @ Ztr + lam * np.eye(D), Ztr.T @ ytr)
acc_rff = (np.sign(Z(Xte) @ w) == yte).mean()

svm = SVC(kernel="rbf", gamma=1 / (2 * 0.5**2), C=1.0).fit(Xtr, ytr)
print(f"KRR acc {acc_krr:.3f} | RFF acc {acc_rff:.3f} | SVM acc {svm.score(Xte, yte):.3f}"
      f" | support vectors: {svm.n_support_.sum()} of {len(Xtr)}")
```

---

## 10.7 Worked problems

**Problem 1.** Show that $k(\mathbf{x},\mathbf{z})=\|\mathbf{x}-\mathbf{z}\|^2$ is **not** a valid kernel.
*Solution.* Its Gram matrix has zero diagonal. A symmetric PSD matrix with zero diagonal must be zero (for $2\times2$: $\det=-k_{12}^2\ge0\Rightarrow k_{12}=0$). Two distinct points give $k_{12}>0$: contradiction.

**Problem 2.** Show that the SVM decision value of a non-support vector can be changed (by moving the point) without changing the classifier, as long as it stays outside the margin.
*Solution.* $\mathbf{w}=\sum\alpha_iy_i\mathbf{x}_i$ only involves $\alpha_i>0$. A point with $\alpha_i=0$ and $y_if(\mathbf{x}_i)>1$ still satisfies all KKT conditions after a small move, so the same $(\boldsymbol\alpha,b)$ remains optimal.

**Problem 3.** Relate $C$ to $\lambda$ in hinge-loss ERM.
*Solution.* $C\sum\xi_i+\tfrac12\|\mathbf{w}\|^2$; divide by $Cn$: $\frac1n\sum\xi_i+\frac{1}{2Cn}\|\mathbf{w}\|^2$, so $\lambda=1/(Cn)$. Large $C$ = weak regularisation.

---

## 10.8 Quiz

**Q1 (single).** In the soft-margin SVM dual, the constraint $0\le\alpha_i\le C$ comes from

- (A) stationarity with respect to $b$ (B) stationarity with respect to $\xi_i$ together with $\mu_i\ge0$ (C) complementary slackness (D) the kernel being PSD

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\partial\mathcal{L}/\partial\xi_i=C-\alpha_i-\mu_i=0$ and $\mu_i\ge0\Rightarrow\alpha_i\le C$; $\alpha_i\ge0$ is dual feasibility. Stationarity in $b$ gives $\sum\alpha_iy_i=0$.
</details>

**Q2 (single).** A point with $0<\alpha_i<C$ satisfies

- (A) $y_if(\mathbf{x}_i)>1$ (B) $y_if(\mathbf{x}_i)=1$ (C) $y_if(\mathbf{x}_i)<0$ (D) nothing in particular

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\alpha_i<C\Rightarrow\mu_i>0\Rightarrow\xi_i=0$ (slackness). $\alpha_i>0\Rightarrow y_if(\mathbf{x}_i)=1-\xi_i=1$. These points are exactly on the margin and fix $b$.
</details>

**Q3 (single).** Kernel ridge regression prediction is

- (A) $\mathbf{k}_*^\top\mathbf{K}^{-1}\mathbf{y}$ (B) $\mathbf{k}_*^\top(\mathbf{K}+\lambda\mathbf{I})^{-1}\mathbf{y}$ (C) $(\mathbf{K}+\lambda\mathbf{I})^{-1}\mathbf{k}_*$ (D) $\mathbf{y}^\top\mathbf{K}\mathbf{k}_*$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Derived in Section 10.3. (A) is the $\lambda\to0$ interpolant (ill-conditioned).
</details>

**Q4 (single).** Random Fourier features for the RBF kernel with length-scale $\ell$ draw frequencies from

- (A) $U[0,2\pi]$ (B) $\mathcal{N}(0,\ell^{2}\mathbf{I})$ (C) $\mathcal{N}(0,\ell^{-2}\mathbf{I})$ (D) a Laplace distribution

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The Fourier transform of $e^{-\|\mathbf{r}\|^2/2\ell^2}$ is proportional to $e^{-\ell^2\|\boldsymbol\omega\|^2/2}$, a Gaussian with variance $\ell^{-2}$. Short length-scales need high frequencies. The phases $b$ are uniform (A); a Laplace spectrum gives the Cauchy kernel.
</details>

**Q5 (single).** The representer theorem says the optimal $f$ lies in the span of

- (A) all functions in $\mathcal{H}$ (B) $\{k(\cdot,\mathbf{x}_i)\}_{i=1}^n$ (C) the eigenfunctions of $k$ (D) the support vectors only, for any loss

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Proof in Section 10.3. Sparsity in support vectors (D) is specific to the hinge loss (via KKT), not a consequence of the representer theorem.
</details>

**Q6 (multiple).** Which are valid kernels?

- (A) $k_1+k_2$ (B) $k_1k_2$ (C) $k_1-k_2$ (D) $\exp(k_1)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** (A) sum of PSD matrices is PSD. (B) Schur product theorem. (D) $\exp(k)=\sum k^m/m!$, a limit of positive combinations of products. (C) can produce negative eigenvalues (e.g. $k_1=k$, $k_2=2k$).
</details>

**Q7 (multiple).** Increasing $C$ in a soft-margin SVM typically

- (A) reduces training errors
- (B) narrows the margin
- (C) increases the risk of overfitting
- (D) increases the number of support vectors

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Larger $C$ penalises slack more (weaker regularisation, $\lambda=1/(Cn)$), so the optimiser trades margin for fewer violations. The number of support vectors usually *decreases* with larger $C$, because fewer points sit inside the margin.
</details>

**Q8 (multiple).** Which statements about exact kernel methods with $n$ training points are true?

- (A) Training cost scales as $O(n^3)$.
- (B) Memory scales as $O(n^2)$.
- (C) Prediction cost per test point is $O(n)$ kernel evaluations (or fewer for SVMs).
- (D) The number of parameters is independent of $n$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Solving with $\mathbf{K}$ is cubic and storing it quadratic; prediction sums over training points (only support vectors for SVMs). Kernel methods are non-parametric: the number of coefficients $\alpha_i$ grows with $n$, so (D) is false.
</details>

---

## 10.9 Projects

!!! example "Project 10.1 — SOAP-kernel regression of molecular energies"
    Using `dscribe` (or your own implementation) compute SOAP descriptors for a small molecular data set (e.g. QM9 subset or MD17 trajectories), fit kernel ridge regression for energies, and plot learning curves (error vs $n$ on a log–log plot). Fit the slope and compare kernels. Learning-curve exponents are a standard currency in quantum-chemistry ML papers.

!!! example "Project 10.2 — SMO from scratch"
    Implement Platt's sequential minimal optimisation for the SVM dual (update two $\alpha$s at a time analytically, maintaining $\sum\alpha_iy_i=0$). Verify against scikit-learn and analyse convergence.

!!! example "Project 10.3 — Symmetry-adapted kernels"
    For a target with a known symmetry (e.g. energy of a periodic 1-D chain invariant to translation and reflection), compare a base RBF kernel, data augmentation, and a group-averaged kernel. Measure sample efficiency gains.

---

## 10.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Kernels vs deep networks**: when do neural networks beat kernels (feature learning), and when are kernels enough? | Compare learning-curve exponents of NTK, kernels and trained networks on scientific targets (Chapter 28) | NeurIPS, JMLR, PRX |
| **Scalable, exact-quality Gaussian/kernel models** (millions of points) | Preconditioned conjugate gradients, structured kernel interpolation, GPU kernels; physics-informed sparsity | ICML, J. Chem. Theory Comput. |
| **Kernels on new scientific objects** (Hamiltonians, band structures, spectra, defects) | Construct PSD similarity measures invariant to gauge/basis choices; prove PSD-ness; test on property prediction | PRB, npj Comput. Mater. |

---

## 10.11 Summary

* SVM = max-margin = hinge-loss ERM; its dual depends on data only via inner products.
* Kernels are PSD similarity functions; they implicitly define (possibly infinite) feature spaces and RKHS smoothness priors.
* Representer theorem: solutions are combinations of kernel functions at the data; KRR = GP mean.
* Scale with Nyström or random features; design kernels to encode physics.
