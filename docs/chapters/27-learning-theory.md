# Chapter 27 — Statistical learning theory

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. State the PAC framework and prove generalisation bounds for finite hypothesis classes (realisable and agnostic).
    2. Define VC dimension, compute it for simple classes, and state the fundamental theorem of statistical learning and Sauer's lemma (with proof).
    3. Define Rademacher complexity, prove the symmetrisation bound, and bound it for norm-constrained linear predictors.
    4. Derive a PAC-Bayes bound and explain why it can be non-vacuous for neural networks.
    5. Explain algorithmic stability and the no-free-lunch theorem, and know what bounds can and cannot tell a practitioner.

**Prerequisites:** Chapters 4, 7, 10.

---

## 27.1 Setting

Data $(\mathbf{x}_i,y_i)\overset{\text{iid}}{\sim}\mathcal{D}$, hypothesis class $\mathcal{H}$, loss $\ell\in[0,1]$. **True risk** $R(h)=\mathbb{E}_\mathcal{D}[\ell(h(\mathbf{x}),y)]$, **empirical risk** $\hat R(h)=\frac1n\sum_i\ell(h(\mathbf{x}_i),y_i)$. Learning theory bounds the **generalisation gap** $R(\hat h)-\hat R(\hat h)$ for the learned $\hat h$ (which depends on the data, so we need bounds uniform over $\mathcal{H}$).

**PAC learnability.** $\mathcal{H}$ is (agnostic) PAC-learnable if there is an algorithm and a sample size $n(\varepsilon,\delta)$, polynomial in $1/\varepsilon,1/\delta$, such that with probability $\ge1-\delta$, $R(\hat h)\le\min_{h\in\mathcal{H}}R(h)+\varepsilon$.

---

## 27.2 Finite classes

**Realisable case** (some $h^\ast\in\mathcal{H}$ has $R=0$; ERM returns a consistent $\hat h$). Fix a "bad" $h$ with $R(h)>\varepsilon$.
1. Probability that $h$ is consistent with all $n$ examples: $(1-R(h))^n<(1-\varepsilon)^n\le e^{-\varepsilon n}$ (using $1-u\le e^{-u}$).
2. Union bound over at most $|\mathcal{H}|$ bad hypotheses: $P(\exists\text{ bad consistent }h)\le|\mathcal{H}|e^{-\varepsilon n}$.
3. Set this to $\delta$: with probability $\ge1-\delta$, every consistent $h$ has $R(h)\le\frac{\log|\mathcal{H}|+\log(1/\delta)}{n}$.

**Agnostic case.** For a fixed $h$, $\hat R(h)$ is a mean of $n$ independent $[0,1]$ variables, so Hoeffding gives $P(|R(h)-\hat R(h)|>\varepsilon)\le2e^{-2n\varepsilon^2}$. Union bound:
$$
\text{w.p. }\ge1-\delta:\quad\forall h\in\mathcal{H},\ \ |R(h)-\hat R(h)|\le\sqrt{\frac{\log(2|\mathcal{H}|/\delta)}{2n}}.
$$
**Consequence for ERM.** Let $h^\star=\arg\min R$. Then $R(\hat h)\le\hat R(\hat h)+\varepsilon\le\hat R(h^\star)+\varepsilon\le R(h^\star)+2\varepsilon$. Note the rates: $1/n$ (realisable) vs $1/\sqrt n$ (agnostic). $\log|\mathcal{H}|$ is a "description length": a class of programs of $b$ bits has $\log|\mathcal{H}|\le b\log2$ — an Occam's razor bound.

---

## 27.3 VC dimension

For infinite classes, count **behaviours** on $n$ points. The growth function $\Pi_\mathcal{H}(n)=\max_{\mathbf{x}_{1:n}}|\{(h(\mathbf{x}_1),\dots,h(\mathbf{x}_n)):h\in\mathcal{H}\}|\le2^n$. $\mathcal{H}$ **shatters** a set if it realises all $2^n$ labellings. The **VC dimension** $d_{VC}$ is the size of the largest shattered set.

**Examples.**
* Thresholds on $\mathbb{R}$ ($h_a(x)=\mathbb{1}[x\ge a]$): $d_{VC}=1$ (two points $x_1<x_2$ cannot get labels $(1,0)$).
* Intervals: $d_{VC}=2$ (three points cannot get $(1,0,1)$).
* Linear classifiers (with bias) in $\mathbb{R}^d$: $d_{VC}=d+1$. *Lower bound:* the origin and the $d$ unit vectors can be shattered (choose weights $w_j=\pm$ and bias to match any labelling). *Upper bound:* by Radon's theorem any $d+2$ points split into two sets whose convex hulls intersect, and no hyperplane can separate them.
* Parameter count is not VC dimension: $\{\mathrm{sign}(\sin(\omega x))\}$ has one parameter and infinite VC dimension.

**Sauer–Shelah lemma.** If $d_{VC}=d$, then $\Pi_\mathcal{H}(n)\le\sum_{i=0}^d\binom ni\le\left(\frac{en}{d}\right)^d$ for $n\ge d$.
*Proof (induction on $n$).* For $n=0$ trivial. Let $H$ be the set of labellings on points $x_1..x_n$; let $H'$ be its restriction to $x_1..x_{n-1}$, and $H''$ the set of labellings $\mathbf{s}$ on $x_1..x_{n-1}$ such that both $(\mathbf{s},0)$ and $(\mathbf{s},1)$ are in $H$. Then $|H|=|H'|+|H''|$ (each $\mathbf{s}\in H'$ extends in one or two ways). $H'$ has VC dimension $\le d$, so $|H'|\le\sum_{i\le d}\binom{n-1}{i}$. $H''$ has VC dimension $\le d-1$ (if $H''$ shattered a set $T$, $H$ would shatter $T\cup\{x_n\}$), so $|H''|\le\sum_{i\le d-1}\binom{n-1}{i}$. Pascal's rule $\binom{n-1}{i}+\binom{n-1}{i-1}=\binom ni$ gives the result. The final inequality, for $n\ge d$: (i) since $n/d\ge1$, each term may be multiplied by $(n/d)^{d-i}\ge1$, so $\sum_{i\le d}\binom ni\le\sum_{i\le d}\binom ni(n/d)^{d-i}=(n/d)^d\sum_{i\le d}\binom ni(d/n)^i$; (ii) adding the terms $i>d$ only increases the sum, and the binomial theorem gives $\sum_{i\le n}\binom ni(d/n)^i=(1+d/n)^n$; (iii) $(1+d/n)^n\le e^d$ because $1+u\le e^u$. Hence $\Pi_\mathcal{H}(n)\le(en/d)^d$. ∎
So growth is polynomial, not exponential, beyond $d$.

**Fundamental theorem.** For binary classification with 0–1 loss, the following are equivalent: $\mathcal{H}$ has finite VC dimension; uniform convergence holds; $\mathcal{H}$ is agnostic PAC-learnable (by ERM). Quantitatively, w.p. $\ge1-\delta$, $\sup_h|R-\hat R|\le C\sqrt{\frac{d_{VC}+\log(1/\delta)}{n}}$, and $\Omega(\frac{d+\log(1/\delta)}{\varepsilon^2})$ samples are necessary.

---

## 27.4 Rademacher complexity

For a class $\mathcal{F}$ of functions $z\mapsto f(z)\in[0,1]$ (think $f=\ell\circ h$), the empirical Rademacher complexity is
$$
\hat{\mathfrak{R}}_S(\mathcal{F})=\mathbb{E}_{\boldsymbol\sigma}\left[\sup_{f\in\mathcal{F}}\frac1n\sum_{i=1}^n\sigma_if(z_i)\right],\quad\sigma_i\in\{\pm1\}\text{ uniform}.
$$
It measures how well the class can correlate with random noise on the actual sample.

**Theorem.** W.p. $\ge1-\delta$, for all $f\in\mathcal{F}$: $\mathbb{E}f\le\frac1n\sum_if(z_i)+2\mathfrak{R}_n(\mathcal{F})+\sqrt{\frac{\log(1/\delta)}{2n}}$.
*Proof.*
1. Let $\Phi(S)=\sup_f(\mathbb{E}f-\hat{\mathbb{E}}_Sf)$. Changing one sample changes $\Phi$ by at most $1/n$, so **McDiarmid's inequality** gives $\Phi(S)\le\mathbb{E}\Phi+\sqrt{\log(1/\delta)/(2n)}$ w.p. $\ge1-\delta$.
2. **Symmetrisation.** Introduce a ghost sample $S'$: $\mathbb{E}f=\mathbb{E}_{S'}\hat{\mathbb{E}}_{S'}f$. Then $\mathbb{E}\Phi=\mathbb{E}_S\sup_f\mathbb{E}_{S'}[\hat{\mathbb{E}}_{S'}f-\hat{\mathbb{E}}_Sf]\le\mathbb{E}_{S,S'}\sup_f\frac1n\sum_i(f(z_i')-f(z_i))$ (sup of expectation ≤ expectation of sup).
3. Swapping $z_i\leftrightarrow z_i'$ does not change the joint distribution, so multiplying each difference by an independent sign $\sigma_i$ leaves the expectation unchanged: $=\mathbb{E}\sup_f\frac1n\sum_i\sigma_i(f(z'_i)-f(z_i))\le2\mathfrak{R}_n(\mathcal{F})$ (split the sup over the two sums). ∎

**Linear predictors with bounded norm.** $\mathcal{F}=\{\mathbf{x}\mapsto\mathbf{w}^\top\mathbf{x}:\|\mathbf{w}\|\le B\}$, $\|\mathbf{x}_i\|\le R$:
1. $\sup_{\|\mathbf{w}\|\le B}\frac1n\sum\sigma_i\mathbf{w}^\top\mathbf{x}_i=\frac Bn\left\|\sum_i\sigma_i\mathbf{x}_i\right\|$ (Cauchy–Schwarz, attained at $\mathbf{w}\parallel\sum\sigma_i\mathbf{x}_i$).
2. Jensen: $\mathbb{E}\|\sum\sigma_i\mathbf{x}_i\|\le\sqrt{\mathbb{E}\|\sum\sigma_i\mathbf{x}_i\|^2}=\sqrt{\sum_i\|\mathbf{x}_i\|^2}$ (cross terms vanish since $\mathbb{E}\sigma_i\sigma_j=0$).
3. So $\hat{\mathfrak{R}}_S\le\frac{B\sqrt{\sum\|\mathbf{x}_i\|^2}}{n}\le\frac{BR}{\sqrt n}$ — **independent of the dimension**. This is why margin-based bounds work for SVMs and kernel methods in infinite-dimensional feature spaces. With a $\rho$-Lipschitz loss, Talagrand's contraction lemma gives $\mathfrak{R}(\ell\circ\mathcal{F})\le\rho\,\mathfrak{R}(\mathcal{F})$.

---

## 27.5 PAC-Bayes

Fix a prior $P$ over hypotheses (chosen before seeing data). For any posterior $Q$ (data-dependent), with probability $\ge1-\delta$:
$$
\mathbb{E}_{h\sim Q}R(h)\le\mathbb{E}_{h\sim Q}\hat R(h)+\sqrt{\frac{D_{\mathrm{KL}}(Q\|P)+\log\frac{2\sqrt n}{\delta}}{2n}}.
$$
*Proof sketch.* (1) Donsker–Varadhan: for any measurable $\phi$, $\mathbb{E}_Q[\phi]\le D_{\mathrm{KL}}(Q\|P)+\log\mathbb{E}_P[e^\phi]$ (it is the dual form of KL, proved like Step 1 of the InfoNCE proof in Chapter 24). (2) Take $\phi(h)=2n(R(h)-\hat R(h))^2$. (3) For each fixed $h$, $\mathbb{E}_S[e^{2n(R-\hat R)^2}]\le2\sqrt n$ (a Hoeffding-type moment bound, Maurer 2004). Because $P$ does not depend on $S$, swap expectations and apply Markov: w.p. $\ge1-\delta$, $\mathbb{E}_P[e^\phi]\le2\sqrt n/\delta$. (4) Combine and apply Jensen to $\mathbb{E}_Q(R-\hat R)^2\ge(\mathbb{E}_QR-\mathbb{E}_Q\hat R)^2$. ∎

**Why it matters for deep learning.** Take $Q=\mathcal{N}(\mathbf{w}_{\text{trained}},\sigma^2\mathbf{I})$ and $P=\mathcal{N}(\mathbf{w}_0,\sigma_0^2\mathbf{I})$ (centred at initialisation). The KL is small if the trained weights are close to initialisation and if the loss is **flat** (large $\sigma$ possible without raising $\hat R$). Optimising this bound yields non-vacuous guarantees (e.g. test error < 20% certified on MNIST for networks with millions of parameters; Dziugaite & Roy 2017) — formalising the intuition that flat minima and compressibility generalise.

---

## 27.6 Stability and no free lunch

**Uniform stability.** An algorithm is $\beta$-stable if replacing one training example changes the loss at any point by at most $\beta$. Then $\mathbb{E}[R(\hat h)-\hat R(\hat h)]\le\beta$, and high-probability versions hold. Ridge regression / regularised ERM with $\lambda$-strongly convex objective and $L$-Lipschitz loss is stable with $\beta\le\frac{2L^2}{\lambda n}$. SGD run for few epochs on smooth losses is stable (Hardt et al.): **training fast generalises**.

**No free lunch.** Averaged uniformly over all target functions on a finite domain, every learner has the same expected off-training-set error. Consequence: generalisation requires assumptions (inductive bias) matched to the problem — smoothness, symmetry, sparsity, compositional structure. In physics and chemistry, these assumptions are known laws (Chapters 21, 34).

**What bounds tell you.** Classical uniform bounds based on parameter counts are vacuous for modern networks (which can fit random labels, Zhang et al. 2017 — so their Rademacher complexity over the full class is near maximal). Useful theory must depend on the algorithm and data: margins, norms, compression, PAC-Bayes, stability, implicit bias (Chapter 28).

---

## 27.7 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

# 1) Finite class: thresholds on a grid; compare the worst-case gap with the Hoeffding+union bound
H = np.linspace(0, 1, 101)             # |H| = 101 threshold classifiers
def true_risk(a):                      # x ~ U(0,1), y = 1[x >= 0.3] with 10% label noise
    return 0.1 + 0.8 * abs(a - 0.3)
n, delta, trials = 200, 0.05, 2000
gaps = []
for _ in range(trials):
    x = rng.random(n); y = (x >= 0.3).astype(int); flip = rng.random(n) < 0.1; y[flip] = 1 - y[flip]
    emp = np.array([np.mean((x >= a).astype(int) != y) for a in H])
    gaps.append(np.max(np.abs(emp - true_risk(H))))
bound = np.sqrt(np.log(2 * len(H) / delta) / (2 * n))
print(f"95th percentile of sup|R - R_hat|: {np.quantile(gaps, 0.95):.3f}   bound: {bound:.3f}")

# 2) Shattering: intervals shatter 2 points but not 3
def interval_labelings(xs):
    pts = np.sort(xs); cuts = np.concatenate([[pts[0] - 1], (pts[:-1] + pts[1:]) / 2, [pts[-1] + 1]])
    labs = {tuple(np.zeros(len(xs), int))}
    for i in range(len(cuts)):
        for j in range(i + 1, len(cuts)):
            labs.add(tuple(((xs > cuts[i]) & (xs < cuts[j])).astype(int)))
    return labs
print("intervals: labelings of 2 points:", len(interval_labelings(np.array([0.2, 0.7]))), "of 4;",
      "of 3 points:", len(interval_labelings(np.array([0.1, 0.5, 0.9]))), "of 8")

# 3) Sauer bound vs 2^n for d=3
from math import comb, e
for nn in [3, 5, 10, 20, 40]:
    print(f"n={nn:2d}: sum_i<=3 C(n,i) = {sum(comb(nn, i) for i in range(4)):6d}  (en/d)^d = {(e * nn / 3) ** 3:9.0f}  2^n = {2 ** nn}")

# 4) Rademacher complexity of norm-bounded linear predictors: estimate vs B*R/sqrt(n), several dims
B = 1.0
for d in [5, 50, 500]:
    for nn in [100, 400]:
        X = rng.normal(size=(nn, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)   # R = 1
        sig = rng.choice([-1, 1], size=(2000, nn))
        est = np.mean(B * np.linalg.norm(sig @ X, axis=1) / nn)
        print(f"d={d:3d}, n={nn}: Rademacher ~ {est:.4f}   B R / sqrt(n) = {B / np.sqrt(nn):.4f}")
# The estimate equals the bound up to Monte-Carlo noise (about 0.001 here) for every d:
# the bound is tight when the x_i are nearly orthogonal (large d) and never depends on d.
```

---

## 27.8 Worked problems

**Problem 1.** How many samples guarantee, with probability 0.99, that every one of $10^6$ hypotheses has $|R-\hat R|\le0.02$?
*Solution.* $n\ge\frac{\log(2\cdot10^6/0.01)}{2\cdot0.02^2}=\frac{\log(2\times10^8)}{0.0008}\approx\frac{19.1}{0.0008}\approx23{,}900$.

**Problem 2.** Compute the VC dimension of axis-aligned rectangles in $\mathbb{R}^2$.
*Solution.* 4. Four points in a diamond can be shattered (any subset is cut out by a rectangle). For any 5 points, take the leftmost, rightmost, top and bottom ones (at most 4 points); a rectangle containing them contains the fifth point too, so the labelling "those four positive, fifth negative" is impossible.

**Problem 3.** Why does PAC-Bayes reward flat minima?
*Solution.* A posterior $\mathcal{N}(\mathbf{w},\sigma^2\mathbf{I})$ with larger $\sigma$ lowers $D_{\mathrm{KL}}(Q\|P)$ (closer to a broad prior), but raises $\mathbb{E}_Q\hat R$ unless the loss stays low in a $\sigma$-neighbourhood. Only flat minima allow large $\sigma$ at small empirical risk, giving a tighter bound.

---

## 27.9 Quiz

**Q1 (single).** In the agnostic finite-class bound, the gap scales with $n$ as

- (A) $1/n$ (B) $1/\sqrt n$ (C) $\log n/n^2$ (D) independent of $n$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** From Hoeffding: $\sqrt{\log(2|\mathcal{H}|/\delta)/(2n)}$. The $1/n$ rate is for the realisable case.
</details>

**Q2 (single).** The VC dimension of linear classifiers with bias in $\mathbb{R}^d$ is

- (A) $d$ (B) $d+1$ (C) $2d$ (D) infinite

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Shown via a shattered set of $d+1$ points and Radon's theorem for $d+2$.
</details>

**Q3 (single).** The Rademacher complexity bound $BR/\sqrt n$ for linear predictors

- (A) grows with the input dimension (B) is independent of the input dimension (C) requires $n>d$ (D) holds only for $d=1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Derived via Cauchy–Schwarz and Jensen with no dimension term; the lab shows the same estimate for $d=5,50,500$.
</details>

**Q4 (single).** Sauer's lemma shows that beyond the VC dimension the growth function is

- (A) exponential (B) polynomial in $n$ (C) constant (D) logarithmic

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\Pi(n)\le(en/d)^d$.
</details>

**Q5 (single).** In PAC-Bayes the prior $P$ must

- (A) equal the posterior (B) be chosen independently of the training sample (C) be Gaussian (D) have zero mean

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The proof swaps expectations over $P$ and $S$; a data-dependent prior breaks this (unless handled by data splitting or differential privacy).
</details>

**Q6 (multiple).** True statements about VC dimension

- (A) A one-parameter class can have infinite VC dimension. (B) Finite VC dimension is equivalent to PAC-learnability for binary classification. (C) It always equals the number of parameters. (D) It is a property of the class, not of the data distribution.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** $\mathrm{sign}(\sin\omega x)$ shows (A) and refutes (C).
</details>

**Q7 (multiple).** Why are parameter-count-based bounds vacuous for deep networks?

- (A) networks can fit random labels, so the class complexity is huge (B) bounds ignore the implicit bias of the training algorithm (C) deep networks do not generalise in practice (D) the bounds scale with the number of parameters, which exceeds $n$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Deep networks do generalise in practice (C false) — that is the puzzle.
</details>

**Q8 (multiple).** Uniform stability

- (A) bounds the expected generalisation gap by $\beta$ (B) holds for strongly convex regularised ERM with $\beta=O(1/(\lambda n))$ (C) implies that SGD with few passes generalises on smooth problems (D) requires a finite hypothesis class

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Stability is an algorithmic property and needs no finiteness of the class.
</details>

---

## 27.10 Projects

!!! example "Project 27.1 — Non-vacuous PAC-Bayes bounds for a small network"
    Train an MLP on MNIST (or a physics dataset) and optimise a PAC-Bayes bound over a Gaussian posterior around the trained weights, with the prior centred at initialisation. Report the certified test-error bound, compare with the actual test error, and study how the bound changes with width, training time and label noise (including random labels).

!!! example "Project 27.2 — Sample complexity of symmetric models"
    For a regression task with known symmetry (e.g. rotation-invariant potentials), estimate the learning curve exponent (error $\propto n^{-a}$) for models with and without built-in symmetry. Relate the gain to the effective reduction of the input space (quotient by the group) and compare with theoretical predictions for invariant kernels.

---

## 27.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Explaining generalisation of overparameterised networks** | Data-dependent and algorithm-dependent bounds: PAC-Bayes, compression, stability, information-theoretic bounds | COLT, NeurIPS, JMLR |
| **Learning curves and scaling exponents** | Kernel/spectral theory of learning curves, data manifold dimension | PRX, NeurIPS, JMLR |
| **Theory for symmetric/equivariant models** | Sample-complexity gains from invariance, generalisation on quotient spaces | ICML, COLT |
| **Bounds under distribution shift** | Domain adaptation theory, discrepancy measures, conformal guarantees (Chapter 30) | ALT, AISTATS |

---

## 27.12 Summary

* Finite classes: $\sqrt{\log|\mathcal{H}|/n}$ gaps (agnostic), $\log|\mathcal{H}|/n$ (realisable).
* VC dimension and Sauer's lemma characterise binary-classification learnability.
* Rademacher complexity gives data-dependent, dimension-free bounds for norm-constrained classes.
* PAC-Bayes and stability explain generalisation through flatness, compression and algorithm behaviour; no free lunch makes inductive bias essential.
