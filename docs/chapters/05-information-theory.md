# Chapter 5 — Information theory for machine learning

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Define and compute entropy, cross-entropy, KL divergence and mutual information.
    2. Prove Gibbs' inequality and the data-processing inequality.
    3. Explain why minimising cross-entropy equals maximum likelihood and KL minimisation.
    4. Derive maximum-entropy distributions (Gaussian, exponential family) with Lagrange multipliers.
    5. Recognise forward vs reverse KL behaviour and its role in variational inference and distillation.

**Prerequisites:** Chapters 3–4.

---

## 5.1 Entropy

The **surprise** of an outcome with probability $p$ is $-\log p$: rare events are more informative. **Entropy** is the expected surprise,
$$
H(X)=-\sum_xp(x)\log p(x).
$$
With $\log_2$ the unit is bits; with $\ln$, nats. Properties:

* $H\ge0$, with equality iff $X$ is deterministic (every term $-p\log p\ge0$ on $[0,1]$, zero only at $p\in\{0,1\}$).
* $H\le\log K$ for $K$ outcomes, with equality for the uniform distribution (proved via KL below, or by the Lagrange computation in Chapter 3).

**Coding interpretation (Shannon's source coding theorem).** The minimum average length of a uniquely decodable binary code for $X$ is between $H(X)$ and $H(X)+1$ bits. Optimal code lengths are $\ell(x)\approx-\log_2p(x)$: Huffman and arithmetic coding. Compression and prediction are the same problem; a language model that assigns probability $p$ to the next token can compress it to $-\log_2p$ bits.

**Differential entropy** for densities, $h(X)=-\int p\log p$, can be negative. For $\mathcal{N}(\mu,\sigma^2)$:
$h=\mathbb{E}\left[\tfrac12\log(2\pi\sigma^2)+\frac{(x-\mu)^2}{2\sigma^2}\right]=\tfrac12\log(2\pi\sigma^2)+\tfrac12=\tfrac12\log(2\pi e\sigma^2)$.
In $d$ dimensions, $h=\tfrac12\log\det(2\pi e\boldsymbol\Sigma)$.

---

## 5.2 Cross-entropy and KL divergence

$$
H(p,q)=-\sum_xp(x)\log q(x),\qquad D_{\mathrm{KL}}(p\|q)=\sum_xp(x)\log\frac{p(x)}{q(x)}=H(p,q)-H(p).
$$
$H(p,q)$ is the average code length when data come from $p$ but the code is optimised for $q$; KL is the *extra* cost.

### Theorem (Gibbs' inequality). $D_{\mathrm{KL}}(p\|q)\ge0$, with equality iff $p=q$.

*Proof.*
1. $-\log$ is strictly convex, so Jensen's inequality applies: $\mathbb{E}[-\log Z]\ge-\log\mathbb{E}[Z]$.
2. Take $Z=q(X)/p(X)$ with $X\sim p$: $D_{\mathrm{KL}}=\mathbb{E}_p[-\log\frac{q}{p}]\ge-\log\mathbb{E}_p[\frac qp]=-\log\sum_xp(x)\frac{q(x)}{p(x)}=-\log\sum_{x:p(x)>0}q(x)\ge-\log1=0$.
3. Equality in Jensen for a strictly convex function requires $Z$ constant, so $q=cp$; normalisation forces $c=1$. $\square$

**Corollary.** $H(X)\le\log K$: take $q$ uniform, $0\le D(p\|u)=\sum p\log p+\log K=\log K-H(p)$.

**KL is not a distance:** it is asymmetric and fails the triangle inequality. Example: $p=(0.5,0.5)$, $q=(0.9,0.1)$: $D(p\|q)=0.5\ln\frac{0.5}{0.9}+0.5\ln\frac{0.5}{0.1}=0.511$ nats, while $D(q\|p)=0.9\ln1.8+0.1\ln0.2=0.368$ nats.

### Cross-entropy loss = maximum likelihood

Let $\hat p$ be the empirical distribution of training labels. For a model $q_\theta(y\mid x)$:
$$
\frac1n\sum_i-\log q_\theta(y_i\mid x_i)=H(\hat p,q_\theta)=D_{\mathrm{KL}}(\hat p\|q_\theta)+H(\hat p).
$$
$H(\hat p)$ does not depend on $\theta$, so **minimising cross-entropy = minimising KL to the data = maximising likelihood**. The irreducible part $H(\hat p)$ is why the cross-entropy loss of a perfect language model is not zero.

### KL between Gaussians (used in every VAE)

For $p=\mathcal{N}(\mu_1,\sigma_1^2)$, $q=\mathcal{N}(\mu_2,\sigma_2^2)$:
1. $\log\frac pq=\log\frac{\sigma_2}{\sigma_1}-\frac{(x-\mu_1)^2}{2\sigma_1^2}+\frac{(x-\mu_2)^2}{2\sigma_2^2}$.
2. Under $p$: $\mathbb{E}(x-\mu_1)^2=\sigma_1^2$ and $\mathbb{E}(x-\mu_2)^2=\sigma_1^2+(\mu_1-\mu_2)^2$.
3. So $D=\log\frac{\sigma_2}{\sigma_1}+\frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}-\frac12$.

With $q=\mathcal{N}(0,1)$: $D=\tfrac12(\mu^2+\sigma^2-1-\log\sigma^2)$, the VAE regulariser (Chapter 22).

---

## 5.3 Forward vs reverse KL

Fitting $q_\theta$ to a target $p$:

* **Forward KL** $D(p\|q)=\mathbb{E}_p[\log p-\log q]$ is infinite wherever $p>0$ and $q=0$. It is **mass-covering**: $q$ spreads to cover all modes of $p$ (may put mass between them). Maximum likelihood minimises forward KL.
* **Reverse KL** $D(q\|p)=\mathbb{E}_q[\log q-\log p]$ is infinite where $q>0$ and $p=0$. It is **mode-seeking**: $q$ locks onto one mode. Variational inference (Chapter 14) minimises reverse KL because it only needs samples from $q$ and the unnormalised $p$.

Knowledge distillation (matching a student to a teacher's softened outputs), RLHF's KL penalty (Chapter 26) and diffusion training all make a choice here, and the choice changes behaviour.

---

## 5.4 Mutual information

$$
I(X;Y)=D_{\mathrm{KL}}(p(x,y)\|p(x)p(y))=H(X)-H(X\mid Y)=H(X)+H(Y)-H(X,Y).
$$
*Derivation of the second form:* $I=\sum p(x,y)\log\frac{p(x,y)}{p(x)p(y)}=\sum p(x,y)\log\frac{p(x\mid y)}{p(x)}=-\sum p(x)\log p(x)+\sum p(x,y)\log p(x\mid y)=H(X)-H(X\mid Y)$.

So $I\ge0$ (Gibbs) and $I=0$ iff independent. MI is the reduction in uncertainty about $X$ from observing $Y$. It underlies feature selection, the InfoNCE contrastive loss (Chapter 24), the information bottleneck, and active learning ("query where the label is most informative about the parameters").

**Chain rule:** $I(X;Y,Z)=I(X;Y)+I(X;Z\mid Y)$.

### Theorem (data-processing inequality). If $X\to Y\to Z$ is a Markov chain (Z depends on X only through Y), then $I(X;Z)\le I(X;Y)$.

*Proof.* Expand $I(X;Y,Z)$ by the chain rule in two orders:
$I(X;Y,Z)=I(X;Z)+I(X;Y\mid Z)=I(X;Y)+I(X;Z\mid Y)$.
The Markov property gives $I(X;Z\mid Y)=0$. Hence $I(X;Z)=I(X;Y)-I(X;Y\mid Z)\le I(X;Y)$ since conditional MI is non-negative. $\square$

**Meaning for ML:** no processing of the data — no network layer, however clever — can create information about the label that was not in the input. Deep networks can only discard or reorganise information.

---

## 5.5 Maximum entropy and the exponential family

**Problem.** Among densities on $\mathbb{R}$ with fixed mean $\mu$ and variance $\sigma^2$, which has the largest entropy?

1. Lagrangian: $\mathcal{L}[p]=-\int p\log p+\lambda_0(\int p-1)+\lambda_1(\int xp-\mu)+\lambda_2(\int(x-\mu)^2p-\sigma^2)$.
2. Pointwise derivative in $p(x)$: $-\log p(x)-1+\lambda_0+\lambda_1x+\lambda_2(x-\mu)^2=0$.
3. So $p(x)=\exp(\lambda_0-1+\lambda_1x+\lambda_2(x-\mu)^2)$, the exponential of a quadratic: a Gaussian (with $\lambda_2<0$ for normalisability).
4. Matching the constraints gives $\mathcal{N}(\mu,\sigma^2)$.

**General result.** Maximising entropy subject to $\mathbb{E}[T_k(x)]=t_k$ gives $p(x)\propto\exp(\sum_k\eta_kT_k(x))$: the **exponential family**. This is why Gaussians, softmax/Boltzmann distributions and logistic models are everywhere: they are the least committal distributions consistent with measured moments. Physicists recognise the Boltzmann distribution $p\propto e^{-\beta E}$ as the max-entropy distribution with fixed mean energy (Chapter 37).

---

## 5.6 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

def H(p):               # entropy in bits, ignoring zeros
    p = np.asarray(p, float); p = p[p > 0]
    return -(p * np.log2(p)).sum()

def KL(p, q):           # nats
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    return (p[m] * np.log(p[m] / q[m])).sum()

print(H([0.5, 0.5]), H([0.9, 0.1]), H(np.ones(8) / 8))        # 1, 0.469, 3 bits
p, q = [0.5, 0.5], [0.9, 0.1]
print("D(p||q) =", round(KL(p, q), 3), " D(q||p) =", round(KL(q, p), 3))

# Mutual information from a joint table
P = np.array([[0.3, 0.1], [0.1, 0.5]])
px, py = P.sum(1), P.sum(0)
I = (P * np.log2(P / np.outer(px, py))).sum()
print("I(X;Y) =", round(I, 4), "bits;  check H(X)+H(Y)-H(X,Y) =",
      round(H(px) + H(py) - H(P.ravel()), 4))

# Monte Carlo KL between Gaussians vs closed form
mu1, s1, mu2, s2 = 0.0, 1.0, 1.0, 2.0
x = rng.normal(mu1, s1, 1_000_000)
logp = -0.5 * ((x - mu1) / s1)**2 - np.log(s1)
logq = -0.5 * ((x - mu2) / s2)**2 - np.log(s2)
closed = np.log(s2 / s1) + (s1**2 + (mu1 - mu2)**2) / (2 * s2**2) - 0.5
print("MC KL", round((logp - logq).mean(), 4), " closed form", round(closed, 4))
```

---

## 5.7 Worked problems

**Problem 1.** A classifier outputs $q=(0.7,0.2,0.1)$ and the true label is class 2. What is the cross-entropy loss in nats? What if the label were class 1?
*Solution.* $-\ln0.2=1.609$; $-\ln0.7=0.357$. The loss only looks at the probability of the true class: with one-hot $p$, $H(p,q)=-\log q_y$.

**Problem 2.** Show that label smoothing with parameter $\epsilon$ over $K$ classes adds a term proportional to $D(u\|q)$.
*Solution.* Target $p=(1-\epsilon)e_y+\epsilon u$ with uniform $u$. $H(p,q)=(1-\epsilon)(-\log q_y)+\epsilon H(u,q)=(1-\epsilon)(-\log q_y)+\epsilon[D(u\|q)+\log K]$. So label smoothing penalises outputs far from uniform: it discourages overconfidence.

**Problem 3.** For a binary symmetric channel that flips a fair bit with probability $f$, compute $I(X;Y)$.
*Solution.* $Y$ is uniform, so $H(Y)=1$. $H(Y\mid X)=H_2(f)=-f\log_2f-(1-f)\log_2(1-f)$. $I=1-H_2(f)$. At $f=0.11$, $H_2\approx0.5$, so half a bit gets through per use: Shannon's channel capacity.

---

## 5.8 Quiz

**Q1 (single).** The entropy of a fair 8-sided die in bits is

- (A) 2 (B) 3 (C) 8 (D) $\ln 8$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $H=-\sum_{k=1}^8\frac18\log_2\frac18=\log_28=3$. (D) is the value in nats ($\approx2.08$); the question asks for bits.
</details>

**Q2 (single).** Minimising the average cross-entropy $-\frac1n\sum\log q_\theta(y_i\mid x_i)$ over $\theta$ is equivalent to

- (A) minimising $D(q_\theta\|\hat p)$ (B) maximising the likelihood (C) maximising $H(q_\theta)$ (D) minimising $H(\hat p)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The average negative log-likelihood *is* the cross-entropy, and $H(\hat p,q_\theta)=D(\hat p\|q_\theta)+H(\hat p)$, so it is forward KL (not reverse, (A)). $H(\hat p)$ is a constant of the data (D).
</details>

**Q3 (single).** You fit a single Gaussian $q$ to a bimodal $p$ by minimising $D(q\|p)$. Typically $q$

- (A) covers both modes with a wide variance (B) concentrates on one mode (C) equals $p$ (D) becomes uniform

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Reverse KL $\mathbb{E}_q[\log q-\log p]$ heavily penalises $q$ placing mass where $p\approx0$ (the valley between modes), so the optimum hugs one mode: mode-seeking. Forward KL would give (A).
</details>

**Q4 (single).** $D_{\mathrm{KL}}(\mathcal{N}(\mu,\sigma^2)\|\mathcal{N}(0,1))$ equals

- (A) $\tfrac12(\mu^2+\sigma^2-1-\log\sigma^2)$ (B) $\tfrac12(\mu^2+\sigma^2)$ (C) $\mu^2-\log\sigma$ (D) $\tfrac12\log\sigma^2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** From the general formula with $\mu_1=\mu,\sigma_1=\sigma,\mu_2=0,\sigma_2=1$: $\log\frac1\sigma+\frac{\sigma^2+\mu^2}{2}-\frac12=\frac12(\mu^2+\sigma^2-1-\log\sigma^2)$. Check: it is zero at $\mu=0,\sigma=1$, as KL must be.
</details>

**Q5 (single).** Which distribution maximises entropy among those on $[0,\infty)$ with fixed mean $m$?

- (A) Uniform on $[0,2m]$ (B) Exponential with mean $m$ (C) Gaussian (D) Gamma(2, 2/m)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** With only the mean constrained ($T(x)=x$), the max-entropy solution is $p\propto e^{\eta x}$ on the support; normalisability on $[0,\infty)$ requires $\eta<0$: the exponential distribution, with $\eta=-1/m$. The Gaussian has unbounded support and needs a variance constraint.
</details>

**Q6 (multiple).** Which are true for any joint distribution?

- (A) $I(X;Y)=I(Y;X)$
- (B) $H(X\mid Y)\le H(X)$
- (C) $D(p\|q)=D(q\|p)$
- (D) $I(X;Y)\le\min(H(X),H(Y))$ for discrete variables

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**
1. (A) The definition $D(p(x,y)\|p(x)p(y))$ is symmetric in $X,Y$.
2. (B) $H(X)-H(X|Y)=I\ge0$: conditioning reduces entropy on average.
3. (C) False (counter-example in Section 5.2).
4. (D) $I=H(X)-H(X|Y)\le H(X)$ since discrete conditional entropy is $\ge0$; by symmetry also $\le H(Y)$.
</details>

**Q7 (multiple).** Consider a deep network computing representations $\mathbf{x}\to\mathbf{h}_1\to\mathbf{h}_2\to\hat y$ (deterministically). With label $y$, which follow from the data-processing inequality?

- (A) $I(y;\mathbf{h}_2)\le I(y;\mathbf{h}_1)$
- (B) $I(y;\mathbf{h}_1)\le I(y;\mathbf{x})$
- (C) $I(y;\hat y)\ge I(y;\mathbf{x})$
- (D) Adding more layers can increase the information about $y$ available in the final layer beyond that in $\mathbf{x}$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.** $y\to\mathbf{x}\to\mathbf{h}_1\to\mathbf{h}_2\to\hat y$ is a Markov chain because each representation is computed from the previous one only. DPI gives (A) and (B) and the reverse of (C). (D) contradicts DPI: layers make information *easier to extract* (more linearly decodable), not more abundant.
</details>

**Q8 (multiple).** Label smoothing with $\epsilon>0$:

- (A) changes the target from one-hot to a mixture with the uniform distribution
- (B) adds a penalty that grows as predictions move away from uniform
- (C) can never change the predicted class (argmax) of a trained model
- (D) makes the minimum achievable training loss larger than zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** (A) by definition. (B) worked problem 2: the extra term is $\epsilon D(u\|q)$. (D) the minimum of $H(p,q)$ over $q$ is $H(p)>0$ for a non-one-hot target. (C) false: training with a different loss leads to different parameters and can change decisions.
</details>

---

## 5.9 Projects

!!! example "Project 5.1 — Language model = compressor"
    Train a character-level n-gram model (or a small transformer later) on a text corpus and use its probabilities with arithmetic coding to compress held-out text. Compare compressed size to `gzip` and to the cross-entropy predicted by the model (bits per character). Explain any gap.

!!! example "Project 5.2 — Estimating mutual information"
    Implement and compare MI estimators on data with known MI (correlated Gaussians, where $I=-\tfrac12\log(1-\rho^2)$): histogram binning, k-nearest-neighbour (Kraskov), and neural variational bounds (MINE, InfoNCE). Show the bias of each as $I$ grows, and explain the $\log N$ ceiling of InfoNCE (Chapter 24).

!!! example "Project 5.3 — The information plane of a network"
    Reproduce the "information bottleneck" analysis of a small network trained on a synthetic task, estimating $I(\mathbf{x};\mathbf{h})$ and $I(y;\mathbf{h})$ during training. Test how conclusions change with the activation function and estimator. This replicates a famous controversy; documenting it carefully is good research training.

---

## 5.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Reliable mutual-information estimation in high dimensions** — all known estimators have exponential sample complexity in the worst case | Exploit structure (low intrinsic dimension, known factorisation); benchmark with ground-truth synthetic data | NeurIPS, ICLR, IEEE Trans. Inf. Theory |
| **Compression view of generalisation** (minimum description length, prequential coding of neural networks) | Compute description lengths of trained models and relate to test loss; connect to PAC-Bayes (Chapter 27) | ICML, COLT |
| **Information-theoretic limits of learning from scientific data** — e.g. how many DFT calculations are needed to learn a potential to given accuracy? | Model the target as a Gaussian process with known kernel and compute information gain; compare with empirical learning curves | J. Chem. Phys., npj Comput. Mater., NeurIPS |
| **Choice of divergence in generative models and alignment** (forward/reverse KL, $\alpha$-divergences, Wasserstein) | Characterise mode coverage vs sample quality trade-offs analytically on mixtures, then at scale | ICML, NeurIPS |

---

## 5.11 Summary

* Entropy is expected surprise and optimal code length; KL is the extra cost of a wrong code and is $\ge0$.
* Cross-entropy loss = maximum likelihood = forward-KL minimisation.
* Forward KL covers modes; reverse KL seeks modes.
* Mutual information measures dependence; processing never increases it.
* Maximum entropy under moment constraints gives the exponential family.
