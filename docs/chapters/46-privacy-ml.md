# Chapter 46 — Privacy-preserving machine learning

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Describe what a trained model leaks about its training data, and measure it with an attack whose metric is worst-case, not average-case.
    2. State differential privacy exactly, and prove the Gaussian mechanism, post-processing invariance and group privacy.
    3. Derive DP-SGD: per-example clipping, calibrated noise, subsampling amplification, and privacy accounting by Rényi DP.
    4. Reconstruct an input from a gradient, and explain exactly when federated learning and secure aggregation do and do not prevent it.
    5. Choose between DP, federated training, unlearning and data minimisation for a stated privacy requirement.

**Prerequisites:** Chapters 7, 9, 14, 17, 27, 45.

---

## 46.1 What a model leaks

A trained model is a lossy, but not harmless, summary of its training set.

* **Membership inference**: was this record in the training set? Harmful whenever the dataset itself is sensitive — a cohort of patients with one disease, a list of people who contacted a helpline.
* **Attribute inference**: given partial knowledge of a record, infer the missing field.
* **Reconstruction / model inversion**: recover a training input (or a class-representative image) from the model or from a gradient.
* **Extraction and memorisation**: language models reproduce verbatim sequences from training data, and the rate grows with model size, with duplication of the sequence in the corpus, and with the length of the prompt prefix. Deduplication of the corpus is the single most effective mitigation.

Memorisation is not pure overfitting pathology. For long-tailed distributions, fitting rare-but-real subpopulations requires memorising examples, so some memorisation is necessary for accuracy — which is why privacy has to be engineered rather than wished away.

---

## 46.2 Measuring leakage honestly

The naive attack scores each candidate record by its loss and thresholds: low loss suggests membership. Reporting its **AUC** or balanced accuracy is the standard mistake, because an attack that is right 55 % of the time on average is uninteresting, while an attack that identifies 1 % of members with near-certainty is a disclosure. Report instead the **true-positive rate at a low false-positive rate** (0.1 % or 1 %), and plot the ROC on log–log axes.

The strong attack is **LiRA** (likelihood ratio): train many shadow models on random subsets, fit Gaussians to the target example's logit-scaled confidence under "in" and "out" models, and score by the likelihood ratio
$$
\Lambda=\frac{p(\phi(x)\mid \text{in})}{p(\phi(x)\mid \text{out})},\qquad \phi=\log\frac{p_y}{1-p_y},
$$
which is the Neyman–Pearson-optimal test given those models and explains why per-example calibration matters: hard examples have high loss whether or not they were trained on, so a global loss threshold wastes most of its power.

---

## 46.3 Differential privacy

**Definition.** A randomised mechanism $\mathcal M$ is $(\varepsilon,\delta)$-differentially private if for all neighbouring datasets $D,D'$ (differing in one record) and all measurable $S$,
$$
\Pr[\mathcal M(D)\in S]\le e^{\varepsilon}\Pr[\mathcal M(D')\in S]+\delta .
$$
It is a property of the *algorithm*, not of an output, and it bounds what any adversary — with any side information, any compute — can learn about one record's presence.

**Post-processing.** If $\mathcal M$ is $(\varepsilon,\delta)$-DP then $g\circ\mathcal M$ is too, for any $g$ independent of $D$.
*Proof.* For any $S$, $\Pr[g(\mathcal M(D))\in S]=\Pr[\mathcal M(D)\in g^{-1}(S)]\le e^\varepsilon\Pr[\mathcal M(D')\in g^{-1}(S)]+\delta=e^\varepsilon\Pr[g(\mathcal M(D'))\in S]+\delta$. ∎ This is why releasing a DP-trained model allows unlimited inference from it with no further privacy loss.

**Group privacy.** If $D,D'$ differ in $k$ records, the guarantee degrades to $(k\varepsilon, k e^{(k-1)\varepsilon}\delta)$, by chaining the definition along a path of $k$ single-record changes. ∎ So DP for individuals does not give DP for families or for a user with many records — hence **user-level** accounting in federated settings.

**Gaussian mechanism.** Let $f$ have $\ell_2$ sensitivity $\Delta_2=\max_{D\sim D'}\|f(D)-f(D')\|_2$. Then $\mathcal M(D)=f(D)+\mathcal N(0,\sigma^2 I)$ with
$$
\sigma\ \ge\ \frac{\Delta_2\sqrt{2\ln(1.25/\delta)}}{\varepsilon}
$$
is $(\varepsilon,\delta)$-DP for $\varepsilon<1$.
*Proof sketch.* Define the privacy loss $L=\ln\frac{p_{\mathcal M(D)}(o)}{p_{\mathcal M(D')}(o)}$. Writing $v=f(D)-f(D')$ and $o=f(D)+\sigma Z$,
$$
L=\frac{\|o-f(D')\|^2-\|o-f(D)\|^2}{2\sigma^2}=\frac{2\sigma\,v^\top Z+\|v\|^2}{2\sigma^2},
$$
so under $o\sim\mathcal M(D)$, $L\sim\mathcal N\!\big(\tfrac{\|v\|^2}{2\sigma^2},\tfrac{\|v\|^2}{\sigma^2}\big)$ — a Gaussian whose mean is half its variance. $(\varepsilon,\delta)$-DP then follows from $\Pr[L>\varepsilon]\le\delta$ plus a standard accounting of the mass above the threshold, and the Gaussian tail bound gives the stated $\sigma$. ∎ Two structural facts fall out: the noise scales with sensitivity, not with dataset size, so averaging over $n$ records makes the *relative* noise shrink as $1/n$; and $\delta$ should be $\ll 1/n$ (otherwise releasing a few random records satisfies the definition).

**Composition.** Basic composition adds $\varepsilon$'s; advanced composition gives $\tilde O(\sqrt{k}\varepsilon)$ for $k$ steps. Modern practice uses **Rényi DP**: $\mathcal M$ is $(\alpha,\varepsilon_\alpha)$-RDP if $D_\alpha(\mathcal M(D)\|\mathcal M(D'))\le\varepsilon_\alpha$. RDP composes by *addition* over steps at fixed $\alpha$, and converts via
$$
(\alpha,\varepsilon_\alpha)\text{-RDP}\ \Rightarrow\ \Big(\varepsilon_\alpha+\frac{\ln(1/\delta)}{\alpha-1},\ \delta\Big)\text{-DP},
$$
which follows from Markov's inequality applied to $e^{(\alpha-1)L}$. Taking the minimum over $\alpha$ gives the tightest bound — exactly what an accountant does.

---

## 46.4 DP-SGD

Private training replaces the gradient step with:

1. sample a minibatch by **Poisson sampling** with rate $q=B/n$ (not a shuffled epoch — amplification theorems assume Poisson);
2. compute **per-example** gradients $g_i$ and clip each, $\bar g_i=g_i\cdot\min(1,C/\|g_i\|_2)$;
3. add noise: $\tilde g=\frac{1}{B}\big(\sum_i\bar g_i+\mathcal N(0,\sigma^2C^2I)\big)$;
4. step with any optimiser, and account the privacy cost with an RDP accountant.

**Why clipping is the whole game.** Adding or removing one record changes $\sum_i\bar g_i$ by at most $C$ in $\ell_2$, because each clipped gradient has norm at most $C$ — so the sensitivity is $C$ by construction, whatever the model, data or loss. Without clipping, sensitivity is unbounded and no finite noise gives any guarantee. The price is bias: clipping shrinks large gradients, which systematically disadvantages exactly the rare examples that are hardest to fit, so DP-SGD costs accuracy unevenly across subgroups.

**Amplification by subsampling** is why DP-SGD is usable at all: a mechanism that is private when applied to the whole dataset becomes roughly $q\varepsilon$-private when applied to a $q$-fraction sample, because an unsampled record is perfectly protected. For the subsampled Gaussian with integer $\alpha$, the standard bound is
$$
\varepsilon_\alpha(q,\sigma)\le\frac{1}{\alpha-1}\ln\sum_{k=0}^{\alpha}\binom{\alpha}{k}(1-q)^{\alpha-k}q^{k}\exp\!\Big(\frac{k(k-1)}{2\sigma^2}\Big),
$$
which the lab implements in four lines; multiply by the number of steps, convert at the best $\alpha$, and you have $\varepsilon$.

**What practitioners do.** $C$ is set near the median gradient norm; $\sigma$ follows from the target $\varepsilon$; very large batches help (less relative noise per step); pretraining on public data then DP-finetuning is by far the most effective recipe, and is how DP language models reach useful quality. Reported $\varepsilon$ values in deployments range from ~1 (strong) to ~10 (weak but still meaningful against the attacks we know); an $\varepsilon$ of 20 is best read as "we clipped and added noise", not as a guarantee.

---

## 46.5 Federated learning, and why it is not privacy

**FedAvg**: a server sends the model to clients, each runs several local steps on its own data, and the server averages the returned updates. It addresses *data movement*, not inference. Two well-documented failure modes:

* **Gradient inversion.** For a single example and a one-hidden-layer network, the input is recovered *exactly* in closed form: with pre-activation $a=W_1^\top x+b_1$, the chain rule gives $\partial L/\partial W_1 = x\,(\partial L/\partial a)^\top$ and $\partial L/\partial b_1 = \partial L/\partial a$, so for any unit $j$ with $(\partial L/\partial b_1)_j\ne0$,
$$
x=\frac{(\partial L/\partial W_1)_{:,j}}{(\partial L/\partial b_1)_j}.
$$
No optimisation, no prior, no approximation. For deeper networks and batches, optimisation-based inversion (matching gradients, with an image prior) reconstructs recognisable images from batches of up to a few dozen.
* **Aggregation is the defence, and it is fragile.** Averaging over a large batch of distinct users obscures individuals, but a malicious server can craft model weights so that one user's update dominates, and small batches are invertible.

**Secure aggregation** lets the server learn only the sum: clients mask updates with pairwise secrets that cancel in the sum, with threshold secret sharing for dropouts. It hides individual updates cryptographically, but the *sum* is still a function of the data, so DP noise is still required for a guarantee — and the right granularity in federated settings is **user-level** DP (clip and noise each user's whole contribution), which by the group-privacy argument of §46.3 is strictly stronger than per-example DP.

---

## 46.6 Unlearning

A deletion request asks for a model that is as if the record had never been there.

* **Exact**: SISA — shard the data, train a model per shard, ensemble; deleting a record needs retraining of one shard only. Cost: accuracy loss from sharding, storage of checkpoints.
* **Approximate**: a Newton-style update using the influence function, $\theta^{-}\approx\theta+H^{-1}\nabla_\theta\ell(z_{\text{del}})$, with noise to make the result indistinguishable from retraining — **certified removal**, whose guarantee is the same $(\varepsilon,\delta)$ indistinguishability as DP.
* **Evaluation**: a model is *not* shown to have unlearned because its loss on the deleted point rose; the test is indistinguishability from a retrained model, probed by membership-inference-style attacks.

A model trained with DP at small $\varepsilon$ satisfies deletion requests automatically, since any single record's influence is already bounded — the cleanest, if most expensive, answer.

---

## 46.7 Code lab

```python
import numpy as np
from scipy.special import gammaln, logsumexp
rng = np.random.default_rng(0)

# ---------- data: a curved target in 200 dimensions, so small samples get memorised ----------
D = 200
tr_ = np.random.default_rng(5)
TW1, TW2 = tr_.normal(size=(D, 8)), tr_.normal(size=8)
def make(m, seed):
    g = np.random.default_rng(seed); Z = g.normal(size=(m, D)) * 0.6
    return Z, ((np.maximum(Z @ TW1, 0) @ TW2) > 0.0).astype(int)
Xte, yte = make(4000, 3)

def attack_metrics(score_in, score_out, fpr_target=0.01):
    """score: higher means 'more likely a member'. Returns AUC and TPR at a low FPR."""
    s = np.concatenate([score_in, score_out])
    lab = np.r_[np.ones(len(score_in)), np.zeros(len(score_out))]
    order = np.argsort(-s); lab = lab[order]
    tp, fp = np.cumsum(lab), np.cumsum(1 - lab)
    tpr, fpr = tp / lab.sum(), fp / (len(lab) - lab.sum())
    k = np.searchsorted(fpr, fpr_target, side='right') - 1
    return np.trapezoid(tpr, fpr), (tpr[k] if k >= 0 else 0.0)

# ---------- 1. a high-capacity model memorises, and more data leaks less ----------
def fit_mlp(X, y, h=256, steps=3000, lr=3e-3):
    g = np.random.default_rng(11)
    P = [g.normal(0, np.sqrt(2/D), (D, h)), np.zeros(h), g.normal(0, np.sqrt(2/h), (h, 2)), np.zeros(2)]
    st = [[np.zeros_like(p), np.zeros_like(p)] for p in P]
    for s in range(1, steps + 1):
        A = np.maximum(X @ P[0] + P[1], 0); lo = A @ P[2] + P[3]
        ex = np.exp(lo - lo.max(1, keepdims=True)); sm = ex / ex.sum(1, keepdims=True)
        dl = sm.copy(); dl[np.arange(len(y)), y] -= 1; dl /= len(y)
        dA = dl @ P[2].T; dA[A <= 0] = 0
        for i, (p, gg) in enumerate(zip(P, [X.T @ dA, dA.sum(0), A.T @ dl, dl.sum(0)])):
            st[i][0] = 0.9*st[i][0] + 0.1*gg; st[i][1] = 0.999*st[i][1] + 0.001*gg**2
            p -= lr * (st[i][0]/(1 - 0.9**s)) / (np.sqrt(st[i][1]/(1 - 0.999**s)) + 1e-8)
    return P
def mlp_losses(P, X, y):
    A = np.maximum(X @ P[0] + P[1], 0); lo = A @ P[2] + P[3]
    ex = np.exp(lo - lo.max(1, keepdims=True)); sm = ex / ex.sum(1, keepdims=True)
    return -np.log(sm[np.arange(len(y)), y] + 1e-12), (lo.argmax(1) == y).mean()

print("membership inference against a 256-unit network (loss-threshold attack)")
for n in [400, 4000]:
    Xi, yi = make(n, 1); Xo, yo = make(n, 2)          # members and non-members, same distribution
    P = fit_mlp(Xi, yi)
    li, acc_tr = mlp_losses(P, Xi, yi); lo_, _ = mlp_losses(P, Xo, yo); _, acc_te = mlp_losses(P, Xte, yte)
    auc, tpr = attack_metrics(-li, -lo_)
    print(f"  n={n:<5} train acc {acc_tr:.3f}  test acc {acc_te:.3f}  mean loss in/out {li.mean():.4f}/{lo_.mean():.3f}"
          f"   AUC {auc:.3f}  TPR@1%FPR {tpr:.3f}")

# ---------- 2. an RDP accountant for the subsampled Gaussian ----------
def rdp_step(q, sigma, alpha):                        # integer alpha >= 2
    k = np.arange(alpha + 1)
    logc = gammaln(alpha+1) - gammaln(k+1) - gammaln(alpha-k+1)
    return logsumexp(logc + (alpha-k)*np.log1p(-q) + k*np.log(q) + k*(k-1)/(2*sigma**2)) / (alpha - 1)
def epsilon(q, sigma, steps, delta=1e-5):
    return min(steps*rdp_step(q, sigma, a) + np.log(1/delta)/(a-1) for a in range(2, 256))

# ---------- 3. DP-SGD: per-example clipping, Gaussian noise, Poisson sampling ----------
def dpsgd(X, y, sigma, C=1.0, B=64, steps=600, lr=0.5, delta=1e-5):
    n = len(X); w = np.zeros(D); b = 0.0; q = B/n
    for _ in range(steps):
        idx = np.flatnonzero(rng.random(n) < q)                  # Poisson sampling, as the theory assumes
        if len(idx) == 0: continue
        Z, t = X[idx], y[idx]
        p = 1/(1 + np.exp(-(Z @ w + b)))
        gw = (p - t)[:, None] * Z; gb = (p - t)                  # per-example gradients
        nrm = np.sqrt((gw**2).sum(1) + gb**2)
        sc = np.minimum(1.0, C/(nrm + 1e-12))                    # clip each example to norm C
        w -= lr * ((gw*sc[:, None]).sum(0) + sigma*C*rng.normal(size=D)) / B
        b -= lr * ((gb*sc).sum() + sigma*C*rng.normal()) / B
    return w, b, (np.inf if sigma == 0 else epsilon(q, sigma, steps, delta))
def lr_losses(w, b, X, y):
    p = np.clip(1/(1 + np.exp(-(X @ w + b))), 1e-12, 1 - 1e-12)
    return -(y*np.log(p) + (1-y)*np.log(1-p)), ((p > 0.5).astype(int) == y).mean()

print("\nDP-SGD on 400 records (delta=1e-5, clip C=1, 600 steps, expected batch 64), 8 repeats")
print("  sigma   epsilon    test acc   attack AUC   TPR@1%FPR")
for sigma in [0.0, 0.8, 1.5, 3.0, 8.0]:
    A, T, AC, E = [], [], [], None
    for r in range(8):
        Xi, yi = make(400, 1000 + r); Xo, yo = make(4000, 5000 + r)
        w, b, E = dpsgd(Xi, yi, sigma)
        li, _ = lr_losses(w, b, Xi, yi); lo_, _ = lr_losses(w, b, Xo, yo); _, at = lr_losses(w, b, Xte, yte)
        a, t = attack_metrics(-li, -lo_); A.append(a); T.append(t); AC.append(at)
    es = "   inf  " if not np.isfinite(E) else f"{E:7.2f}"
    print(f"  {sigma:<6} {es}    {np.mean(AC):.3f}      {np.mean(A):.3f}        {np.mean(T):.3f}")

# ---------- 4. gradient inversion: one gradient can be one person's record ----------
h = 32
g2 = np.random.default_rng(3)
W1, b1 = g2.normal(0, 0.3, (D, h)), np.zeros(h)
W2, b2 = g2.normal(0, 0.3, (h, 2)), np.zeros(2)
def first_layer_grads(Z, t):
    A0 = Z @ W1 + b1; A = np.maximum(A0, 0); lo = A @ W2 + b2
    ex = np.exp(lo - lo.max(1, keepdims=True)); sm = ex/ex.sum(1, keepdims=True)
    dl = sm.copy(); dl[np.arange(len(t)), t] -= 1; dl /= len(t)
    dA = dl @ W2.T; dA[A0 <= 0] = 0
    return Z.T @ dA, dA.sum(0)                                   # dL/dW1 (D x h), dL/db1 (h)

print("\ngradient inversion of the first layer, mean over 50 batches")
for B in [1, 2, 8, 64]:
    cos, relerr = [], []
    for r in range(50):
        Z, t = make(B, 20000 + 97*B + r)
        gW1, gb1 = first_layer_grads(Z, t)
        j = int(np.argmax(np.abs(gb1)))                          # any unit with a non-zero bias gradient
        xhat = gW1[:, j]/gb1[j]
        cos.append(xhat @ Z[0]/(np.linalg.norm(xhat)*np.linalg.norm(Z[0])))
        relerr.append(np.linalg.norm(xhat - Z[0])/np.linalg.norm(Z[0]))
    extra = f", relative error {np.mean(relerr):.2e}" if B == 1 else ""
    print(f"  batch size {B:<3}: cosine to example 0 = {np.mean(cos):+.3f}" + extra)
```

**What you should see.**

*Memorisation is measurable, and more data leaks less.* Both networks reach 1.000 training accuracy with a mean member loss of 0.0000 — they have memorised their training sets exactly — but the non-member loss is 1.198 with 400 records and 0.860 with 4000, and the attack's AUC falls from 0.825 to 0.652 while test accuracy *rises* from 0.765 to 0.848. More data is simultaneously the cheapest privacy measure and the cheapest accuracy measure, which is worth knowing before reaching for noise.

*The two attack metrics disagree, and both are telling the truth.* AUC is 0.825 for the small model, yet TPR at 1 % FPR is 0.005 — at or below chance. The reason is in the numbers above: every member's loss is exactly 0.0000, so a global threshold cannot rank members against each other, and the most-confident 1 % is an arbitrary tie-break. §46.2 warns that AUC can hide a strong attack; this is the mirror image, an impressive AUC with no high-confidence identification at all. It is also exactly the gap LiRA closes: by comparing each example against shadow models trained *without* it, the attack learns that a loss of zero is unremarkable for an easy point and damning for a hard one. Always report both numbers, and never conclude "safe" from either one alone.

*Privacy has a price, and the accountant shows the exchange rate.* The $\sigma=0$ row is ordinary training: unbounded $\varepsilon$, accuracy 0.747, attack AUC 0.637. Raising $\sigma$ to 8 brings $\varepsilon$ to 2.51 and the attack to 0.560, at 0.620 accuracy. Look at the middle rows before concluding that DP is cheap: $\sigma=0.8$ costs almost no accuracy (0.742) and buys $\varepsilon=66.8$, which is not a guarantee of anything — $e^{66.8}$ is an astronomical likelihood ratio. Reporting that number as "we trained with differential privacy" would be true and useless. Note also that the noise is calibrated to one record's clipped gradient whatever $n$ is, so this 400-record run shows DP at its most expensive; the same code on 400 000 records would barely lose accuracy at the same $\varepsilon$.

*One gradient can be one person's record.* For a batch of one, the first-layer reconstruction is exact — relative error $4\times10^{-17}$, machine precision, with no prior and no optimisation — because $\partial L/\partial W_1=x\,(\partial L/\partial a)^\top$ is rank one in $x$ and the bias gradient supplies the scale. The cosine then decays as the batch grows: 0.519 at $B=2$, 0.165 at 8, 0.035 at 64, roughly as $1/\sqrt B$, because the recovered vector is a weighted mean of the batch. That is the whole privacy argument for federated learning in one table: sending gradients instead of data is not private in itself; *aggregation over many distinct contributors* is what hides anything, and a server that controls the model can shrink the effective batch back to one.

---

## 46.8 Worked problems

**Problem 1.** Show that releasing $(\mathcal M_1(D),\mathcal M_2(D))$ with $\mathcal M_i$ being $(\varepsilon_i,\delta_i)$-DP is $(\varepsilon_1+\varepsilon_2,\delta_1+\delta_2)$-DP.
*Solution.* For product events, $\Pr[\mathcal M_1\in S_1,\mathcal M_2\in S_2]=\Pr[\mathcal M_1\in S_1]\Pr[\mathcal M_2\in S_2\mid \mathcal M_1]$; applying the definition to each factor multiplies the $e^{\varepsilon_i}$ factors and accumulates the additive terms, giving $e^{\varepsilon_1+\varepsilon_2}$ and $\delta_1+\delta_2$ after extending from product events to general measurable sets. ∎ Basic composition is linear in $\varepsilon$, which is why thousands of SGD steps need RDP instead.

**Problem 2.** DP-SGD with $C=1$, $\sigma=1$, $q=0.01$, $T=10^4$. Roughly what is $\varepsilon$ at $\delta=10^{-5}$, and what happens if you double the batch while keeping the number of *epochs* fixed?
*Solution.* Numerically the accountant gives $\varepsilon$ of order 10 for these settings. Doubling $B$ at fixed epochs doubles $q$ and halves $T$. Per-step RDP grows roughly like $q^2/\sigma^2$ in the small-$q$ regime, so the product $T\cdot q^2$ doubles — privacy cost rises. But the *noise per averaged gradient* drops by $1/\sqrt2$, which usually buys more utility than the extra $\varepsilon$ costs; hence the large-batch regime of practical DP training, with $\sigma$ raised to compensate.

**Problem 3.** A hospital proposes federated learning with secure aggregation over 8 hospitals and claims patient-level privacy. What do you tell them?
*Solution.* Secure aggregation hides individual *hospital* updates from the server, which is meaningful, but with 8 contributors the sum is close to any one contributor's update, and nothing bounds what the released model reveals about a patient. Patient-level privacy needs per-example (or per-patient) clipping and noise inside each hospital, with an accountant over all rounds; and the model must still be checked against membership inference. Also: a malicious server can send weights that isolate one hospital's contribution, so the threat model must state whether the server is honest-but-curious or malicious.

---

## 46.9 Quiz

**Q1 (single).** Differential privacy is a property of

- (A) a dataset (B) a released output (C) a randomised algorithm (D) a model architecture

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The definition quantifies over neighbouring inputs and all outputs, so it constrains the mechanism. No single output can be "private".
</details>

**Q2 (single).** In DP-SGD, clipping exists to

- (A) speed up training (B) bound the sensitivity of the gradient sum to one record (C) prevent exploding gradients (D) reduce variance

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Without a bound on each example's contribution, sensitivity is unbounded and no finite noise gives a guarantee. Stability benefits are a side effect.
</details>

**Q3 (single).** Reporting only AUC for a membership-inference attack is misleading because

- (A) AUC is biased (B) it averages over thresholds and hides high-confidence identification of a few individuals (C) AUC needs balanced classes (D) it ignores the model's accuracy

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** TPR at a low FPR is the disclosure-relevant number.
</details>

**Q4 (single).** Post-processing invariance means

- (A) you can retrain on the output for free (B) any function of a DP output is DP with the same parameters (C) noise can be removed later (D) $\delta$ can be set to zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Proved in §46.3; it is why a DP-trained model can be queried without limit.
</details>

**Q5 (single).** For a single example and a one-hidden-layer network, the input can be recovered from the first-layer gradients

- (A) approximately, with an image prior (B) exactly, as $(\partial L/\partial W_1)_{:,j}/(\partial L/\partial b_1)_j$ (C) only if the activation is linear (D) never

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\partial L/\partial W_1=x(\partial L/\partial a)^\top$ is rank one in $x$, and the bias gradient gives the scale.
</details>

**Q6 (multiple).** Which reduce memorisation in language models?

- (A) deduplicating the training corpus (B) training longer on the same data (C) DP-SGD (D) larger models at fixed data

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.** B and D increase it: repetition and capacity both raise extraction rates.
</details>

**Q7 (multiple).** True about federated learning

- (A) it keeps raw data on devices (B) it provides differential privacy by itself (C) gradient inversion can reconstruct inputs from small batches (D) user-level DP is the right granularity when one user has many records

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.** B is the common and costly misconception.
</details>

**Q8 (multiple).** Legitimate ways to satisfy a deletion request

- (A) retrain from scratch without the record (B) SISA shard retraining (C) certified removal with a noised influence-function update (D) fine-tune to raise the loss on the deleted record

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** D changes a symptom; the requirement is indistinguishability from a model trained without the record.
</details>

---

## 46.10 Projects

!!! example "Project 46.1 — A real privacy audit"
    Take a model and dataset of your choice (CIFAR-10 or a tabular medical set). Implement LiRA with 64 shadow models, report log–log ROC with TPR at 0.1 % and 1 % FPR, and compare with the loss-threshold baseline. Then train the same architecture with DP-SGD at $\varepsilon\in\{1,3,8\}$ (Opacus or your own accountant), and report the audit against each, plus per-subgroup accuracy so the uneven cost of clipping is visible. Deliverable: a privacy card for the model stating the mechanism, $(\varepsilon,\delta)$, the accounting method, the audit numbers, and the subgroup table.

!!! example "Project 46.2 — Federated reconstruction and its defences"
    Implement FedAvg over 20 simulated clients on a small image dataset. Reconstruct inputs by gradient matching for batch sizes 1, 8 and 64 and for 1 versus 5 local steps, reporting PSNR of reconstructions. Then measure how much each defence costs and buys: gradient clipping and noise at several $\sigma$, secure aggregation over $k$ clients (simulated), and large-batch training. Plot reconstruction quality against model utility, and state the threat model (honest-but-curious versus malicious server) for each point.

---

## 46.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Tight privacy auditing** | Lower bounds on $\varepsilon$ from attacks, one-run auditing, canary design, auditing without retraining | IEEE S&P, USENIX Security, NeurIPS |
| **DP at foundation-model scale** | Public pretraining plus private finetuning, parameter-efficient DP, per-user accounting for long documents, DP synthetic data | ICML, NeurIPS, ACL |
| **Unlearning that is verifiable** | Certified removal beyond convex models, deletion-aware architectures, audits that distinguish unlearning from suppression | ICLR, CCS |
| **Privacy for agents and retrieval** | Leakage through retrieved context and tool calls, cross-session memory, inference-time attribution of training data | ACL, IEEE S&P |

---

## 46.12 Summary

* Models leak membership, attributes and sometimes verbatim records; measure it with calibrated attacks and report TPR at low FPR.
* Differential privacy constrains the algorithm, survives post-processing, composes (tightly via RDP) and degrades linearly for groups.
* DP-SGD gets its guarantee from per-example clipping, Gaussian noise and subsampling amplification — and its cost falls unevenly on rare examples.
* Federated learning moves computation, not privacy: single-example gradients invert exactly, so clipping, noise and genuine aggregation are still required.
* Unlearning must be judged by indistinguishability from retraining; DP training satisfies deletion requests by construction.
