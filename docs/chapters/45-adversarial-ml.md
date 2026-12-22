# Chapter 45 — Adversarial robustness

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. State a threat model precisely — perturbation set, attacker knowledge, query budget, goal — and refuse robustness claims that do not.
    2. Derive FGSM and PGD as solutions to a constrained maximisation, and implement them from scratch.
    3. Explain why adversarial examples exist and why robustness and standard accuracy can genuinely conflict.
    4. Evaluate defences adaptively, recognise gradient masking, and run the sanity checks that have broken most published defences.
    5. Train robust models with the min–max objective, and certify robustness with randomised smoothing.

**Prerequisites:** Chapters 10, 14, 17, 27, 30.

---

## 45.1 Threat models

A robustness claim without a threat model is not a claim. Specify four things.

* **Perturbation set** $\mathcal S$. Usually $\ell_p$ balls ($\ell_\infty$ with $\varepsilon=8/255$ on CIFAR-10 is the convention), but also patches, spatial transforms, colour shifts, text paraphrases, or physically realisable changes (stickers, printed patterns). A model robust to $\ell_\infty$ may be trivially broken by a small rotation.
* **Attacker knowledge**. White-box (weights and architecture), grey-box (architecture only), black-box (query access), or transfer-only (no access at all).
* **Budget**. Gradient steps, queries, compute, and whether queries return probabilities or just labels. Hard-label black-box attacks with a few thousand queries succeed on undefended models.
* **Goal**. Untargeted (any wrong label) or targeted (a chosen label); evasion at test time (this chapter) versus poisoning at training time (Chapter 47).

The deployment question is always which of these an adversary actually has. Most production harm comes from the weakest threat models — transfer attacks and hard-label queries — not from the white-box setting the literature optimises for.

---

## 45.2 Attacks

### FGSM: the optimal single step

Linearise the loss around $x$: $\ell(x+\delta)\approx \ell(x)+g^\top\delta$ with $g=\nabla_x\ell$. Maximise over $\|\delta\|_\infty\le\varepsilon$. By Hölder's inequality, $g^\top\delta\le\|g\|_1\|\delta\|_\infty\le\varepsilon\|g\|_1$, with equality at
$$
\delta^\star=\varepsilon\,\mathrm{sign}(g),
$$
which is the **fast gradient sign method**. The same argument under $\|\delta\|_2\le\varepsilon$ gives $\delta^\star=\varepsilon g/\|g\|_2$, and under $\|\delta\|_1\le\varepsilon$ it puts all the budget on the single largest-magnitude coordinate. The sign function is not a heuristic; it is the exact maximiser of a linear function over an $\ell_\infty$ ball.

### PGD: iterate and project

The loss is not linear, so iterate — projected gradient ascent inside $\mathcal S$:
$$
x^{t+1}=\Pi_{\mathcal S}\big(x^t+\alpha\,\mathrm{sign}(\nabla_x\ell(x^t))\big),
$$
starting from a **random point** in the ball and repeating from several restarts, because the inner problem is non-concave. PGD with enough steps and restarts is the standard strong attack; typical settings use $\alpha\approx\varepsilon/4$ and 20–100 steps.

Other attacks worth knowing: **C&W**, which minimises perturbation size subject to a margin constraint and is the reference for $\ell_2$; **AutoAttack**, an ensemble (APGD with cross-entropy and DLR losses, FAB, Square) that removes step-size and loss-function tuning from the evaluator's hands and is the de-facto standard; **transfer attacks**, exploiting that adversarial directions are shared across models trained on the same data; and **query-based black-box** attacks that estimate gradients (NES, SPSA) or walk along the decision boundary (Boundary, HopSkipJump) using only labels.

---

## 45.3 Why adversarial examples exist

Three complementary explanations, all worth holding at once.

* **Linearity in high dimension.** For a linear model the loss change under FGSM is $\varepsilon\|w\|_1$, which grows with dimension while each pixel moves by only $\varepsilon$. Imperceptible per-coordinate changes sum to a large change in the logit.
* **Non-robust features.** Datasets contain features that are genuinely predictive but brittle; a standard model uses them because they lower the loss. This explains transferability: different models learn the same brittle features from the same data.
* **Geometry.** In high dimension, most of the mass of a ball lies near its surface, and decision boundaries pass close to typical points; the distance to the boundary shrinks relative to the scale of the data.

**Robustness and accuracy can conflict.** The standard construction: let $y=\pm1$ uniformly, $x_1=y$ with probability $p=0.95$ and $-y$ otherwise, and $x_2,\dots,x_{d+1}\sim\mathcal N(\eta y,1)$ with small $\eta$. Averaging the weak features gives accuracy approaching 1, but an $\ell_\infty$ adversary with $\varepsilon=2\eta$ flips all of them at once, driving accuracy to 0. A classifier restricted to $x_1$ is robust but capped at 95 %. Within this distribution, robustness *requires* discarding accurate-but-brittle features, so the trade-off is real and not an artefact of poor training — though better models and more data shift the frontier outward.

---

## 45.4 Defences and how evaluation goes wrong

Most published defences have been broken, usually within months, and nearly always because the evaluation measured the attack's failure rather than the model's robustness. The mechanism has a name: **gradient masking** (or obfuscated gradients). If a defence makes gradients uninformative — by non-differentiable preprocessing, randomisation, saturation, or exploding/vanishing gradients — then gradient attacks fail while the decision boundary is unchanged, and transfer or black-box attacks still succeed. The lab demonstrates this in a few lines: rounding inputs to a grid gives exactly zero input gradients, so FGSM reports 93.3 % "robust" accuracy at a large $\varepsilon$, and a transfer attack from a smooth surrogate then collapses the same model to 3.7 %.

Sanity checks that catch masking (Athalye, Carlini and Wagner's checklist, and the reason AutoAttack exists):

1. **Unbounded attack must reach 0 % accuracy.** If large $\varepsilon$ leaves accuracy high, the attack is broken, not the model robust.
2. **More iterations must not help much** once converged; if accuracy keeps dropping with steps, you stopped too early.
3. **Black-box must not beat white-box.** If it does, your gradients are masked.
4. **Random noise of the same magnitude** must be much weaker than the attack.
5. **Adaptive attacks**: design the attack against *this* defence (straight-through/BPDA for non-differentiable parts, EOT for randomised ones), not a generic one.
6. Report with **AutoAttack** and publish checkpoints; compare against RobustBench's leaderboard rather than against undefended baselines.

---

## 45.5 Adversarial training

Robust learning is a saddle-point problem (Madry et al.):
$$
\min_\theta\ \mathbb E_{(x,y)}\Big[\max_{\delta\in\mathcal S}\ \ell(f_\theta(x+\delta),y)\Big].
$$
**Why "attack, then take one gradient step" is legitimate**: by Danskin's theorem, if $\delta^\star(\theta)$ maximises the inner problem, the gradient of the max equals the gradient at the maximiser, $\nabla_\theta\max_\delta \ell=\nabla_\theta\ell(f_\theta(x+\delta^\star),y)$. The theorem needs an exact inner maximiser, which PGD only approximates; this is why weak inner attacks yield weak robustness, and why single-step adversarial training can **catastrophically overfit**, collapsing to gradient masking rather than robustness.

Practicalities:

* Cost is $k{+}1$ forward/backward passes per step for $k$ PGD steps; fast variants (FGSM with random start, "free"/YOPO training) cut it, with care for catastrophic overfitting.
* **TRADES** splits the objective into natural error plus a boundary term, $\mathcal L=\mathrm{CE}(f(x),y)+\beta\,\mathrm{KL}(f(x)\,\|\,f(x+\delta))$, trading clean accuracy for robustness through $\beta$ explicitly.
* **Extra data helps a lot** — unlabelled data, and more recently large quantities of generated data, give the biggest gains on RobustBench.
* Robust overfitting: test robustness peaks and then degrades during training, so early stopping on a robust validation metric is standard.
* Scale of the problem today: on CIFAR-10 at $\varepsilon=8/255$, the best certified-free empirical robust accuracy is roughly 70 % against about 95 % clean; on ImageNet at $\varepsilon=4/255$ it is far lower. Robustness is not solved.

---

## 45.6 Certified robustness

Empirical robustness is "no attack we tried worked". A **certificate** is a proof that no perturbation in $\mathcal S$ changes the prediction.

**Randomised smoothing** (Cohen, Rosenfeld and Kolter) turns any classifier $f$ into
$$
g(x)=\arg\max_c\ \Pr_{Z\sim\mathcal N(0,\sigma^2I)}\big[f(x+Z)=c\big].
$$
If the top class $c_A$ has probability at least $\underline{p_A}$ and the runner-up at most $\overline{p_B}$, then $g(x+\delta)=c_A$ for all
$$
\|\delta\|_2<\frac{\sigma}{2}\big(\Phi^{-1}(\underline{p_A})-\Phi^{-1}(\overline{p_B})\big),
$$
and in the binary case this reduces to $R=\sigma\Phi^{-1}(\underline{p_A})$. *Proof idea*: among all classifiers with the same class probability under $\mathcal N(x,\sigma^2I)$, the one whose probability drops fastest at $x+\delta$ is a half-space orthogonal to $\delta$ — this is the Neyman–Pearson lemma, since the likelihood ratio between two shifted Gaussians is monotone in the projection onto $\delta$. Computing the shift of a Gaussian half-space probability gives the formula. ∎

Practicalities: $\underline{p_A}$ must come from a **confidence bound** on Monte-Carlo samples (Clopper–Pearson), the procedure abstains when the bound is weak, the certified radius grows with $\sigma$ while clean accuracy falls, and the base classifier must be trained on noisy inputs. Other certification families: interval bound propagation and convex relaxations (tight for small networks, loose as depth grows), Lipschitz-constrained architectures, and exact verification with SMT/MILP solvers (sound and complete but exponential).

---

## 45.7 Code lab

```python
import numpy as np
from scipy.stats import norm
rng = np.random.default_rng(0)

# ---------- data: a curved boundary in 20 dimensions, drawn by a random teacher network ----------
d, n = 20, 6000
tr_ = np.random.default_rng(7)
TW1, TW2 = tr_.normal(size=(d, 8)), tr_.normal(size=8)
X = rng.normal(size=(n, d)) * 0.6
f = np.maximum(X @ TW1, 0) @ TW2
y = (f > np.median(f)).astype(int)                         # genuinely non-linear target
Xtr, ytr, Xte, yte = X[:4500], y[:4500], X[4500:], y[4500:]

# ---------- a linear model has an exact certificate ----------
w = np.zeros(d); bb = 0.0
for t in range(1, 3001):                                   # logistic regression by gradient descent
    p = 1 / (1 + np.exp(-(Xtr @ w + bb))); g = (p - ytr) / len(ytr)
    w -= 1.0 * (Xtr.T @ g + 1e-4 * w); bb -= 1.0 * g.sum()
marg = np.abs(Xte @ w + bb) / np.abs(w).sum()              # distance to the boundary in l-infinity
clean = ((Xte @ w + bb > 0).astype(int) == yte).mean()
print(f"linear model: clean accuracy {clean:.3f}")
for eps in [0.02, 0.05, 0.1]:
    print(f"  eps={eps}: certified robust accuracy {np.mean(((Xte @ w + bb > 0).astype(int) == yte) & (marg > eps)):.3f}"
          f"   (exact: a linear boundary flips iff |f(x)|/||w||_1 <= eps)")

# ---------- a small ReLU network, with hand-written gradients ----------
h = 64
def init(seed):
    r = np.random.default_rng(seed)
    return [r.normal(0, np.sqrt(2 / d), (d, h)), np.zeros(h), r.normal(0, np.sqrt(2 / h), (h, 2)), np.zeros(2)]
def forward(P, Z):
    A = np.maximum(Z @ P[0] + P[1], 0); return A, A @ P[2] + P[3]
def loss_and_grads(P, Z, t):
    A, logits = forward(P, Z)
    m = logits.max(1, keepdims=True); ex = np.exp(logits - m); sm = ex / ex.sum(1, keepdims=True)
    L = -np.mean(np.log(sm[np.arange(len(t)), t] + 1e-12))
    dlog = sm.copy(); dlog[np.arange(len(t)), t] -= 1; dlog /= len(t)
    gW2 = A.T @ dlog; gb2 = dlog.sum(0); dA = dlog @ P[2].T; dA[A <= 0] = 0
    return L, [Z.T @ dA, dA.sum(0), gW2, gb2], dA @ P[0].T       # last item: gradient w.r.t. the input
def train(P, Z, t, steps=2500, attack=None, eps=0.05):
    st = [[np.zeros_like(p), np.zeros_like(p)] for p in P]
    for s in range(1, steps + 1):
        idx = rng.integers(0, len(Z), 256); zb, tb = Z[idx], t[idx]
        if attack is not None: zb = attack(P, zb, tb, eps)
        _, gs, _ = loss_and_grads(P, zb, tb)
        for i, (p, g) in enumerate(zip(P, gs)):
            st[i][0] = 0.9 * st[i][0] + 0.1 * g; st[i][1] = 0.999 * st[i][1] + 0.001 * g ** 2
            p -= 2e-3 * (st[i][0] / (1 - 0.9 ** s)) / (np.sqrt(st[i][1] / (1 - 0.999 ** s)) + 1e-8)
    return P
def fgsm(P, Z, t, eps):
    _, _, gx = loss_and_grads(P, Z, t); return np.clip(Z + eps * np.sign(gx), -4, 4)
def pgd(P, Z, t, eps, steps=40, restarts=2):
    best = Z.copy(); worst = np.full(len(Z), -np.inf)
    for _ in range(restarts):
        Za = Z + rng.uniform(-eps, eps, Z.shape)
        for _ in range(steps):
            _, _, gx = loss_and_grads(P, Za, t)
            Za = np.clip(np.clip(Za + (eps / 4) * np.sign(gx), Z - eps, Z + eps), -4, 4)
        _, lg = forward(P, Za)
        marg_a = lg[np.arange(len(t)), 1 - t] - lg[np.arange(len(t)), t]      # higher = more adversarial
        upd = marg_a > worst; worst[upd] = marg_a[upd]; best[upd] = Za[upd]
    return best
def acc(P, Z, t): return (forward(P, Z)[1].argmax(1) == t).mean()
net = train(init(1), Xtr, ytr)
print(f"\nstandard network: clean accuracy {acc(net, Xte, yte):.3f}")
print("  eps    FGSM   PGD-40x2  PGD-100x5")
for eps in [0.1, 0.2, 0.3, 0.5]:
    print(f"  {eps:<5}  {acc(net, fgsm(net, Xte, yte, eps), yte):.3f}  {acc(net, pgd(net, Xte, yte, eps), yte):.3f}     "
          f"{acc(net, pgd(net, Xte, yte, eps, steps=100, restarts=5), yte):.3f}")

rob = train(init(1), Xtr, ytr, attack=lambda P, Z, t, e: pgd(P, Z, t, e, steps=7, restarts=1), eps=0.1)
print(f"adversarially trained at eps=0.1: clean accuracy {acc(rob, Xte, yte):.3f}")
for eps in [0.1, 0.2]:
    print(f"  eps={eps}: FGSM {acc(rob, fgsm(rob, Xte, yte, eps), yte):.3f}   PGD-40x2 {acc(rob, pgd(rob, Xte, yte, eps), yte):.3f}")

# ---------- gradient masking: a 'defence' that only hides the gradient ----------
def quantise(Z): return np.round(Z * 4) / 4                   # non-differentiable preprocessing
def d_acc(P, Z, t): return (forward(P, quantise(Z))[1].argmax(1) == t).mean()
def d_fgsm(P, Z, t, eps):
    Zq = quantise(Z); _, _, g_inner = loss_and_grads(P, Zq, t)
    dq_dx = np.zeros_like(Z)                                  # d(round)/dx = 0 almost everywhere
    gx = g_inner * dq_dx                                      # chain rule through the defence
    return np.clip(Z + eps * np.sign(gx), -4, 4)
eps = 0.3
print(f"\n'defence' = rounding inputs to a 0.25 grid, eps={eps}")
print(f"  clean accuracy                       {d_acc(net, Xte, yte):.3f}")
print(f"  FGSM through the rounding (masked)   {d_acc(net, d_fgsm(net, Xte, yte, eps), yte):.3f}")
print(f"  transfer from a smooth surrogate     {d_acc(net, pgd(net, Xte, yte, eps), yte):.3f}")
print(f"  random noise of the same size        {d_acc(net, np.clip(Xte + rng.uniform(-eps, eps, Xte.shape), -4, 4), yte):.3f}")

# ---------- randomised smoothing: a certificate, not a hope ----------
sigma, n0, nsamp, alpha = 0.25, 200, 2000, 0.001
noisy = train(init(2), Xtr + sigma * rng.normal(size=Xtr.shape), ytr)      # base classifier sees noise
sub = slice(0, 400)
Zs, ts = Xte[sub], yte[sub]
counts = np.zeros((len(Zs), 2))
for _ in range(nsamp // 100):                                              # Monte-Carlo in chunks
    noise = sigma * rng.normal(size=(100, len(Zs), d))
    for b in range(100):
        pred = forward(noisy, Zs + noise[b])[1].argmax(1)
        counts[np.arange(len(Zs)), pred] += 1
top = counts.argmax(1); nA = counts.max(1)
# Clopper-Pearson lower bound on p_A (one-sided, via the Beta quantile)
from scipy.stats import beta as beta_dist
pA = beta_dist.ppf(alpha, nA, nsamp - nA + 1)
R = np.where(pA > 0.5, sigma * norm.ppf(np.clip(pA, 1e-9, 1 - 1e-9)), 0.0)
correct = (top == ts) & (pA > 0.5)
print(f"\nrandomised smoothing (sigma={sigma}): smoothed accuracy {correct.mean():.3f}, "
      f"abstain/uncertain {np.mean(pA <= 0.5):.3f}")
for r in [0.05, 0.1, 0.2]:
    print(f"  certified accuracy at l2 radius {r}: {np.mean(correct & (R >= r)):.3f}")
print(f"  median certified radius among certified points: {np.median(R[correct]):.3f}")
```

**What you should see.**

*An exact certificate is cheap for a linear model.* The logistic model reaches 0.830 clean accuracy on this curved target, and its robust accuracy follows without any attack at all, because the decision flips exactly when $|f(x)|/\|w\|_1\le\varepsilon$: 0.775 at $\varepsilon=0.02$, 0.683 at 0.05, 0.514 at 0.1. Notice how fast it falls — that is $\|w\|_1$ growing with dimension, the linearity explanation turned into arithmetic.

*A single step over-reports robustness, and the error grows with the budget.* The network reaches 0.955 clean. At $\varepsilon=0.1$ FGSM and PGD agree almost exactly (0.488 against 0.477), because over a small ball the network is nearly linear and FGSM is then nearly optimal. By $\varepsilon=0.3$ FGSM leaves 0.071 standing where PGD leaves 0.033, and at $\varepsilon=0.5$ it is 0.023 against 0.001 — a twentyfold over-statement of robustness. The lesson is not that FGSM is always weak but that the gap is a function of curvature times budget, which you cannot know in advance; so evaluate with the iterated attack. The third column is sanity check 2: PGD with 100 steps and 5 restarts matches PGD-40 with 2 restarts to the third decimal, which is what a converged attack looks like. If those two columns had differed, the 40-step number would have been an upper bound on the model's vulnerability, not a measurement.

*Adversarial training works and costs.* Training against a 7-step PGD at $\varepsilon=0.1$ raises robust accuracy from 0.477 to 0.541 at that budget, and from 0.156 to 0.243 at twice the budget it was trained for. Clean accuracy falls from 0.955 to 0.861. That nine-point drop is the trade-off of §45.3 in two numbers, on a problem where the labels are a deterministic function of the inputs and so no Bayes error forces it: the robust model is giving up accurate but brittle structure, exactly as the theory says.

*Gradient masking is indistinguishable from robustness if you only run a gradient attack.* Rounding inputs to a 0.25 grid changes almost nothing about the decision boundary, but $\mathrm{d}\,\mathrm{round}/\mathrm{d}x=0$ almost everywhere, so the chain rule returns a zero gradient, FGSM moves nothing, and the "defence" reports 0.933 under attack at $\varepsilon=0.3$ — better than adversarially trained accuracy at a third of that budget, which should already be suspicious. The transfer attack from the smooth model takes it to 0.037. Random noise of the same magnitude leaves 0.882, barely below clean: that is sanity check 4, a defence whose accuracy under "attack" is close to its accuracy under noise is not being attacked. Checks 1, 3 and 4 all fire here, and each one is a single line of code.

*Certificates are guarantees with a price.* The smoothed classifier gets 0.882 and abstains on 2.8 % of points, and the certified accuracy falls with radius: 0.823 at $\ell_2$ radius 0.05, 0.748 at 0.1, 0.598 at 0.2, with a median certified radius of 0.321 among the points it certifies. Those numbers are below the empirical robustness above, and that comparison is the point. Within its radius no attack can succeed — not PGD, not AutoAttack, not whatever is published next year — whereas every empirical number in this chapter is a statement about the attacks that were tried. Increasing $\sigma$ would buy radius and cost clean accuracy; that single knob is the whole design space of smoothing.

---

## 45.8 Worked problems

**Problem 1.** Prove $\max_{\|\delta\|_\infty\le\varepsilon}g^\top\delta=\varepsilon\|g\|_1$.
*Solution.* Upper bound: $g^\top\delta=\sum_ig_i\delta_i\le\sum_i|g_i||\delta_i|\le\varepsilon\sum_i|g_i|$. Attained by $\delta_i=\varepsilon\,\mathrm{sign}(g_i)$, which is feasible and gives $\sum_i\varepsilon|g_i|$. ∎ Hence FGSM is the exact maximiser of the linearised loss.

**Problem 2.** A paper reports 60 % accuracy under PGD at $\varepsilon=8/255$, and 55 % at $\varepsilon=128/255$. What do you conclude?
*Solution.* That the evaluation is broken. At $\varepsilon=128/255$ the attacker can move half the dynamic range of every pixel and should reach ~0 % on any classifier; accuracy staying at 55 % means the attack is not finding adversarial examples (masked or vanishing gradients, wrong step size, or a bug), not that the model is robust. Re-evaluate with AutoAttack, an unbounded attack, and a black-box baseline.

**Problem 3.** You smooth with $\sigma=0.5$ and measure $\underline{p_A}=0.99$. What radius do you certify, and what if you had $\underline{p_A}=0.6$?
*Solution.* $R=\sigma\Phi^{-1}(\underline{p_A})=0.5\times2.326=1.16$. With $\underline{p_A}=0.6$: $0.5\times0.253=0.13$. The radius diverges slowly as $p_A\to1$, so a confident base classifier under noise is what buys radius — and because $\underline{p_A}$ is a confidence bound, more samples also buy radius.

---

## 45.9 Quiz

**Q1 (single).** FGSM uses $\mathrm{sign}(\nabla_x\ell)$ because

- (A) it is faster than the true gradient (B) it is the exact maximiser of the linearised loss over an $\ell_\infty$ ball (C) signs are more stable numerically (D) it avoids overfitting

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Hölder's inequality, Problem 1.
</details>

**Q2 (single).** For an $\ell_2$ budget the optimal single step is

- (A) $\varepsilon\,\mathrm{sign}(g)$ (B) $\varepsilon g/\|g\|_2$ (C) $\varepsilon g/\|g\|_1$ (D) $\varepsilon g$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Cauchy–Schwarz is tight when $\delta\parallel g$.
</details>

**Q3 (single).** Black-box attacks beating white-box attacks on a defence indicates

- (A) genuine robustness (B) gradient masking (C) a bug in the black-box attack (D) label noise

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** White-box has strictly more information, so it should be at least as strong.
</details>

**Q4 (single).** Danskin's theorem justifies

- (A) using FGSM instead of PGD (B) differentiating through the maximiser of the inner problem by evaluating the gradient at $\delta^\star$ (C) randomised smoothing (D) early stopping

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It requires an exact inner maximiser, which is why weak attacks give weak robustness.
</details>

**Q5 (single).** The randomised-smoothing radius in the binary case is

- (A) $\sigma\Phi^{-1}(\underline{p_A})$ (B) $\sigma \underline{p_A}$ (C) $\sigma^2\Phi(\underline{p_A})$ (D) $\varepsilon/\sigma$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**
</details>

**Q6 (multiple).** Sanity checks for a robustness evaluation

- (A) unbounded attack drives accuracy to zero (B) more PGD steps stop helping (C) random noise is much weaker than the attack (D) the defence is only tested with the attack it was designed against

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** D is the error; adaptive attacks are required.
</details>

**Q7 (multiple).** True about the robustness–accuracy trade-off

- (A) there are distributions where robustness provably costs accuracy (B) it can be reduced with more and better data (C) TRADES exposes it as a tunable $\beta$ (D) it means robust models are always less accurate in practice

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** The frontier moves with data and architecture; the trade-off is not a fixed constant.
</details>

**Q8 (multiple).** Why certified defences matter despite weaker numbers

- (A) they hold against attacks not yet invented (B) they make abstention explicit (C) they give a radius you can reason about in a specification (D) they are cheaper to evaluate than empirical robustness

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Certification is usually more expensive, not cheaper (many noisy forward passes).
</details>

---

## 45.10 Projects

!!! example "Project 45.1 — Reproduce and break"
    Pick a published defence with code (not adversarial training) and reproduce its reported numbers. Then run the §45.4 checklist: unbounded attack, step and restart sweeps, transfer from an undefended surrogate, black-box Square attack, EOT if randomised, BPDA if non-differentiable, and finally AutoAttack. Report the robustness curve under each. Whether it survives or not, the deliverable is the same: a complete adaptive evaluation with the exact threat model stated.

!!! example "Project 45.2 — Robustness you can certify"
    Train a CIFAR-10 model with (a) PGD adversarial training, (b) TRADES at three $\beta$ values, and (c) Gaussian-noise training for randomised smoothing at three $\sigma$. Report the clean/robust frontier under AutoAttack for (a) and (b), and the certified-accuracy-versus-radius curve for (c) with Clopper–Pearson bounds and abstention rates. Then measure the compute cost of each point on the frontier and discuss what you would deploy under a fixed budget.

---

## 45.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Robustness beyond $\ell_p$ balls** | Perceptual and semantic threat models, generative-model-defined neighbourhoods, physical-world evaluation | ICML, ICCV, IEEE S&P |
| **Closing the robust–clean gap** | Generated data at scale, architecture search for robustness, better inner maximisation, robust pretraining | NeurIPS, RobustBench |
| **Scalable certification** | Tighter relaxations, Lipschitz architectures, smoothing with learned denoisers, verification for transformers | ICLR, CAV, NeurIPS |
| **Robustness of generative and multimodal models** | Jailbreak-resistant training, attacks on agents and tool use, cross-modal transfer (see Chapter 47) | IEEE S&P, USENIX Security, ACL |

---

## 45.12 Summary

* Define the threat model first: perturbation set, knowledge, budget, goal.
* FGSM and PGD are the exact and iterated solutions of a constrained maximisation; PGD with restarts, or AutoAttack, is the minimum bar for evaluation.
* Adversarial examples arise from high-dimensional linearity, brittle predictive features and boundary geometry, and robustness can genuinely cost accuracy.
* Gradient masking mimics robustness; run the checklist, use adaptive and black-box attacks, and compare against established leaderboards.
* Adversarial training is the reliable empirical defence, and randomised smoothing gives guarantees whose price is accuracy, abstention and compute.
