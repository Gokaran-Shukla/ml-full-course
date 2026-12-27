# Chapter 53 — Learning while acting: online learning and bandits

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Define regret, and explain what can be guaranteed without any assumption about the data.
    2. Prove the regret bound of the exponentially weighted forecaster.
    3. Prove the regret bound of online gradient descent, and turn it into a statement about SGD.
    4. Derive the UCB rule and its logarithmic regret; implement Thompson sampling.
    5. Evaluate a new policy from old data with importance weights.

**Prerequisites:** Chapters 4, 6, 14, 25, 27.

---

## 53.1 A game without a data distribution

So far the training data came first, all from one distribution, and the decision came afterwards. Often it's different. A spam filter meets opponents who adapt. A website must choose *today* which headline to show. In each round $t=1,\dots,T$:

1. we choose an action $a_t$,
2. the world reveals the losses,
3. we pay $\ell_t(a_t)$.

The losses may come from an enemy who knows our method. An absolute guarantee is then impossible. But a *relative* one is possible: compare with the best single action in hindsight,

$$
R_T=\sum_{t=1}^T\ell_t(a_t)-\min_a\sum_{t=1}^T\ell_t(a).
$$

$R_T$ is the **regret**. If it grows more slowly than $T$, we do as well as the best fixed choice *on average*, even though we didn't know it. If we see the losses of all the actions, it's called **full information**. If we see only our own, it's a **bandit problem**.

---

## 53.2 Listening to experts

There are $N$ experts (models, rules, people). Each has a loss in $[0,1]$ in every round. Give each expert a weight, choose at random in proportion to it, and reduce the weight of those who were wrong:

$$
w_{t+1}(i)=w_t(i)\,e^{-\eta\ell_t(i)},\qquad p_t(i)=\frac{w_t(i)}{W_t},\qquad W_t=\sum_iw_t(i).
$$

**Theorem.** With $\eta=\sqrt{8\ln N/T}$ the expected regret is at most $\sqrt{\tfrac T2\ln N}$, *for every sequence of losses*.

*Proof.* Watch $\ln W_t$. On the one hand, for each expert $i$:

$$
\ln\frac{W_{T+1}}{W_1}\ge\ln\frac{w_{T+1}(i)}N=-\eta L_T(i)-\ln N,\qquad L_T(i)=\sum_t\ell_t(i).
$$

On the other hand, by Hoeffding's lemma (Chapter 4), $\ln\mathbb E[e^{-\eta X}]\le-\eta\mathbb E X+\eta^2/8$ for $X\in[0,1]$, so

$$
\ln\frac{W_{t+1}}{W_t}=\ln\sum_ip_t(i)e^{-\eta\ell_t(i)}\le-\eta\,\mathbf p_t\cdot\boldsymbol\ell_t+\frac{\eta^2}8 .
$$

Sum over $t$ and combine: $\sum_t\mathbf p_t\cdot\boldsymbol\ell_t-L_T(i)\le\frac{\ln N}\eta+\frac{\eta T}8$. The best $\eta$ makes both terms equal. $\square$

The number of experts enters only through its logarithm. A thousand bad experts cost almost nothing. The same argument is behind AdaBoost (Chapter 11), where the "experts" are the training examples, and behind solutions of zero-sum games.

Randomness is essential. If the choice is deterministic, the enemy gives exactly this action the loss 1, every time. With two actions, one of them has at most $T/2$ in total, and so the regret is at least $T/2$.

---

## 53.3 Online gradient descent

Now the action is a vector $\mathbf w$ in a convex set of diameter $D$, and the losses are convex functions with gradients $\|\mathbf g_t\|\le G$. Do the obvious thing: $\mathbf w_{t+1}=\Pi(\mathbf w_t-\eta\mathbf g_t)$, where $\Pi$ is the projection onto the set.

**Theorem** (Zinkevich, 2003). $R_T\le\frac{D^2}{2\eta}+\frac{\eta G^2T}2$, thus $R_T\le DG\sqrt T$ for $\eta=\frac D{G\sqrt T}$.

*Proof.* Let $\mathbf u$ be any fixed point. A projection doesn't increase the distance to points of the set:

$$
\|\mathbf w_{t+1}-\mathbf u\|^2\le\|\mathbf w_t-\mathbf u\|^2-2\eta\,\mathbf g_t\cdot(\mathbf w_t-\mathbf u)+\eta^2G^2 .
$$

Convexity gives $\ell_t(\mathbf w_t)-\ell_t(\mathbf u)\le\mathbf g_t\cdot(\mathbf w_t-\mathbf u)$. Solve for this and sum; the distances cancel pairwise, except for the first one. $\square$

**From online to batch.** Let the $\ell_t$ now be losses on independent examples from one distribution. Then for the average $\bar{\mathbf w}=\frac1T\sum\mathbf w_t$ the expected risk is at most that of the best $\mathbf u$ plus $\mathbb E[R_T]/T\le DG/\sqrt T$ (Jensen). So **SGD with one pass over the data generalises**, with a proof of five lines and without uniform convergence.

With *strongly* convex losses and $\eta_t\propto1/t$ the regret is only logarithmic. If you replace the Euclidean distance by the Kullback–Leibler divergence, you get the exponential weights of the last section. Both are special cases of **mirror descent**.

---

## 53.4 Bandits: explore or exploit

Now we see only the reward of the arm that we pulled. Assume again a distribution: arm $a$ has the mean $\mu_a$, the best one $\mu^*$, and $\Delta_a=\mu^*-\mu_a$ is the gap. The expected regret is $\sum_a\Delta_a\,\mathbb E[n_a(T)]$, with $n_a(T)$ the number of pulls.

**Always the best so far** can stay with a bad arm for ever, after an unlucky start. **$\varepsilon$-greedy** explores at random with a fixed probability and therefore pays a fixed amount per round: linear regret, though with a small slope.

**UCB: optimism in the face of uncertainty.** Choose the arm with the largest *plausible* mean:

$$
a_t=\arg\max_a\Big(\hat\mu_a+\sqrt{\frac{2\ln t}{n_a}}\Big).
$$

The second term is the half-width of a confidence interval (Hoeffding). An arm is chosen either because it's good or because we know little about it. In both cases the choice pays off: we earn something, or we learn something.

**Why the regret is logarithmic.** Suppose that all the confidence intervals hold. If the bad arm $a$ is chosen, its upper limit is at least that of the best arm, which is at least $\mu^*$. So $\mu_a+2\sqrt{2\ln t/n_a}\ge\hat\mu_a+\sqrt{2\ln t/n_a}\ge\mu^*$, hence $n_a\le8\ln t/\Delta_a^2$. An arm with a gap $\Delta_a$ is pulled at most that often, plus a constant number of times for the rare failures of the intervals. The total regret is about $\sum_a\frac{8\ln T}{\Delta_a}$. Lai and Robbins (1985) showed that no reasonable method can do better than logarithmic.

**Thompson sampling** (1933!) is Bayesian. Keep a posterior for each mean. In each round draw *one* sample from each, and pull the arm with the largest. An arm is therefore chosen with the probability that it is the best one, given what we know. For yes/no rewards the posterior is a Beta distribution (Chapter 14). It's simple, handles delayed answers well, and in practice it's often better than UCB.

**Contextual bandits.** Often we know something about the user or the sample, $\mathbf x_t$. Assume $\mathbb E[r\mid\mathbf x,a]=\mathbf x^\top\boldsymbol\theta_a$. Ridge regression for each arm gives an estimate and an uncertainty $\sqrt{\mathbf x^\top\mathbf A_a^{-1}\mathbf x}$, and the optimistic choice is **LinUCB**. This is reinforcement learning (Chapter 25) without a consequence for the next state.

Bayesian optimisation (Chapter 15) is a bandit problem, too, with infinitely many arms whose rewards are related by a kernel. *Successive halving* for hyperparameters is another one: start many runs, stop the worse half, and give the others twice the budget.

---

## 53.5 What would have happened?

A new policy $\pi$ should be tested without users having to suffer from it. We have only the log of the old policy $\pi_0$: $(\mathbf x_t,a_t,r_t)$ and the probability $\pi_0(a_t\mid\mathbf x_t)$ with which it chose. **Inverse propensity scoring**:

$$
\hat V(\pi)=\frac1T\sum_t\frac{\pi(a_t\mid\mathbf x_t)}{\pi_0(a_t\mid\mathbf x_t)}\,r_t .
$$

It's unbiased, because $\sum_a\pi_0(a)\frac{\pi(a)}{\pi_0(a)}r(a)=\sum_a\pi(a)r(a)$, provided the old policy gave every action that the new one uses a positive probability. The price is variance: rare actions get large weights. The *doubly robust* estimator combines the weights with a model of the reward, exactly as in Chapter 29.

The practical lesson: **write down the probabilities** when you deploy a system. Without them, the log is nearly worthless afterwards.

---

## 53.6 Code lab

```python
import numpy as np

rng = np.random.default_rng(0)

# 1) experts in two worlds
T, N = 5000, 10
def play(eta, world):
    w = np.zeros(N); ours = 0.0
    for t in range(T):
        p = np.exp(-eta * (w - w.min())); p /= p.sum()
        if world == "enemy":
            loss = np.zeros(N); loss[np.argmax(p)] = 1.0           # punish the expert whom we trust most
        else:
            loss = (rng.random(N) < np.where(np.arange(N) == 7, 0.4, 0.5)).astype(float)   # expert 7 is better
        ours += p @ loss; w += loss
    return ours - w.min()
best = np.sqrt(8 * np.log(N) / T)
for eta in (best / 50, best, 5.0):
    print(f"eta {eta:.4f}: regret against an enemy {play(eta, 'enemy'):7.1f}, in a random world {play(eta, 'random'):7.1f}")
print(f"guarantee for eta {best:.4f} in every world: {np.sqrt(T / 2 * np.log(N)):.1f}")

# 2) bandits with yes/no rewards
means = np.array([0.30, 0.35, 0.40, 0.45, 0.50]); T, A = 10000, 5
def bandit(rule, rng):
    n, s, regret, at = np.zeros(A), np.zeros(A), 0.0, []
    for t in range(1, T + 1):
        if rule == "Thompson":
            a = np.argmax(rng.beta(1 + s, 1 + n - s))
        elif t <= A:
            a = t - 1
        elif rule == "greedy":
            a = np.argmax(s / n)
        elif rule == "epsilon":
            a = rng.integers(A) if rng.random() < 0.1 else np.argmax(s / n)
        else:
            a = np.argmax(s / n + np.sqrt(2 * np.log(t) / n))
        n[a] += 1; s[a] += rng.random() < means[a]
        regret += means.max() - means[a]
        if t in (1000, 5000, 10000): at.append(regret)
    return at
for rule in ("greedy", "epsilon", "UCB", "Thompson"):
    r = np.mean([bandit(rule, np.random.default_rng(k)) for k in range(20)], 0)
    print(f"{rule:9s} regret after 1000 / 5000 / 10000 rounds: " + " / ".join(f"{v:.0f}" for v in r))

# 3) judging a new policy from old data
n = 20000
x = rng.random(n)                                             # one property of the user
reward = lambda x, a: np.where(a == 1, x, 0.5)                # action 1 is good for large x
p0 = np.where(x > 0.5, 0.2, 0.8)                              # the old policy usually chose the wrong one
a = (rng.random(n) < p0).astype(int)
r = (rng.random(n) < reward(x, a)).astype(float)
new = (x > 0.5).astype(int)
prob = np.where(a == 1, p0, 1 - p0)
w = (a == new) / prob
truth = np.mean(np.where(x > 0.5, x, 0.5))
print(f"old policy {r.mean():.3f}; new policy: true {truth:.3f}, from the log with weights {np.mean(w * r):.3f} "
      f"± {np.std(w * r) / np.sqrt(n):.3f}")
```

**What you should see.** With the right $\eta$ the regret stays below the guarantee in both worlds. A tiny learning rate gives the enemy no target but learns too slowly in the random world. A large one is excellent in the random world, but it jumps from expert to expert, and the enemy exploits that. Only the middle one is safe in both. In the bandit problem the greedy rule often gets stuck with a bad arm, and its regret grows linearly. That of $\varepsilon$-greedy does so, too, with a smaller slope. UCB is so careful that it is still behind after 10,000 rounds, although its curve flattens. Thompson sampling is best here. In the third part the log of a *bad* policy is enough to predict the value of a good one.

---

## 53.7 Worked problems

**P1.** *You don't know $T$ in advance. How do you choose $\eta$?* With the **doubling trick**: play in blocks of length $1,2,4,\dots,2^m$, and restart with the right $\eta$ in each. The regrets add up to $\sum_{k\le m}c\sqrt{2^k}\le c\,\frac{\sqrt2}{\sqrt2-1}\sqrt T$: a constant factor of 3.4. In practice $\eta_t\propto1/\sqrt t$ is simpler and better.

**P2.** *Two arms with a gap $\Delta$. How many pulls are needed to find the better one with an error probability of $\delta$?* Pull each arm $n$ times. By Hoeffding's inequality for the $n$ differences, which lie in $[-1,1]$: $P(\text{difference}\le0)\le e^{-n\Delta^2/2}$. So $n=\frac{2\ln(1/\delta)}{\Delta^2}$ per arm. Half the gap costs four times the data. That's the arithmetic of A/B tests.

**P3.** *Why is a bandit algorithm sometimes better than an A/B test, and sometimes worse?* An A/B test gives both variants 50 % until the end, and so it wastes half of the traffic on the worse one. A bandit moves the traffic early. But it knows little about the worse arm, its data are collected adaptively (ordinary confidence intervals are wrong), and it confuses itself if the rewards change with the time of day. For a lasting decision with a clean estimate of the effect, take the test. For many short-lived choices, take the bandit.

---

## 53.8 Quiz

**Q1 (single).** Regret compares our loss with

- (A) the best sequence of actions (B) the best single action in hindsight (C) random guessing (D) the loss of the previous round

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Against the best *sequence* no guarantee is possible: whoever changes in every round can always be right.
</details>

**Q2 (single).** The number of experts grows from 10 to 1000. The regret bound grows by the factor

- (A) 100 (B) 10 (C) about 1.7 (D) 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $\sqrt{\ln1000/\ln10}=\sqrt3\approx1.73$.
</details>

**Q3 (multiple).** Why does the UCB rule prefer an arm?

- (A) Its average is high. (B) It has been pulled only a few times. (C) It was pulled last. (D) Its variance is known to be small.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.** The sum of the average and the width of the interval decides.
</details>

**Q4 (single).** What is the probability that Thompson sampling chooses arm $a$?

- (A) $1/A$ (B) The posterior probability that $a$ is the best (C) Proportional to its average (D) 1 for the best, 0 for the others

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** One draws a possible world from the posterior and acts optimally in it.
</details>

**Q5 (multiple).** Inverse propensity scoring fails or becomes unusable if

- (A) the old policy never took an action that the new one takes (B) the probabilities weren't recorded and can't be reconstructed (C) the new policy equals the old one (D) some of the probabilities are tiny

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** In case (C) all the weights are 1, and one gets the ordinary average.
</details>

**Q6 (single).** The online-to-batch argument shows for SGD with one pass that

- (A) the training error is zero (B) the averaged weights have an excess risk of the order $1/\sqrt T$ for convex losses (C) deep networks generalise (D) a second pass is harmful

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Convexity is needed twice: in the regret bound and for the average. For deep networks the argument doesn't apply.
</details>

---

## 53.9 Projects

!!! example "Project 53.1 — A bandit in the laboratory"
    You may synthesise 60 samples from a grid of 500 recipes (use a published data set as the "laboratory"). Compare random search, UCB with a Gaussian process, Thompson sampling and successive halving with noisy, cheap pre-tests. Report the best sample found after 20, 40 and 60 trials, averaged over 50 starts, with confidence intervals.

!!! example "Project 53.2 — Bandits in a changing world"
    Let the means of the arms change slowly, or jump suddenly. Show that UCB fails. Repair it with a sliding window or with discounted counts, and find out how the best window length depends on the speed of the change.

---

## 53.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Exploration with large neural networks** | Ensembles and last-layer posteriors for Thompson sampling | NeurIPS, RLC |
| **Valid statistics from adaptive data** | Weighted estimators, always-valid confidence sequences | Annals of Statistics, JASA |
| **Preference feedback** (duelling bandits) for language models | Active choice of the comparisons in RLHF | ICML, ACL |

---

## 53.11 Summary

* Regret: compete with the best fixed choice, without assumptions about the data.
* Exponential weights: $\sqrt{T\ln N/2}$. Online gradient descent: $DG\sqrt T$. SGD follows from it.
* Bandits see only their own reward: UCB is optimistic, Thompson draws from the posterior; both have logarithmic regret.
* Log the probabilities, and you can test a new policy with old data.
