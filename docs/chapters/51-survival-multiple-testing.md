# Chapter 51 — Time until an event, and many tests at once

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Explain censoring, and why leaving censored cases out gives wrong answers.
    2. Derive the Kaplan–Meier estimator as a maximum-likelihood estimate.
    3. Write down Cox's proportional-hazards model and derive its partial likelihood.
    4. Evaluate survival models with the concordance index.
    5. Control the family-wise error rate and the false discovery rate, and prove the Holm procedure.

**Prerequisites:** Chapters 4, 6, 9.

---

## 51.1 Censored data

How long does a battery last? When does a customer leave? How long does a patient live after the treatment? The answer is a time $T$. When the study ends, some batteries still work. For them we know only $T>c$: the observation is **censored**.

Two obvious shortcuts are wrong. *Leaving out* the censored cases drops the long-lived ones, and the average is too small. *Treating the end of the study as the event* makes it too small as well. Both errors grow with the share of censored cases.

For each case we record $(t_i,\delta_i)$: the time of the event ($\delta_i=1$) or of the last observation ($\delta_i=0$). Three functions describe $T$:

- the **survival function** $S(t)=P(T>t)$,
- the density $f(t)=-S'(t)$,
- the **hazard** $h(t)=\lim_{\varepsilon\to0}P(t<T\le t+\varepsilon\mid T>t)/\varepsilon=f(t)/S(t)$: the risk *now*, for those who are still there.

From $h=-S'/S=-(\log S)'$ follows $S(t)=\exp\big(-\int_0^th\big)$. A constant hazard gives the exponential distribution: no memory. A rising hazard describes wear, a falling one the failures of early days.

**The likelihood.** If the reason for the censoring has nothing to do with the future of the case (*independent censoring*), an event contributes $f(t_i)$, and a censored case $S(t_i)$:

$$
L=\prod_if(t_i)^{\delta_i}S(t_i)^{1-\delta_i}=\prod_ih(t_i)^{\delta_i}S(t_i).
$$

For a constant hazard $h$: $\log L=\sum_i(\delta_i\log h-ht_i)$, so $\hat h=\sum\delta_i/\sum t_i$. That is the number of *events* divided by the *total time of observation*. Censored cases count in the denominator only.

---

## 51.2 The Kaplan–Meier estimator

Without a formula for $h$ we let the data speak. Let $t_{(1)}<t_{(2)}<\dots$ be the times at which events happen, $d_j$ the number of events at $t_{(j)}$, and $r_j$ the number **at risk** just before: not yet failed and not yet censored. To survive $t_{(j)}$, one must have survived all the earlier times and then this one:

$$
\hat S(t)=\prod_{j:\,t_{(j)}\le t}\Big(1-\frac{d_j}{r_j}\Big).
$$

**It's a maximum-likelihood estimate.** Put the whole risk on the event times, with the conditional probability $q_j$ to fail at $t_{(j)}$. The likelihood is $\prod_jq_j^{d_j}(1-q_j)^{r_j-d_j}$: independent binomial factors. The maximum is $\hat q_j=d_j/r_j$. $\square$

Its variance is approximately (Greenwood) $\hat S(t)^2\sum_{t_{(j)}\le t}\frac{d_j}{r_j(r_j-d_j)}$. The curve becomes unreliable on the right, where few are still at risk. A good figure therefore prints the numbers at risk under the axis.

**Are two groups different?** At every event time compare the observed number of events in group 1 with the expected one, $d_jr_{1j}/r_j$. The sum of the differences, divided by its standard deviation, is the **log-rank test**.

---

## 51.3 Cox's proportional hazards

How do properties $\mathbf x$ change the risk? Cox (1972) assumed that they *multiply* it:

$$
h(t\mid\mathbf x)=h_0(t)\,e^{\boldsymbol\beta^\top\mathbf x}.
$$

$h_0$ is an unknown function common to all. $e^{\beta_j}$ is the **hazard ratio**: the factor by which the risk changes if $x_j$ grows by 1. The trick is that $\boldsymbol\beta$ can be estimated without ever knowing $h_0$.

**The partial likelihood.** At time $t_i$ somebody has an event. Given that *exactly one* of those at risk has it, what is the probability that it's case $i$?

$$
\frac{h_0(t_i)e^{\boldsymbol\beta^\top\mathbf x_i}}{\sum_{k:\,t_k\ge t_i}h_0(t_i)e^{\boldsymbol\beta^\top\mathbf x_k}}=\frac{e^{\boldsymbol\beta^\top\mathbf x_i}}{\sum_{k:\,t_k\ge t_i}e^{\boldsymbol\beta^\top\mathbf x_k}} .
$$

$h_0$ cancels. Multiply over all the events and take the logarithm:

$$
\ell(\boldsymbol\beta)=\sum_{i:\,\delta_i=1}\Big(\boldsymbol\beta^\top\mathbf x_i-\log\sum_{k:\,t_k\ge t_i}e^{\boldsymbol\beta^\top\mathbf x_k}\Big).
$$

Every term is a softmax: "who of those still there is next?" The function is concave (minus a log-sum-exp of linear functions), so Newton's method finds the maximum. The gradient is a sum of *observed minus expected* properties: $\sum_{\delta_i=1}\big(\mathbf x_i-\bar{\mathbf x}_i(\boldsymbol\beta)\big)$, where $\bar{\mathbf x}_i$ is the average over those at risk, weighted with their risk.

Replace $\boldsymbol\beta^\top\mathbf x$ by a neural network, and you have "DeepSurv". Nothing else changes.

**Check the assumption.** Proportional means: the ratio of two hazards never changes. If a treatment harms at first and helps later, the curves cross, and one number can't describe that.

**Evaluation: the concordance index.** Among all pairs for which we know who had the event first, what fraction does the model order correctly? 0.5 is guessing, 1 is perfect. Like the AUC (Chapter 7) it looks only at the order. For the probabilities themselves use the Brier score at fixed times.

---

## 51.4 Testing thousands of hypotheses

A gene study tests 20,000 genes at the level 5 %. Even if no gene matters, about 1000 will be "significant". The same happens if you compare 40 variants of a model with the baseline.

| | not rejected | rejected |
|---|---|---|
| null hypothesis true | ✓ | $V$: false discoveries |
| null hypothesis false | missed | true discoveries |

Let $R$ be the number of all rejections. Two goals:

- **Family-wise error rate**, $\mathrm{FWER}=P(V\ge1)$: not a single false alarm. Suitable if every claim is expensive.
- **False discovery rate**, $\mathrm{FDR}=\mathbb E[V/\max(R,1)]$: at most a certain *share* of the discoveries is false. Suitable if the discoveries are candidates for the next experiment.

**Bonferroni.** Reject if $p_i\le\alpha/m$. By the union bound $P(V\ge1)\le m_0\,\alpha/m\le\alpha$.

**Holm** (1979) is always at least as powerful. Sort the $p$-values. Compare the smallest one with $\alpha/m$, the next one with $\alpha/(m-1)$, and so on. Stop at the first failure.

*Proof that $\mathrm{FWER}\le\alpha$.* Let $m_0$ be the number of true null hypotheses. Consider the *first* true one that is rejected, at step $j$. Before it only false ones were rejected, so $j-1\le m-m_0$, and thus $m-j+1\ge m_0$. Its $p$-value is at most $\alpha/(m-j+1)\le\alpha/m_0$. But the probability that any of the $m_0$ true hypotheses has a $p$-value $\le\alpha/m_0$ is at most $\alpha$ (union bound). $\square$ No independence was needed.

**Benjamini–Hochberg** (1995) controls the FDR at the level $q$: find the largest $k$ with $p_{(k)}\le qk/m$, and reject the $k$ smallest. For independent tests $\mathrm{FDR}\le q\,m_0/m$. The idea: if you reject everything up to a threshold $s$, you expect about $ms$ false ones, and you have $R(s)$ in total. BH takes the largest threshold with $ms/R(s)\le q$.

---

## 51.5 Code lab

```python
import numpy as np

rng = np.random.default_rng(1)

# 1) censoring and Kaplan-Meier
n = 500
T = rng.exponential(10, n)                                   # true mean 10
C = rng.uniform(0, 20, n)                                    # end of the observation
t, event = np.minimum(T, C), T <= C
print(f"censored: {1 - event.mean():.0%}")
print(f"mean without the censored cases {t[event].mean():.2f}, treating censoring as an event {t.mean():.2f}, "
      f"events / total time {t.sum() / event.sum():.2f}  (truth 10)")

def kaplan_meier(t, event, at):
    S = 1.0
    for s in np.unique(t[event]):
        if s > at:
            break
        S *= 1 - np.sum((t == s) & event) / np.sum(t >= s)
    return S
for at in (5, 10, 15):
    print(f"  S({at:2d}): Kaplan-Meier {kaplan_meier(t, event, at):.3f}, true {np.exp(-at / 10):.3f}")

# 2) Cox regression with Newton's method
n, beta_true = 800, np.array([0.8, -0.5, 0.0])
X = rng.normal(size=(n, 3))
T = (rng.exponential(1, n) / np.exp(X @ beta_true)) ** 0.5     # baseline hazard 2t: unknown to the model
C = rng.exponential(1.5, n)
t, event = np.minimum(T, C), T <= C
order = np.argsort(-t); X, t, event = X[order], t[order], event[order]   # longest first: at risk = everybody before
beta = np.zeros(3)
for step in range(20):
    w = np.exp(X @ beta)
    s0 = np.cumsum(w)
    s1 = np.cumsum(w[:, None] * X, 0)
    s2 = np.cumsum(w[:, None, None] * X[:, :, None] * X[:, None, :], 0)
    mean = s1 / s0[:, None]
    grad = (X - mean)[event].sum(0)
    info = (s2 / s0[:, None, None] - mean[:, :, None] * mean[:, None, :])[event].sum(0)
    delta = np.linalg.solve(info, grad); beta += delta
    if np.abs(delta).max() < 1e-10:
        break
se = np.sqrt(np.diag(np.linalg.inv(info)))
print("Cox:", ", ".join(f"{b:+.2f} ± {s:.2f}" for b, s in zip(beta, se)), " true", beta_true, f" ({step + 1} steps)")

risk = X @ beta
good = total = 0
for i in np.flatnonzero(event):
    later = t > t[i]
    good += np.sum(risk[i] > risk[later]); total += later.sum()
print(f"concordance index {good / total:.3f}")

# 3) many tests: 900 true null hypotheses and 100 real effects
def reject(p, method, a=0.05):
    m = len(p); o = np.argsort(p); s = p[o]; out = np.zeros(m, bool)
    if method == "none": return p <= a
    if method == "Bonferroni": return p <= a / m
    if method == "Holm":
        ok = s <= a / (m - np.arange(m)); k = m if ok.all() else np.argmin(ok)
    if method == "BH":
        ok = np.flatnonzero(s <= a * np.arange(1, m + 1) / m); k = ok[-1] + 1 if len(ok) else 0
    out[o[:k]] = True
    return out

from math import erfc
res = {k: [] for k in ("none", "Bonferroni", "Holm", "BH")}
for rep in range(200):
    z = rng.normal(size=1000); z[900:] += 3.5
    p = np.array([erfc(abs(v) / np.sqrt(2)) for v in z])
    for k in res:
        r = reject(p, k); V, R = r[:900].sum(), r.sum()
        res[k].append((V >= 1, V / max(R, 1), r[900:].mean()))
for k, v in res.items():
    a = np.mean(v, 0)
    print(f"{k:10s} FWER {a[0]:.2f}, FDR {a[1]:.3f}, real effects found {a[2]:.0%}")
```

**What you should see.** Both shortcuts give a mean far below 10, and the correct formula comes close. Cox's method finds the coefficients although it never learned that the baseline hazard was $2t$. In the last table "no correction" finds most of the effects, but a third of its discoveries are false. Bonferroni and Holm avoid false alarms and miss more than half. Benjamini–Hochberg lies in between and keeps its promise of 5 %.

---

## 51.6 Worked problems

**P1.** *Five machines: failures after 2, 5 and 7 months, censored after 3 and 8 months. Calculate $\hat S$.*
At 2: 5 at risk, factor $4/5$. At 5: the machine censored at 3 has left, 3 at risk, factor $2/3$. At 7: 2 at risk, factor $1/2$. So $\hat S=0.8,\ 0.533,\ 0.267$. The censored machine at 3 made no step, but it changed the size of the later ones.

**P2.** *Show that the Cox gradient vanishes at $\boldsymbol\beta=0$ exactly if the averages agree.* For $\boldsymbol\beta=0$ all the weights are 1, and the gradient is $\sum_{\delta_i=1}(\mathbf x_i-\bar{\mathbf x}_i)$ with the plain average over those at risk. For one yes/no variable this is the numerator of the log-rank test: observed minus expected events. So the log-rank test is the *score test* of Cox's model.

**P3.** *You try 20 model variants on the same test set and report the best one, with $p=0.01$ against the baseline. What do you say about it?* With Bonferroni the corrected value is $20\cdot0.01=0.2$: no evidence. Better: choose on a validation set and use the test set once (Chapter 7). Then no correction is needed.

---

## 51.7 Quiz

**Q1 (single).** A customer is still active at the end of the study. His contribution to the likelihood is

- (A) $f(t)$ (B) $S(t)$ (C) $h(t)$ (D) nothing

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** We know only that the event comes later than $t$, and the probability of that is $S(t)$.
</details>

**Q2 (multiple).** Which quantities does the partial likelihood of Cox's model depend on?

- (A) The order of the times (B) The exact distances between the event times (C) The properties of those at risk (D) The baseline hazard

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.** Stretching the time axis changes neither the order nor who is at risk. The baseline hazard cancels.
</details>

**Q3 (single).** A hazard ratio of 0.5 for a treatment means

- (A) treated patients live twice as long (B) at each moment, the risk of those still alive is half as large (C) half of the patients are cured (D) the survival probability doubles

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It's a statement about the risk at each moment. It means $S_1(t)=S_0(t)^{0.5}$. Twice as long would follow only for a constant hazard.
</details>

**Q4 (single).** For which procedure is no independence of the tests needed to control the FWER?

- (A) Only Bonferroni (B) Bonferroni and Holm (C) Neither (D) Benjamini–Hochberg

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Both proofs use only the union bound. BH controls a different quantity.
</details>

**Q5 (multiple).** 200 discoveries were made with BH at $q=10\,\%$. Which statements are justified?

- (A) On average over many such studies, at most about 10 % of the discoveries are false. (B) Each single discovery is false with a probability of at most 10 %. (C) About 20 false ones are to be expected. (D) At least one is certainly false.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C** (as an expectation and an upper estimate). (B) is wrong: the discoveries with the largest $p$-values are less reliable than the others. Nothing is certain.
</details>

**Q6 (single).** Censored patients left the study *because they felt worse*. What happens to the Kaplan–Meier curve?

- (A) Nothing (B) It's too optimistic (C) It's too pessimistic (D) It can't be calculated

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The estimator assumes that those who left had the same risk as those who stayed. Here theirs was higher, and the remaining ones look too healthy.
</details>

---

## 51.8 Projects

!!! example "Project 51.1 — When does the hard disk fail?"
    Use the public drive statistics of a storage provider, or simulated data with wear. Fit Kaplan–Meier curves for each model, a Cox model with daily sensor values, and a gradient-boosted version. Evaluate with the concordance index and with calibration at 30 days. Pay attention to time: train on the past, test on the future.

!!! example "Project 51.2 — The honest leaderboard"
    Take the results of 30 methods on 20 data sets from a published benchmark. Test each method against the baseline, correct with Holm and with BH, and find out how many claims of "significantly better" survive. Then simulate how large a benchmark must be to detect an improvement of 0.5 points.

---

## 51.9 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Calibrated individual survival curves** | Conformal methods for censored data, proper scoring rules | JRSS B, NeurIPS |
| **Competing risks and several states** with neural networks | Multi-state models, neural ODEs for hazards | ML4H, Biometrics |
| **Testing while the data arrive** | E-values and always-valid $p$-values, online FDR control | Annals of Statistics, ICML |

---

## 51.10 Summary

* Censored cases carry information: they count as "at risk" until they leave.
* Kaplan–Meier multiplies conditional survival probabilities. Cox compares, at each event, who it could have been.
* The concordance index measures the order, the Brier score the probabilities.
* Bonferroni and Holm avoid any false alarm; Benjamini–Hochberg limits their share.
