# Chapter 52 — Hidden states over time: HMMs, Kalman and particle filters

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Write a hidden Markov model as a graphical model, and derive the forward, backward and Viterbi recursions.
    2. Learn its parameters with EM (Baum–Welch), and work with logarithms or scaling.
    3. Derive the Kalman filter line by line from Gaussian conditioning.
    4. Explain smoothing, and why it's better than filtering.
    5. Implement a particle filter for nonlinear problems, and recognise the collapse of the weights.

**Prerequisites:** Chapters 4, 12, 14.

---

## 52.1 One picture for all of them

Something changes with time, and we can't see it directly: the true position of an aircraft, the phase of an illness, the word that was meant by a sound. We see only noisy traces. The model has two parts:

$$
\mathbf z_1\to\mathbf z_2\to\mathbf z_3\to\cdots\quad\text{(hidden)},\qquad \mathbf z_t\to\mathbf x_t\quad\text{(observed)},
$$

$$
p(\mathbf z_{1:T},\mathbf x_{1:T})=p(\mathbf z_1)\prod_{t=2}^Tp(\mathbf z_t\mid\mathbf z_{t-1})\prod_{t=1}^Tp(\mathbf x_t\mid\mathbf z_t).
$$

The hidden states form a Markov chain: given the present, the future doesn't depend on the past. The observations themselves are *not* a Markov chain, and they remember a lot.

Four questions, always the same:

| Name | Question | Use |
|---|---|---|
| Filtering | $p(\mathbf z_t\mid\mathbf x_{1:t})$ | Where am I now? |
| Prediction | $p(\mathbf z_{t+k}\mid\mathbf x_{1:t})$ | Where shall I be? |
| Smoothing | $p(\mathbf z_t\mid\mathbf x_{1:T})$ | Where was I, seen from today? |
| Likelihood | $p(\mathbf x_{1:T})$ | How well does the model fit? |

If the states are discrete, it's a **hidden Markov model**. If everything is linear and Gaussian, it's the **Kalman filter**. For everything else there are approximations such as **particles**. The recursion behind it is one and the same:

$$
\underbrace{p(\mathbf z_t\mid\mathbf x_{1:t-1})}_{\text{predict}}=\int p(\mathbf z_t\mid\mathbf z_{t-1})\,p(\mathbf z_{t-1}\mid\mathbf x_{1:t-1})\,d\mathbf z_{t-1},\qquad
\underbrace{p(\mathbf z_t\mid\mathbf x_{1:t})}_{\text{correct}}\propto p(\mathbf x_t\mid\mathbf z_t)\,p(\mathbf z_t\mid\mathbf x_{1:t-1}).
$$

---

## 52.2 Hidden Markov models

Let there be $K$ states, the start probabilities $\pi_k$, the transitions $A_{jk}=P(z_t=k\mid z_{t-1}=j)$ and the emissions $b_k(\mathbf x)=p(\mathbf x\mid z=k)$. Summing over all $K^T$ paths is hopeless. But the sum can be reordered.

**Forward.** Define $\alpha_t(k)=p(\mathbf x_{1:t},z_t=k)$. Then

$$
\alpha_1(k)=\pi_kb_k(\mathbf x_1),\qquad \alpha_t(k)=b_k(\mathbf x_t)\sum_j\alpha_{t-1}(j)A_{jk},\qquad p(\mathbf x_{1:T})=\sum_k\alpha_T(k).
$$

The cost is $O(TK^2)$ instead of $O(K^T)$.

**Backward.** With $\beta_t(k)=p(\mathbf x_{t+1:T}\mid z_t=k)$: $\beta_T=1$ and $\beta_t(j)=\sum_kA_{jk}b_k(\mathbf x_{t+1})\beta_{t+1}(k)$. Smoothing follows from both:

$$
\gamma_t(k)=P(z_t=k\mid\mathbf x_{1:T})=\frac{\alpha_t(k)\beta_t(k)}{p(\mathbf x_{1:T})}.
$$

**Viterbi.** For the single most probable *path* replace the sum by a maximum and remember where it came from. This isn't the same as taking the most probable state at each time: a sequence of the individually best states may contain a forbidden transition.

**Underflow.** $\alpha_t$ falls exponentially, and after a few hundred steps it's 0 in floating-point numbers. Normalise $\alpha_t$ in each step and keep the factors $c_t$. Then $\log p(\mathbf x_{1:T})=\sum_t\log c_t$.

**Learning: Baum–Welch.** It's EM (Chapter 12). The E-step calculates $\gamma_t(k)$ and the expected transitions $\xi_t(j,k)\propto\alpha_{t-1}(j)A_{jk}b_k(\mathbf x_t)\beta_t(k)$. The M-step counts: $A_{jk}\leftarrow\sum_t\xi_t(j,k)\big/\sum_{t}\sum_{k'}\xi_t(j,k')$, and the parameters of the emissions become averages weighted with $\gamma_t(k)$.

**The limits.** In a state with self-transition $a$ the chain stays for a geometrically distributed time: the most probable duration is always 1 step. Real phases aren't like that. Semi-Markov models give each state a distribution for its duration. And one of $K$ states can remember only $\log_2K$ bits of the past. That's what recurrent networks and state-space models improve (Chapter 19).

---

## 52.3 The Kalman filter

Now the states are vectors, and everything is linear and Gaussian:

$$
\mathbf z_t=\mathbf F\mathbf z_{t-1}+\boldsymbol\varepsilon_t,\ \boldsymbol\varepsilon_t\sim\mathcal N(0,\mathbf Q),\qquad
\mathbf x_t=\mathbf H\mathbf z_t+\boldsymbol\eta_t,\ \boldsymbol\eta_t\sim\mathcal N(0,\mathbf R).
$$

Gaussians stay Gaussians, so mean $\mathbf m$ and covariance $\mathbf P$ are all we need.

**Predict.** A linear map and additional noise: $\ \mathbf m^-=\mathbf F\mathbf m,\quad \mathbf P^-=\mathbf F\mathbf P\mathbf F^\top+\mathbf Q$.

**Correct.** State and measurement are jointly Gaussian, with $\operatorname{Cov}(\mathbf z,\mathbf x)=\mathbf P^-\mathbf H^\top$ and $\operatorname{Cov}(\mathbf x)=\mathbf H\mathbf P^-\mathbf H^\top+\mathbf R=:\mathbf S$. Insert this into the rule for conditioning (Chapter 4):

$$
\mathbf K=\mathbf P^-\mathbf H^\top\mathbf S^{-1},\qquad \mathbf m=\mathbf m^-+\mathbf K(\mathbf x-\mathbf H\mathbf m^-),\qquad \mathbf P=(\mathbf I-\mathbf K\mathbf H)\mathbf P^- .
$$

$\mathbf K$ is the **Kalman gain**. In one dimension with $H=1$: $K=\frac{P^-}{P^-+R}$. If the measurement is much better than the prediction ($R\ll P^-$), $K\approx1$: believe the measurement. In the opposite case stay with the prediction. Notice that $\mathbf P$ doesn't depend on the measured values: the uncertainty is known in advance.

**Smoothing** (Rauch, Tung and Striebel) runs backwards and lets later measurements correct earlier states: with $\mathbf G=\mathbf P_t\mathbf F^\top(\mathbf P^-_{t+1})^{-1}$,

$$
\mathbf m^s_t=\mathbf m_t+\mathbf G(\mathbf m^s_{t+1}-\mathbf m^-_{t+1}),\qquad \mathbf P^s_t=\mathbf P_t+\mathbf G(\mathbf P^s_{t+1}-\mathbf P^-_{t+1})\mathbf G^\top .
$$

**Nonlinear problems.** The *extended* Kalman filter linearises around the current estimate, the *unscented* one sends a few well-chosen points through the function. Both keep a single bell curve. If the truth has two humps (is the robot in this corridor or in the other one, which looks the same?), they fail.

**A link to Chapter 15.** A Gaussian process in time with a Matérn kernel *is* a Kalman model. So GP regression on a time series costs $O(n)$ instead of $O(n^3)$.

---

## 52.4 Particle filters

If no formula helps, represent the distribution by a crowd of samples. Every particle is a hypothesis "the state is $\mathbf z^{(i)}$".

1. **Move** each particle with the dynamics: $\mathbf z_t^{(i)}\sim p(\mathbf z_t\mid\mathbf z_{t-1}^{(i)})$.
2. **Weigh** it by how well it explains the measurement: $w^{(i)}\propto p(\mathbf x_t\mid\mathbf z_t^{(i)})$.
3. **Resample**: draw $N$ particles with these probabilities. Good hypotheses are copied, bad ones die.

Without step 3 after a short time a single particle has nearly all the weight. The **effective sample size** $1/\sum_iw_i^2$ measures that; resample when it falls below $N/2$, for example. As a by-product, the averages of the unnormalised weights give an unbiased estimate of the likelihood.

The price: the necessary number of particles grows exponentially with the dimension of the state. In five dimensions a particle filter is excellent, in 5000 useless. Weather services therefore use *ensemble* Kalman filters, which estimate covariances from about a hundred simulations.

---

## 52.5 Code lab

```python
import numpy as np

rng = np.random.default_rng(3)

# 1) a hidden Markov model: calm and stormy days, learned from the data
K, T = 2, 1500
A = np.array([[0.97, 0.03], [0.10, 0.90]]); mu = np.array([0.0, 2.0]); sd = np.array([1.0, 1.0])
z = [0]
for t in range(1, T):
    z.append(rng.choice(K, p=A[z[-1]]))
z = np.array(z); x = rng.normal(mu[z], sd[z])

def emissions(x, mu, sd):
    return np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))

def forward_backward(B, A, pi):
    T, K = B.shape
    a, b, c = np.zeros((T, K)), np.ones((T, K)), np.zeros(T)
    for t in range(T):
        p = pi if t == 0 else a[t - 1] @ A
        a[t] = p * B[t]; c[t] = a[t].sum(); a[t] /= c[t]
    for t in range(T - 2, -1, -1):
        b[t] = A @ (B[t + 1] * b[t + 1]) / c[t + 1]
    return a, b, c

def viterbi(B, A, pi):
    T, K = B.shape
    score, back = np.log(pi + 1e-300) + np.log(B[0]), np.zeros((T, K), int)
    for t in range(1, T):
        s = score[:, None] + np.log(A)
        back[t] = s.argmax(0); score = s.max(0) + np.log(B[t])
    path = [int(score.argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return np.array(path[::-1])

A_, mu_, sd_, pi_ = np.array([[0.8, 0.2], [0.2, 0.8]]), np.array([-0.5, 1.0]), np.ones(2), np.ones(2) / 2
for it in range(200):
    B = emissions(x, mu_, sd_); a, b, c = forward_backward(B, A_, pi_)
    g = a * b
    xi = a[:-1, :, None] * A_[None] * (B[1:] * b[1:] / c[1:, None])[:, None, :]
    A_ = xi.sum(0) / xi.sum((0, 2))[:, None]; pi_ = g[0]
    mu_ = (g * x[:, None]).sum(0) / g.sum(0); sd_ = np.sqrt((g * (x[:, None] - mu_) ** 2).sum(0) / g.sum(0))
print("learned transitions", A_.round(3).tolist(), " means", mu_.round(2), " (true", A.tolist(), mu, ")")
B = emissions(x, mu_, sd_); a, b, c = forward_backward(B, A_, pi_)
acc = lambda s: (s == z).mean()
print(f"right states: threshold alone {acc((x > 1).astype(int)):.3f}, filter {acc(a.argmax(1)):.3f}, "
      f"smoother {acc((a * b).argmax(1)):.3f}, Viterbi {acc(viterbi(B, A_, pi_)):.3f}")

# 2) Kalman filter and smoother: position and speed from noisy positions
T, dt, q, r = 200, 1.0, 0.02, 3.0
F = np.array([[1, dt], [0, 1]]); H = np.array([[1.0, 0]])
Q = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]); R = np.array([[r ** 2]])
s = np.zeros((T, 2)); s[0] = [0, 1]
for t in range(1, T):
    s[t] = F @ s[t - 1] + rng.multivariate_normal([0, 0], Q)
y = s[:, 0] + r * rng.normal(size=T)
m, P = np.zeros(2), np.eye(2) * 100; ms, Ps, mp, Pp = [], [], [], []
for t in range(T):
    if t: m, P = F @ m, F @ P @ F.T + Q
    mp.append(m); Pp.append(P)
    G = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
    m, P = m + G @ (y[t] - H @ m), P - G @ H @ P
    ms.append(m); Ps.append(P)
sm = [ms[-1]]
for t in range(T - 2, -1, -1):
    J = Ps[t] @ F.T @ np.linalg.inv(Pp[t + 1])
    sm.append(ms[t] + J @ (sm[-1] - mp[t + 1]))
sm, ms = np.array(sm[::-1]), np.array(ms)
e = lambda u: np.sqrt(np.mean((u - s[:, 0]) ** 2))
print(f"position error: measurement {e(y):.2f}, filter {e(ms[:, 0]):.2f}, smoother {e(sm[:, 0]):.2f}; "
      f"speed error of the filter {np.sqrt(np.mean((ms[20:, 1] - s[20:, 1]) ** 2)):.2f}")

# 3) a particle filter for a standard nonlinear test problem
T = 100
f = lambda z, t: z / 2 + 25 * z / (1 + z ** 2) + 8 * np.cos(1.2 * t)
zt = np.zeros(T); zt[0] = rng.normal()
for t in range(1, T):
    zt[t] = f(zt[t - 1], t) + np.sqrt(10) * rng.normal()
obs = zt ** 2 / 20 + rng.normal(size=T)                       # the sign of z is invisible!
for N in (20, 200, 5000):
    p = rng.normal(size=N); est, ess = [], []
    for t in range(T):
        if t: p = f(p, t) + np.sqrt(10) * rng.normal(size=N)
        lw = -0.5 * (obs[t] - p ** 2 / 20) ** 2
        w = np.exp(lw - lw.max()); w /= w.sum()
        est.append(w @ p); ess.append(1 / np.sum(w ** 2))
        p = rng.choice(p, N, p=w)
    print(f"{N:5d} particles: error {np.sqrt(np.mean((np.array(est) - zt) ** 2)):.2f}, effective sample size {np.mean(ess):.0f}")
```

**What you should see.** EM finds the transitions without ever seeing a state. A threshold ignores the neighbouring days and is much worse than the filter, and the smoother is a little better still. The Kalman filter divides the error of the position by a factor of two or more, and it gets the *speed*, which was never measured. In the third part 20 particles aren't enough, while the step from 200 to 5000 hardly matters: the rest of the error is real ignorance, because the measurement doesn't show the sign.

---

## 52.6 Worked problems

**P1.** *Derive the steady state of the one-dimensional Kalman filter for a random walk ($F=H=1$).* In the steady state $P^-=P+Q$ and $P=\frac{P^-R}{P^-+R}$. Inserting gives $(P^-)^2-QP^--QR=0$, so $P^-=\tfrac12\big(Q+\sqrt{Q^2+4QR}\big)$. For $Q\ll R$: $P^-\approx\sqrt{QR}$ and $K\approx\sqrt{Q/R}$. The filter is then an exponential average $m\leftarrow m+K(x-m)$ with the memory $1/K=\sqrt{R/Q}$. The well-known smoothing with a fixed factor is a Kalman filter that has settled.

**P2.** *Give an example in which the best single states don't form a possible path.* Take four states and two times, and let only three paths be possible: $P(AA)=0.4$, $P(BC)=0.3$ and $P(DC)=0.3$. The best single states are $A$ at time 1 (0.4) and $C$ at time 2 (0.6). But the path $AC$ is impossible. Viterbi returns $AA$.

**P3.** *Why is the estimate of the likelihood by a particle filter unbiased, although the logarithm isn't?* Each factor $\frac1N\sum_iw^{(i)}$ is an unbiased estimate of the next conditional density, given the present particles, and resampling is unbiased, too. By induction the product is unbiased. For the logarithm Jensen's inequality applies: $\mathbb E\log\hat L\le\log\mathbb E\hat L$. So the logarithm is systematically too small, and the more so the fewer particles you use.

---

## 52.7 Quiz

**Q1 (single).** The forward algorithm costs

- (A) $O(K^T)$ (B) $O(TK)$ (C) $O(TK^2)$ (D) $O(T^2K)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** At each of $T$ steps, each of $K$ states sums over $K$ predecessors.
</details>

**Q2 (multiple).** Which statements about smoothing are true?

- (A) It uses later observations. (B) It can run in real time without any delay. (C) At the last time it agrees with filtering. (D) Its uncertainty is never larger than that of filtering.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D** (D holds for the covariance in the linear Gaussian case). For real time you need filtering, or smoothing with a fixed delay.
</details>

**Q3 (single).** In a one-dimensional Kalman filter the measurement noise $R$ is overestimated by far. The filter then

- (A) follows the measurements too closely (B) reacts too slowly (C) diverges at once (D) is unchanged

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A large $R$ gives a small gain. The filter trusts its prediction, and lags behind.
</details>

**Q4 (single).** Which quantity of the linear Kalman filter can be calculated before the first measurement?

- (A) The mean (B) The covariance and the gain (C) The likelihood (D) None

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The recursion for $\mathbf P$ contains no measured value. In practice it's an advantage, and also a warning: the filter doesn't notice by itself that the model is wrong. Watch the size of $\mathbf x-\mathbf H\mathbf m^-$.
</details>

**Q5 (multiple).** What helps against the collapse of the weights in a particle filter?

- (A) Resampling (B) More particles (C) A proposal that takes the new measurement into account (D) A measurement with much less noise

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** A very precise measurement makes it *worse*: hardly any particle hits the narrow region.
</details>

**Q6 (single).** Baum–Welch is a special case of

- (A) Gradient descent (B) EM (C) Gibbs sampling (D) Newton's method

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The hidden states are the missing data. As always with EM, the likelihood never falls, and the result may be a local maximum.
</details>

---

## 52.8 Projects

!!! example "Project 52.1 — Single-molecule traces"
    Ion channels and folding proteins jump between a few states, and one measures a noisy signal. Simulate such traces, estimate the number of states with the Bayesian information criterion (Chapter 14), and the rates with Baum–Welch. How short may a state be before it is missed?

!!! example "Project 52.2 — Sensor fusion"
    A phone has a fast, drifting acceleration sensor and a slow, noisy GPS. Write a Kalman filter that combines both, with the bias of the sensor as a part of the state. Compare it with each sensor alone, and test the calibration: does the truth lie in the 95 % region 95 % of the time?

---

## 52.9 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Deep state-space models** that quantify uncertainty | Structured matrices with Kalman-like inference, amortised smoothing | NeurIPS, ICLR |
| **Data assimilation with learned models** for weather and climate | Diffusion models as a prior, neural emulators inside ensemble filters | JAMES, ICML |
| **Particle filters in high dimensions** | Localisation, learned proposals, transport maps | SIAM/ASA JUQ, AISTATS |

---

## 52.10 Summary

* Predict, correct, repeat: one recursion for HMM, Kalman and particle filters.
* HMM: sums over paths in $O(TK^2)$; Viterbi for the best path; Baum–Welch to learn.
* Kalman: the gain weighs prediction against measurement; the smoother also uses the future.
* Particles handle any model, but only in few dimensions.
