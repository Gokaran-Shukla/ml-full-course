# Chapter 25 — Reinforcement learning

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Formalise sequential decisions as MDPs and derive the Bellman expectation and optimality equations.
    2. Prove the Bellman operator is a $\gamma$-contraction and hence that value iteration converges; prove the policy improvement theorem.
    3. Implement TD learning, SARSA and Q-learning, and explain deep Q-networks and their stabilisers.
    4. Derive the policy-gradient theorem, REINFORCE with baselines, actor–critic, GAE and PPO.
    5. Recognise model-based RL, offline RL, exploration and RL from human feedback, and scientific uses (plasma control, quantum control, molecular design, experiment planning).

**Prerequisites:** Chapters 4, 6, 16.

---

## 25.1 Markov decision processes

An MDP is $(\mathcal{S},\mathcal{A},P,R,\gamma)$: states, actions, transition kernel $P(s'\mid s,a)$, reward $R(s,a)$, discount $\gamma\in[0,1)$. A policy $\pi(a\mid s)$ induces trajectories $s_0,a_0,r_0,s_1,\dots$. The **return** $G_t=\sum_{k\ge0}\gamma^kr_{t+k}$; with $|r|\le R_{\max}$, $|G_t|\le R_{\max}/(1-\gamma)$ (geometric series), so values are finite.

Value functions: $V^\pi(s)=\mathbb{E}_\pi[G_t\mid s_t=s]$, $Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid s_t=s,a_t=a]$, and $V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$.

**Bellman expectation equation.** Split the return into first reward plus discounted rest, $G_t=r_t+\gamma G_{t+1}$, and use the Markov property:
$$
V^\pi(s)=\sum_a\pi(a\mid s)\Big[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\Big].
$$
In matrix form for finite MDPs, $\mathbf{V}^\pi=\mathbf{r}^\pi+\gamma\mathbf{P}^\pi\mathbf{V}^\pi\Rightarrow\mathbf{V}^\pi=(\mathbf{I}-\gamma\mathbf{P}^\pi)^{-1}\mathbf{r}^\pi$; the inverse exists because $\mathbf{P}^\pi$ is stochastic (spectral radius 1) and $\gamma<1$.

**Bellman optimality.** $V^\ast(s)=\max_a\big[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\ast(s')\big]$, $Q^\ast(s,a)=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_{a'}Q^\ast(s',a')$. A greedy policy with respect to $Q^\ast$ is optimal.

---

## 25.2 Dynamic programming

**Theorem (contraction).** The optimality operator $(\mathcal{T}V)(s)=\max_a[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')]$ satisfies $\|\mathcal{T}V-\mathcal{T}U\|_\infty\le\gamma\|V-U\|_\infty$.
*Proof.*
1. For any functions $f,g$ on actions, $|\max_af(a)-\max_ag(a)|\le\max_a|f(a)-g(a)|$. (If $\max f\ge\max g$ and $a^\ast$ attains $\max f$: $\max f-\max g\le f(a^\ast)-g(a^\ast)\le\max_a|f-g|$; symmetric otherwise.)
2. Apply with $f(a)=R+\gamma\sum P V$, $g(a)=R+\gamma\sum PU$: $|(\mathcal{T}V)(s)-(\mathcal{T}U)(s)|\le\gamma\max_a\left|\sum_{s'}P(s'\mid s,a)(V(s')-U(s'))\right|\le\gamma\max_a\sum_{s'}P(s'\mid s,a)\|V-U\|_\infty=\gamma\|V-U\|_\infty$.
3. Take the max over $s$. ∎
By Banach's fixed-point theorem, $\mathcal{T}$ has a unique fixed point $V^\ast$ and **value iteration** $V_{k+1}=\mathcal{T}V_k$ converges geometrically: $\|V_k-V^\ast\|_\infty\le\gamma^k\|V_0-V^\ast\|_\infty$. To reach accuracy $\varepsilon$ needs $k\approx\log(\|V_0-V^\ast\|/\varepsilon)/(1-\gamma)$ iterations (using $\log(1/\gamma)\ge1-\gamma$).

**Policy improvement theorem.** If $\pi'$ is greedy w.r.t. $Q^\pi$, then $V^{\pi'}\ge V^\pi$ everywhere.
*Proof.* $V^\pi(s)\le\max_aQ^\pi(s,a)=Q^\pi(s,\pi'(s))=\mathbb{E}[r_t+\gamma V^\pi(s_{t+1})\mid s_t=s,a_t=\pi'(s)]$. Apply the same inequality to $V^\pi(s_{t+1})$ and unroll: $V^\pi(s)\le\mathbb{E}_{\pi'}[r_t+\gamma r_{t+1}+\gamma^2V^\pi(s_{t+2})]\le\dots\le V^{\pi'}(s)$. ∎
**Policy iteration** (evaluate, then improve) therefore improves monotonically and terminates in finitely many steps for finite MDPs (finitely many deterministic policies, no repeats).

---

## 25.3 Learning from samples

Without a model, estimate values from experience.

* **Monte Carlo:** $V(s)\leftarrow V(s)+\alpha(G_t-V(s))$. Unbiased, high variance, needs complete episodes.
* **TD(0):** $V(s_t)\leftarrow V(s_t)+\alpha\,\delta_t$, $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$ (bootstrapping). Lower variance, biased early; converges for tabular $V^\pi$ under Robbins–Monro step sizes ($\sum\alpha=\infty,\sum\alpha^2<\infty$).
* **SARSA (on-policy):** $Q(s,a)\leftarrow Q+\alpha[r+\gamma Q(s',a')-Q]$ with $a'$ from the behaviour policy.
* **Q-learning (off-policy):** $Q(s,a)\leftarrow Q+\alpha[r+\gamma\max_{a'}Q(s',a')-Q]$ — a stochastic approximation of the optimality operator; converges to $Q^\ast$ in the tabular case if all pairs are visited infinitely often.

**Exploration.** ε-greedy, softmax/Boltzmann, optimism in the face of uncertainty (UCB bonuses $c\sqrt{\log t/N(s,a)}$), Thompson sampling, intrinsic curiosity rewards.

**Deep Q-networks (DQN).** Approximate $Q_\theta$ with a neural net; minimise $(r+\gamma\max_{a'}Q_{\bar\theta}(s',a')-Q_\theta(s,a))^2$. Stabilisers: **experience replay** (break temporal correlation), **target network** $\bar\theta$ updated slowly, **double Q-learning** (choose $a'$ with $Q_\theta$, evaluate with $Q_{\bar\theta}$) to reduce maximisation bias, which arises because $\mathbb{E}[\max_a\hat Q]\ge\max_a\mathbb{E}[\hat Q]$ (Jensen on the convex max). The **deadly triad** — function approximation + bootstrapping + off-policy data — can diverge.

---

## 25.4 Policy gradients

Parameterise $\pi_\theta(a\mid s)$ and maximise $J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}[G(\tau)]$.

**Policy-gradient theorem (likelihood-ratio derivation).**
1. $J=\int p_\theta(\tau)G(\tau)d\tau$ with $p_\theta(\tau)=p(s_0)\prod_t\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t)$.
2. $\nabla J=\int\nabla p_\theta\,G=\int p_\theta\nabla\log p_\theta\,G=\mathbb{E}[\nabla\log p_\theta(\tau)G(\tau)]$ (log-derivative trick).
3. $\log p_\theta(\tau)=\log p(s_0)+\sum_t\log\pi_\theta(a_t\mid s_t)+\sum_t\log P(\cdot)$; only the policy terms depend on $\theta$ — **the dynamics need not be known or differentiable**.
4. So $\nabla J=\mathbb{E}\left[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)\,G(\tau)\right]$.
5. **Causality:** an action at time $t$ cannot affect earlier rewards. For $k<t$, $\mathbb{E}[\nabla\log\pi(a_t\mid s_t)r_k]=\mathbb{E}\big[r_k\,\mathbb{E}[\nabla\log\pi(a_t\mid s_t)\mid s_t,\text{past}]\big]=0$ because $\mathbb{E}_{a\sim\pi}[\nabla\log\pi(a\mid s)]=\sum_a\nabla\pi(a\mid s)=\nabla1=0$. Hence replace $G(\tau)$ by the reward-to-go $G_t$: $\nabla J=\mathbb{E}[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)G_t]$ (REINFORCE).
6. **Baselines:** for any $b(s_t)$, $\mathbb{E}[\nabla\log\pi(a_t\mid s_t)b(s_t)]=0$ by the same identity, so subtracting $b$ keeps the gradient unbiased while reducing variance; the natural choice $b=V^\pi(s_t)$ gives the **advantage** $A=Q-V$.

**Actor–critic** learns $V_w$ (critic) by TD and updates the actor with $\delta_t$ or $\hat A_t$. **GAE** $\hat A_t=\sum_l(\gamma\lambda)^l\delta_{t+l}$ interpolates between TD ($\lambda=0$, low variance) and Monte Carlo ($\lambda=1$, low bias).

**PPO.** Maximise the clipped surrogate
$$
\mathbb{E}\left[\min\big(\rho_t\hat A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\big)\right],\qquad\rho_t=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\text{old}}(a_t\mid s_t)}.
$$
The ratio is an importance weight allowing several gradient steps on one batch; clipping removes the incentive to move $\rho$ beyond $[1-\epsilon,1+\epsilon]$, approximating a trust region (TRPO bounds the KL between successive policies, justified by a monotonic-improvement bound). PPO is the workhorse of RL from human feedback (Chapter 26).

---

## 25.5 Beyond the basics

* **Model-based RL:** learn $\hat P,\hat R$ and plan (MPC, Dyna, MuZero, Dreamer); far more sample-efficient, but model errors compound.
* **Offline RL:** learn from a fixed dataset without interaction (medicine, chemistry labs); must avoid overestimating unseen actions (conservative Q-learning, behaviour regularisation).
* **Bandits:** the one-state special case; regret bounds $O(\sqrt{KT\log T})$ for UCB; contextual bandits for adaptive experiments.
* **Multi-agent, hierarchical, partially observed (POMDP) RL.**

**RL in science and engineering.**
* Magnetic control of tokamak plasmas (DeepMind & EPFL, 2022): policy trained in simulation, deployed on hardware.
* Quantum control and error correction: pulse shaping, gate design, decoder learning.
* Molecular design: generate molecules token-by-token or graph-edit-by-edit with property rewards (beware reward hacking with inaccurate property predictors).
* Chip floorplanning, matrix-multiplication algorithm discovery (AlphaTensor), sorting algorithms (AlphaDev) — RL as search over discrete structures (Chapter 38).
* Adaptive experimental design and self-driving labs (with BO, Chapter 15).

**Pitfalls.** Sim-to-real gaps; reward misspecification and hacking; huge variance across seeds (report many seeds and confidence intervals); hyperparameter sensitivity.

---

## 25.6 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

# 4x4 gridworld: start (0,0), goal (3,3) reward +1, "lava" at (1,1),(2,1) reward -1, slip prob 0.1
S, A, gamma = 16, 4, 0.95
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
goal, lava = 15, {5, 9}
def step_det(s, a):
    r, c = divmod(s, 4); dr, dc = moves[a]
    r2, c2 = min(max(r + dr, 0), 3), min(max(c + dc, 0), 3)
    return 4 * r2 + c2
P = np.zeros((S, A, S)); R = np.zeros((S, A))
for s in range(S):
    for a in range(A):
        if s == goal or s in lava:
            P[s, a, s] = 1.0; continue                        # absorbing
        for a2 in range(A):
            p = 0.9 if a2 == a else 0.1 / 3
            P[s, a, step_det(s, a2)] += p
        R[s, a] = sum(P[s, a, s2] * (1.0 if s2 == goal else -1.0 if s2 in lava else -0.01) for s2 in range(S))

# 1) value iteration and the contraction rate
V = np.zeros(S); gaps = []
for k in range(200):
    Vn = (R + gamma * P @ V).max(1)
    gaps.append(np.abs(Vn - V).max()); V = Vn
pi_star = (R + gamma * P @ V).argmax(1)
print("value-iteration gap ratios (should be <= gamma):", np.round(np.array(gaps[11:15]) / np.array(gaps[10:14]), 3))
print("V*(start) =", round(V[0], 4))

# 2) policy evaluation by linear solve equals iterative evaluation
Ppi = P[np.arange(S), pi_star]; rpi = R[np.arange(S), pi_star]
V_lin = np.linalg.solve(np.eye(S) - gamma * Ppi, rpi)
print("linear-solve V^pi* matches V*:", np.allclose(V_lin, V, atol=1e-6))

# 3) tabular Q-learning: epsilon-greedy, exploring starts, step size 1/N(s,a)^0.6 (Robbins-Monro)
cum = P.cumsum(2)
def sample_next(s, a): return int(np.searchsorted(cum[s, a], rng.random()))
Q = np.zeros((S, A)); N = np.zeros((S, A))
nonterminal = [s for s in range(S) if s != goal and s not in lava]
for ep in range(20000):
    s = rng.choice(nonterminal)
    for t in range(60):
        a = rng.integers(A) if rng.random() < 0.3 else Q[s].argmax()
        s2 = sample_next(s, a); r = 1.0 if s2 == goal else -1.0 if s2 in lava else -0.01
        done = s2 == goal or s2 in lava
        N[s, a] += 1
        Q[s, a] += N[s, a] ** -0.6 * (r + (0 if done else gamma * Q[s2].max()) - Q[s, a])
        s = s2
        if done: break
agree = np.mean([Q[s].argmax() == pi_star[s] for s in nonterminal])
print(f"Q-learning: greedy policy matches optimal on {agree:.2f} of states; "
      f"max |max_a Q - V*| = {np.abs(Q.max(1) - V)[nonterminal].max():.3f}")

# 4) REINFORCE with and without a baseline on a 3-armed bandit: gradient variance
means = np.array([0.2, 0.5, 0.8]); theta = np.zeros(3)
def grads(theta, n, baseline):
    p = np.exp(theta) / np.exp(theta).sum(); g = []
    for _ in range(n):
        a = rng.choice(3, p=p); r = means[a] + 0.5 * rng.normal()
        score = -p.copy(); score[a] += 1                       # grad log softmax
        g.append(score * (r - (p @ means if baseline else 0.0)))
    return np.array(g)
g0, g1 = grads(theta, 20000, False), grads(theta, 20000, True)
print("mean gradient  no baseline:", g0.mean(0).round(3), " baseline:", g1.mean(0).round(3))
print("total variance no baseline:", g0.var(0).sum().round(3), " baseline:", g1.var(0).sum().round(3))
```

---

## 25.7 Worked problems

**Problem 1.** With $\gamma=0.99$ and rewards in $[0,1]$, bound $V$ and estimate the number of value-iteration sweeps to reach error $10^{-3}$ from $V_0=0$.
*Solution.* $V\le1/(1-\gamma)=100$. Need $\gamma^k\cdot100\le10^{-3}\Rightarrow k\ge\ln(10^5)/(-\ln0.99)\approx11.5/0.01005\approx1146$.

**Problem 2.** Show $\mathbb{E}_{a\sim\pi}[\nabla_\theta\log\pi_\theta(a\mid s)]=0$.
*Solution.* $\sum_a\pi\nabla\log\pi=\sum_a\nabla\pi=\nabla\sum_a\pi=\nabla1=0$.

**Problem 3.** Why does Q-learning overestimate values with noisy estimates?
*Solution.* The target uses $\max_a\hat Q(s',a)$; with unbiased noisy $\hat Q$, $\mathbb{E}[\max_a\hat Q]\ge\max_a\mathbb{E}[\hat Q]=\max_aQ$ by Jensen (max is convex). Double Q-learning decouples selection and evaluation to remove this bias.

---

## 25.8 Quiz

**Q1 (single).** The Bellman optimality operator is a contraction in

- (A) the $\ell_2$ norm with factor 1 (B) the sup norm with factor $\gamma$ (C) the $\ell_1$ norm with factor $1/\gamma$ (D) no norm

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Proven in 25.2; the lab shows successive gap ratios ≤ 0.95.
</details>

**Q2 (single).** Q-learning is off-policy because its target uses

- (A) the action actually taken next (B) $\max_{a'}Q(s',a')$, independent of the behaviour policy (C) Monte Carlo returns (D) a learned model

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** SARSA uses the behaviour policy's next action (A) and is on-policy.
</details>

**Q3 (single).** Subtracting a state-dependent baseline in REINFORCE

- (A) biases the gradient (B) leaves it unbiased and can reduce variance (C) requires a model of the dynamics (D) only works for deterministic policies

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\mathbb{E}[\nabla\log\pi\,b(s)]=0$; the lab shows equal means and lower variance.
</details>

**Q4 (single).** The policy-gradient estimator does not need

- (A) $\nabla\log\pi_\theta$ (B) sampled returns (C) the transition probabilities $P(s'\mid s,a)$ (D) trajectories

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The dynamics terms in $\log p_\theta(\tau)$ do not depend on $\theta$.
</details>

**Q5 (single).** In PPO, clipping the ratio $\rho_t$ to $[1-\epsilon,1+\epsilon]$

- (A) guarantees global optimality (B) limits how far one update moves the policy (C) removes the need for advantages (D) makes the method on-policy only in theory

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It approximates a trust region; nothing guarantees global optimality.
</details>

**Q6 (multiple).** The "deadly triad" that can make value learning diverge consists of

- (A) function approximation (B) bootstrapping (C) off-policy learning (D) discounting

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (Sutton & Barto.) Discounting with $\gamma<1$ alone is benign.
</details>

**Q7 (multiple).** DQN stabilisers include

- (A) experience replay (B) target networks (C) double Q-learning (D) removing exploration

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Exploration is still required (D false).
</details>

**Q8 (multiple).** Risks when using RL to design molecules with a learned property predictor as reward

- (A) reward hacking: exploiting predictor errors (B) generating chemically invalid or unsynthesisable structures (C) guaranteed improvement in real experiments (D) mode collapse onto a few scaffolds

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Nothing guarantees real-world improvement (C); validation by independent calculation or experiment is required.
</details>

---

## 25.9 Projects

!!! example "Project 25.1 — RL for quantum control"
    Simulate a single qubit (or two coupled qubits) with controllable Hamiltonian terms. Use PPO to design piecewise-constant pulses that implement an X or CNOT gate with maximal fidelity under amplitude noise. Compare with GRAPE (gradient-based optimal control) and discuss robustness, sample complexity and what an RL paper in quantum physics must show to be convincing.

!!! example "Project 25.2 — Offline RL from logged experiments"
    Build a simulator of a chemical process (e.g. a reactor with temperature and feed controls). Log data from a suboptimal heuristic controller, then learn policies offline with behaviour cloning, fitted Q-iteration and conservative Q-learning. Evaluate in the simulator and analyse failures due to distribution shift.

---

## 25.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Sample-efficient, safe RL for physical systems** | Model-based RL with uncertainty, safe exploration via constraints, sim-to-real transfer | Nature, Science Robotics, CoRL |
| **Offline RL with guarantees** | Pessimism principles, uncertainty quantification, off-policy evaluation with confidence intervals | ICML, JMLR |
| **RL for discovery in discrete spaces** (algorithms, molecules, proofs) | Search + learned value (AlphaZero-style), verifiable rewards, curriculum | Nature, NeurIPS |
| **Reward design and hacking** | Robust reward models, adversarial evaluation, human-feedback efficiency (Chapter 26) | NeurIPS, ICLR |

---

## 25.11 Summary

* MDPs and Bellman equations; the optimality operator is a $\gamma$-contraction ⇒ value iteration converges.
* Policy improvement is monotone; TD, SARSA and Q-learning learn from samples.
* Policy gradient = $\mathbb{E}[\nabla\log\pi\cdot\text{advantage}]$; baselines cut variance; PPO approximates trust regions.
* Science uses: control, quantum, design and discovery — with careful evaluation across seeds and against reward hacking.
