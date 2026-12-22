# Chapter 19 — Sequence models: RNNs, LSTMs and state-space models

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Write recurrent networks as dynamical systems and derive backpropagation through time (BPTT).
    2. Prove why plain RNN gradients vanish or explode, and show how LSTM/GRU gating creates a gradient highway.
    3. Build sequence-to-sequence models with attention and teacher forcing.
    4. Derive linear state-space models (S4/Mamba family): discretisation, recurrent and convolutional views.
    5. Apply sequence models to time series, spectra, trajectories and biological sequences.

**Prerequisites:** Chapters 16, 17.

---

## 19.1 Recurrent networks

A vanilla RNN updates a hidden state:
$$
\mathbf{h}_t=\tanh(\mathbf{W}\mathbf{h}_{t-1}+\mathbf{U}\mathbf{x}_t+\mathbf{b}),\qquad\hat{\mathbf{y}}_t=\mathbf{V}\mathbf{h}_t+\mathbf{c}.
$$
The same parameters are reused at every step (weight sharing in time, as convolution shares in space). An RNN is a discrete-time non-linear dynamical system driven by inputs; with enough units it can approximate any measurable sequence-to-sequence map with fading memory, and with unbounded precision it is Turing complete — but what it can *learn* is limited by gradient flow.

**Tasks:** many-to-one (classify a sequence), many-to-many aligned (tagging), sequence-to-sequence (translation), autoregressive generation $p(\mathbf{x}_{1:T})=\prod_tp(\mathbf{x}_t\mid\mathbf{x}_{<t})$.

---

## 19.2 Backpropagation through time

Unroll the recurrence into a deep feed-forward graph with shared weights, then apply backprop. With $\mathbf{a}_t=\mathbf{W}\mathbf{h}_{t-1}+\mathbf{U}\mathbf{x}_t+\mathbf{b}$ and $\mathcal{L}=\sum_t\ell_t$:

1. Define $\boldsymbol\gamma_t=\partial\mathcal{L}/\partial\mathbf{h}_t$ (total, including future effects).
2. $\mathbf{h}_t$ affects $\ell_t$ directly and $\mathbf{h}_{t+1}$ via $\mathbf{a}_{t+1}$:
$$
\boldsymbol\gamma_t=\mathbf{V}^\top\frac{\partial\ell_t}{\partial\hat{\mathbf{y}}_t}+\mathbf{W}^\top\big(\boldsymbol\gamma_{t+1}\odot(1-\mathbf{h}_{t+1}^2)\big),\qquad\boldsymbol\gamma_{T+1}=\mathbf{0}.
$$
3. With $\boldsymbol\delta_t=\boldsymbol\gamma_t\odot(1-\mathbf{h}_t^2)=\partial\mathcal{L}/\partial\mathbf{a}_t$, sum contributions over time because parameters are shared:
$$
\nabla_\mathbf{W}=\sum_t\boldsymbol\delta_t\mathbf{h}_{t-1}^\top,\quad\nabla_\mathbf{U}=\sum_t\boldsymbol\delta_t\mathbf{x}_t^\top,\quad\nabla_\mathbf{b}=\sum_t\boldsymbol\delta_t.
$$
**Truncated BPTT** backpropagates only $k$ steps for long sequences, trading bias for memory.

---

## 19.3 Vanishing and exploding gradients

The influence of $\mathbf{h}_k$ on $\mathbf{h}_t$ ($t>k$) is the Jacobian product
$$
\frac{\partial\mathbf{h}_t}{\partial\mathbf{h}_k}=\prod_{s=k+1}^{t}\mathbf{D}_s\mathbf{W},\qquad\mathbf{D}_s=\mathrm{diag}(1-\mathbf{h}_s^2).
$$
**Bound.** $\|\mathbf{D}_s\|\le1$, so $\left\|\partial\mathbf{h}_t/\partial\mathbf{h}_k\right\|\le\|\mathbf{W}\|^{t-k}$. If $\|\mathbf{W}\|<1$ (largest singular value below 1), gradients from $t-k$ steps ago shrink exponentially: the network cannot learn long-range dependencies.
**Explosion.** For the linear case $\mathbf{D}_s=\mathbf{I}$, the product is $\mathbf{W}^{t-k}$; if the spectral radius $\rho(\mathbf{W})>1$, its norm grows like $\rho^{t-k}$ along the leading eigenvector. Remedy for explosion: gradient-norm clipping. Remedy for vanishing: change the architecture.

---

## 19.4 LSTM and GRU

**LSTM** keeps a cell state $\mathbf{c}_t$ with additive updates controlled by gates (all $\sigma$ = logistic):
$$
\begin{aligned}
\mathbf{f}_t&=\sigma(\mathbf{W}_f[\mathbf{h}_{t-1},\mathbf{x}_t]+\mathbf{b}_f),\quad\mathbf{i}_t=\sigma(\mathbf{W}_i[\cdot]+\mathbf{b}_i),\quad\mathbf{o}_t=\sigma(\mathbf{W}_o[\cdot]+\mathbf{b}_o),\\
\tilde{\mathbf{c}}_t&=\tanh(\mathbf{W}_c[\cdot]+\mathbf{b}_c),\quad\mathbf{c}_t=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t,\quad\mathbf{h}_t=\mathbf{o}_t\odot\tanh(\mathbf{c}_t).
\end{aligned}
$$
**Gradient highway.** Along the direct path, $\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1}=\mathrm{diag}(\mathbf{f}_t)$ (plus indirect terms through the gates). Hence $\partial\mathbf{c}_t/\partial\mathbf{c}_k\approx\prod_{s=k+1}^t\mathrm{diag}(\mathbf{f}_s)$: if the network learns $\mathbf{f}\approx1$ for a unit, information and gradient pass through unchanged for many steps — like a residual connection in time. Initialise the forget-gate bias to $+1$ or more so this happens early in training. Parameters: $4(d_h(d_h+d_x)+d_h)$.

**GRU** merges cell and hidden state: $\mathbf{z}_t$ (update), $\mathbf{r}_t$ (reset), $\tilde{\mathbf{h}}_t=\tanh(\mathbf{W}[\mathbf{r}_t\odot\mathbf{h}_{t-1},\mathbf{x}_t])$, $\mathbf{h}_t=(1-\mathbf{z}_t)\odot\mathbf{h}_{t-1}+\mathbf{z}_t\odot\tilde{\mathbf{h}}_t$ — an interpolation, so again a near-identity path when $\mathbf{z}_t\approx0$. Three gate blocks instead of four; similar accuracy.

---

## 19.5 Sequence-to-sequence and attention

An **encoder** RNN reads $\mathbf{x}_{1:S}$; a **decoder** RNN generates $\mathbf{y}_{1:T}$ autoregressively. Compressing the whole source into one vector is a bottleneck. **Attention** (Bahdanau) lets the decoder at step $t$ form a context
$$
\mathbf{c}_t=\sum_s\alpha_{ts}\mathbf{h}^{\text{enc}}_s,\qquad\alpha_{ts}=\frac{\exp e_{ts}}{\sum_{s'}\exp e_{ts'}},\qquad e_{ts}=\mathrm{score}(\mathbf{h}^{\text{dec}}_{t-1},\mathbf{h}^{\text{enc}}_s).
$$
Dropping recurrence entirely and using attention everywhere gives the transformer (Chapter 20).

**Training.** *Teacher forcing* feeds the ground-truth previous token to the decoder during training. This creates *exposure bias*: at test time the model conditions on its own (possibly wrong) outputs. Mitigations: scheduled sampling, sequence-level training. **Decoding:** greedy, beam search (keep the $B$ best partial sequences by log-probability; length-normalise), sampling with temperature/top-$p$ (Chapter 26).

---

## 19.6 State-space models

A continuous-time linear SSM: $\dot{\mathbf{s}}(t)=\mathbf{A}\mathbf{s}(t)+\mathbf{B}u(t)$, $y(t)=\mathbf{C}\mathbf{s}(t)$.

**Discretisation (zero-order hold).** Assume $u$ constant over a step $\Delta$.
1. Solution: $\mathbf{s}(t+\Delta)=e^{\mathbf{A}\Delta}\mathbf{s}(t)+\int_0^\Delta e^{\mathbf{A}(\Delta-\tau)}\mathbf{B}u\,d\tau$.
2. Evaluate the integral (for invertible $\mathbf{A}$): $\int_0^\Delta e^{\mathbf{A}\sigma}d\sigma=\mathbf{A}^{-1}(e^{\mathbf{A}\Delta}-\mathbf{I})$.
3. So $\mathbf{s}_k=\bar{\mathbf{A}}\mathbf{s}_{k-1}+\bar{\mathbf{B}}u_k$ with $\bar{\mathbf{A}}=e^{\mathbf{A}\Delta}$, $\bar{\mathbf{B}}=\mathbf{A}^{-1}(e^{\mathbf{A}\Delta}-\mathbf{I})\mathbf{B}$.

**Two equivalent views.**
* *Recurrent:* $O(1)$ memory per step — fast autoregressive inference.
* *Convolutional:* unrolling from $\mathbf{s}_0=0$, $y_k=\sum_{j=0}^{k}\mathbf{C}\bar{\mathbf{A}}^j\bar{\mathbf{B}}\,u_{k-j}$, i.e. $y=\bar K*u$ with kernel $\bar K_j=\mathbf{C}\bar{\mathbf{A}}^j\bar{\mathbf{B}}$ — parallel training with FFT in $O(L\log L)$.

**Stability and long memory.** The state decays like $\bar{\mathbf{A}}^j$; eigenvalues of $\mathbf{A}$ with negative real part give $|e^{\lambda\Delta}|<1$ (stable). S4 initialises $\mathbf{A}$ from the HiPPO matrix, which makes the state an online projection of the input history onto Legendre polynomials, preserving long-range information. Diagonal variants (S4D, S5) simplify computation. **Mamba** makes $\Delta,\mathbf{B},\mathbf{C}$ input-dependent ("selective"), which breaks the convolutional view but allows content-based gating; it is trained with a parallel scan (associative recurrence). Linear-time SSMs compete with transformers on long sequences (genomics with $10^6$ bases, audio, long time series).

**Physics note.** Linear SSMs are linear time-invariant systems; their kernels are impulse responses. Koopman-operator approaches (Chapter 34) learn linear dynamics in a lifted state space — the same mathematics from a different direction.

---

## 19.7 Applications in science

* Time series: sensor data, climate indices, battery degradation, earthquake precursors (with care about leakage, Chapter 7).
* Trajectories: learning MD or particle tracks; generating sequences of molecular conformations.
* Spectra and signals: 1-D sequence models for spectroscopy and gravitational-wave strain.
* Biological sequences: DNA/protein language models (LSTMs historically, now transformers/SSMs; Chapters 41–42).
* SMILES strings for molecules (Chapter 40), with grammar constraints.

---

## 19.8 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

# 1) Vanilla RNN with BPTT + gradient check
dx, dh, T = 3, 8, 12
P = {"W": rng.normal(0, 0.4, (dh, dh)), "U": rng.normal(0, 0.4, (dh, dx)),
     "b": np.zeros(dh), "V": rng.normal(0, 0.4, (1, dh))}
xs = rng.normal(size=(T, dx)); ys = rng.normal(size=T)

def run(P, xs, ys):
    h = np.zeros(dh); H = [h]; loss = 0.0; outs = []
    for t in range(T):
        h = np.tanh(P["W"] @ h + P["U"] @ xs[t] + P["b"]); H.append(h)
        yhat = (P["V"] @ h)[0]; outs.append(yhat)
        loss += 0.5 * (yhat - ys[t])**2
    return loss, H, outs

def bptt(P, xs, ys):
    loss, H, outs = run(P, xs, ys)
    g = {k: np.zeros_like(v) for k, v in P.items()}
    gamma_next = np.zeros(dh); h_next = None
    for t in range(T - 1, -1, -1):
        dy = outs[t] - ys[t]
        g["V"] += dy * H[t + 1][None, :]
        gamma = P["V"][0] * dy
        if h_next is not None:
            gamma += P["W"].T @ (gamma_next * (1 - h_next**2))
        delta = gamma * (1 - H[t + 1]**2)
        g["W"] += np.outer(delta, H[t]); g["U"] += np.outer(delta, xs[t]); g["b"] += delta
        gamma_next, h_next = gamma, H[t + 1]
    return loss, g

loss, g = bptt(P, xs, ys)
err = 0
for k in P:
    for _ in range(5):
        idx = tuple(rng.integers(0, s) for s in P[k].shape)
        old = P[k][idx]; e = 1e-6
        P[k][idx] = old + e; lp = run(P, xs, ys)[0]
        P[k][idx] = old - e; lm = run(P, xs, ys)[0]
        P[k][idx] = old
        err = max(err, abs((lp - lm) / (2 * e) - g[k][idx]))
print("BPTT max abs gradient error:", err)

# 2) Gradient decay with distance: ||dh_t/dh_0|| for W with spectral norm 0.9 vs 1.5
#    (with ||W||=1.5, tanh saturation shrinks D_s and keeps the norm near or below 1;
#     clean exponential explosion is seen in the linear RNN, where D_s = I)
for scale in [0.9, 1.5]:
    W = rng.normal(size=(dh, dh)); W *= scale / np.linalg.norm(W, 2)
    h = rng.normal(size=dh) * 0.1; J = np.eye(dh); norms = []
    for t in range(50):
        h = np.tanh(W @ h + 0.1 * rng.normal(size=dh))
        J = np.diag(1 - h**2) @ W @ J
        norms.append(np.linalg.norm(J, 2))
    print(f"||W||={scale}: Jacobian norm after 10, 30, 50 steps:", [f"{norms[i]:.1e}" for i in (9, 29, 49)])

# 3) Linear SSM: recurrent view == convolutional view
from scipy.linalg import expm
N, L, Dt = 4, 200, 0.1
A = -np.diag([0.5, 1.0, 2.0, 4.0]) + 0.3 * rng.normal(size=(N, N))
Bv = rng.normal(size=(N, 1)); Cv = rng.normal(size=(1, N))
Ab = expm(A * Dt); Bb = np.linalg.solve(A, (Ab - np.eye(N))) @ Bv
u = rng.normal(size=L)
s = np.zeros((N, 1)); y_rec = []
for k in range(L):
    s = Ab @ s + Bb * u[k]; y_rec.append((Cv @ s).item())
Kker = np.array([(Cv @ np.linalg.matrix_power(Ab, j) @ Bb).item() for j in range(L)])
y_conv = np.convolve(u, Kker)[:L]
print("SSM recurrent vs convolution max diff:", np.abs(np.array(y_rec) - y_conv).max())
print("stable (max |eig(A_bar)| < 1):", np.abs(np.linalg.eigvals(Ab)).max() < 1)
```

---

## 19.9 Worked problems

**Problem 1.** Parameter count of an LSTM with $d_x=50$, $d_h=128$.
*Solution.* $4\,(128\cdot(128+50)+128)=4\,(22{,}784+128)=91{,}648$.

**Problem 2.** A scalar linear RNN $h_t=wh_{t-1}+x_t$. After how many steps does a gradient decay by $10^{-3}$ when $w=0.9$?
*Solution.* $0.9^n=10^{-3}\Rightarrow n=\ln10^{-3}/\ln0.9\approx65.6$, so about 66 steps.

**Problem 3.** Show the ZOH discretisation reduces to forward Euler for small $\Delta$.
*Solution.* $e^{\mathbf{A}\Delta}=\mathbf{I}+\mathbf{A}\Delta+O(\Delta^2)$ and $\mathbf{A}^{-1}(e^{\mathbf{A}\Delta}-\mathbf{I})=\Delta\mathbf{I}+O(\Delta^2)$, giving $\mathbf{s}_k\approx\mathbf{s}_{k-1}+\Delta(\mathbf{A}\mathbf{s}_{k-1}+\mathbf{B}u_k)$.

---

## 19.10 Quiz

**Q1 (single).** In BPTT, the gradient of a shared weight matrix is

- (A) the gradient at the last step only (B) the sum over time steps of per-step contributions (C) the average of the first and last steps (D) zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The same $\mathbf{W}$ appears at every step; by the multivariable chain rule, contributions add.
</details>

**Q2 (single).** For a tanh RNN, if $\|\mathbf{W}\|_2<1$ then $\|\partial\mathbf{h}_t/\partial\mathbf{h}_k\|$

- (A) grows exponentially (B) decays at least exponentially in $t-k$ (C) is constant (D) is undefined

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\le\prod\|\mathbf{D}_s\|\|\mathbf{W}\|\le\|\mathbf{W}\|^{t-k}$.
</details>

**Q3 (single).** The LSTM component mainly responsible for long-range gradient flow is

- (A) the output gate (B) the additive cell update with forget gate (C) the tanh on the hidden state (D) the input embedding

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1}\approx\mathrm{diag}(\mathbf{f}_t)$; with $\mathbf{f}\approx1$ the path is near-identity.
</details>

**Q4 (single).** Teacher forcing causes

- (A) exploding gradients (B) exposure bias at inference (C) slower training (D) the vanishing gradient problem

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The model never sees its own errors during training. Teacher forcing actually speeds training (C false).
</details>

**Q5 (single).** A linear time-invariant SSM can be trained in parallel because its output is

- (A) a sum of sigmoids (B) a convolution of the input with kernel $\mathbf{C}\bar{\mathbf{A}}^j\bar{\mathbf{B}}$ (C) independent of earlier inputs (D) computed by attention

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Unrolling the linear recurrence gives a convolution (proved and verified in the lab).
</details>

**Q6 (multiple).** Which help with exploding gradients in RNNs?

- (A) gradient-norm clipping (B) smaller spectral radius of $\mathbf{W}$ (C) increasing the learning rate (D) gated architectures

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Clipping caps updates; smaller spectral radius limits growth; gates (sigmoid outputs in $[0,1]$) bound the multiplicative factors. A higher learning rate (C) worsens instability.
</details>

**Q7 (multiple).** Compared with transformers, SSMs like S4/Mamba

- (A) have linear-time inference per token with constant memory (B) scale to very long sequences more cheaply (C) always outperform transformers on in-context retrieval (D) can be computed as convolutions when time-invariant

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Fixed-size state limits exact recall of arbitrary earlier tokens; transformers typically do better on copying/retrieval tasks (C false).
</details>

**Q8 (multiple).** ZOH-discretised SSM with continuous $\mathbf{A}$ whose eigenvalues have negative real parts

- (A) has $|\lambda(\bar{\mathbf{A}})|<1$ for any $\Delta>0$ (B) is unstable for large $\Delta$ (C) forgets the distant past exponentially (D) has $\bar{\mathbf{A}}=\mathbf{I}+\Delta\mathbf{A}$ exactly

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.** Eigenvalues of $e^{\mathbf{A}\Delta}$ are $e^{\lambda\Delta}$ with $|e^{\lambda\Delta}|=e^{\mathrm{Re}(\lambda)\Delta}<1$ for all $\Delta>0$ — unlike forward Euler, which can go unstable for large $\Delta$ (B false for ZOH). (D) is only a first-order approximation.
</details>

---

## 19.11 Projects

!!! example "Project 19.1 — Learning chaotic dynamics"
    Generate Lorenz-63 trajectories. Train an LSTM, a GRU and a diagonal SSM to forecast; evaluate short-term error in units of Lyapunov time and long-term statistics (invariant measure histograms, power spectrum) of free-running rollouts. Discuss which metric a physics journal would accept as evidence of learning the attractor.

!!! example "Project 19.2 — Long-range genomic dependencies"
    Construct synthetic DNA tasks where the label depends on motifs separated by $10^2$–$10^5$ bases. Compare a CNN, an LSTM and an SSM; plot accuracy vs separation. Then test on a real regulatory-element dataset (Chapter 41).

---

## 19.12 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Expressivity limits of linear-recurrent models** vs attention | Formal-language and circuit-complexity analyses; hybrid attention–SSM designs | ICLR, NeurIPS, COLT |
| **Faithful long-horizon forecasting** of chaotic and multiscale systems | Physics-informed losses on invariant statistics, Koopman/SSM hybrids, uncertainty over trajectories | Chaos, PNAS, NeurIPS |
| **Irregularly sampled scientific time series** | Continuous-time SSMs, neural CDEs, Gaussian-process hybrids | ICML, AISTATS |

---

## 19.13 Summary

* RNNs are learned dynamical systems; BPTT sums gradient contributions over time.
* Jacobian products make plain RNN gradients vanish or explode; gates give an additive, near-identity path.
* Attention removes the fixed-vector bottleneck in seq2seq.
* Linear SSMs have recurrent and convolutional views; HiPPO/selective variants handle very long sequences.
