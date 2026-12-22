# Chapter 35 — Neural quantum states

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Prove the variational principle and derive the variational Monte Carlo (VMC) estimator, including the zero-variance property of the local energy.
    2. Derive the RBM wavefunction by marginalising hidden units, and know autoregressive, convolutional, transformer and fermionic (Slater–Jastrow, backflow, FermiNet) ansätze.
    3. Derive the energy gradient and stochastic reconfiguration (SR) as imaginary-time evolution projected onto the variational manifold (a natural gradient).
    4. Implement VMC+SR for a spin chain and benchmark it against exact diagonalisation.
    5. Understand sign structure, entanglement capacity, time evolution and tomography with neural states, and the open problems in the field.

**Prerequisites:** Chapters 6, 14, 16, 20; quantum mechanics (Hilbert spaces, spin-1/2, second quantisation helps for §35.5).

---

## 35.1 The variational principle

For a Hamiltonian $\hat H$ with ground energy $E_0$ and any normalisable state $|\psi\rangle$:
$$
E[\psi]=\frac{\langle\psi|\hat H|\psi\rangle}{\langle\psi|\psi\rangle}\ge E_0 .
$$
*Proof.* Expand in eigenstates $\hat H|n\rangle=E_n|n\rangle$: $|\psi\rangle=\sum_nc_n|n\rangle$. Then $\langle\psi|\hat H|\psi\rangle=\sum_n|c_n|^2E_n\ge E_0\sum_n|c_n|^2=E_0\langle\psi|\psi\rangle$, with equality iff $\psi$ lies in the ground eigenspace. ∎

**The many-body challenge.** For $N$ spins-1/2 the Hilbert space has $2^N$ amplitudes $\psi(\mathbf{s})$, $\mathbf{s}\in\{\pm1\}^N$. Exact diagonalisation stops near $N\approx40$. A **neural quantum state** (NQS; Carleo & Troyer 2017) represents $\psi_\theta(\mathbf{s})$ by a network with polynomially many parameters and optimises $E[\psi_\theta]$.

---

## 35.2 Variational Monte Carlo

Write the energy as an expectation over the Born distribution $p_\theta(\mathbf{s})=|\psi_\theta(\mathbf{s})|^2/\sum_{\mathbf{s}'}|\psi_\theta(\mathbf{s}')|^2$:
$$
E[\psi_\theta]=\sum_\mathbf{s}p_\theta(\mathbf{s})\,E_{\text{loc}}(\mathbf{s}),\qquad E_{\text{loc}}(\mathbf{s})=\frac{\langle\mathbf{s}|\hat H|\psi_\theta\rangle}{\langle\mathbf{s}|\psi_\theta\rangle}=\sum_{\mathbf{s}'}H_{\mathbf{s}\mathbf{s}'}\frac{\psi_\theta(\mathbf{s}')}{\psi_\theta(\mathbf{s})}.
$$
*Derivation.* $\langle\psi|\hat H|\psi\rangle=\sum_{\mathbf{s}}\psi^*(\mathbf{s})\sum_{\mathbf{s}'}H_{\mathbf{s}\mathbf{s}'}\psi(\mathbf{s}')=\sum_\mathbf{s}|\psi(\mathbf{s})|^2\sum_{\mathbf{s}'}H_{\mathbf{s}\mathbf{s}'}\frac{\psi(\mathbf{s}')}{\psi(\mathbf{s})}$; divide by $\langle\psi|\psi\rangle=\sum|\psi|^2$. ∎
For local Hamiltonians, $H_{\mathbf{s}\mathbf{s}'}\ne0$ for only $O(N)$ configurations $\mathbf{s}'$, so $E_{\text{loc}}$ is cheap. Sample $\mathbf{s}\sim p_\theta$ by **Metropolis–Hastings** (Chapter 14) — propose a spin flip, accept with $\min(1,|\psi(\mathbf{s}')/\psi(\mathbf{s})|^2)$; normalisation is never needed — or exactly for autoregressive models.

**Zero-variance property.** If $\psi_\theta$ is an exact eigenstate with energy $E$, then $\hat H|\psi\rangle=E|\psi\rangle$ gives $E_{\text{loc}}(\mathbf{s})=E$ for every $\mathbf{s}$, so the estimator has zero variance. The variance $\mathrm{Var}_p(E_{\text{loc}})=\langle\hat H^2\rangle-\langle\hat H\rangle^2$ is a built-in, sample-based measure of how far the state is from an eigenstate; report it (the "V-score" normalises it by $N$ for cross-method comparison).

**Gradient.** Let $O_k(\mathbf{s})=\partial_{\theta_k}\log\psi_\theta(\mathbf{s})$. For real parameters and real or complex $\psi$:
$$
\partial_{\theta_k}E=2\,\mathrm{Re}\Big[\langle E_{\text{loc}}O_k^*\rangle-\langle E_{\text{loc}}\rangle\langle O_k^*\rangle\Big]=2\,\mathrm{Re}\,\mathrm{Cov}(O_k^*,E_{\text{loc}}) .
$$
*Derivation.* Write $E=\frac{\langle\psi|H|\psi\rangle}{\langle\psi|\psi\rangle}$ and use $\partial_k\psi(\mathbf{s})=O_k(\mathbf{s})\psi(\mathbf{s})$. Numerator: $\partial_k\langle\psi|H|\psi\rangle=\sum_{\mathbf{s},\mathbf{s}'}[O_k^*(\mathbf{s})\psi^*(\mathbf{s})H_{\mathbf{s}\mathbf{s}'}\psi(\mathbf{s}')+\psi^*(\mathbf{s})H_{\mathbf{s}\mathbf{s}'}O_k(\mathbf{s}')\psi(\mathbf{s}')]$. The first term is $\langle\psi|\psi\rangle\langle O_k^*E_{\text{loc}}\rangle$; the second is its complex conjugate by Hermiticity of $H$. So $\partial_k\langle\psi|H|\psi\rangle=2\langle\psi|\psi\rangle\mathrm{Re}\langle O_k^*E_{\text{loc}}\rangle$. Similarly $\partial_k\langle\psi|\psi\rangle=2\langle\psi|\psi\rangle\mathrm{Re}\langle O_k^*\rangle$. Quotient rule: $\partial_kE=2\mathrm{Re}\langle O_k^*E_{\text{loc}}\rangle-2E\,\mathrm{Re}\langle O_k^*\rangle$. ∎
The covariance form shows the gradient has zero variance at an eigenstate too (since $E_{\text{loc}}$ is constant).

---

## 35.3 Ansätze

**Restricted Boltzmann machine.** Visible spins $\mathbf{s}$, hidden $h_j\in\{\pm1\}$, $j=1..M$, with
$$
\psi(\mathbf{s})=\sum_{\mathbf{h}}e^{\sum_ia_is_i+\sum_jb_jh_j+\sum_{ij}W_{ij}s_ih_j}=e^{\mathbf{a}^\top\mathbf{s}}\prod_{j=1}^M2\cosh\Big(b_j+\sum_iW_{ij}s_i\Big).
$$
*Derivation.* The exponent is linear in each $h_j$ and the $h_j$ do not interact, so the sum factorises: $\sum_{\mathbf{h}}\prod_je^{h_j\theta_j}=\prod_j(e^{\theta_j}+e^{-\theta_j})=\prod_j2\cosh\theta_j$ with $\theta_j=b_j+\sum_iW_{ij}s_i$. ∎
$\log\psi$ is a one-hidden-layer network with activation $\log\cosh$; $O$-derivatives: $O_{a_i}=s_i$, $O_{b_j}=\tanh\theta_j$, $O_{W_{ij}}=s_i\tanh\theta_j$. With hidden density $\alpha=M/N$ of 1–4, RBMs reach high accuracy on 1D/2D Heisenberg and Ising models; complex parameters capture sign structures. RBMs can represent volume-law entangled states with $O(N^2)$ parameters (Deng, Li & Das Sarma 2017), unlike matrix product states of fixed bond dimension.

**Deeper and structured models.**
* **CNNs / group-CNNs** with lattice symmetries (translations, point group, spin flip) built in, or symmetrised by projecting $\psi$ onto symmetry sectors: $\psi_{\text{sym}}(\mathbf{s})=\sum_{g\in G}\chi(g)\psi(g\mathbf{s})$.
* **Autoregressive** models (RNNs, transformers): $\psi(\mathbf{s})=\prod_i\psi(s_i\mid s_{<i})$ with normalised conditionals give **exact, independent samples** (no Markov chain autocorrelation).
* **Vision-transformer NQS** currently give state-of-the-art energies for frustrated 2D magnets such as the $J_1$–$J_2$ Heisenberg model.
* **Sign structure.** For bipartite Heisenberg antiferromagnets the Marshall sign rule makes $\psi$ positive after a sublattice rotation; for frustrated models, learning the sign is the hardest part — often handled by a separate phase network or by imposing a known reference sign.

---

## 35.4 Stochastic reconfiguration

Plain gradient descent on $E$ is slow because parameter space is curved: equal steps in $\theta$ produce very different changes in the state. **SR** (Sorella 1998) projects imaginary-time evolution onto the variational manifold.

**Derivation.** Imaginary-time evolution $|\psi(\tau+\delta\tau)\rangle=(1-\delta\tau\hat H)|\psi(\tau)\rangle$ converges to the ground state (components $e^{-E_n\tau}$ decay relative to $e^{-E_0\tau}$). We seek a parameter update $\delta\boldsymbol\theta$ such that $|\psi_{\theta+\delta\theta}\rangle\approx|\psi_\theta\rangle+\sum_k\delta\theta_k\hat O_k|\psi_\theta\rangle$ best matches $(1-\delta\tau\hat H)|\psi_\theta\rangle$ up to normalisation and phase. Minimise the Fubini–Study distance between the two rays; to first order this is the weighted least-squares problem
$$
\min_{\delta\boldsymbol\theta}\Big\langle\Big|\sum_k\delta\theta_k(O_k-\langle O_k\rangle)+\delta\tau(E_{\text{loc}}-\langle E_{\text{loc}}\rangle)\Big|^2\Big\rangle_p,
$$
where subtracting the means removes the components along $|\psi\rangle$ (normalisation/phase). Setting the derivative with respect to $\delta\theta_k^*$ to zero:
$$
\sum_lS_{kl}\delta\theta_l=-\delta\tau\,F_k,\quad S_{kl}=\langle O_k^*O_l\rangle-\langle O_k^*\rangle\langle O_l\rangle,\quad F_k=\langle O_k^*E_{\text{loc}}\rangle-\langle O_k^*\rangle\langle E_{\text{loc}}\rangle .
$$
$S$ is the **quantum geometric tensor** (the Fubini–Study metric restricted to the manifold), so SR is the **natural gradient** (Chapter 6) of $E$ with respect to that metric — the quantum analogue of the Fisher-information natural gradient (Amari). In practice: regularise $S+\epsilon I$ (it is often singular), use $\delta\tau\sim0.01$–$0.1$, and for large models solve via the $N_s\times N_s$ sample-space formulation (MinSR, Chen & Heyl 2024) since $S=\bar O^\dagger\bar O/N_s$ has rank $\le N_s$.

**Real-time evolution.** Replacing $\delta\tau\to i\,\delta t$ gives time-dependent VMC (tVMC, the McLachlan/Dirac–Frenkel principle) for quench dynamics.

---

## 35.5 Fermions and ab initio problems

Fermionic wavefunctions must be **antisymmetric** under exchange of electrons.
* **Slater–Jastrow:** $\psi(\mathbf{r}_1..\mathbf{r}_n)=e^{J(\mathbf{r})}\det[\phi_j(\mathbf{r}_i)]$ — the Jastrow factor (symmetric, can be a network) multiplies an antisymmetric determinant. Electron-electron cusp conditions fix the short-distance behaviour of $J$.
* **Backflow:** orbitals depend on all positions, $\phi_j(\mathbf{r}_i;\{\mathbf{r}_{\ne i}\})$, equivariantly; the determinant remains antisymmetric because permuting electrons permutes rows. **FermiNet** (Pfau et al. 2020) and **PauliNet** (Hermann et al. 2020) build such permutation-equivariant orbitals with neural networks and reach near-exact energies for small molecules in **continuous space**; PsiFormer uses attention. These use VMC with KFAC (a natural-gradient approximation).
* **Lattice fermions** (Hubbard model): neural backflow, Gutzwiller–projected determinants with neural Jastrows, or second-quantised NQS with Jordan–Wigner signs.
* **Solids:** periodic neural wavefunctions for the homogeneous electron gas and real materials now compete with diffusion Monte Carlo at small cell sizes.

---

## 35.6 Other uses of neural states

* **Quantum state tomography:** learn $\psi$ or a density matrix from measurement data in several bases by maximum likelihood (Torlai et al. 2018) — scales to tens of qubits where full tomography needs exponentially many measurements.
* **Open quantum systems:** neural density operators and steady states of Lindblad equations.
* **Finite temperature:** purification or minimally entangled typical states with NQS.
* **Benchmarking:** compare with DMRG (1D, quasi-1D), QMC (sign-free models), tensor networks (PEPS) in 2D. Always report energy, variance (V-score), system size, symmetry sector and observables (correlation functions, structure factors), not energy alone.

---

## 35.7 Code lab

```python
import numpy as np, itertools
rng = np.random.default_rng(0)

# Transverse-field Ising chain, periodic: H = -J sum s^z_i s^z_{i+1} - h sum s^x_i (critical point h = J)
N, J, h = 8, 1.0, 1.0
confs = np.array(list(itertools.product([-1, 1], repeat=N)))
index = {tuple(c): i for i, c in enumerate(confs)}
dim = 2 ** N
H = np.zeros((dim, dim))
for i, c in enumerate(confs):
    H[i, i] = -J * np.sum(c * np.roll(c, -1))
    for k in range(N):
        c2 = c.copy(); c2[k] *= -1; H[i, index[tuple(c2)]] += -h
E0 = np.linalg.eigvalsh(H)[0]
print(f"exact ground energy (ED, 2^{N} states): {E0:.6f}")

M = 2 * N                                                  # hidden density alpha = 2
def init():
    return [0.01 * rng.normal(size=N), 0.01 * rng.normal(size=M), 0.01 * rng.normal(size=(N, M))]
def log_psi(s, a, b, W):
    return s @ a + np.sum(np.log(np.cosh(s @ W + b)), axis=-1)
def O_derivs(s, a, b, W):
    t = np.tanh(s @ W + b)
    return np.concatenate([s, t, (s[:, :, None] * t[:, None, :]).reshape(len(s), -1)], axis=1)
def stats(params):
    lp = log_psi(confs, *params); psi = np.exp(lp - lp.max()); p = psi ** 2 / np.sum(psi ** 2)
    Eloc = (H @ psi) / psi
    return p, Eloc, p @ Eloc, p @ (Eloc - p @ Eloc) ** 2

def optimise(params, steps, use_sr, eta):
    for it in range(steps):
        p, Eloc, E, var = stats(params)
        O = O_derivs(confs, *params); Oc = O - p @ O
        F = (Oc * p[:, None]).T @ (Eloc - E)                 # Cov(O, E_loc): half the energy gradient
        if use_sr:
            S = (Oc * p[:, None]).T @ Oc
            d = np.linalg.solve(S + 1e-3 * np.eye(len(S)), F)
        else:
            d = F
        a, b, W = params
        params = [a - eta * d[:N], b - eta * d[N:N + M], W - eta * d[N + M:].reshape(N, M)]
    return params

for name, use_sr, eta in [("plain gradient", False, 0.05), ("stochastic reconfiguration", True, 0.05)]:
    rng = np.random.default_rng(1)
    params = optimise(init(), 300, use_sr, eta)
    p, Eloc, E, var = stats(params)
    print(f"{name:28s}: E = {E:.6f}, relative error {(E - E0) / abs(E0):.2e}, Var(E_loc) = {var:.2e}")

# Metropolis sampling with the trained (SR) state: Monte Carlo estimate with error bar
lp_table = dict(zip(map(tuple, confs), log_psi(confs, *params)))
_, Eloc_table, _, _ = stats(params); Eloc_of = dict(zip(map(tuple, confs), Eloc_table))
s = rng.choice([-1, 1], N); samples = []
for sweep in range(4000):
    for _ in range(N):
        k = rng.integers(N); s2 = s.copy(); s2[k] *= -1
        if rng.random() < np.exp(2 * (lp_table[tuple(s2)] - lp_table[tuple(s)])): s = s2
    if sweep >= 200: samples.append(Eloc_of[tuple(s)])
samples = np.array(samples)
blocks = samples[: len(samples) // 20 * 20].reshape(20, -1).mean(1)           # blocking for correlated samples
print(f"Metropolis VMC estimate: {samples.mean():.5f} +/- {blocks.std(ddof=1) / np.sqrt(20):.5f}  (exact {E0:.5f})")

# Observable: nearest-neighbour zz correlation, NQS vs exact
w0 = np.linalg.eigh(H)[1][:, 0]; p_exact = w0 ** 2
zz = np.mean(confs * np.roll(confs, -1, axis=1), axis=1)
p_nqs, _, _, _ = stats(params)
print(f"<s^z_i s^z_(i+1)>: NQS {p_nqs @ zz:.5f}, exact {p_exact @ zz:.5f}")
```

---

## 35.8 Worked problems

**Problem 1.** For the transverse-field Ising model, write $E_{\text{loc}}(\mathbf{s})$ for an RBM.
*Solution.* Diagonal part: $-J\sum_is_is_{i+1}$. Off-diagonal: $\hat\sigma^x_k$ flips spin $k$, so $-h\sum_k\psi(\mathbf{s}^{(k)})/\psi(\mathbf{s})$ with $\mathbf{s}^{(k)}$ the configuration with spin $k$ flipped. For the RBM, $\frac{\psi(\mathbf{s}^{(k)})}{\psi(\mathbf{s})}=e^{-2a_ks_k}\prod_j\frac{\cosh(\theta_j-2W_{kj}s_k)}{\cosh\theta_j}$ — cost $O(M)$ per flip with cached $\theta_j$.

**Problem 2.** Show that for $h=0$ an RBM with one hidden unit can represent the ferromagnetic ground state $\frac{1}{\sqrt2}(|{\uparrow\cdots\uparrow}\rangle+|{\downarrow\cdots\downarrow}\rangle)$ arbitrarily well.
*Solution.* Take $\mathbf{a}=0$, $b=0$, $W_{i1}=w$. Then $\psi(\mathbf{s})=2\cosh(w\sum_is_i)$, maximal for the two fully polarised states, with ratio to any other configuration $\cosh(wN)/\cosh(w(N-2))\to e^{2w}\to\infty$ as $w\to\infty$. The normalised state converges to the GHZ-like superposition.

**Problem 3.** Why does SR need regularisation, and what does a vanishing eigenvalue of $S$ mean?
*Solution.* A zero eigenvalue of $S$ is a parameter direction that does not change the (normalised) state — redundancy (e.g. a global phase or gauge freedom). $S$ is then singular and $S^{-1}F$ ill-defined; adding $\epsilon I$ (or truncating small eigenvalues) restricts updates to directions that change the state.

---

## 35.9 Quiz

**Q1 (single).** The variational energy of any trial state is

- (A) below the ground energy (B) at least the ground energy (C) equal to the average eigenvalue (D) unrelated to the spectrum

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\sum|c_n|^2E_n\ge E_0\sum|c_n|^2$.
</details>

**Q2 (single).** At an exact eigenstate, the local energy $E_{\text{loc}}(\mathbf{s})$ is

- (A) zero (B) constant, equal to the eigenvalue (C) random with large variance (D) undefined

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\hat H\psi=E\psi$ gives $E_{\text{loc}}=E$ for every configuration: the zero-variance property.
</details>

**Q3 (single).** Summing out the hidden units of an RBM gives

- (A) $e^{\mathbf{a}^\top\mathbf{s}}\prod_j2\cosh(b_j+\sum_iW_{ij}s_i)$ (B) a Slater determinant (C) $\sum_j\tanh(\cdot)$ (D) a Gaussian

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** The non-interacting hidden units factorise.
</details>

**Q4 (single).** Stochastic reconfiguration is

- (A) a sampling method (B) the natural gradient with respect to the quantum geometric tensor, equivalent to projected imaginary-time evolution (C) a symmetry projection (D) exact diagonalisation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The lab shows SR reaching ~$10^{-6}$ relative error where plain gradient descent remains far behind in the same number of steps.
</details>

**Q5 (single).** Autoregressive neural quantum states are attractive because they

- (A) are always more accurate (B) allow exact independent sampling without Markov chains (C) are automatically antisymmetric (D) need no parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Normalised conditionals give direct sampling.
</details>

**Q6 (multiple).** Antisymmetric neural wavefunctions for electrons can be built from

- (A) determinants of permutation-equivariant (backflow) orbitals (B) a symmetric Jastrow factor times a determinant (C) a plain MLP on concatenated coordinates (D) Pfaffians

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** A plain MLP is not antisymmetric.
</details>

**Q7 (multiple).** What should an NQS benchmark report?

- (A) energy and the energy variance (V-score) (B) system size and boundary conditions (C) observables such as correlation functions (D) only the number of parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
</details>

**Q8 (multiple).** Difficulties for NQS on frustrated magnets include

- (A) learning a non-trivial sign structure (B) rugged optimisation landscapes (C) the Hilbert space being too small (D) sampling with slow Markov chains in some regimes

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**
</details>

---

## 35.10 Projects

!!! example "Project 35.1 — Frustrated $J_1$–$J_2$ Heisenberg model"
    Implement VMC with SR (or MinSR) for the 2D $J_1$–$J_2$ model on a $6\times6$ lattice using a symmetric CNN or RBM with a Marshall-sign reference. Compare energies and spin structure factors with exact diagonalisation at small sizes and literature values (DMRG/ViT NQS) near $J_2/J_1=0.5$. Study how symmetry projection and network depth change the V-score.

!!! example "Project 35.2 — Quench dynamics with time-dependent VMC"
    Prepare the ground state of the transverse-field Ising chain at $h=0.5$, then quench to $h=1$ and evolve with tVMC. Compare the magnetisation and nearest-neighbour correlations with exact dynamics for $N=12$ and with MPS/TEBD for $N=40$. Investigate where errors grow (entanglement growth) and how regularisation and time-step choice affect stability.

---

## 35.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Frustrated and fermionic 2D systems beyond DMRG/QMC** | Transformer NQS, symmetry projections, sign-structure learning, MinSR scaling | PRL, PRX, Nature Physics, Science |
| **Ab initio solids with neural wavefunctions** | Periodic FermiNet/PsiFormer, twist averaging, finite-size corrections | Nature Comms, PRL, JCTC |
| **Stable long-time dynamics** | Improved tVMC regularisation, projected time evolution, error control | PRX Quantum, PRB |
| **Representability and entanglement theory** | Connections to tensor networks, complexity of sign structures | PRX, Quantum |
| **NQS for quantum hardware** | Tomography, error mitigation, benchmarking quantum simulators | PRX Quantum, npj Quantum Information |

---

## 35.12 Summary

* VMC estimates energies with the local energy; at eigenstates its variance vanishes, a built-in accuracy check.
* RBMs marginalise to products of cosh; modern NQS use CNNs, autoregressive models and transformers; fermions need antisymmetric (determinant/Pfaffian) structures.
* The energy gradient is a covariance; SR is the natural gradient under the quantum geometric tensor and dramatically speeds convergence.
* NQS are used for ground states, dynamics, tomography and ab initio electronic structure; frustrated and fermionic systems are the frontier.
