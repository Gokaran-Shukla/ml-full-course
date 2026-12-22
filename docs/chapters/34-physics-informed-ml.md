# Chapter 34 — Physics-informed ML and neural operators

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Formulate physics-informed neural networks (PINNs) for forward and inverse PDE problems, and explain their failure modes with the NTK.
    2. Impose constraints exactly (hard boundary conditions, conserved quantities) rather than as penalties.
    3. Derive DeepONet and the Fourier neural operator (FNO) from the kernel-integral view of solution operators, and explain resolution invariance.
    4. Build Hamiltonian and Lagrangian networks and prove that their learned dynamics conserve energy.
    5. Choose between solvers, surrogates and hybrids for a scientific problem, and evaluate them fairly.

**Prerequisites:** Chapters 3, 6, 16, 21, 28. Familiarity with ODE/PDE basics.

---

## 34.1 Three ways to put physics into a model

1. **In the loss** (soft constraints): penalise violations of governing equations — PINNs.
2. **In the architecture** (hard constraints): symmetries (Chapter 21), conservation laws (Hamiltonian networks), exact boundary conditions, divergence-free fields by construction ($\mathbf{u}=\nabla\times\boldsymbol\psi$).
3. **In the data and the solver** (hybrids): learn corrections or closures inside a classical solver; learn solution operators from simulation data (neural operators).

Hard constraints usually beat soft ones when they are available: they hold exactly everywhere, reduce the hypothesis space, and remove a loss-balancing hyperparameter.

---

## 34.2 Physics-informed neural networks

Problem: find $u(\mathbf{x})$ with $\mathcal{N}[u]=f$ in $\Omega$ and $\mathcal{B}[u]=g$ on $\partial\Omega$. Parameterise $u_\theta$ by a network and minimise
$$
\mathcal{L}(\theta)=\frac{1}{N_r}\sum_{i}\big|\mathcal{N}[u_\theta]\,(\mathbf{x}_i^r)-f(\mathbf{x}_i^r)\big|^2+\lambda_b\frac{1}{N_b}\sum_j\big|\mathcal{B}[u_\theta]\,(\mathbf{x}_j^b)-g(\mathbf{x}_j^b)\big|^2+\lambda_d\frac1{N_d}\sum_k|u_\theta(\mathbf{x}_k^d)-u_k|^2,
$$
with collocation points $\mathbf{x}^r$, boundary points, and optional measurements. Derivatives of $u_\theta$ with respect to inputs come from automatic differentiation (Chapter 16).

**Inverse problems.** Unknown coefficients (diffusivity, a source term, a material parameter) become trainable alongside $\theta$, fitted to sparse measurements — the main practical strength of PINNs.

**Worked derivative.** For $u_\theta(x)=\sum_ja_j\tanh(w_jx+b_j)+c$: with $t_j=\tanh(z_j)$, $\frac{d}{dz}\tanh=1-t^2$ and $\frac{d^2}{dz^2}\tanh=-2t(1-t^2)$, so $u''_\theta(x)=\sum_ja_jw_j^2(-2t_j(1-t_j^2))$. If the inner weights are fixed (random features), the PDE residual is **linear** in $(\mathbf{a},c)$, and the PINN problem becomes linear least squares — the lab solves $u''=-\pi^2\sin\pi x$ this way to $10^{-12}$ accuracy. This is a useful baseline and shows that a large part of PINN difficulty is **optimisation**, not expressivity.

**Failure modes and fixes.**
* **Spectral bias / stiffness.** Through the NTK lens (Wang, Yu & Perdikaris 2022), the residual and boundary terms have kernels with very different eigenvalues; gradient descent fits the large-eigenvalue part and stalls on the rest. Fixes: adaptive loss weights balancing NTK traces or gradient norms; Fourier-feature embeddings $[\sin(2\pi B\mathbf{x}),\cos(2\pi B\mathbf{x})]$ for multiscale solutions.
* **Causality violation** in time-dependent problems: the network fits late times before early ones; weight residuals by how well earlier times are resolved (causal training).
* **Ill-conditioning** of differential operators (high-order derivatives square the condition number); second-order optimisers (L-BFGS, natural gradient) after Adam help markedly.
* **Sampling:** adaptive collocation (resample where residuals are large).
* **Honest comparison:** for forward problems on simple geometries, classical solvers (finite elements, spectral methods) are usually faster and more accurate; PINNs are most valuable for inverse problems, irregular data assimilation, and high-dimensional PDEs (e.g. Hamilton–Jacobi–Bellman, many-body Schrödinger via neural quantum states, Chapter 35).

**Hard boundary conditions.** Write $u_\theta(\mathbf{x})=g(\mathbf{x})+d(\mathbf{x})\,N_\theta(\mathbf{x})$ where $g$ satisfies the BC and $d$ vanishes on $\partial\Omega$ (e.g. $x(1-x)$ on $[0,1]$). The BC holds exactly and the boundary loss disappears.

---

## 34.3 Neural operators

Many scientific tasks need to solve the same PDE for many inputs (initial conditions, coefficients, forcings). Learn the **solution operator** $\mathcal{G}:a\mapsto u$ between function spaces from pairs $(a_i,u_i)$ produced by a solver.

**Why operators are kernels.** For a linear PDE $\mathcal{L}u=f$ with Green's function $G$: $u(\mathbf{x})=\int G(\mathbf{x},\mathbf{y})f(\mathbf{y})d\mathbf{y}$. A neural operator generalises this: layers
$$
v_{l+1}(\mathbf{x})=\sigma\Big(Wv_l(\mathbf{x})+\int\kappa_\phi(\mathbf{x},\mathbf{y})v_l(\mathbf{y})d\mathbf{y}\Big),
$$
alternating local linear maps, integral operators and nonlinearities. Because parameters live in the kernel (a function), the model is defined independently of the grid: **discretisation invariance**.

**Fourier neural operator** (Li et al. 2021). Assume translation invariance, $\kappa(\mathbf{x},\mathbf{y})=\kappa(\mathbf{x}-\mathbf{y})$. Then the integral is a convolution and, by the convolution theorem,
$$
\int\kappa(\mathbf{x}-\mathbf{y})v(\mathbf{y})d\mathbf{y}=\mathcal{F}^{-1}\big(\hat\kappa(\mathbf{k})\cdot\hat v(\mathbf{k})\big)(\mathbf{x}).
$$
*Proof (1D, periodic).* Expand $v(y)=\sum_k\hat v_ke^{iky}$ and $\kappa(z)=\sum_k\hat\kappa_ke^{ikz}$ (normalised so $\frac{1}{2\pi}\int e^{i(k-k')y}dy=\delta_{kk'}$). Then $\frac1{2\pi}\int\kappa(x-y)v(y)dy=\sum_{k,k'}\hat\kappa_k\hat v_{k'}e^{ikx}\frac1{2\pi}\int e^{i(k'-k)y}dy=\sum_k\hat\kappa_k\hat v_ke^{ikx}$. ∎
FNO learns $\hat\kappa(\mathbf{k})=R_\phi(\mathbf{k})$ (complex matrices over channels) for the lowest $k_{\max}$ modes and truncates the rest. Cost $O(N\log N)$ via FFT. A model trained at one resolution evaluates at another by computing the FFT on the new grid (**zero-shot super-resolution**) — valid for the modes it learned; frequencies absent from training data cannot be learned.

For the linear problem $-u''+u=f$ on a periodic domain, the exact solution operator is a Fourier multiplier $\hat u_k=\hat f_k/(k^2+1)$, so a single linear FNO layer can represent it exactly; the lab learns these multipliers from noisy data and applies them on a 4× finer grid.

**DeepONet** (Lu et al. 2021). Based on the universal approximation theorem for operators (Chen & Chen 1995): $\mathcal{G}(a)(\mathbf{y})\approx\sum_{k=1}^pb_k(a(\mathbf{x}_1),\dots,a(\mathbf{x}_m))\,t_k(\mathbf{y})$, a **branch** net encoding the input function at fixed sensors and a **trunk** net encoding the query location. Flexible output locations; input must be sampled at fixed sensors.

**Others.** Graph neural operators (irregular meshes), transformers as operators, U-Net surrogates, latent-space evolution (encode, evolve with a learned ODE, decode). Weather models (GraphCast, FourCastNet, GenCast) are operator learning at scale, now rivalling numerical weather prediction on many metrics.

**Evaluation.** Relative $L^2$ error on held-out inputs; long-rollout stability (errors compound for autoregressive surrogates); conservation errors; physical spectra (energy spectra in turbulence); speed-up **including** the cost of generating training data; and out-of-distribution inputs.

---

## 34.4 Conservation by construction: Hamiltonian and Lagrangian networks

**Hamiltonian neural networks** (Greydanus et al. 2019). Learn a scalar $H_\theta(\mathbf{q},\mathbf{p})$ and define dynamics
$$
\dot{\mathbf{q}}=\frac{\partial H_\theta}{\partial\mathbf{p}},\qquad\dot{\mathbf{p}}=-\frac{\partial H_\theta}{\partial\mathbf{q}}.
$$
Train by matching observed time derivatives. **Theorem:** $H_\theta$ is exactly conserved along the learned flow.
*Proof.* $\frac{d}{dt}H_\theta=\frac{\partial H_\theta}{\partial\mathbf{q}}\cdot\dot{\mathbf{q}}+\frac{\partial H_\theta}{\partial\mathbf{p}}\cdot\dot{\mathbf{p}}=\frac{\partial H_\theta}{\partial\mathbf{q}}\cdot\frac{\partial H_\theta}{\partial\mathbf{p}}-\frac{\partial H_\theta}{\partial\mathbf{p}}\cdot\frac{\partial H_\theta}{\partial\mathbf{q}}=0$. ∎
The flow also preserves phase-space volume (Liouville: the vector field is divergence-free, $\nabla\cdot(\partial_pH,-\partial_qH)=\partial_q\partial_pH-\partial_p\partial_qH=0$). An unconstrained network for $(\dot{\mathbf{q}},\dot{\mathbf{p}})$ has neither property; small errors accumulate into energy drift (the lab shows a dissipative drift). Integrate with **symplectic** schemes (leapfrog/Störmer–Verlet), which exactly conserve a "shadow" Hamiltonian close to $H$, giving bounded energy error over exponentially long times.

**Lagrangian neural networks** learn $L_\theta(\mathbf{q},\dot{\mathbf{q}})$ and obtain accelerations from the Euler–Lagrange equation: $\ddot{\mathbf{q}}=(\nabla_{\dot q}\nabla_{\dot q}^\top L)^{-1}[\nabla_qL-(\nabla_q\nabla_{\dot q}^\top L)\dot{\mathbf{q}}]$ — useful when canonical momenta are unknown.

**Beyond.** Dissipative systems (port-Hamiltonian / GENERIC structures: energy conservation plus entropy production), Noether-based symmetry discovery, and **equivariant MLIPs** (Chapter 36) where forces are gradients of a learned invariant energy — the most successful instance of conservation by construction in science.

---

## 34.5 Hybrids, closures and inverse design

* **Closure models.** Learn unresolved terms (subgrid stresses in turbulence LES, exchange–correlation functionals in DFT) and embed them in a solver; train *through* the solver with differentiable simulation so that the learned term improves the full simulation, not just a one-step error ("solver-in-the-loop").
* **Learned solvers.** Learn preconditioners, multigrid smoothers, or time-stepping corrections; guarantee convergence by keeping a classical solver as fallback.
* **Differentiable simulation** for inverse design: optimise geometry or material parameters by back-propagating through a solver (adjoint methods; Chapter 38 derives the adjoint).
* **Operator surrogates in optimisation loops:** cheap evaluation enables uncertainty quantification and Bayesian inverse problems (Chapter 14).

**When to use what.** Few repeated solves → classical solver. Many solves of the same family (design loops, ensembles, real-time) → operator surrogate trained on solver data. Sparse measurements with partially known physics → PINN-style inverse problem or hybrid. Known invariances/conservation laws → put them in the architecture.

---

## 34.6 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

# 1) Physics-informed least squares (random-feature PINN): u'' = -pi^2 sin(pi x), u(0)=u(1)=0
m = 200
w = rng.normal(0, 8, m); b = rng.uniform(-8, 8, m)              # fixed random inner weights
def feats(x):
    t = np.tanh(np.outer(x, w) + b)
    return t, (-2 * t * (1 - t ** 2)) * w ** 2                    # features and their second derivatives
xc = np.linspace(0, 1, 100)
T, T2 = feats(xc); Tb, _ = feats(np.array([0.0, 1.0]))
A = np.vstack([np.c_[T2, np.zeros(len(xc))], 10 * np.c_[Tb, np.ones(2)]])   # PDE rows, weighted BC rows
rhs = np.r_[-np.pi ** 2 * np.sin(np.pi * xc), [0.0, 0.0]]
coef = np.linalg.lstsq(A, rhs, rcond=None)[0]
xt = np.linspace(0, 1, 1000); Tt, _ = feats(xt)
u = Tt @ coef[:-1] + coef[-1]
print(f"random-feature PINN: max error vs sin(pi x) = {np.abs(u - np.sin(np.pi * xt)).max():.2e}")

# 2) Fourier-layer operator learning for -u'' + u = f (periodic), learned from noisy data, applied on a finer grid
def solve(f):
    k = np.fft.rfftfreq(len(f), 1 / len(f)); return np.fft.irfft(np.fft.rfft(f) / (k ** 2 + 1), len(f))
def random_forcing(N, kmax=8):
    x = np.arange(N) * 2 * np.pi / N
    return rng.normal() + sum((rng.normal() * np.sin(k * x) + rng.normal() * np.cos(k * x)) / k for k in range(1, kmax + 1))
N, modes = 64, 9
F = np.array([random_forcing(N) for _ in range(200)])
U = np.array([solve(f) for f in F]) + 0.01 * rng.normal(size=(200, N))         # noisy solver data
Fh, Uh = np.fft.rfft(F)[:, :modes], np.fft.rfft(U)[:, :modes]
R = (np.conj(Fh) * Uh).sum(0) / (np.abs(Fh) ** 2).sum(0)                     # least-squares Fourier multipliers
print("learned multipliers:", np.round(R.real[:5], 4), " exact 1/(k^2+1):", np.round(1 / (np.arange(5) ** 2 + 1), 4))
def fno_apply(f):
    fh = np.fft.rfft(f); out = np.zeros_like(fh); out[:modes] = R * fh[:modes]; return np.fft.irfft(out, len(f))
for Nt in [64, 256]:
    errs = []
    for _ in range(50):
        ft = random_forcing(Nt); errs.append(np.linalg.norm(fno_apply(ft) - solve(ft)) / np.linalg.norm(solve(ft)))
    print(f"grid N={Nt:3d}: mean relative L2 error {np.mean(errs):.2e}" + ("   (trained on N=64 only)" if Nt != 64 else ""))

# 3) Hamiltonian structure: learned H conserves energy; an unconstrained vector field drifts
n = 400; q = rng.uniform(-2, 2, n); p = rng.uniform(-2, 2, n)
dq = p + 0.01 * rng.normal(size=n); dp = -np.sin(q) + 0.01 * rng.normal(size=n)   # noisy pendulum derivatives
terms = [(a, c) for a in range(5) for c in range(5) if 0 < a + c <= 4]        # H = sum theta_ac q^a p^c
dHdp = lambda q, p: np.stack([c * q ** a * p ** max(c - 1, 0) if c > 0 else 0 * q for a, c in terms], -1)
dHdq = lambda q, p: np.stack([a * q ** max(a - 1, 0) * p ** c if a > 0 else 0 * q for a, c in terms], -1)
theta = np.linalg.lstsq(np.vstack([dHdp(q, p), -dHdq(q, p)]), np.r_[dq, dp], rcond=None)[0]
bt = [(a, c) for a in range(4) for c in range(4) if a + c <= 3]
Phi = lambda q, p: np.stack([q ** a * p ** c for a, c in bt], -1)
cq = np.linalg.lstsq(Phi(q, p), dq, rcond=None)[0]; cp = np.linalg.lstsq(Phi(q, p), dp, rcond=None)[0]
H_true = lambda q, p: p ** 2 / 2 - np.cos(q)
def rk4_energy(fq, fp, q, p, h=0.05, steps=4000):
    E = []
    for _ in range(steps):
        k1 = (fq(q, p), fp(q, p)); k2 = (fq(q + h / 2 * k1[0], p + h / 2 * k1[1]), fp(q + h / 2 * k1[0], p + h / 2 * k1[1]))
        k3 = (fq(q + h / 2 * k2[0], p + h / 2 * k2[1]), fp(q + h / 2 * k2[0], p + h / 2 * k2[1]))
        k4 = (fq(q + h * k3[0], p + h * k3[1]), fp(q + h * k3[0], p + h * k3[1]))
        q = q + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); p = p + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        E.append(H_true(q, p))
    return np.array(E)
for name, fq, fp in [("Hamiltonian model", lambda q, p: dHdp(q, p) @ theta, lambda q, p: -dHdq(q, p) @ theta),
                     ("unconstrained model", lambda q, p: Phi(q, p) @ cq, lambda q, p: Phi(q, p) @ cp)]:
    E = rk4_energy(fq, fp, 1.0, 0.0)
    print(f"{name:20s}: true energy starts {-np.cos(1):.4f}, range over 200 time units [{E.min():.4f}, {E.max():.4f}], final {E[-1]:.4f}")
```

---

## 34.7 Worked problems

**Problem 1.** Construct a network ansatz that satisfies $u(0)=1$ and $u(1)=2$ exactly on $[0,1]$.
*Solution.* $u_\theta(x)=1+x+x(1-x)N_\theta(x)$. At $x=0$: $1$; at $x=1$: $2$; the free network modifies the interior only.

**Problem 2.** Show that the FNO layer commutes with translations on a periodic grid.
*Solution.* Translating $v$ by $s$ multiplies $\hat v_k$ by $e^{-iks}$. The layer multiplies by $R_k$ (diagonal in $k$), so the output's modes are $R_k\hat v_ke^{-iks}$: the translated output. The pointwise $W$ and activation also commute with translations. Hence FNO layers are translation-equivariant, like CNNs, but with global receptive field.

**Problem 3.** Why does an energy-conserving learned model still show small energy oscillations in the lab?
*Solution.* The model conserves its **learned** $H_\theta$ exactly in continuous time, not the true $H$; $H_\theta\ne H$ slightly because of noise and the polynomial basis, so the true energy oscillates as the trajectory follows level sets of $H_\theta$. The oscillation is bounded (no drift). RK4 itself is not symplectic, but at this step size its energy error is much smaller than the model error.

---

## 34.8 Quiz

**Q1 (single).** The main practical advantage of PINNs over classical solvers is usually

- (A) faster forward solves on simple geometries (B) inverse problems that combine sparse data with known equations (C) guaranteed convergence (D) no need for derivatives

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** For forward problems classical solvers are typically faster and more accurate; PINNs shine where data and partial physics must be combined.
</details>

**Q2 (single).** An FNO trained at 64 grid points can be evaluated at 256 points because

- (A) it interpolates the input (B) its parameters are Fourier multipliers of a kernel, independent of the grid (C) it was trained on all resolutions (D) it ignores the input

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The learned operator acts on modes; the FFT on the finer grid gives the same low modes. The lab shows similar error at both resolutions.
</details>

**Q3 (single).** In a Hamiltonian neural network, the learned $H_\theta$ is conserved because

- (A) of weight decay (B) $\dot H_\theta=\partial_qH\,\partial_pH-\partial_pH\,\partial_qH=0$ identically (C) training data is noise-free (D) the integrator is Euler

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The symplectic structure makes the time derivative vanish for any $H_\theta$.
</details>

**Q4 (single).** A frequent cause of PINN training failure is

- (A) too few parameters (B) imbalanced loss terms and spectral bias, seen as disparate NTK eigenvalues (C) using tanh (D) exact boundary conditions

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The random-feature lab shows expressivity is rarely the bottleneck; optimisation is.
</details>

**Q5 (single).** A hard Dirichlet boundary condition can be imposed by

- (A) a large penalty weight (B) writing $u=g+d\cdot N_\theta$ with $d=0$ on the boundary (C) more collocation points (D) early stopping

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Penalties only approximate the constraint.
</details>

**Q6 (multiple).** Fair evaluation of a neural-operator surrogate includes

- (A) the cost of generating training data (B) long-rollout stability (C) out-of-distribution inputs (D) only the one-step training error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** One-step error hides compounding errors and data costs.
</details>

**Q7 (multiple).** Ways to embed physics as hard constraints

- (A) equivariant architectures (B) Hamiltonian/Lagrangian parameterisations (C) divergence-free fields as curls of a potential (D) adding the PDE residual to the loss

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** (D) is a soft constraint.
</details>

**Q8 (multiple).** About DeepONet

- (A) uses branch and trunk networks (B) rests on a universal approximation theorem for operators (C) requires a periodic domain (D) can be queried at arbitrary output locations

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Periodicity is a convenience for FFT-based FNOs, not a DeepONet requirement.
</details>

---

## 34.9 Projects

!!! example "Project 34.1 — Inverse problem: recover a spatially varying diffusivity"
    Simulate 2D heat diffusion with an unknown inhomogeneous diffusivity $D(\mathbf{x})$ (e.g. a material with an inclusion). Given sparse noisy temperature sensors, recover $D$ with (a) a PINN with $D_\phi$ as a second network, (b) adjoint-based optimisation through a finite-difference solver. Compare accuracy, robustness to noise and cost; quantify uncertainty with an ensemble or Laplace approximation.

!!! example "Project 34.2 — Operator learning for a materials PDE"
    Generate data for the Cahn–Hilliard or phase-field crystal equation with random initial conditions. Train an FNO and a U-Net surrogate to predict the state after time $\Delta t$; roll out autoregressively for 100 steps. Evaluate structure factors and domain-size growth laws ($L\propto t^{1/3}$) against the solver, test resolution transfer, and diagnose instabilities (try noise injection and spectral regularisation).

---

## 34.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Reliable PINN training and error certificates** | Natural-gradient/second-order optimisers, a-posteriori error estimators, hybrid FEM–NN | J. Comput. Phys., SIAM J. Sci. Comput., ICLR |
| **Stable long rollouts of learned surrogates** | Spectral/energy-preserving architectures, generative (diffusion) surrogates, multi-step training | NeurIPS, ICML, PNAS |
| **Foundation models for PDEs** | Pretraining across equation families, in-context operator learning | NeurIPS, ICLR, Nature Machine Intelligence |
| **Learned closures that generalise** | Solver-in-the-loop training, symbolic distillation, physical constraints (realisability, Galilean invariance) | JFM, PRFluids, PRL |
| **Learning dissipative and open-system dynamics** | Port-Hamiltonian/GENERIC networks, Lindblad structure for quantum dynamics | PRX, PRL, NeurIPS |

---

## 34.11 Summary

* PINNs add PDE residuals to the loss; their hard part is optimisation (NTK imbalance, stiffness), and they excel at inverse problems.
* Hard constraints (exact BCs, symmetries, Hamiltonian structure) hold everywhere and simplify training.
* Neural operators learn maps between functions; FNO is a learned Fourier multiplier with resolution invariance; DeepONet uses branch and trunk nets.
* Hamiltonian networks conserve learned energy exactly; combine with symplectic integration for long-time stability.
