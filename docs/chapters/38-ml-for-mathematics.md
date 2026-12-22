# Chapter 38 — ML for mathematics and scientific computing

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Derive the adjoint method for neural ODEs and differentiable simulators, and implement it with constant memory in the number of steps.
    2. Explain how ML accelerates numerical methods (learned solvers, preconditioners, multigrid, surrogates) while keeping guarantees.
    3. Use ML to discover mathematical conjectures (feature attribution on invariants, sparse regression), and understand how such discoveries were made and proved.
    4. Describe neural and LLM-based theorem proving in formal systems (Lean), symbolic mathematics with transformers, and their evaluation.
    5. Frame algorithm and construction discovery as search (tensor decomposition, evolutionary program search, cross-entropy method) and apply it to small problems.

**Prerequisites:** Chapters 3, 6, 20, 25, 26, 34.

---

## 38.1 Neural ODEs and the adjoint method

A **neural ODE** (Chen et al. 2018) defines a continuous-depth model $\frac{d\mathbf{x}}{dt}=f_\theta(\mathbf{x},t)$, $\mathbf{x}(0)=\mathbf{x}_0$, output $\mathbf{x}(T)$. A ResNet step $\mathbf{x}_{k+1}=\mathbf{x}_k+hf(\mathbf{x}_k)$ is its Euler discretisation. Uses: continuous-time dynamics from irregular data, continuous normalising flows (Chapter 22), and **any differentiable simulator** whose parameters we want to fit.

**Problem.** Compute $\frac{dL}{d\theta}$ for $L(\mathbf{x}(T))$. Back-propagating through the solver's steps needs memory $O(\text{steps})$. The adjoint method needs $O(1)$ memory.

**Theorem (adjoint).** Define the adjoint $\mathbf{a}(t)=\frac{\partial L}{\partial\mathbf{x}(t)}$ (row vector). Then
$$
\frac{d\mathbf{a}}{dt}=-\mathbf{a}\,\frac{\partial f}{\partial\mathbf{x}},\quad\mathbf{a}(T)=\frac{\partial L}{\partial\mathbf{x}(T)},\qquad\frac{dL}{d\theta}=\int_0^T\mathbf{a}(t)\frac{\partial f}{\partial\theta}\,dt .
$$
*Proof (Lagrangian method).*
1. Augment the loss with a multiplier enforcing the ODE: $\mathcal{L}=L(\mathbf{x}(T))-\int_0^T\mathbf{a}(t)\big(\dot{\mathbf{x}}-f(\mathbf{x},\theta)\big)dt$. Since the constraint holds, $\mathcal{L}=L$ for any $\mathbf{a}$, so $\frac{dL}{d\theta}=\frac{d\mathcal{L}}{d\theta}$.
2. Differentiate, with $\mathbf{x}_\theta=\partial\mathbf{x}/\partial\theta$: $\frac{d\mathcal{L}}{d\theta}=\frac{\partial L}{\partial\mathbf{x}(T)}\mathbf{x}_\theta(T)-\int_0^T\mathbf{a}\big(\dot{\mathbf{x}}_\theta-f_\mathbf{x}\mathbf{x}_\theta-f_\theta\big)dt$.
3. Integrate $\int\mathbf{a}\dot{\mathbf{x}}_\theta$ by parts: $=\mathbf{a}(T)\mathbf{x}_\theta(T)-\mathbf{a}(0)\mathbf{x}_\theta(0)-\int\dot{\mathbf{a}}\mathbf{x}_\theta$; and $\mathbf{x}_\theta(0)=0$ (the initial condition does not depend on $\theta$).
4. Collect: $\frac{d\mathcal{L}}{d\theta}=\big(\tfrac{\partial L}{\partial\mathbf{x}(T)}-\mathbf{a}(T)\big)\mathbf{x}_\theta(T)+\int_0^T(\dot{\mathbf{a}}+\mathbf{a}f_\mathbf{x})\mathbf{x}_\theta\,dt+\int_0^T\mathbf{a}f_\theta\,dt$.
5. Choose $\mathbf{a}$ to kill the terms involving the expensive $\mathbf{x}_\theta$: $\mathbf{a}(T)=\partial L/\partial\mathbf{x}(T)$ and $\dot{\mathbf{a}}=-\mathbf{a}f_\mathbf{x}$. What remains is $\int\mathbf{a}f_\theta dt$. ∎

**Algorithm.** Solve forward to $\mathbf{x}(T)$. Then solve backward from $T$ to $0$ the augmented system $[\dot{\mathbf{x}},\dot{\mathbf{a}},\dot{\mathbf{g}}]=[f,-\mathbf{a}f_\mathbf{x},-\mathbf{a}f_\theta]$ starting from $[\mathbf{x}(T),\partial L/\partial\mathbf{x}(T),\mathbf{0}]$; at $t=0$, $\mathbf{g}=\int_0^T\mathbf{a}f_\theta dt=dL/d\theta$. The vector–Jacobian products $\mathbf{a}f_\mathbf{x}$, $\mathbf{a}f_\theta$ come from reverse-mode autodiff. **Caveat:** re-integrating $\mathbf{x}$ backward can be unstable for dissipative or chaotic systems (errors grow); use checkpointing (store some states, recompute between them) or "discretise-then-optimise" with the solver's own adjoint. The same derivation underlies adjoint methods in PDE-constrained optimisation, seismic inversion and shape optimisation.

**Variants.** Augmented neural ODEs (extra dimensions to overcome the fact that ODE flows cannot cross trajectories — homeomorphism constraint), neural SDEs, neural CDEs for irregular time series, and **universal differential equations** (known physics plus a learned term; Rackauckas et al.).

---

## 38.2 ML inside numerical methods

**Learned components with guarantees.** The safest pattern keeps a classical method that guarantees correctness and lets ML improve speed:
* **Preconditioners and initial guesses** for iterative linear solvers: Krylov methods converge to the exact solution regardless; a learned preconditioner only changes the iteration count.
* **Multigrid**: learn prolongation/restriction operators or smoothers (Greenfeld et al. 2019).
* **Time stepping**: learn corrections to coarse solvers (solver-in-the-loop, Chapter 34), or the "parareal" coarse propagator.
* **Adaptive mesh refinement** and **sparse grid** choices via RL.
* **Quadrature and integration**: learned importance sampling (flows) for high-dimensional integrals, with unbiased estimators.

**Learned numerical schemes.** Learn finite-difference coefficients that are accurate on coarse grids for a specific PDE family (Bar-Sinai et al. 2019); with built-in conservation (flux form), stability is easier to keep.

**Randomised numerical linear algebra** (sketching, randomised SVD) is a sister field: it gives provable approximation guarantees and is often the right tool before learning anything.

---

## 38.3 ML-guided conjecture discovery

**The pattern** (Davies et al., Nature 2021). (1) Generate data: many mathematical objects with computed invariants $X(z)$ and a target $Y(z)$. (2) Train a model to predict $Y$ from $X$; if it beats chance, a relationship exists. (3) Use **attribution** (gradient saliency, Chapter 31) to find which invariants matter. (4) The mathematician forms a precise conjecture from those invariants and **proves** it. Outcomes: a new relationship between algebraic and geometric invariants of knots (the signature related to the "natural slope"), and progress on the combinatorial invariance conjecture for Kazhdan–Lusztig polynomials.

**Sparse regression for identities.** When the relation may be a simple formula, regress the target on a library of candidate invariants with sparsity (as SINDy, Chapter 37). The lab "discovers" that the number of triangles in a graph is $\mathrm{tr}(A^3)/6$ from random graphs.
*Proof of the identity.* $(A^3)_{ii}=\sum_{j,k}A_{ij}A_{jk}A_{ki}$ counts closed walks of length 3 from $i$. A closed 3-walk visits three distinct vertices (no self-loops), i.e. a triangle. Each triangle contributes 6 closed walks: 3 starting vertices × 2 directions. Hence $\mathrm{tr}(A^3)=6\times\#\text{triangles}$. ∎ The ML step finds the candidate; the proof makes it mathematics.

**Experimental mathematics.** The Ramanujan Machine searches for continued-fraction formulas for constants; integer-sequence models (OEIS) propose recurrences; GNNs predict properties of combinatorial objects. Always verify with exact arithmetic and prove.

---

## 38.4 Theorem proving and symbolic mathematics

**Formal proof.** In proof assistants (Lean 4 with Mathlib, Coq, Isabelle), a proof is a sequence of **tactics** transforming goals until none remain; the kernel checks every step, so a found proof is certainly correct. This makes theorem proving an ideal RL/search domain: perfect verification, sparse reward.

**Approaches.**
* **Language-model provers**: predict the next tactic given the proof state; combine with best-first or Monte-Carlo tree search over proof states (GPT-f, HyperTree Proof Search, ReProver with premise retrieval).
* **Expert iteration**: attempt many theorems, add found proofs to training data, retrain (Polu et al.). With synthetic problem generation and RL, systems such as AlphaProof reached IMO silver-medal level on formalised problems (2024); LLM provers continue to improve on miniF2F and PutnamBench.
* **Autoformalisation**: translate informal statements and proofs into Lean — the bottleneck for scaling formal mathematics; errors in formal statements (proving the wrong theorem) are a key risk, so check statements carefully.
* **Informal reasoning**: LLMs solving competition mathematics in natural language need verification (by humans, formal checkers, or numerical tests).

**Symbolic mathematics with transformers.** Lample & Charton (2020) trained seq2seq transformers to integrate functions and solve ODEs, generating training pairs by differentiating random expressions (backward generation). They outperformed computer-algebra systems on their test distribution but generalise poorly outside it — a lesson on distribution shift. Outputs are easily verified (differentiate the proposed antiderivative), so use generate-and-verify.

---

## 38.5 Discovering algorithms and constructions

**Algorithms as tensor decompositions.** Multiplying $2\times2$ matrices is a bilinear map, represented by a $4\times4\times4$ tensor $\mathcal{T}$ with $\mathcal{T}_{(ik),(kj),(ij)}=1$. A decomposition $\mathcal{T}=\sum_{r=1}^R\mathbf{u}_r\otimes\mathbf{v}_r\otimes\mathbf{w}_r$ gives an algorithm using $R$ scalar multiplications: $m_r=(\mathbf{u}_r\cdot\mathrm{vec}A)(\mathbf{v}_r\cdot\mathrm{vec}B)$, $\mathrm{vec}C=\sum_r m_r\mathbf{w}_r$. The naive algorithm has $R=8$; **Strassen's** has $R=7$, and applied recursively gives $O(n^{\log_27})=O(n^{2.807})$. AlphaTensor (Fawzi et al., Nature 2022) cast decomposition as a single-player game solved by RL with MCTS and found new low-rank decompositions (e.g. for $4\times4$ matrices in modular arithmetic, 47 multiplications vs 49). The lab verifies Strassen's decomposition exactly.

**Program search with LLMs.** FunSearch (Romera-Paredes et al., Nature 2024): an LLM proposes code for a priority function; an evaluator scores the constructions it produces; the best programs are fed back (evolutionary loop). It found larger cap sets in dimension 8 than previously known and better bin-packing heuristics. AlphaEvolve extends this to algorithms and mathematical constructions broadly. Key ingredients: **a cheap, exact evaluator** and a search space of programs (interpretable, generalisable).

**Cross-entropy method and RL for constructions.** Wagner (2021) used the cross-entropy method with a small network to find counterexamples to graph-theory conjectures. CEM keeps a distribution over constructions, samples, keeps the elite fraction, refits the distribution, and repeats — the lab finds an optimal 13-bit Barker sequence (aperiodic autocorrelations all of magnitude ≤ 1, energy 6).

---

## 38.6 Code lab

```python
import numpy as np
from sklearn.linear_model import Lasso, LinearRegression
rng = np.random.default_rng(0)

# 1) Adjoint method for an ODE (Lotka-Volterra), checked against finite differences
def f(x, th):
    a, b, d, g = th; return np.array([a * x[0] - b * x[0] * x[1], d * x[0] * x[1] - g * x[1]])
def f_x(x, th):
    a, b, d, g = th; return np.array([[a - b * x[1], -b * x[0]], [d * x[1], d * x[0] - g]])
def f_th(x, th):
    return np.array([[x[0], -x[0] * x[1], 0, 0], [0, 0, x[0] * x[1], -x[1]]])
def rk4(fun, y, t0, t1, n):
    h = (t1 - t0) / n
    for i in range(n):
        t = t0 + i * h
        k1 = fun(t, y); k2 = fun(t + h / 2, y + h / 2 * k1); k3 = fun(t + h / 2, y + h / 2 * k2); k4 = fun(t + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y
theta = np.array([1.0, 0.5, 0.4, 0.8]); x0 = np.array([2.0, 1.0]); T, n = 5.0, 2000; target = np.array([1.0, 1.0])
loss = lambda th: np.sum((rk4(lambda t, y: f(y, th), x0, 0, T, n) - target) ** 2)
xT = rk4(lambda t, y: f(y, theta), x0, 0, T, n)
def augmented(t, y):                       # [x, a, g]: x' = f, a' = -a f_x, g' = -a f_theta (integrated backward)
    x, a = y[:2], y[2:4]
    return np.concatenate([f(x, theta), -a @ f_x(x, theta), -a @ f_th(x, theta)])
yb = rk4(augmented, np.concatenate([xT, 2 * (xT - target), np.zeros(4)]), T, 0.0, n)
eps = 1e-6
fd = np.array([(loss(theta + eps * e) - loss(theta - eps * e)) / (2 * eps) for e in np.eye(4)])
print("adjoint gradient:          ", np.round(yb[4:], 6))
print("finite-difference gradient:", np.round(fd, 6))
print("initial state recovered by backward solve:", np.round(yb[:2], 6), "(stored memory: O(1) in the number of steps)")

# 2) Conjecture discovery: which invariants predict the number of triangles?
X, y = [], []
for _ in range(400):
    m = rng.integers(8, 20); p = rng.uniform(0.1, 0.6)
    A = np.triu((rng.random((m, m)) < p).astype(float), 1); A = A + A.T
    tri = sum(A[i, j] * A[j, k] * A[i, k] for i in range(m) for j in range(i + 1, m) for k in range(j + 1, m))
    ev = np.linalg.eigvalsh(A); deg = A.sum(1)
    X.append([np.sum(ev ** k) for k in range(1, 6)] + [A.sum() / 2, np.sum(deg ** 2), np.sum(deg ** 3), m]); y.append(tri)
X, y = np.array(X), np.array(y)
names = ["tr A", "tr A^2", "tr A^3", "tr A^4", "tr A^5", "edges", "sum deg^2", "sum deg^3", "n"]
sd = X.std(0); sd[sd == 0] = 1
lasso = Lasso(alpha=0.5, max_iter=100000).fit(X / sd, y)
selected = [i for i, c in enumerate(lasso.coef_) if abs(c) > 1e-6]
refit = LinearRegression(fit_intercept=False).fit(X[:, selected], y)
print("selected invariants:", [names[i] for i in selected], " refit coefficient(s):", np.round(refit.coef_, 6), "(1/6 =", round(1 / 6, 6), ")")

# 3) Strassen's algorithm as a rank-7 decomposition of the 2x2 matrix-multiplication tensor
Tm = np.zeros((4, 4, 4))
for i in range(2):
    for j in range(2):
        for k in range(2):
            Tm[2 * i + k, 2 * k + j, 2 * i + j] = 1            # vec index: A_ik, B_kj -> C_ij
U = np.array([[1, 0, 0, 1], [0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 0, 1], [1, 1, 0, 0], [-1, 0, 1, 0], [0, 1, 0, -1]])
V = np.array([[1, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, -1], [-1, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]])
W = np.array([[1, 0, 0, 1], [0, 0, 1, -1], [0, 1, 0, 1], [1, 0, 1, 0], [-1, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]])
print("Strassen reconstruction error:", np.abs(np.einsum("ra,rb,rc->abc", U, V, W) - Tm).max())
Am, Bm = rng.normal(size=(2, 2)), rng.normal(size=(2, 2))
mults = (U @ Am.ravel()) * (V @ Bm.ravel())                     # 7 scalar multiplications
print("C from 7 products equals A @ B:", np.allclose((W.T @ mults).reshape(2, 2), Am @ Bm))

# 4) Cross-entropy method finds an optimal low-autocorrelation (Barker) sequence of length 13
nb = 13
energy = lambda S: sum(np.sum(S[:, : nb - k] * S[:, k:], 1) ** 2 for k in range(1, nb))
p = np.full(nb, 0.5); best = (np.inf, None)
for it in range(200):
    S = np.where(rng.random((500, nb)) < p, 1, -1); E = energy(S)
    elite = S[np.argsort(E)[:50]]; p = 0.7 * p + 0.3 * (elite == 1).mean(0)
    if E.min() < best[0]: best = (E.min(), S[np.argmin(E)])
s = best[1]; C = [int(np.sum(s[: nb - k] * s[k:])) for k in range(1, nb)]
print(f"best energy {best[0]} (optimum 6); autocorrelations {C}")
```

---

## 38.7 Worked problems

**Problem 1.** Apply the adjoint method to $\dot x=-\theta x$, $x(0)=x_0$, $L=x(T)$. Verify against the closed form.
*Solution.* $x(t)=x_0e^{-\theta t}$, so $dL/d\theta=-Tx_0e^{-\theta T}$. Adjoint: $\dot a=-a\,\partial f/\partial x=\theta a$ with $a(T)=1$, so $a(t)=e^{-\theta(T-t)}$. Then $\frac{dL}{d\theta}=\int_0^Ta(t)\frac{\partial f}{\partial\theta}dt=\int_0^Te^{-\theta(T-t)}(-x_0e^{-\theta t})dt=-x_0e^{-\theta T}T$. ✓

**Problem 2.** Why does a found Lean proof not need to be checked by a human, while an LLM's natural-language proof does?
*Solution.* Lean's small trusted kernel type-checks every step against the axioms; correctness reduces to the kernel and the faithfulness of the **formal statement**. Natural-language proofs have no mechanical checker and may contain plausible but invalid steps. The remaining human task in the formal case is to confirm the formal statement means what was intended.

**Problem 3.** Strassen's algorithm uses 18 additions vs 4 for the naive method. Why is it still asymptotically faster?
*Solution.* Recursively applied to $n\times n$ matrices split into $2\times2$ blocks, multiplications of blocks cost $T(n/2)$ each while additions cost $O(n^2)$: $T(n)=7T(n/2)+O(n^2)$, so $T(n)=O(n^{\log_27})$ by the master theorem. The additions only affect the constant.

---

## 38.8 Quiz

**Q1 (single).** The adjoint method's memory cost in the number of solver steps is

- (A) linear (B) quadratic (C) constant (ignoring checkpointing) (D) exponential

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The state is recomputed by integrating backward rather than stored.
</details>

**Q2 (single).** The adjoint satisfies

- (A) $\dot{\mathbf{a}}=\mathbf{a}f_\mathbf{x}$ forward in time from $\mathbf{a}(0)=0$ (B) $\dot{\mathbf{a}}=-\mathbf{a}f_\mathbf{x}$ backward from $\mathbf{a}(T)=\partial L/\partial\mathbf{x}(T)$ (C) $\mathbf{a}=f$ (D) $\dot{\mathbf{a}}=0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Chosen to eliminate the sensitivity terms $\mathbf{x}_\theta$.
</details>

**Q3 (single).** In the Davies et al. workflow, the role of ML is to

- (A) prove theorems (B) detect that a relationship exists and point, via attribution, to the relevant invariants (C) replace mathematicians (D) generate random knots only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Mathematicians formulated and proved the conjectures.
</details>

**Q4 (single).** A rank-$R$ decomposition of the matrix-multiplication tensor yields an algorithm with

- (A) $R$ additions (B) $R$ scalar multiplications (C) $R^2$ multiplications (D) no multiplications

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Each rank-one term is one product of two linear forms.
</details>

**Q5 (single).** Why are proof assistants attractive environments for RL?

- (A) rewards are dense (B) verification is exact and automatic (C) the state space is small (D) proofs are short

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Perfect verification makes search reliable despite sparse rewards.
</details>

**Q6 (multiple).** Safe ways to use learning inside numerical solvers

- (A) learned preconditioners for Krylov methods (B) learned initial guesses for Newton iterations (C) replacing a convergent solver with an unverified network in a safety-critical code (D) learned multigrid smoothers

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** The classical outer method preserves correctness.
</details>

**Q7 (multiple).** Ingredients of FunSearch-style discovery

- (A) an LLM proposing programs (B) an exact, cheap evaluator (C) an evolutionary loop keeping the best programs (D) human labelling of every candidate

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
</details>

**Q8 (multiple).** Limitations of transformer-based symbolic integration

- (A) poor generalisation outside the training distribution of expressions (B) outputs cannot be verified (C) dependence on how training pairs were generated (D) they can be combined with verification by differentiation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.** (B) is false: differentiating the answer verifies it, which (D) exploits.
</details>

---

## 38.9 Projects

!!! example "Project 38.1 — Universal differential equations for an experimental system"
    Take time-series data from a physical system with partly known dynamics (e.g. a driven pendulum with unknown friction, or magnetisation dynamics with unknown damping). Fit a universal differential equation (known terms + neural correction) with the adjoint method; then distil the neural term into a symbolic expression (SINDy/PySR). Compare forecasting accuracy and the physical plausibility of the discovered term, and test on held-out driving conditions.

!!! example "Project 38.2 — Search for a better construction"
    Choose an open combinatorial or algebraic optimisation problem with an exact evaluator (e.g. low-autocorrelation binary sequences for $n\ge60$, cap sets in small dimensions, sphere packing configurations, or low-rank decompositions of small tensors over $\mathbb{Z}_2$). Implement CEM, simulated annealing, and an evolutionary program search (optionally with an LLM proposing heuristics). Report best constructions found, compare with known records, and analyse which inductive biases helped.

---

## 38.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Scalable autoformalisation and formal proof search** | LLM provers with retrieval, RL from verifier feedback, synthetic theorem generation | ICLR, NeurIPS, ITP, CICM |
| **ML-assisted discovery in pure mathematics** | Invariant datasets + attribution, program search for constructions, human–AI collaboration protocols | Nature, PNAS, Experimental Mathematics |
| **Learned solvers with guarantees** | Learned preconditioners/multigrid with convergence proofs, error estimators | SIAM J. Sci. Comput., J. Comput. Phys., NeurIPS |
| **Stable adjoints for chaotic and stiff systems** | Shadowing/least-squares adjoints, checkpointing, discretise-then-optimise | J. Comput. Phys., SIAM J. Sci. Comput. |
| **New fast algorithms** | Tensor decomposition search, LLM-guided algorithm evolution, verified implementations | Nature, STOC/FOCS (for proofs), SODA |

---

## 38.11 Summary

* The adjoint method computes ODE/simulator gradients with constant memory by integrating a backward equation; it is derived by Lagrange multipliers and integration by parts.
* ML accelerates numerics best inside classical methods that guarantee correctness.
* ML finds candidate conjectures (attribution, sparse regression); proofs turn them into mathematics.
* Formal theorem proving combines LLMs with exact verification; algorithm discovery is search with exact evaluators (tensor decompositions, program evolution, CEM).
