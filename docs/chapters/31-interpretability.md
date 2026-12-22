# Chapter 31 — Interpretability and explainability

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Distinguish intrinsic from post-hoc, local from global, and attribution from mechanistic explanations, and state what each can and cannot show.
    2. Derive integrated gradients and prove its completeness axiom; explain the failure of plain gradients (saturation).
    3. Derive Shapley values from their axioms, compute them exactly for small models, and relate SHAP to linear models.
    4. Use probing with control tasks and causal interventions (activation patching) to test hypotheses about representations.
    5. Explain superposition and train a sparse autoencoder that recovers superposed features; connect interpretability to scientific discovery.

**Prerequisites:** Chapters 11, 16, 20, 24.

---

## 31.1 What do we want to explain?

* **Intrinsically interpretable models**: sparse linear models, small trees, GAMs, symbolic formulas (Chapter 37). Often competitive on tabular and scientific data — try them first (Rudin's argument for high-stakes decisions).
* **Post-hoc local attributions**: which input features drove this prediction?
* **Global explanations**: what has the model learned overall (feature importance, partial dependence, concepts)?
* **Mechanistic interpretability**: which internal circuits compute the output — reverse-engineering the algorithm.

**Evaluate explanations.** Explanations are claims; test them. *Faithfulness* (does removing high-attribution features change the output most? deletion/insertion curves), *sanity checks* (attributions should change when model weights are randomised — some saliency methods fail, Adebayo et al. 2018), *robustness*, and *usefulness* to humans in controlled studies. Plausibility to a human is not faithfulness.

---

## 31.2 Gradient-based attribution

**Saliency** $\partial f/\partial x_i$: cheap but local. **Saturation problem:** for $f(x)=\min(1,x)$ at $x=2$ the gradient is 0 though $x$ fully determines the output; ReLU networks have piecewise-constant gradients that are noisy and shattered.

**Integrated gradients** (Sundararajan et al. 2017). Choose a baseline $\mathbf{x}'$ (black image, zero embedding, reference molecule) and integrate gradients along the straight path:
$$
\mathrm{IG}_i(\mathbf{x})=(x_i-x_i')\int_0^1\frac{\partial f}{\partial x_i}\big(\mathbf{x}'+\alpha(\mathbf{x}-\mathbf{x}')\big)\,d\alpha .
$$
**Completeness:** $\sum_i\mathrm{IG}_i(\mathbf{x})=f(\mathbf{x})-f(\mathbf{x}')$.
*Proof.*
1. Let $\gamma(\alpha)=\mathbf{x}'+\alpha(\mathbf{x}-\mathbf{x}')$, so $\gamma'(\alpha)=\mathbf{x}-\mathbf{x}'$.
2. Chain rule: $\frac{d}{d\alpha}f(\gamma(\alpha))=\sum_i\frac{\partial f}{\partial x_i}(\gamma(\alpha))\,(x_i-x_i')$.
3. Integrate from 0 to 1 (fundamental theorem of calculus): $f(\mathbf{x})-f(\mathbf{x}')=\sum_i(x_i-x_i')\int_0^1\frac{\partial f}{\partial x_i}(\gamma(\alpha))d\alpha=\sum_i\mathrm{IG}_i$. ∎
IG also satisfies *sensitivity* (a feature that changes the output gets nonzero attribution, which saturation-blind gradients violate) and *implementation invariance* (depends only on the function). For a linear model, $\mathrm{IG}_i=w_i(x_i-x_i')$. In practice approximate the integral with 20–300 Riemann steps and check completeness numerically. **The baseline matters:** attributions explain the difference from the baseline, so choose it to mean "absence of signal" in your domain.

**Other methods.** SmoothGrad (average gradients over noisy copies), Grad-CAM (gradient-weighted feature maps for CNNs), attention maps (attention weights are not explanations by themselves: different attention patterns can give the same output; Jain & Wallace 2019).

---

## 31.3 Shapley values and SHAP

Treat features as players in a cooperative game with value $v(S)$ = model output when only features in $S$ are "present". **Shapley's theorem:** the unique attribution satisfying *efficiency* ($\sum_i\phi_i=v(N)-v(\varnothing)$), *symmetry* (interchangeable players get equal shares), *dummy* (a player adding nothing gets 0) and *additivity* (attributions of a sum of games add) is
$$
\phi_i=\sum_{S\subseteq N\setminus\{i\}}\frac{|S|!\,(|N|-|S|-1)!}{|N|!}\big(v(S\cup\{i\})-v(S)\big).
$$
*Derivation of the weights.* Consider all $|N|!$ orderings in which players join, equally likely. Player $i$'s marginal contribution in an ordering is $v(P\cup\{i\})-v(P)$ where $P$ is the set preceding it. For a given $S$, the number of orderings with predecessors exactly $S$ is $|S|!$ (orderings of $S$) times $(|N|-|S|-1)!$ (orderings of those after $i$). Dividing by $|N|!$ gives the weight. Efficiency follows because, in each ordering, marginal contributions telescope to $v(N)-v(\varnothing)$. ∎ (Uniqueness: additivity and symmetry/dummy pin down the value on the basis of "unanimity games", which span all games.)

**Defining "absent".** SHAP sets $v(S)=\mathbb{E}[f(\mathbf{x}_S,\mathbf{X}_{\bar S})]$: replace absent features by draws from a background distribution. *Interventional* (marginal) draws break correlations and may evaluate the model off-manifold; *observational* (conditional) draws respect correlations but credit features for their correlates. The two answer different questions.

**Linear model.** With interventional SHAP and independent features, $f=\mathbf{w}^\top\mathbf{x}+b$ gives $\phi_i=w_i(x_i-\mathbb{E}x_i)$ (each feature's marginal contribution is the same in every coalition). **Exact cost** is $2^{|N|}$ evaluations; KernelSHAP approximates by weighted regression, TreeSHAP computes exact values for tree ensembles in polynomial time.

**Pitfalls.** Attributions are not causal effects (Chapter 29); correlated features split credit arbitrarily; explanations can be manipulated by adversarially built models that behave differently off-manifold (Slack et al. 2020).

---

## 31.4 Probing and causal interventions

**Probes.** Train a simple (linear) classifier to predict a property (part of speech, magnetisation, bond order) from hidden activations. High accuracy shows the information is linearly decodable, **not** that the model uses it. Use **control tasks** (random labels with the same structure; Hewitt & Liang) — selectivity = probe accuracy minus control accuracy — and prefer simple probes.

**Interventions.** To show a representation is *used*, intervene:
* **Activation patching / causal tracing:** run the model on a clean input and a corrupted input; copy one activation from the clean run into the corrupted run; measure how much of the clean output is restored. Localises where information is processed (e.g. factual recall in mid-layer MLPs; Meng et al. 2022).
* **Ablation:** zero or mean-replace a neuron, head or direction and measure the effect.
* **Steering:** add a direction (e.g. difference of mean activations between two concepts) to change behaviour — evidence the direction is causally relevant.

**Circuits.** In small transformers, researchers have reverse-engineered complete algorithms: induction heads (copying previous continuations, underlying in-context learning), indirect-object identification circuits, and the Fourier-based modular-addition algorithm in grokked networks (Chapter 28).

---

## 31.5 Superposition and sparse autoencoders

**The puzzle.** Individual neurons are often **polysemantic** (respond to unrelated concepts). Elhage et al. (2022) showed with toy models that when features are **sparse**, a network can store more features than it has dimensions by assigning them nearly orthogonal directions — **superposition** — accepting small interference because features rarely co-occur. In $d$ dimensions one can place $\exp(O(d\epsilon^2))$ vectors with pairwise $|\cos|<\epsilon$ (Johnson–Lindenstrauss style), so capacity grows exponentially in $d$.

**Consequence.** Features are directions, not neurons, and there are more of them than dimensions, so PCA (at most $d$ orthogonal directions) cannot recover them.

**Sparse autoencoders (SAEs).** Learn an overcomplete dictionary: $\mathbf{z}=\mathrm{ReLU}(W_e\mathbf{a}+\mathbf{b})\in\mathbb{R}^m$ with $m\gg d$, $\hat{\mathbf{a}}=D^\top\mathbf{z}$, loss $\|\mathbf{a}-\hat{\mathbf{a}}\|^2+\lambda\|\mathbf{z}\|_1$, decoder rows normalised. The L1 penalty makes only a few features active per input, so the decoder rows align with the sparse underlying feature directions (this is sparse dictionary learning, with identifiability results from compressed sensing). Applied to LLM residual streams, SAEs yield millions of interpretable features (Bricken et al. 2023; Templeton et al. 2024), which can be used for steering and circuit analysis. Open issues: feature splitting with dictionary size, dead features, reconstruction error that still matters for model behaviour, and evaluating whether features are "real". The lab recovers superposed features in a toy setting where PCA fails.

---

## 31.6 Interpretability for science

The goal in science is often **discovery**, not justification:
* Symbolic regression on learned components (e.g. distil a GNN's message function into a formula; Cranmer et al. 2020 recovered force laws and a dark-matter halo relation).
* Probing physics models: do neural quantum states or MLIPs encode order parameters, bond orders, or locality? Linear probes plus interventions answer this.
* Attribution on molecules/materials: which atoms or substructures drive a predicted property — validated against chemical intuition and, ideally, by synthesising modified compounds.
* Concept discovery in protein language models (SAE features aligned with secondary structure, binding sites).
Claims of "the model discovered X" require causal tests and controls; reviewers at Nature-family journals now ask for them.

---

## 31.7 Code lab

```python
import numpy as np
from itertools import combinations
from math import factorial
from sklearn.decomposition import PCA
rng = np.random.default_rng(0)

# 1) Integrated gradients on a small tanh network: completeness and the saturation failure of plain gradients
W1 = rng.normal(size=(4, 16)); b1 = rng.normal(size=16); w2 = rng.normal(size=16)
f = lambda x: np.tanh(3 * x @ W1 + b1) @ w2
grad = lambda x: (W1 * (3 * (1 - np.tanh(3 * x @ W1 + b1) ** 2) * w2)).sum(1)
x, x0 = rng.normal(size=4), np.zeros(4)
alphas = (np.arange(300) + 0.5) / 300
ig = (x - x0) * np.mean([grad(x0 + a * (x - x0)) for a in alphas], axis=0)
print(f"IG = {np.round(ig, 3)};  sum {ig.sum():.4f}  vs f(x)-f(x0) {f(x) - f(x0):.4f}")
print(f"saturation: f=min(1,x) at x=2: gradient 0, IG from baseline 0 = {2 * np.mean([float(a * 2 < 1) for a in alphas]):.3f} = f(2)-f(0)")

# 2) Exact Shapley values by enumeration (interventional, background sample)
background = rng.normal(size=(500, 4))
g = lambda X: X[:, 0] * X[:, 1] + np.sin(X[:, 2]) + 0.5 * X[:, 3]
def v(S, xq):
    Xb = background.copy(); Xb[:, list(S)] = xq[list(S)]
    return g(Xb).mean()
def shapley(xq, nfeat=4):
    phi = np.zeros(nfeat)
    for i in range(nfeat):
        others = [j for j in range(nfeat) if j != i]
        for r in range(nfeat):
            for S in combinations(others, r):
                wgt = factorial(len(S)) * factorial(nfeat - len(S) - 1) / factorial(nfeat)
                phi[i] += wgt * (v(S + (i,), xq) - v(S, xq))
    return phi
xq = np.array([1.0, 2.0, 0.5, -1.0])
phi = shapley(xq)
print(f"Shapley {np.round(phi, 3)}; sum {phi.sum():.4f} vs g(x) - E g {g(xq[None])[0] - g(background).mean():.4f}")
print(f"feature 3 is linear (0.5 x3): phi_3 = {phi[3]:.4f} vs 0.5*(x3 - mean) = {0.5 * (xq[3] - background[:, 3].mean()):.4f}")

# 3) Superposition: 10 sparse features stored in 5 dimensions; a sparse autoencoder recovers them, PCA cannot
nf, d, N = 10, 5, 20000
Wtrue = rng.normal(size=(nf, d)); Wtrue /= np.linalg.norm(Wtrue, axis=1, keepdims=True)
F = (rng.random((N, nf)) < 0.05) * rng.uniform(0.5, 1.5, (N, nf))
A = F @ Wtrue                                          # observed activations (superposed)
m, lam, lr = 20, 0.3, 3e-3
We = rng.normal(size=(d, m)) * 0.3; be = np.zeros(m)
D = rng.normal(size=(m, d)); D /= np.linalg.norm(D, axis=1, keepdims=True)
params = [We, be, D]; Mo = [np.zeros_like(p) for p in params]; Vo = [np.zeros_like(p) for p in params]
for t in range(1, 12001):                             # Adam on reconstruction + L1 sparsity
    xb = A[rng.integers(0, N, 256)]
    h = xb @ We + be; z = np.maximum(h, 0); r = z @ D - xb
    gz = (2 * r @ D.T + lam * np.sign(z)) / len(xb) * (h > 0)
    grads = [xb.T @ gz, gz.sum(0), 2 * z.T @ r / len(xb)]
    for i, (p, gr) in enumerate(zip(params, grads)):
        Mo[i] = 0.9 * Mo[i] + 0.1 * gr; Vo[i] = 0.999 * Vo[i] + 0.001 * gr ** 2
        p -= lr * (Mo[i] / (1 - 0.9 ** t)) / (np.sqrt(Vo[i] / (1 - 0.999 ** t)) + 1e-8)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
z = np.maximum(A @ We + be, 0)
sae_match = np.abs(Wtrue @ D.T).max(1)
pca_match = np.abs(Wtrue @ PCA(d).fit(A).components_.T).max(1)
print(f"SAE relative reconstruction error {np.mean((z @ D - A) ** 2) / np.mean(A ** 2):.3f}, active features per input {np.mean((z > 1e-6).sum(1)):.2f}")
print(f"best |cos| to each true feature: SAE mean {sae_match.mean():.3f} (min {sae_match.min():.3f});  PCA mean {pca_match.mean():.3f}")
```

---

## 31.8 Worked problems

**Problem 1.** Compute the exact Shapley values of $f(x_1,x_2)=x_1x_2$ at $\mathbf{x}=(2,3)$ with baseline $(0,0)$ (absent = 0).
*Solution.* $v(\varnothing)=0$, $v(\{1\})=2\cdot0=0$, $v(\{2\})=0$, $v(\{1,2\})=6$. $\phi_1=\frac12(v(\{1\})-v(\varnothing))+\frac12(v(\{1,2\})-v(\{2\}))=0+3=3$; by symmetry $\phi_2=3$. Sum $6=f(\mathbf{x})-f(\mathbf{0})$. The interaction is split equally.

**Problem 2.** Show IG and Shapley (with the same baseline) agree for additive functions $f=\sum_ig_i(x_i)$.
*Solution.* IG: $\frac{\partial f}{\partial x_i}=g_i'(x_i)$, so $\mathrm{IG}_i=(x_i-x_i')\int_0^1g_i'(x_i'+\alpha(x_i-x_i'))d\alpha=g_i(x_i)-g_i(x_i')$. Shapley: $v(S\cup\{i\})-v(S)=g_i(x_i)-g_i(x_i')$ for every $S$, and the weights sum to 1. Equal. They differ only in how interactions are divided.

**Problem 3.** A linear probe reaches 95% accuracy predicting the magnetisation sign from a neural quantum state's hidden layer, and 93% on a control task with shuffled-but-structured labels. What can you conclude?
*Solution.* Selectivity is only 2%; the probe is expressive enough to memorise, so the evidence that magnetisation is specially represented is weak. Use a simpler probe or more data, then test causally (ablate the probe direction and measure whether predicted magnetisation changes).

---

## 31.9 Quiz

**Q1 (single).** Completeness of integrated gradients states that attributions sum to

- (A) 1 (B) $f(\mathbf{x})-f(\mathbf{x}')$ (C) $\|\nabla f(\mathbf{x})\|$ (D) the number of features

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Follows from the chain rule and the fundamental theorem of calculus along the path; the lab checks it numerically.
</details>

**Q2 (single).** Plain gradients can assign zero importance to a decisive feature because of

- (A) completeness (B) saturation (C) symmetry (D) efficiency

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** In flat regions (e.g. $\min(1,x)$ at $x=2$) the local gradient vanishes.
</details>

**Q3 (single).** The Shapley weight for coalition $S$ not containing $i$ is

- (A) $1/2^{|N|}$ (B) $\frac{|S|!(|N|-|S|-1)!}{|N|!}$ (C) $|S|/|N|$ (D) $1/|N|$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It is the fraction of orderings in which exactly $S$ precedes $i$.
</details>

**Q4 (single).** High linear-probe accuracy for a property shows that the property is

- (A) causally used by the model (B) linearly decodable from the representation (C) absent from the representation (D) learned by the last layer only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Use requires interventional evidence.
</details>

**Q5 (single).** Superposition is favoured when features are

- (A) dense and correlated (B) sparse (rarely active together) (C) all equally frequent and always active (D) binary

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Sparse features rarely interfere, so storing them in nearly orthogonal directions costs little.
</details>

**Q6 (multiple).** Properties of Shapley values

- (A) efficiency (B) symmetry (C) dummy (D) they always equal causal effects

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** They explain a model's output, not the world's causal structure.
</details>

**Q7 (multiple).** Good practice when evaluating attributions

- (A) model-randomisation sanity checks (B) deletion/insertion faithfulness curves (C) relying only on visual plausibility (D) checking sensitivity to the baseline

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Plausibility is not faithfulness.
</details>

**Q8 (multiple).** Why can a sparse autoencoder recover superposed features when PCA cannot?

- (A) the dictionary is overcomplete ($m>d$) (B) the L1 penalty favours explanations with few active features (C) PCA directions are constrained to be orthogonal and at most $d$ (D) SAEs use labels of the true features

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** SAEs are unsupervised; the lab shows mean cosine ≈0.98 for the SAE vs ≈0.71 for PCA.
</details>

---

## 31.10 Projects

!!! example "Project 31.1 — What does a machine-learned potential know?"
    Take a trained equivariant interatomic potential (or a GNN you train on QM9/MD17). Probe intermediate features for bond order, coordination number and local charge with linear probes and control tasks; apply integrated gradients to energies to get atomic attributions and compare with atomic energy decompositions; then test causally by ablating probe directions and measuring the energy change. Write up which physical concepts are represented and used.

!!! example "Project 31.2 — Sparse autoencoders on a scientific foundation model"
    Train SAEs on activations of a small protein or molecular language model (or a transformer you train on SMILES). Label the top features by their activating inputs, quantify interpretability with automated labelling plus a held-out test, and use the top features to steer generation (e.g. towards a functional group). Study how features split as the dictionary grows.

---

## 31.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Scalable, faithful mechanistic interpretability** | SAEs/transcoders, attribution graphs, automated circuit discovery with causal validation | ICLR, NeurIPS, ICML |
| **Evaluating explanations rigorously** | Ground-truth benchmarks with planted mechanisms, faithfulness metrics | NeurIPS D&B, FAccT |
| **Interpretability as a discovery tool in science** | Probing + symbolic distillation of physics/chemistry models, experimental validation | Nature Comms, PNAS, Nature Machine Intelligence |
| **Theory of superposition and features** | Toy models, compressed sensing, geometry of representations | ICML, JMLR |

---

## 31.12 Summary

* Explanations are claims to be tested for faithfulness, not judged by plausibility.
* Integrated gradients satisfies completeness by the fundamental theorem of calculus; baselines matter.
* Shapley values are the unique fair attribution under four axioms; SHAP's choice of "absent" changes the question.
* Probes show decodability; interventions show use. Superposition explains polysemantic neurons, and sparse autoencoders recover superposed features.
