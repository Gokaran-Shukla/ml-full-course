# Chapter 21 — Geometric deep learning: graphs, sets and symmetry

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Formalise invariance and equivariance with group actions; state the DeepSets characterisation of permutation-invariant functions.
    2. Write message-passing neural networks (GCN, GraphSAGE, GAT, GIN) and prove their permutation equivariance.
    3. Relate GNN expressive power to the Weisfeiler–Lehman test and know its failure cases and remedies.
    4. Build E(3)-invariant and equivariant networks for atoms (SchNet, EGNN, tensor-field/NequIP/MACE ideas) and verify equivariance numerically.
    5. Diagnose over-smoothing and over-squashing, and choose architectures for molecules, materials, particles and networks.

**Prerequisites:** Chapters 2, 16, 18, 20.

---

## 21.1 Symmetry as an inductive bias

A **group** $G$ acts on inputs by $\mathbf{x}\mapsto g\cdot\mathbf{x}$ and on outputs by $\mathbf{y}\mapsto g\star\mathbf{y}$. A function is
* **invariant** if $f(g\cdot\mathbf{x})=f(\mathbf{x})$ (energy of a molecule under rotation),
* **equivariant** if $f(g\cdot\mathbf{x})=g\star f(\mathbf{x})$ (forces rotate with the molecule; per-atom features permute with atoms).

Compositions of equivariant layers are equivariant: $f_2(f_1(g\cdot\mathbf{x}))=f_2(g\star f_1(\mathbf{x}))=g\diamond f_2(f_1(\mathbf{x}))$. Ending with an invariant pooling gives an invariant model. The "geometric deep learning blueprint" (Bronstein et al.): equivariant local layers + pooling, on a domain with symmetry group $G$ — CNNs (translations on grids, Chapter 18), transformers/DeepSets (permutations on sets), GNNs (permutations on graphs), equivariant networks (rotations on point clouds).

**Why bake symmetry in rather than augment?** Exact symmetry holds everywhere, not only near training data; it reduces the hypothesis class and so the sample complexity; for physics it is non-negotiable (a potential that is not rotation-invariant produces spurious torques and violates conservation of angular momentum).

---

## 21.2 Sets: DeepSets

**Theorem (Zaheer et al., for countable domains or fixed-size sets with continuity conditions).** A function on finite sets is permutation-invariant iff it can be written $f(X)=\rho\left(\sum_{x\in X}\phi(x)\right)$.
*Sufficiency* is immediate: sums ignore order. *Necessity sketch* (countable domain): map each element $x$ to a distinct code $c(x)\in\{0,1,2,\dots\}$ and let $\phi(x)=4^{-c(x)}$. Then $\sum_{x\in X}\phi(x)$ is a base-4 expansion of the multiset (digits = multiplicities, which are $<4$ for small sets — use base $n+1$ for sets up to size $n$), hence injective on multisets; define $\rho$ on the image as $f$ of the decoded set. For continuous inputs the latent dimension must be at least the set size for exact representation, a limitation of sum-decomposition.

Permutation-*equivariant* linear maps on $\mathbb{R}^n$ are exactly $\mathbf{x}\mapsto a\mathbf{x}+b\mathbf{1}\mathbf{1}^\top\mathbf{x}$ (self term + mean/sum of others): only two free parameters per channel pair. (*Proof:* commuting with all permutation matrices forces equal diagonal entries and equal off-diagonal entries.)

---

## 21.3 Message passing on graphs

Graph $G=(V,E)$ with node features $\mathbf{h}_v$, edge features $\mathbf{e}_{uv}$. A **message-passing layer**:
$$
\mathbf{m}_v=\bigoplus_{u\in\mathcal{N}(v)}M(\mathbf{h}_v,\mathbf{h}_u,\mathbf{e}_{uv}),\qquad\mathbf{h}_v'=U(\mathbf{h}_v,\mathbf{m}_v),
$$
with a permutation-invariant aggregator $\bigoplus$ (sum, mean, max, attention). After $K$ layers, node $v$ depends on its $K$-hop neighbourhood. Graph-level outputs use a readout $\rho(\bigoplus_v\mathbf{h}_v)$.

**Equivariance proof.** Relabelling nodes by a permutation $\pi$ permutes $\mathbf{H}$'s rows and both indices of $\mathbf{A}$: $\mathbf{H}\to\mathbf{P}\mathbf{H}$, $\mathbf{A}\to\mathbf{P}\mathbf{A}\mathbf{P}^\top$. Node $\pi(v)$ has neighbours $\pi(\mathcal{N}(v))$ with the same features, the aggregator ignores order, and $M,U$ are shared across nodes — so $\mathbf{h}'_{\pi(v)}$ in the relabelled graph equals $\mathbf{h}'_v$ in the original: $\mathrm{MP}(\mathbf{P}\mathbf{H},\mathbf{P}\mathbf{A}\mathbf{P}^\top)=\mathbf{P}\,\mathrm{MP}(\mathbf{H},\mathbf{A})$.

**Common layers.**

| Layer | Update |
|---|---|
| GCN | $\mathbf{H}'=\sigma(\hat{\mathbf{D}}^{-1/2}\hat{\mathbf{A}}\hat{\mathbf{D}}^{-1/2}\mathbf{H}\mathbf{W})$, $\hat{\mathbf{A}}=\mathbf{A}+\mathbf{I}$ |
| GraphSAGE | $\mathbf{h}'_v=\sigma(\mathbf{W}[\mathbf{h}_v\,\|\,\mathrm{mean}_{u\in\mathcal{N}(v)}\mathbf{h}_u])$ |
| GAT | attention weights $\alpha_{vu}=\mathrm{softmax}_u(\mathrm{LeakyReLU}(\mathbf{a}^\top[\mathbf{W}\mathbf{h}_v\|\mathbf{W}\mathbf{h}_u]))$ |
| GIN | $\mathbf{h}'_v=\mathrm{MLP}\big((1+\epsilon)\mathbf{h}_v+\sum_{u\in\mathcal{N}(v)}\mathbf{h}_u\big)$ |

**Spectral view of GCN.** The normalised Laplacian $\mathbf{L}=\mathbf{I}-\mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}=\mathbf{U}\boldsymbol\Lambda\mathbf{U}^\top$ defines a graph Fourier transform. Spectral filters $g(\mathbf{L})=\mathbf{U}g(\boldsymbol\Lambda)\mathbf{U}^\top$ approximated by low-order polynomials are local (a degree-$K$ polynomial in $\mathbf{L}$ only reaches $K$ hops, because $(\mathbf{L}^K)_{uv}=0$ beyond distance $K$). GCN is the first-order case with the renormalisation trick — a **low-pass filter**.

---

## 21.4 Expressive power: the WL hierarchy

**1-WL colour refinement.** Start with colours $c_v^{(0)}$ = node labels; iterate $c_v^{(t+1)}=\mathrm{hash}\big(c_v^{(t)},\{\{c_u^{(t)}:u\in\mathcal{N}(v)\}\}\big)$. If colour histograms differ at some step, the graphs are non-isomorphic.

**Theorem (Xu et al.; Morris et al.).** Any message-passing GNN distinguishes no more graphs than 1-WL. A GNN with injective aggregation and update (e.g. GIN with sum aggregation and MLPs) matches 1-WL.
*Proof idea.* By induction on layers: if two nodes have equal WL colours at step $t$, they have equal GNN features at layer $t$, because the GNN update is a function of exactly the same information (own feature and multiset of neighbour features). Mean and max aggregators lose multiset information (mean cannot tell $\{a,b\}$ from $\{a,a,b,b\}$; max cannot tell $\{a,b\}$ from $\{a,b,b\}$), so they are strictly weaker than sum.

**Failure case.** Two disjoint triangles vs one hexagon: both 2-regular with 6 nodes, so every node always sees two neighbours of the same colour — identical WL colourings, yet one graph has cycles of length 3 and the other does not. Message-passing GNNs cannot count triangles or detect such cycles in general, which matters for chemistry (ring sizes).

**Remedies.** Add structural features (cycle counts, random-walk or Laplacian positional encodings), higher-order GNNs ($k$-WL on tuples, costly), subgraph GNNs, graph transformers with positional encodings — and, for molecules, **3-D geometry**, which resolves most such ambiguities.

**Over-smoothing.** Repeated low-pass filtering makes node features converge: for a connected graph, $(\hat{\mathbf{D}}^{-1/2}\hat{\mathbf{A}}\hat{\mathbf{D}}^{-1/2})^K\mathbf{H}$ converges to a rank-one matrix (the top eigenvector) as $K\to\infty$, erasing distinctions. **Over-squashing:** information from exponentially many distant nodes must pass through narrow bottlenecks (measured by the Jacobian $\partial\mathbf{h}_v^{(K)}/\partial\mathbf{h}_u^{(0)}$ and graph curvature). Remedies: residuals, normalisation, graph rewiring, virtual nodes, global attention.

---

## 21.5 Geometric graphs: E(3) symmetry for atoms

Atoms have positions $\mathbf{r}_i\in\mathbb{R}^3$ and species $Z_i$. Physical targets transform under the Euclidean group E(3) (rotations, reflections, translations) and permutations of identical atoms.

**Invariant models (SchNet, DimeNet).** Use only invariant quantities: distances $r_{ij}=\|\mathbf{r}_i-\mathbf{r}_j\|$ (and angles). Messages $\mathbf{m}_{ij}=\mathbf{h}_j\odot W(\mathrm{RBF}(r_{ij}))\,f_{\text{cut}}(r_{ij})$ with a smooth cutoff so the energy is differentiable and local. Energy $E=\sum_iE_i(\mathbf{h}_i)$ is size-extensive; forces $\mathbf{F}_i=-\partial E/\partial\mathbf{r}_i$ by autodiff are automatically equivariant and conservative.
*Why are gradient forces equivariant?* If $E(\mathbf{R}\mathbf{r})=E(\mathbf{r})$ for rotation $\mathbf{R}$, differentiate both sides with respect to $\mathbf{r}$: $\mathbf{R}^\top\nabla E(\mathbf{R}\mathbf{r})=\nabla E(\mathbf{r})$, so $\nabla E(\mathbf{R}\mathbf{r})=\mathbf{R}\nabla E(\mathbf{r})$. ∎

**E(n)-equivariant GNN (EGNN).** Update scalars and coordinates:
$$
\mathbf{m}_{ij}=\phi_e(\mathbf{h}_i,\mathbf{h}_j,\|\mathbf{r}_i-\mathbf{r}_j\|^2),\quad
\mathbf{r}_i'=\mathbf{r}_i+C\sum_{j\ne i}(\mathbf{r}_i-\mathbf{r}_j)\,\phi_x(\mathbf{m}_{ij}),\quad
\mathbf{h}_i'=\phi_h\big(\mathbf{h}_i,\textstyle\sum_j\mathbf{m}_{ij}\big).
$$
*Equivariance proof.* Under $\mathbf{r}\to\mathbf{R}\mathbf{r}+\mathbf{t}$: distances are unchanged, so $\mathbf{m}_{ij}$ and $\mathbf{h}'_i$ are unchanged (invariant). The coordinate update becomes $\mathbf{R}\mathbf{r}_i+\mathbf{t}+C\sum_j\mathbf{R}(\mathbf{r}_i-\mathbf{r}_j)\phi_x(\mathbf{m}_{ij})=\mathbf{R}\mathbf{r}_i'+\mathbf{t}$ (translations cancel in differences; $\mathbf{R}$ factors out of the linear sum). ∎

**Tensor-field / higher-order equivariant networks (TFN, NequIP, MACE, Allegro).** Features carry irreducible representations of SO(3) (scalars $\ell=0$, vectors $\ell=1$, rank-2 tensors $\ell=2$, …). Messages combine neighbour features with spherical harmonics $Y_\ell(\hat{\mathbf{r}}_{ij})$ via Clebsch–Gordan tensor products, which are the unique bilinear equivariant maps between irreps. Higher $\ell$ and many-body messages (MACE builds body-order-4+ correlations efficiently, as in the atomic cluster expansion) give state-of-the-art accuracy and data efficiency for interatomic potentials (Chapter 36). Equivariant outputs predict vectors and tensors directly: dipoles, polarisabilities, NMR shielding, Hamiltonian matrices.

**Periodic systems (crystals).** Build graphs with neighbours across periodic images (minimum-image or radius graphs including lattice translations); CGCNN, MEGNet, M3GNet, CHGNet follow this route.

---

## 21.6 Applications

* **Molecules:** property prediction (QM9, OC20), ML potentials, reaction prediction, generative models over graphs and 3-D (Chapters 39–40).
* **Materials:** crystal property prediction and universal potentials (Chapter 36).
* **Particle physics:** jets and event reconstruction as point clouds (ParticleNet, Chapter 37).
* **Biology:** protein structure graphs, interaction networks, single-cell neighbourhood graphs (Chapters 41–42).
* **Informatics/security:** knowledge graphs, recommendation, fraud and malware call-graph analysis (Chapters 44, 48).
* **Mathematics:** GNNs guided discoveries in knot theory and representation theory (Chapter 38).

---

## 21.7 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

# 1) GCN layer and permutation equivariance
def gcn(A, H, W):
    Ah = A + np.eye(len(A)); d = Ah.sum(1)
    return np.maximum((Ah / np.sqrt(d)[:, None] / np.sqrt(d)[None, :]) @ H @ W, 0)
n, f = 8, 5
A = (rng.random((n, n)) < 0.35).astype(float); A = np.triu(A, 1); A = A + A.T
H = rng.normal(size=(n, f)); W = rng.normal(size=(f, 4))
P = np.eye(n)[rng.permutation(n)]
print("GCN permutation-equivariant:", np.allclose(gcn(P @ A @ P.T, P @ H, W), P @ gcn(A, H, W)))

# 2) 1-WL fails: two triangles vs a hexagon
def wl_hist(A, iters=4):
    c = [0] * len(A)
    for _ in range(iters):
        sig = [(c[v], tuple(sorted(c[u] for u in np.nonzero(A[v])[0]))) for v in range(len(A))]
        lut = {s: i for i, s in enumerate(sorted(set(sig)))}
        c = [lut[s] for s in sig]
    return sorted(c)
tri2 = np.zeros((6, 6))
for a, b in [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]: tri2[a, b] = tri2[b, a] = 1
hexa = np.zeros((6, 6))
for a in range(6): hexa[a, (a + 1) % 6] = hexa[(a + 1) % 6, a] = 1
print("1-WL histograms equal:", wl_hist(tri2) == wl_hist(hexa),
      "| triangles (trace(A^3)/6):", int(np.trace(np.linalg.matrix_power(tri2, 3)) / 6), "vs", int(np.trace(np.linalg.matrix_power(hexa, 3)) / 6))

# 3) Over-smoothing: feature spread after K rounds of GCN propagation (no weights)
Ah = A + np.eye(n); d = Ah.sum(1); S = Ah / np.sqrt(d)[:, None] / np.sqrt(d)[None, :]
X = rng.normal(size=(n, 3))
for K in [1, 4, 16, 64]:
    Z = np.linalg.matrix_power(S, K) @ X
    Zn = Z / np.sqrt(d)[:, None]                 # remove the degree factor of the top eigenvector
    print(f"K={K:2d}: relative spread of normalised node features {np.std(Zn, 0).mean() / np.abs(Zn).mean():.2e}")

# 4) EGNN layer: rotation/translation equivariance of coordinates, invariance of scalars
def mlp(x, Ws):
    for W in Ws[:-1]: x = np.tanh(x @ W)
    return x @ Ws[-1]
fh = 4
We = [rng.normal(0, 0.5, (2 * fh + 1, 16)), rng.normal(0, 0.5, (16, 8))]
Wx = [rng.normal(0, 0.5, (8, 8)), rng.normal(0, 0.5, (8, 1))]
Wh = [rng.normal(0, 0.5, (fh + 8, 16)), rng.normal(0, 0.5, (16, fh))]
def egnn(h, r):
    N = len(h); diff = r[:, None, :] - r[None, :, :]; d2 = (diff**2).sum(-1, keepdims=True)
    hi = np.repeat(h[:, None, :], N, 1); hj = np.repeat(h[None, :, :], N, 0)
    m = mlp(np.concatenate([hi, hj, d2], -1), We)
    mask = 1 - np.eye(N)[:, :, None]
    r_new = r + (diff * mlp(m, Wx) * mask).sum(1) / (N - 1)
    h_new = mlp(np.concatenate([h, (m * mask).sum(1)], -1), Wh)
    return h_new, r_new
N = 6; h = rng.normal(size=(N, fh)); r = rng.normal(size=(N, 3))
Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
if np.linalg.det(Q) < 0: Q[:, 0] *= -1
t = rng.normal(size=3)
h1, r1 = egnn(h, r); h2, r2 = egnn(h, r @ Q.T + t)
print("EGNN scalars invariant:", np.allclose(h1, h2), "| coordinates equivariant:", np.allclose(r2, r1 @ Q.T + t))

# 5) Forces from an invariant energy are equivariant (finite-difference gradient)
def energy(r):  # pairwise invariant toy potential
    dmat = np.sqrt(((r[:, None] - r[None]) ** 2).sum(-1) + np.eye(len(r)))
    return np.sum(np.triu((1 / dmat) ** 12 - (1 / dmat) ** 6, 1))
def forces(r, e=1e-6):
    F = np.zeros_like(r)
    for i in range(r.size):
        dr = np.zeros(r.size); dr[i] = e; dr = dr.reshape(r.shape)
        F.flat[i] = -(energy(r + dr) - energy(r - dr)) / (2 * e)
    return F
r0 = rng.normal(size=(5, 3)) * 1.5
print("energy invariant:", np.isclose(energy(r0), energy(r0 @ Q.T + t)),
      "| forces equivariant:", np.allclose(forces(r0 @ Q.T + t), forces(r0) @ Q.T, atol=1e-5))
```

---

## 21.8 Worked problems

**Problem 1.** Show mean aggregation cannot distinguish a node with neighbours $\{a,b\}$ from one with $\{a,a,b,b\}$, but sum can.
*Solution.* Means: $(a+b)/2$ both. Sums: $a+b$ vs $2a+2b$, different unless $a+b=0$; with injective $\phi$ applied first (GIN), sums of $\phi$ distinguish multisets.

**Problem 2.** Why must interatomic potentials use a smooth cutoff function?
*Solution.* If a neighbour enters the cutoff sphere with a non-zero contribution, $E$ jumps, so forces are infinite (a delta function) at that instant and MD energy is not conserved. A cutoff with $f(r_c)=f'(r_c)=0$ makes $E$ and $\mathbf{F}$ continuous.

**Problem 3.** Give the GCN propagation for a node of degree 3 whose neighbours all have degree 3.
*Solution.* With self-loops, $\hat d=4$ for all involved nodes: $\mathbf{h}'_v=\frac14(\mathbf{h}_v+\sum_{u}\mathbf{h}_u)\mathbf{W}$ — an average over the closed neighbourhood.

---

## 21.9 Quiz

**Q1 (single).** A message-passing GNN with sum aggregation and injective updates is at most as powerful as

- (A) 3-WL (B) 1-WL (C) graph isomorphism testing in general (D) a CNN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It matches 1-WL exactly; it cannot exceed it (21.4).
</details>

**Q2 (single).** Two disjoint triangles and a 6-cycle are

- (A) distinguished by 1-WL (B) indistinguishable by 1-WL and hence by standard MPNNs (C) isomorphic (D) distinguished by GCN only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Both are 2-regular, so colour refinement never splits; they are non-isomorphic (one has triangles). Verified in the lab.
</details>

**Q3 (single).** For an invariant energy $E(\mathbf{r})$, forces $-\nabla E$ under a rotation $\mathbf{R}$

- (A) are invariant (B) rotate: $\mathbf{F}(\mathbf{R}\mathbf{r})=\mathbf{R}\mathbf{F}(\mathbf{r})$ (C) change sign (D) are undefined

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Proven by differentiating $E(\mathbf{R}\mathbf{r})=E(\mathbf{r})$ (21.5).
</details>

**Q4 (single).** Repeated GCN propagation on a connected graph without residuals tends to

- (A) increase feature diversity (B) make node features nearly identical up to degree scaling (over-smoothing) (C) count triangles (D) diverge

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The normalised propagation matrix has a unique top eigenvalue 1 with eigenvector $\propto\sqrt{\hat d}$; powers converge to its projector (lab part 3).
</details>

**Q5 (single).** In EGNN, the coordinate update uses $\mathbf{r}_i-\mathbf{r}_j$ multiplied by invariant scalars because

- (A) it is cheaper (B) linear combinations of relative vectors with invariant coefficients transform equivariantly (C) distances are not available (D) it guarantees energy conservation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Rotations factor out of the sum and translations cancel in differences (proof in 21.5).
</details>

**Q6 (multiple).** DeepSets-style $\rho(\sum\phi(x))$

- (A) is permutation-invariant (B) can represent any permutation-invariant function on countable domains (C) needs latent dimension at least the set size for exact representation in continuous settings (D) is permutation-equivariant at the set level

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** It outputs one value for the set: invariant, not equivariant (D).
</details>

**Q7 (multiple).** Ways to exceed 1-WL expressivity

- (A) add cycle counts or Laplacian positional encodings (B) use higher-order (k-WL) GNNs (C) replace sum with mean aggregation (D) use 3-D coordinates of atoms

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Mean is weaker than sum (C).
</details>

**Q8 (multiple).** Desirable properties of an ML interatomic potential

- (A) E(3)-invariant energy (B) forces as exact energy gradients (C) smooth cutoff (D) dependence on atom ordering in the input file

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Dependence on atom ordering (D) breaks permutation symmetry and is unphysical.
</details>

---

## 21.10 Projects

!!! example "Project 21.1 — Equivariant potential from scratch"
    Implement an EGNN or a simple $\ell\le1$ equivariant network in PyTorch or JAX, trained on energies and forces of a small molecule (e.g. revMD17 ethanol/aspirin). Measure force MAE vs training-set size (learning curve), compare with SchNet-style invariant models, run NVE molecular dynamics and test energy drift. Discuss what higher body order buys.

!!! example "Project 21.2 — Expressivity in chemistry"
    Construct molecular graph pairs that 1-WL cannot distinguish but which differ in a target property (e.g. ring strain). Show that an MPNN fails, then show that cycle-count features, a subgraph GNN or 3-D information fixes it. Quantify accuracy and cost.

---

## 21.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Long-range interactions in ML potentials** (electrostatics, dispersion, charge transfer) | Ewald-type message passing, latent charges, equivariant long-range layers | Nature Comms, J. Chem. Phys., NeurIPS |
| **Expressivity vs efficiency** for geometric GNNs (body order, $\ell_{\max}$) | Completeness theory for invariant descriptors; ACE-style bases; benchmarks with known answers | ICML, PRB, npj Comput. Mater. |
| **Over-squashing** and rewiring with guarantees | Curvature-based rewiring, effective resistance, graph transformers | ICLR, NeurIPS |
| **Universal (foundation) atomistic models** | Pre-training across the periodic table; fine-tuning and uncertainty | Nature, Science, Nature Mater. |

---

## 21.12 Summary

* Symmetry: invariance/equivariance, composition of equivariant layers, final invariant pooling.
* Message passing is permutation-equivariant; its power is bounded by 1-WL, and sum aggregation attains it.
* For atoms, use E(3)-invariant energies and gradient forces (automatically equivariant); EGNN/tensor-field networks handle vectors and tensors.
* Watch for over-smoothing and over-squashing; add structure, geometry or global attention.
