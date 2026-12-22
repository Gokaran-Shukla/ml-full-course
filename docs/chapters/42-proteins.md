# Chapter 42 — Proteins: structure, function and design

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Read a protein problem as a learning problem: sequence, MSA, structure, function, and the datasets and splits each demands.
    2. Derive why *direct* couplings (inverse covariance) and not correlations identify contacts, and implement contact prediction from coevolution.
    3. Explain how distances become coordinates, what a contact map does and does not determine, and how AlphaFold-style models bridge the gap.
    4. Score variants zero-shot with profile and pairwise models, and show why epistasis forces you past independent sites.
    5. Design proteins computationally with an honest in-silico filter cascade, and apply the responsible-research norms the field expects.

**Prerequisites:** Chapters 10, 19, 21, 26, 36, 41.

---

## 42.1 The protein problem

A protein is a chain of amino acids (20 standard types) that folds into a 3-D structure which determines its function. For machine learning the objects are:

| Object | Representation | Typical task |
|---|---|---|
| Sequence | string over 20 letters, length 50–2000 | function, localisation, stability |
| MSA | aligned homologues, $N_{\text{seq}}\times L$ | contacts, conservation, fitness |
| Backbone | coordinates of N, Cα, C per residue; or torsions $(\phi,\psi)$ | structure prediction, design |
| All-atom structure | ~8 atoms per residue + ligands | docking, catalysis, affinity |
| Complex | two or more chains | interface prediction, binder design |

Core resources: UniProt (sequences), PDB (~230 k experimental structures), AlphaFold DB (~200 M predicted structures), Pfam/InterPro (families), CATH/SCOP (folds), BindingDB/PDBbind (affinities), ProteinGym (deep mutational scanning benchmarks).

**Splits are everything.** Proteins come in families; two sequences with 40 % identity have nearly the same fold. Random splits therefore leak massively. Cluster at a sequence-identity threshold (MMseqs2/CD-HIT at 30 %, or by fold with CATH) and split clusters; for structure prediction use **temporal** splits (train on PDB entries released before a date, test after), which is what CASP enforces by being blind.

---

## 42.2 Coevolution: why inverse covariance finds contacts

If two residues touch in the folded structure, a destabilising mutation at one is often compensated by a mutation at the other, so their columns in an MSA **covary**. Correlation alone is misleading: if $i$ contacts $j$ and $j$ contacts $k$, then $i$ and $k$ are correlated too, with no contact at all. Transitive chains of such couplings swamp the signal, which is why covariance-based contact prediction stalled for twenty years.

The fix is a **generative model of the MSA**. Maximum entropy subject to matching single-site frequencies $f_i(a)$ and pair frequencies $f_{ij}(a,b)$ gives the Potts model
$$
P(a_1,\dots,a_L)=\frac1Z\exp\Big(\sum_i h_i(a_i)+\sum_{i<j}J_{ij}(a_i,a_j)\Big),
$$
with the fields and couplings as Lagrange multipliers (Chapter 37's derivation for the Ising case is identical). The couplings $J_{ij}$ are *direct* interactions; correlations are their dressed, transitive consequence.

**Why the inverse covariance.** For a multivariate Gaussian $X\sim\mathcal N(0,\Sigma)$ with precision $\Lambda=\Sigma^{-1}$, write the density as $\propto\exp(-\tfrac12\sum_{ij}\Lambda_{ij}x_ix_j)$. Conditioning on all other coordinates leaves, for the pair $(i,j)$, a density whose only $x_ix_j$ term is $-\Lambda_{ij}x_ix_j$; hence
$$
\Lambda_{ij}=0\iff X_i\perp X_j\mid X_{\setminus\{i,j\}} .
$$
Conditional independence given everything else is exactly "no direct coupling". Expanding the Potts model to leading order in small couplings (mean-field DCA) gives $J_{ij}\approx-(C^{-1})_{ij}$ where $C$ is the covariance of the one-hot encoded MSA. Pseudo-likelihood maximisation (plmDCA, GREMLIN) is the better estimator in practice; both share this logic.

Two practical corrections:

* **Average product correction (APC)**: $S^{\text{APC}}_{ij}=S_{ij}-\dfrac{S_{i\cdot}S_{\cdot j}}{S_{\cdot\cdot}}$, removing per-column biases (conservation, phylogeny).
* **Effective sequence count** $N_{\text{eff}}$ (sequences reweighted by 80 % identity clustering). Contact prediction needs roughly $N_{\text{eff}}\gtrsim 5L$; shallow MSAs are the classic reason a prediction fails.

The lab reproduces the central result exactly: on a synthetic MSA with planted contacts and deliberately planted transitive chains, covariance and mutual information reach precision 0.79 while the precision matrix reaches 1.00.

---

## 42.3 Protein language models and variant effects

A masked language model trained on hundreds of millions of sequences (ESM-2, ProtTrans; MSA Transformer conditions on an MSA; Evo models DNA/protein jointly) learns conservation and coevolution implicitly. Its attention maps contain contacts, and a simple linear head on top predicts them.

**Zero-shot variant scoring.** For a mutation $wt\to mt$ at position $i$,
$$
\text{score}=\log p_\theta(x_i=mt\mid x_{\setminus i})-\log p_\theta(x_i=wt\mid x_{\setminus i}),
$$
which correlates with deep mutational scanning fitness without any labels — the standard baseline on ProteinGym. Variants: wild-type marginals, mutant marginals, masked marginals, and pseudo-likelihood for multi-mutants.

**Why pairwise terms matter.** An independent-site profile (PSSM) cannot represent compensation: it assigns each position a fixed preference regardless of context. In the lab, on a landscape with real pairwise interactions, the independent-site model reaches Spearman 0.53 while the pairwise model reaches 1.00. This is why Potts models (EVmutation) and PLMs outperform PSSMs on epistatic landscapes, and why multi-mutant prediction is harder than single-mutant prediction.

---

## 42.4 Structure prediction

**The classical pipeline** was: MSA → contacts/distances → 3-D by restrained optimisation. The lab walks this path and shows its ceiling.

**AlphaFold2** replaced the hand-built parts with one end-to-end system; the ideas worth carrying to other domains:

* **Two representations**: an MSA representation $(N_{\text{seq}}\times L\times c)$ and a **pair** representation $(L\times L\times c)$ that updates jointly with it over 48 Evoformer blocks.
* **Triangle updates and triangle attention**: pair features are updated using the other two edges of every triangle $(i,j,k)$, so the network enforces metric consistency (the triangle inequality is a constraint on distances; the architecture builds it in rather than learning it).
* **Structure module with Invariant Point Attention**: operates on per-residue rigid frames (rotation + translation), producing coordinates equivariantly.
* **FAPE loss**: frame-aligned point error — for every residue frame, superimpose and measure predicted vs true atom positions, clamped. Because the error is computed in each local frame, it is invariant to global rotation and translation, and it penalises local geometry rather than being dominated by a global superposition.
* **Recycling**: feed the output back as input three times, a cheap way to deepen the computation.
* **Confidence heads**: pLDDT (per-residue local accuracy, 0–100) and PAE (pairwise aligned error, in Å). Low pLDDT often marks genuine disorder, which is information. But note what they do *not* mean: high confidence does not mean the right conformational state, does not predict mutation effects, and does not measure binding.

**AlphaFold3 / co-folding** generalises to complexes with ligands, nucleic acids and modifications using a diffusion decoder over atom coordinates in place of the structure module. Open reimplementations (OpenFold, Boltz, Chai) matter for research because training details and licences differ.

**Where these models still fail.** Point mutations that destabilise a fold (the prediction barely moves), alternative conformations and allostery, intrinsically disordered regions, orphan proteins with shallow MSAs, binding affinity, and anything requiring a free-energy landscape rather than one structure. Each is an open problem, not a bug.

---

## 42.5 Design

* **Inverse folding** — given a backbone, choose a sequence. ProteinMPNN is a message-passing network over backbone geometry; sequence recovery around 50 % and, more importantly, high experimental success in making the designed backbone fold.
* **Backbone generation** — diffusion on frames (RFdiffusion) or flow matching, conditioned on motifs, symmetry, or a target site.
* **Pipelines** — generate backbone → inverse fold → predict structure of the design → accept if the prediction matches the intended backbone ("self-consistency RMSD" below ~2 Å) and confidence is high → order genes → express and assay. Report the funnel honestly: thousands of designs, hundreds ordered, a handful that work.
* **Beyond backbones** — enzyme active-site scaffolding, conditional generation for ligand binding, and antibody/nanobody design, where the loops that matter are exactly the parts models predict worst.

**In-silico success is not success.** Self-consistency uses the same models that generated the design, so it is a consistency check, not a validation; AlphaFold confidence on a designed sequence is not evidence that it folds. Only expression, biophysics (CD, SEC, thermal stability) and binding measurements are.

**Responsible research.** Protein design is dual-use. The field's norms — and increasingly funders' and publishers' requirements — include screening synthesis orders against hazard databases, working with providers who are signatories to screening frameworks, institutional biosafety review, and declining work on agents of concern. Build these checks into the project plan from the start, state them in the paper, and treat any request that circumvents them as a red flag.

---

## 42.6 Function, interactions and evaluation

* **Function prediction**: GO terms (CAFA challenges), EC numbers, subcellular localisation. Baselines that transfer annotations by homology (BLAST/MMseqs) are strong; beat them on *remote* homologues or do not claim improvement.
* **Interactions**: interface residues, complex structures, and affinity ($K_d$, $\Delta\Delta G$). Affinity datasets are small and biased; report per-target performance, not pooled correlation, and use time or target splits.
* **Stability** ($\Delta\Delta G$ of mutations): mega-scale datasets now exist; check for the classic antisymmetry bug — predictors should satisfy $\Delta\Delta G(A\to B)=-\Delta\Delta G(B\to A)$, and many do not.
* **Leakage control is the main reviewer question.** State the clustering tool, the identity threshold, and whether test homologues were removed from the *training MSAs* as well as the training set.

---

## 42.7 Code lab

```python
import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
rng = np.random.default_rng(0)

# ================= 1. coevolution: correlations vs direct couplings =================
L, Nseq = 40, 6000
J = np.zeros((L, L)); edges = set()
while len(edges) < 18:                                    # planted long-range "contacts"
    i, j = sorted(rng.integers(0, L, 2))
    if j - i >= 4: edges.add((int(i), int(j)))
for _ in range(60):                                       # planted transitive chains i-j-k with no i-k contact
    es = sorted(edges); (i, j) = es[rng.integers(len(es))]; k = int(rng.integers(0, L))
    if abs(k - j) >= 4 and abs(k - i) >= 4 and (min(j, k), max(j, k)) not in edges and len(edges) < 24:
        edges.add((min(j, k), max(j, k)))
edges = sorted(edges)
for i, j in edges: J[i, j] = J[j, i] = rng.choice([-1, 1]) * rng.uniform(0.8, 1.1)
h = rng.normal(0, 0.2, L)
S = rng.choice([-1.0, 1.0], size=(Nseq, L))               # a two-letter "MSA" from a Potts (Ising) model
for sweep in range(80):                                   # Gibbs sampling, all sequences in parallel
    for i in range(L):
        f = S @ J[i] + h[i]
        S[:, i] = np.where(rng.random(Nseq) < 1 / (1 + np.exp(-2 * f)), 1.0, -1.0)

C = np.cov(S.T); P1 = (S > 0).mean(0); MI = np.zeros((L, L))
for i in range(L):
    for j in range(i + 1, L):
        p11 = ((S[:, i] > 0) & (S[:, j] > 0)).mean(); p10 = ((S[:, i] > 0) & (S[:, j] < 0)).mean()
        p01 = ((S[:, i] < 0) & (S[:, j] > 0)).mean(); p00 = 1 - p11 - p10 - p01
        MI[i, j] = MI[j, i] = sum(p * np.log(p / (pa * pb)) for p, pa, pb in
            [(p11, P1[i], P1[j]), (p10, P1[i], 1 - P1[j]), (p01, 1 - P1[i], P1[j]), (p00, 1 - P1[i], 1 - P1[j])] if p > 0)
DCA = np.abs(np.linalg.inv(C + 1e-6 * np.eye(L)))         # mean-field direct couplings
np.fill_diagonal(DCA, 0.0)
true = np.zeros((L, L), bool)
for i, j in edges: true[i, j] = true[j, i] = True
def precision_at(M, k):
    iu = np.triu_indices(L, 4)                            # score only long-range pairs, as contact predictors do
    return true[iu][np.argsort(-M[iu])[:k]].mean()
print(f"planted long-range contacts: {len(edges)}")
for name, M in [("|covariance|", np.abs(C - np.diag(np.diag(C)))), ("mutual information", MI),
                ("precision matrix (DCA)", DCA)]:
    print(f"  precision@{len(edges)}  {name:24s} {precision_at(M, len(edges)):.2f}")

# ================= 2. from distances and contacts to coordinates =================
n = 60; X = np.zeros((n, 3))
for i in range(1, n):                                     # a self-avoiding chain with 3.8 A spacing
    while True:
        d = rng.normal(size=3); d /= np.linalg.norm(d); cand = X[i - 1] + 3.8 * d
        if i < 2 or np.min(np.linalg.norm(X[:i - 1] - cand, axis=1)) > 4.0: X[i] = cand; break
X -= X.mean(0)
D = np.linalg.norm(X[:, None] - X[None], axis=-1); contacts = (D < 8.0) & (D > 0)
def mds(Dm):                                              # classical MDS: double centre, take top 3 eigenvectors
    Jc = np.eye(len(Dm)) - 1 / len(Dm); Bm = -0.5 * Jc @ (Dm ** 2) @ Jc
    w, V = np.linalg.eigh(Bm); idx = np.argsort(w)[::-1][:3]
    return V[:, idx] * np.sqrt(np.maximum(w[idx], 0))
def kabsch_rmsd(P, Q):                                    # optimal superposition, proper rotations only
    P = P - P.mean(0); Q = Q - Q.mean(0)
    U, s, Vt = np.linalg.svd(P.T @ Q); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return np.sqrt(np.mean(np.sum((P @ R - Q) ** 2, 1)))
def both_hands(P, Q):                                     # distances fix a structure only up to reflection
    return kabsch_rmsd(P, Q), kabsch_rmsd(P * np.array([1, 1, -1.0]), Q)
print(f"\ncontact density {contacts.sum() / (n * (n - 1)):.3f}")
print(f"  MDS from exact distances:      RMSD {min(both_hands(mds(D), X)):.2e} A (best of the two hands)")
Dgeo = shortest_path(np.where(contacts, D, 0.0), directed=False)   # only contacts known -> geodesic estimate
Y0 = mds(Dgeo); print(f"  MDS from the contact graph:    RMSD {min(both_hands(Y0, X)):.2f} A")
ci, cj = np.triu_indices(n, 1); is_c = contacts[ci, cj]; is_nb = (cj - ci) == 1
target = np.where(is_nb, 3.8, 6.0)                        # bond length, and a mid-range target for contacts
Y = Y0.copy(); mom = np.zeros_like(Y); vel = np.zeros_like(Y)
for t in range(1, 3001):                                  # restraint refinement (what NMR/Rosetta codes do)
    diff = Y[ci] - Y[cj]; dist = np.linalg.norm(diff, axis=1) + 1e-9
    g = np.zeros(len(ci)); sel = is_c | is_nb
    g[sel] = 2 * (dist[sel] - target[sel])
    far = (~sel) & (dist < 8.0); g[far] = 2 * (dist[far] - 8.0)     # non-contacts must stay apart
    G = np.zeros_like(Y); gv = (g / dist)[:, None] * diff
    np.add.at(G, ci, gv); np.add.at(G, cj, -gv); G /= len(ci)
    mom = 0.9 * mom + 0.1 * G; vel = 0.999 * vel + 0.001 * G ** 2
    Y -= 2.0 * (mom / (1 - 0.9 ** t)) / (np.sqrt(vel / (1 - 0.999 ** t)) + 1e-8)
dY = np.linalg.norm(Y[:, None] - Y[None], axis=-1); r1, r2 = both_hands(Y, X)
print(f"  after restraint refinement:    RMSD {min(r1, r2):.2f} A, "
      f"{(((dY < 8) & (dY > 0)) == contacts).mean():.3f} of pairs match the contact map")
print(f"  the two mirror images fit about equally well: {r1:.2f} A and {r2:.2f} A")

# ================= 3. epistasis: independent sites vs pairwise models =================
Lf = 24; Jf = np.zeros((Lf, Lf))
for _ in range(14):
    i, j = rng.integers(0, Lf, 2)
    if i != j: Jf[i, j] = Jf[j, i] = rng.normal(0, 1.2)
hf = rng.normal(0, 0.5, Lf)
def fitness(Z): return Z @ hf + 0.5 * np.einsum("ni,ij,nj->n", Z, Jf, Z)
Ztr, Zte = rng.choice([-1.0, 1.0], (3000, Lf)), rng.choice([-1.0, 1.0], (1000, Lf))
ytr = fitness(Ztr) + rng.normal(0, 0.3, 3000); yte = fitness(Zte) + rng.normal(0, 0.3, 1000)
iu = np.triu_indices(Lf, 1)
def pair_feats(Z): return np.c_[Z, Z[:, iu[0]] * Z[:, iu[1]]]
m1 = Ridge(1.0).fit(Ztr, ytr); m2 = Ridge(1.0).fit(pair_feats(Ztr), ytr)
print(f"\nvariant effects: independent-site model Spearman {spearmanr(m1.predict(Zte), yte).statistic:.2f}"
      f"   pairwise model {spearmanr(m2.predict(pair_feats(Zte)), yte).statistic:.2f}")
```

**What you should see.**

*Direct couplings beat correlations.* With 24 planted contacts, covariance and mutual information both reach precision 0.79 at rank 24, while the inverse covariance reaches 1.00. The errors made by the correlation-based scores are precisely the transitive pairs planted for the purpose: $i$–$j$ and $j$–$k$ are contacts, so $i$ and $k$ covary with no contact between them. Inverting the covariance conditions on every other position and removes them. Twenty years of contact prediction turned on this single step.

*Distances determine structure; contacts do not.* Classical MDS on exact distances recovers the chain to $10^{-14}$ Å — distance geometry is exact, which is why predicting a distogram is enough to fold a protein. Note that the recovery holds only up to rotation, translation **and reflection**, so the lab scores both hands. Replace exact distances by a binary 8 Å contact map and the same machinery gives about 8 Å; restraint refinement reaches roughly 5.8 Å while satisfying 98 % of the contact map. Satisfying the contacts is not the same as being right. And the two mirror images fit about equally well (5.8 Å against 6.9 Å), because a contact map is invariant under reflection while a real protein is not: nothing in the restraints chooses a handedness. Binned distances, torsion angles, local frames and FAPE exist to supply exactly the information that a contact map throws away.

*Epistasis.* On a landscape with pairwise interactions, the independent-site model reaches Spearman 0.53 and the pairwise model 1.00, with the same data. A PSSM cannot express compensation; Potts models and protein language models can, which is why they dominate variant-effect benchmarks and why multi-mutant prediction remains the hard case.

---

## 42.8 Worked problems

**Problem 1.** Show that for a Gaussian, zero precision entry means conditional independence.
*Solution.* The density is $\propto\exp(-\tfrac12 x^\top\Lambda x)$. Fix $x_{\setminus\{i,j\}}$; as a function of $(x_i,x_j)$ the exponent is $-\tfrac12(\Lambda_{ii}x_i^2+\Lambda_{jj}x_j^2+2\Lambda_{ij}x_ix_j)+\text{linear}$. The conditional density factorises into a function of $x_i$ times a function of $x_j$ exactly when the cross term vanishes, i.e. $\Lambda_{ij}=0$. ∎

**Problem 2.** An MSA has 300 sequences for a 400-residue protein. What do you expect from DCA, and what do you do?
*Solution.* $N_{\text{eff}}\ll 5L=2000$: couplings are badly undersampled and contact precision will be poor. Options: deepen the MSA (metagenomic databases, jackhmmer iterations), use a protein language model that does not need the MSA, use MSA-free structure prediction (ESMFold), or accept the structure prediction will be low-confidence and report pLDDT honestly.

**Problem 3.** Why is FAPE preferred to RMSD-after-superposition as a training loss?
*Solution.* A single global superposition lets one badly placed domain dominate the gradient and provides no signal about local geometry. FAPE evaluates predicted atoms in *each* residue's local frame, so it is still invariant to global rotation and translation but penalises local errors everywhere; clamping bounds the gradient from gross outliers. It also handles multi-domain and multi-chain cases where no single global alignment is meaningful.

---

## 42.9 Quiz

**Q1 (single).** Mutual information between MSA columns over-predicts contacts because

- (A) MSAs are too small (B) it captures transitive correlations through intermediate residues (C) it ignores conservation (D) it is not symmetric

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The lab plants $i$–$j$–$k$ chains and shows exactly those false positives.
</details>

**Q2 (single).** For a Gaussian model, a zero entry of $\Sigma^{-1}$ means

- (A) zero correlation (B) conditional independence given all other variables (C) equal variances (D) nothing

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Proved in Problem 1; this is why DCA uses the precision matrix.
</details>

**Q3 (single).** Classical MDS on an exact distance matrix recovers coordinates

- (A) approximately (B) exactly, up to rotation, translation and reflection (C) only for convex shapes (D) never

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** RMSD $10^{-14}$ Å in the lab; the reflection ambiguity is precisely the handedness problem.
</details>

**Q4 (single).** FAPE is invariant to

- (A) global rotation and translation (B) permutation of residues (C) reflection (D) sequence identity

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** It is computed in local frames, so global pose does not matter — but chirality does, which is why reflection is not a symmetry of the loss.
</details>

**Q5 (single).** A design passes "self-consistency" if

- (A) an experiment confirms the fold (B) a structure predictor applied to the designed sequence reproduces the intended backbone (C) its sequence matches a natural protein (D) its pLDDT exceeds 50

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It is a consistency check between models, not validation.
</details>

**Q6 (multiple).** Legitimate ways to split protein data

- (A) cluster at 30 % sequence identity and split clusters (B) temporal split by PDB release date (C) split by fold class (D) random split of sequences

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Random splits leak homologues.
</details>

**Q7 (multiple).** What high pLDDT does *not* tell you

- (A) which conformational state is occupied (B) the effect of a point mutation (C) binding affinity to a partner (D) the expected local backbone accuracy

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** D is what pLDDT was trained to estimate.
</details>

**Q8 (multiple).** Reasons a pairwise model beats a PSSM for variant effects

- (A) compensatory mutations are context dependent (B) epistasis is pervasive in real landscapes (C) multi-mutant effects are not additive (D) PSSMs cannot be computed from an MSA

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
</details>

---

## 42.10 Projects

!!! example "Project 42.1 — Contacts, structures and confidence, end to end"
    Pick 20 proteins with experimental structures released after your model cut-off. For each: build an MSA, compute $N_{\text{eff}}$, run plmDCA or GREMLIN (or a PLM contact head), and measure long-range precision at $L$, $L/2$, $L/5$. Then fold each with an open AlphaFold reimplementation and correlate pLDDT and PAE with the real error (GDT-TS or lDDT against the experimental structure). Report how contact precision and $N_{\text{eff}}$ predict final accuracy — the relationship is the result.

!!! example "Project 42.2 — A design funnel you can defend"
    Generate 200 backbones for a small helical bundle (RFdiffusion or a reimplementation), design 8 sequences each with ProteinMPNN, fold every design, and keep those with self-consistency RMSD < 2 Å and pLDDT > 85. Then *stress-test the filter*: shuffle designed sequences, and design sequences for scrambled backbones, and check how often the filter still passes them. Report the false-positive rate of your own in-silico criteria, and write the biosafety and synthesis-screening plan you would follow before ordering anything.

---

## 42.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Conformational ensembles, not single structures** | MSA subsampling, generative ensembles, flow matching to Boltzmann distributions, coupling to MD and enhanced sampling | Nature, Science, NeurIPS |
| **Mutation effects on stability and function from structure** | Physics-aware models, mega-scale $\Delta\Delta G$ data, antisymmetric architectures, PLM–structure hybrids | Nature Methods, PNAS |
| **Binding affinity and specificity** | Co-folding with ligands, free-energy perturbation hybrids, target-split benchmarks | JCTC, Nature Machine Intelligence |
| **Designing function (catalysis, allostery), not just folds** | Active-site scaffolding, ensemble-aware design, closed-loop design–test cycles | Nature, Science, Nature Chemical Biology |
| **Shallow-MSA and orphan proteins** | Protein language models at scale, metagenomic mining, structure-informed pretraining | ICLR, Bioinformatics |

---

## 42.12 Summary

* Protein ML stands on MSAs, structures and functional assays; splits must respect homology and time or results are meaningless.
* Correlations in an MSA are transitive; direct couplings (inverse covariance, pseudo-likelihood) identify contacts, as the lab demonstrates at precision 1.00 versus 0.79.
* Distance geometry turns distances into coordinates exactly, but a binary contact map leaves ~8 Å of error and the wrong handedness — which is what distograms, frames and FAPE fix.
* Zero-shot variant scoring from sequence models works because they capture epistasis; independent-site profiles cannot.
* Design is a funnel of generation, inverse folding and in-silico filters whose false-positive rate you must measure, under biosafety norms stated up front.
