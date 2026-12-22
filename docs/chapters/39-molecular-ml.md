# Chapter 39 — Molecular machine learning

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Represent molecules as strings (SMILES, SELFIES), graphs, fingerprints and 3D geometries, and know what each representation preserves and loses.
    2. Implement circular (Morgan/ECFP-style) fingerprints from the Weisfeiler–Lehman relabelling and prove their permutation invariance.
    3. Build message-passing neural networks for molecular graphs and equivariant models for 3D structures; relate them to quantum-chemistry targets.
    4. Use kernel methods (Coulomb matrix, SOAP) and learning curves, and choose models by data size.
    5. Evaluate honestly with scaffold and time splits, applicability domains and uncertainty, and avoid leakage in chemical datasets.

**Prerequisites:** Chapters 10, 11, 21, 30, 36; general chemistry.

---

## 39.1 Representations

**Strings.** **SMILES** writes a molecular graph as a depth-first traversal: atoms as symbols, branches in parentheses, ring closures as digits (e.g. ethanol `CCO`, benzene `c1ccccc1`, acetic acid `CC(=O)O`). One molecule has many valid SMILES; **canonical** SMILES fixes one by a canonical atom ordering. Many random strings are invalid. **SELFIES** is a grammar in which every string decodes to a valid molecule, useful for generative models (Chapter 40). InChI is a layered canonical identifier.

**Graphs.** Atoms are nodes (features: element, charge, aromaticity, hybridisation, number of hydrogens), bonds are edges (order, conjugation, ring membership). Graphs are natural for GNNs and respect permutation symmetry.

**3D geometry.** Coordinates $\{\mathbf{r}_i,Z_i\}$ determine quantum-mechanical properties; but molecules are flexible — many conformers — so 2D-graph properties (e.g. solubility) may be better predicted from graphs, while energies, dipoles and spectra need geometry (or ensembles of conformers).

**Descriptors.** Physicochemical descriptors (molecular weight, logP, topological polar surface area, counts of donors/acceptors), and **fingerprints** — bit or count vectors of substructures.

---

## 39.2 Circular fingerprints and Weisfeiler–Lehman

**Algorithm (ECFP / Morgan, radius $R$).**
1. Initial label of atom $i$: a hash of its invariant features (element, degree, charge, ring membership...).
2. Iterate $r=1..R$: new label of $i$ = hash(old label of $i$, **sorted multiset** of neighbours' old labels (and bond types)).
3. Collect all labels from all iterations; fold each by hashing into one of $n$ bits (or count occurrences).
This is exactly the **Weisfeiler–Lehman** colour refinement (Chapter 21) with hashing; the label at radius $r$ encodes the substructure within $r$ bonds.

**Permutation invariance.** Relabelling atoms by a permutation $\pi$ maps neighbour multisets to neighbour multisets (sorted, so order is irrelevant), so labels transform as $\ell'_{\pi(i)}=\ell_i$ at every iteration (induction on $r$). The fingerprint is a function of the multiset $\{\ell_i\}$ — unchanged. ∎ The lab checks this numerically.

**Limits.** Bit collisions (different substructures hashed to the same bit); no 3D or stereo information unless added; WL cannot distinguish some non-isomorphic graphs (e.g. certain regular graphs) — rarely an issue for organic molecules but relevant to expressivity theory. Despite simplicity, ECFP + random forest or gradient boosting is a **strong baseline** that many deep models fail to beat on small datasets (MoleculeNet, TDC). Always include it.

**Similarity.** Tanimoto (Jaccard) similarity of bit vectors $T(A,B)=\frac{|A\cap B|}{|A\cup B|}$ is the standard chemical similarity and a valid kernel (min-max kernel for counts) for GPs.

---

## 39.3 Message-passing neural networks

The MPNN framework (Gilmer et al. 2017) unifies molecular GNNs:
$$
\mathbf{m}_i^{t+1}=\sum_{j\in\mathcal{N}(i)}M_t(\mathbf{h}_i^t,\mathbf{h}_j^t,\mathbf{e}_{ij}),\quad\mathbf{h}_i^{t+1}=U_t(\mathbf{h}_i^t,\mathbf{m}_i^{t+1}),\quad\hat y=R(\{\mathbf{h}_i^T\}),
$$
with a permutation-invariant readout $R$ (sum, mean, attention; sum for extensive properties like energy, mean for intensive ones like HOMO–LUMO gap). Variants: GCN, GIN (as expressive as WL with injective sums), D-MPNN/Chemprop (messages on directed bonds, avoiding immediate back-tracking), attentive FP, graph transformers with positional encodings (Laplacian eigenvectors, random walks).

**3D models.** SchNet (continuous-filter convolutions on distances), DimeNet (angles via directional messages), PaiNN, NequIP/MACE (equivariant, Chapter 36), and SE(3)-transformers. They predict energies, forces, dipoles (equivariant vector outputs: $\boldsymbol\mu=\sum_iq_i\mathbf{r}_i+\sum_i\boldsymbol\mu_i$ with learned charges and atomic dipoles), polarisabilities (rank-2 tensors) and NMR shifts.

**Datasets and targets.** QM9 (134k small organics, DFT properties), MD17/rMD17 (MD trajectories), ANI-1x/2x, SPICE, OMol25 (large DFT datasets for potentials), MoleculeNet/TDC (biophysics/ADMET), PCQM4Mv2. Quantum-chemistry accuracy targets: **chemical accuracy** 1 kcal/mol ≈ 43 meV for energies; DFT error itself is often 2–5 kcal/mol, so beating DFT-labelled targets below DFT's error vs experiment does not mean beating DFT vs reality.

**Δ-learning.** Learn the difference between a cheap method and an expensive one: $E_{\text{CCSD(T)}}\approx E_{\text{DFT}}+f_\theta$. The correction is smoother and needs less data — a key strategy for high-accuracy chemistry.

---

## 39.4 Kernels and learning curves

**Coulomb matrix** (Rupp et al. 2012): $C_{ii}=\frac12Z_i^{2.4}$, $C_{ij}=\frac{Z_iZ_j}{|\mathbf{r}_i-\mathbf{r}_j|}$. Invariant to translations and rotations (depends on distances), but not to atom permutations; fix by sorting rows by norm or using the **sorted eigenvalue spectrum** (permutation invariant, since $PCP^\top$ has the same eigenvalues: $\det(PCP^\top-\lambda I)=\det(P(C-\lambda I)P^\top)=\det(C-\lambda I)$). Better modern representations: SOAP, FCHL, ACE.

**Kernel ridge regression** (Chapter 10) with Laplacian or Gaussian kernels gives smooth learning curves: test error $\varepsilon\approx a\,n^{-b}$ — straight lines on log–log plots. Comparing representations by the **offset and slope** of learning curves is standard practice in quantum ML (better representations shift curves down; more physics steepens them).

**Model choice by data size.** $<10^3$ examples: fingerprints/descriptors + GP/KRR/RF, Δ-learning, pretrained embeddings. $10^3$–$10^5$: GNNs become competitive. $>10^5$ and 3D labels: equivariant networks and pretraining.

---

## 39.5 Evaluation that reflects reality

* **Scaffold split**: group molecules by Bemis–Murcko scaffold (ring systems + linkers) and put whole scaffolds in test. Measures generalisation to new chemotypes. Random splits overestimate performance because close analogues sit across the split.
* **Time split**: train on compounds made before a date, test after — mimics prospective use in drug discovery.
* **Activity cliffs**: tiny structural changes with large property changes; models often fail there — report performance on cliff pairs.
* **Applicability domain**: flag test molecules far from training data (Tanimoto similarity to nearest neighbour, uncertainty; Chapter 30).
* **Data quality**: assay variability (replicate noise sets a ceiling on achievable error), unit and protocol inconsistencies, duplicates with different values, salts and tautomers (standardise structures first).
* **Baselines**: ECFP+RF/GBM, simple descriptors, and nearest-neighbour lookup. Report mean ± std over several scaffold splits.

---

## 39.6 Code lab

```python
import numpy as np, hashlib
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
rng = np.random.default_rng(0)

# Synthetic "chemistry": molecules = scaffold (ring system) + random substituents; property has a scaffold effect
def make_scaffold(sid):
    r = np.random.default_rng(1000 + sid); n = r.integers(5, 9)
    types = list(r.choice(["C", "C", "C", "N", "O", "S"], n)); edges = [(i, (i + 1) % n) for i in range(n)]
    if r.random() < 0.5:                                          # fused second ring
        m = r.integers(4, 6); base = len(types); types += list(r.choice(["C", "C", "N"], m))
        edges += [(0, base)] + [(base + i, base + i + 1) for i in range(m - 1)] + [(base + m - 1, 1)]
    return types, edges
def molecule(sid):
    types, edges = make_scaffold(sid)
    for _ in range(rng.integers(1, 5)):
        anchor = rng.integers(len(types)); types.append(rng.choice(["C", "N", "O", "F", "Cl"])); edges.append((anchor, len(types) - 1))
        if rng.random() < 0.4: types.append(rng.choice(["C", "O"])); edges.append((len(types) - 2, len(types) - 1))
    return types, edges
contrib = {"C": 0.2, "N": -0.5, "O": -0.7, "S": 0.6, "F": 0.3, "Cl": 0.8}
def target(types, edges, sid):
    deg = np.zeros(len(types))
    for a, b in edges: deg[a] += 1; deg[b] += 1
    hetero_bonds = sum(1 for a, b in edges if types[a] != "C" and types[b] != "C")
    return sum(contrib[t] for t in types) + 0.5 * hetero_bonds + 0.3 * np.sum(deg == 3) + np.sin(sid)

def circular_fp(types, edges, radius=2, nbits=1024):                # Morgan/ECFP-style count fingerprint (WL hashing)
    nbrs = [[] for _ in types]
    for a, b in edges: nbrs[a].append(b); nbrs[b].append(a)
    labels, fp = list(types), np.zeros(nbits)
    for _ in range(radius + 1):
        for l in labels: fp[int(hashlib.md5(l.encode()).hexdigest(), 16) % nbits] += 1
        labels = [labels[i] + "(" + ",".join(sorted(labels[j] for j in nbrs[i])) + ")" for i in range(len(types))]
    return fp

# Permutation invariance check
t, e = molecule(3); perm = rng.permutation(len(t)); inv = np.argsort(perm)
t2 = [t[perm[i]] for i in range(len(t))]; e2 = [(inv[a], inv[b]) for a, b in e]
print("fingerprint unchanged under atom renumbering:", np.array_equal(circular_fp(t, e), circular_fp(t2, e2)))

X, y, scaffold = [], [], []
for sid in range(60):
    for _ in range(30):
        t, e = molecule(sid); X.append(circular_fp(t, e)); y.append(target(t, e, sid)); scaffold.append(sid)
X, y, scaffold = np.array(X), np.array(y), np.array(scaffold)
idx = rng.permutation(len(y)); tr, te = idx[:1440], idx[1440:]
rf = RandomForestRegressor(200, random_state=0, n_jobs=-1).fit(X[tr], y[tr])
held = np.isin(scaffold, rng.choice(60, 12, replace=False))
rf2 = RandomForestRegressor(200, random_state=0, n_jobs=-1).fit(X[~held], y[~held])
print(f"property std {y.std():.2f};  MAE random split {np.mean(np.abs(rf.predict(X[te]) - y[te])):.3f};  "
      f"MAE scaffold split {np.mean(np.abs(rf2.predict(X[held]) - y[held])):.3f}")

# Coulomb-matrix eigenvalues + kernel ridge: invariances and a learning curve on toy 3D molecules
Zs = np.array([1, 6, 7, 8])
def random_mol():
    n = rng.integers(4, 9); Z = rng.choice(Zs, n, p=[0.4, 0.3, 0.15, 0.15]); R = np.zeros((n, 3))
    for i in range(1, n):                                         # grow a chain-like molecule with ~1.1-1.5 A bonds
        while True:
            cand = R[rng.integers(i)] + rng.normal(size=3) / np.sqrt(3) * rng.uniform(1.1, 1.5)
            if np.min(np.linalg.norm(R[:i] - cand, axis=1)) > 1.0: R[i] = cand; break
    return Z, R
def toy_energy(Z, R):                                             # pairwise model "quantum" energy
    d = np.linalg.norm(R[:, None] - R[None], axis=-1); iu = np.triu_indices(len(Z), 1)
    s = np.sqrt(np.outer(Z, Z))[iu]
    return np.sum(-s * np.exp(-1.5 * (d[iu] - 1.2)) + 0.5 * s * np.exp(-3 * (d[iu] - 1.0)))
def cm_spectrum(Z, R, size=8):
    d = np.linalg.norm(R[:, None] - R[None], axis=-1); np.fill_diagonal(d, 1)
    C = np.outer(Z, Z) / d; np.fill_diagonal(C, 0.5 * Z ** 2.4)
    ev = np.sort(np.linalg.eigvalsh(C))[::-1]; return np.r_[ev, np.zeros(size - len(ev))]
Z, R = random_mol(); Q, _ = np.linalg.qr(rng.normal(size=(3, 3))); p = rng.permutation(len(Z))
print("CM spectrum invariant to rotation+translation+permutation:",
      np.allclose(cm_spectrum(Z, R), cm_spectrum(Z[p], (R @ Q.T + 3.0)[p])))
mols = [random_mol() for _ in range(3000)]
F = np.array([cm_spectrum(*m) for m in mols]); E = np.array([toy_energy(*m) for m in mols])
Ftr, Etr, Fte, Ete = F[:2500], E[:2500], F[2500:], E[2500:]
for ntrain in [100, 300, 1000, 2500]:
    krr = KernelRidge(kernel="laplacian", gamma=1 / 100, alpha=1e-6).fit(Ftr[:ntrain], Etr[:ntrain])
    print(f"KRR, n_train={ntrain:5d}: test MAE {np.mean(np.abs(krr.predict(Fte) - Ete)):.3f}   (energy std {E.std():.2f})")
```

**What you should see.** The fingerprint is identical under renumbering. MAE rises from about 0.68 (random split) to about 1.0 (scaffold split) on a property with standard deviation 1.69: analogues across a random split flatter the model. The Coulomb spectrum is invariant, and the KRR learning curve falls from about 3.8 to 2.0 but then **flattens**. The flattening is a lesson, not a bug: an 8-number eigenvalue spectrum cannot distinguish all geometries (different molecules can share a spectrum), so the error has a floor set by the representation. A complete representation (SOAP, ACE, or the full sorted matrix) keeps the log–log curve straight. Diagnosing such plateaus is how representation papers are argued.

---

## 39.7 Worked problems

**Problem 1.** Write a SMILES for isopropanol and for toluene.
*Solution.* Isopropanol: `CC(O)C` (central carbon with a hydroxyl branch). Toluene: `Cc1ccccc1` (methyl on an aromatic ring; lowercase `c` = aromatic carbon, `1` opens and closes the ring).

**Problem 2.** Why does sum readout suit atomisation energies and mean readout suit HOMO–LUMO gaps?
*Solution.* Atomisation energy is extensive (scales with molecule size); a sum of atomic contributions scales likewise. The gap is intensive (does not grow with size; it depends on the frontier orbitals); a mean or attention readout does not grow with the number of atoms.

**Problem 3.** Your model's random-split MAE is 0.3 log units but scaffold-split MAE is 0.8. Assay replicate noise is 0.4. What do you report?
*Solution.* Report both, with the scaffold split as the estimate for new chemotypes. The random-split error below replicate noise (0.3 < 0.4) suggests memorisation of near-duplicates or leakage — investigate duplicates across the split. State that achievable error is bounded below by ~0.4.

---

## 39.8 Quiz

**Q1 (single).** ECFP/Morgan fingerprints are a hashed version of

- (A) the Fourier transform of the molecule (B) Weisfeiler–Lehman colour refinement (C) the Coulomb matrix (D) PCA of coordinates

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Iterative relabelling by own label plus sorted neighbour labels.
</details>

**Q2 (single).** A scaffold split usually gives

- (A) lower test error than a random split (B) higher, more realistic error for new chemotypes (C) identical error (D) no test set

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The lab shows MAE rising when whole scaffolds are held out.
</details>

**Q3 (single).** Sorted Coulomb-matrix eigenvalues are permutation invariant because

- (A) eigenvalues of $PCP^\top$ equal those of $C$ (B) the matrix is diagonal (C) charges are integers (D) they are sorted by atomic number

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Similar matrices share characteristic polynomials.
</details>

**Q4 (single).** Δ-learning means

- (A) learning rates that change (B) learning the difference between a cheap and an expensive method (C) predicting gradients only (D) training on differences between molecules

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**
</details>

**Q5 (single).** SELFIES was designed so that

- (A) strings are shorter (B) every string decodes to a valid molecule (C) stereochemistry is removed (D) molecules are canonical

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**
</details>

**Q6 (multiple).** Strong baselines for small molecular datasets include

- (A) ECFP + random forest (B) descriptors + gradient boosting (C) nearest-neighbour Tanimoto lookup (D) a billion-parameter model trained from scratch on 500 molecules

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
</details>

**Q7 (multiple).** Sources of error or leakage in chemical datasets

- (A) duplicates with different measured values (B) salts/tautomers not standardised (C) analogues across a random split (D) using canonical SMILES

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Canonicalisation helps detect duplicates.
</details>

**Q8 (multiple).** For predicting a molecular dipole moment vector with a 3D model

- (A) the output must be rotation-equivariant (B) $\boldsymbol\mu=\sum_iq_i\mathbf{r}_i$ with learned charges is equivariant (C) a scalar invariant network suffices for the vector (D) total charge conservation can be built in by normalising learned charges

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Invariant scalars cannot represent a rotating vector.
</details>

---

## 39.9 Projects

!!! example "Project 39.1 — Honest benchmarking on a real property"
    Using a public dataset (e.g. aqueous solubility, lipophilicity, or QM9 gaps) and RDKit, compare ECFP+RF, descriptors+GBM, a D-MPNN (Chemprop) and a 3D equivariant model, under random, scaffold and (if available) time splits with five repeats. Add uncertainty (ensembles) and an applicability-domain analysis (error vs Tanimoto distance to training set). Discuss when deep models help.

!!! example "Project 39.2 — Δ-learning towards coupled-cluster accuracy"
    For a small-molecule set with DFT and CCSD(T) energies (or MP2 vs DFT if compute is limited), learn the correction with KRR on SOAP/FCHL and with an equivariant network. Plot learning curves (log–log) for direct learning vs Δ-learning and estimate how many expensive calculations are needed to reach chemical accuracy.

---

## 39.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Out-of-distribution generalisation to new chemistry** | Pretraining on large 3D/QM data, physics-informed features, uncertainty-aware active learning | J. Chem. Inf. Model., JCTC, NeurIPS |
| **Conformer ensembles and flexibility** | Models over conformer distributions, generative conformer sampling, Boltzmann weighting | ICLR, J. Chem. Phys. |
| **Accurate, transferable quantum chemistry at scale** | Δ-learning to coupled cluster, foundation MLIPs for organic chemistry, learned DFT | Nature Chemistry, JACS, Science |
| **Data quality and benchmarks** | Curated datasets with replicate noise, prospective evaluation, activity-cliff benchmarks | J. Med. Chem., Digital Discovery |

---

## 39.11 Summary

* Molecules can be strings, graphs, fingerprints or geometries; choose by target property and data size.
* Circular fingerprints are hashed WL refinement and are permutation invariant; with RF/GBM they are strong baselines.
* MPNNs and equivariant 3D models learn representations; readouts must match extensive vs intensive targets; Δ-learning reaches high accuracy with less data.
* Scaffold/time splits, applicability domains and data-quality checks are required for credible results.
