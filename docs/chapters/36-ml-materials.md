# Chapter 36 — ML for condensed matter and materials

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Derive the locality ansatz for machine-learned interatomic potentials (MLIPs) and build invariant descriptors (symmetry functions, SOAP, ACE) with their completeness properties.
    2. Explain equivariant message-passing potentials (NequIP, MACE), training on energies, forces and stresses, and why forces must be gradients of an energy.
    3. Use uncertainty and active learning to build training sets, and validate MLIPs on physical observables (phonons, diffusion, phase stability), not only test errors.
    4. Describe ML for electronic structure: ML Hamiltonians/tight-binding, charge densities, exchange–correlation functionals, and band-structure/topology prediction.
    5. Design generative and screening workflows for materials discovery (stability, synthesisability) and know the benchmarks and their pitfalls.

**Prerequisites:** Chapters 15, 21, 30, 34; basic solid-state physics and DFT.

---

## 36.1 The Born–Oppenheimer energy surface and locality

Within Born–Oppenheimer, nuclei move on a potential energy surface $E(\{\mathbf{R}_i,Z_i\})$ obtained from electronic structure (DFT, coupled cluster). DFT costs $O(N^3)$ per step; molecular dynamics needs $10^6$+ steps. An MLIP learns $E$ from reference calculations and evaluates at $O(N)$ cost.

**Locality ansatz** (Behler–Parrinello 2007):
$$
E=\sum_{i=1}^N\varepsilon\big(\mathcal{N}_i\big),\qquad\mathcal{N}_i=\{(\mathbf{r}_{ij},Z_j):r_{ij}<r_c\},
$$
the total energy is a sum of atomic energies depending only on the neighbourhood within a cutoff $r_c$ (typically 4–6 Å). Justification: electronic "nearsightedness" (Kohn) — in insulators density-matrix elements decay exponentially with distance. Limitations: long-range electrostatics and dispersion (add explicit physics terms or long-range message passing), metals at low temperature, charge transfer between distant sites.

**Symmetries the model must respect.** $E$ is invariant to translations, rotations, reflections and permutations of identical atoms; forces $\mathbf{F}_i=-\nabla_{\mathbf{R}_i}E$ are equivariant vectors; stress $\sigma=\frac1V\partial E/\partial\epsilon$. Taking forces as **gradients of the learned energy** guarantees energy conservation in MD (Chapter 34) and equivariance for free (Chapter 21: the gradient of an invariant function is equivariant). Direct force prediction is faster but non-conservative — MD then heats up or drifts.

---

## 36.2 Descriptors

A descriptor maps $\mathcal{N}_i$ to an invariant vector $\mathbf{q}_i$; then $\varepsilon=f(\mathbf{q}_i)$ with a network, a kernel (GAP) or a linear model.

**Atom-centred symmetry functions (ACSF).** Radial $G^{\text{rad}}_i=\sum_je^{-\eta(r_{ij}-r_s)^2}f_c(r_{ij})$ with smooth cutoff $f_c(r)=\frac12(\cos(\pi r/r_c)+1)$ for $r<r_c$; angular terms $\sum_{j,k}(1+\lambda\cos\theta_{ijk})^\zeta e^{-\eta(r_{ij}^2+r_{ik}^2)}f_cf_c$. Invariant by construction (distances and angles), permutation invariant (sums over neighbours). The smooth cutoff makes energy and forces continuous as atoms cross $r_c$.

**SOAP.** Smooth the neighbour density with Gaussians, $\rho_i(\mathbf{r})=\sum_je^{-\alpha|\mathbf{r}-\mathbf{r}_{ij}|^2}f_c(r_{ij})$, expand in radial functions and spherical harmonics, $\rho_i=\sum_{nlm}c_{nlm}g_n(r)Y_{lm}(\hat{\mathbf{r}})$. The **power spectrum** $p_{nn'l}=\sum_mc_{nlm}c^*_{n'lm}$ is rotation-invariant.
*Why.* Under rotation $\mathcal{R}$, coefficients transform by the Wigner matrix: $c_{nlm}\to\sum_{m'}D^l_{mm'}(\mathcal{R})c_{nlm'}$ with $D^l$ unitary. Then $\sum_mc_{nlm}c^*_{n'lm}=\mathbf{c}_{nl}^\top\mathbf{c}^*_{n'l}\to(D\mathbf{c}_{nl})^\top(D\mathbf{c}_{n'l})^*=\mathbf{c}_{nl}^\top D^\top D^*\mathbf{c}^*_{n'l}=\mathbf{c}_{nl}^\top\mathbf{c}^*_{n'l}$ since $D^\dagger D=I$ implies $D^\top D^*=I$. ∎ The SOAP kernel $k(\mathbf{p}_i,\mathbf{p}_j)=(\hat{\mathbf{p}}_i\cdot\hat{\mathbf{p}}_j)^\zeta$ equals the rotationally averaged overlap of neighbour densities.

**Body order and completeness.** The power spectrum is a 3-body descriptor (it sees pairs of neighbours with the central atom); the bispectrum is 4-body. Pongor-type counterexamples show that 3-body descriptors cannot distinguish certain environments (Pozdnyakov et al. 2020), so higher body order matters. **Atomic Cluster Expansion (ACE)** (Drautz 2019) builds a complete, systematic basis: atomic base $A_{inlm}=\sum_jR_{nl}(r_{ij})Y_{lm}(\hat{\mathbf{r}}_{ij})$, products $\prod_{t=1}^{\nu}A_{in_tl_tm_t}$ contracted with Clebsch–Gordan coefficients to invariants of body order $\nu+1$. Cost is linear in neighbours because products are formed *after* summing over neighbours (the "density trick"), rather than enumerating tuples.

---

## 36.3 Equivariant message-passing potentials

Graph networks over atoms within $r_c$ (Chapter 21) learn their own descriptors.
* **SchNet, DimeNet:** invariant messages using distances (and angles).
* **NequIP** (Batzner et al. 2022): features are irreducible representations (scalars, vectors, rank-$l$ tensors); messages are tensor products of neighbour features with spherical harmonics of $\hat{\mathbf{r}}_{ij}$ weighted by learned radial functions; equivariance holds layer by layer. Very data-efficient (hundreds of configurations).
* **MACE** (Batatia et al. 2022): ACE-style higher-body-order messages (product of $A$-features up to order 3–4) with only two message-passing layers — high accuracy, smaller receptive field, faster.
* **Allegro:** strictly local equivariant model for massive parallel MD.

**Training.** Loss on energies, forces and stresses:
$$
\mathcal{L}=w_E\sum_c\Big(\frac{E_c-\hat E_c}{N_c}\Big)^2+w_F\sum_{c,i}\|\mathbf{F}_{ci}-\hat{\mathbf{F}}_{ci}\|^2+w_\sigma\sum_c\|\sigma_c-\hat\sigma_c\|^2 .
$$
Forces give $3N$ labels per configuration and dominate learning; energy per atom avoids size bias. Forces in training require **second derivatives** (gradient of the force loss w.r.t. parameters, through $\nabla_\mathbf{R}E$) — autodiff handles it. Reference data must be consistent (same functional, k-points, smearing, pseudopotentials); mixing settings injects noise.

**Foundation MLIPs.** Universal potentials trained on large DFT databases (Materials Project, Alexandria, OMat): M3GNet, CHGNet, MACE-MP, GNoME, eqV2, and others cover most of the periodic table. Use: (i) zero-shot screening and pre-relaxation; (ii) fine-tuning with a few hundred system-specific calculations for production accuracy. They inherit the reference functional's errors (often PBE: underbound, band gaps irrelevant to energy but magnetism and van der Waals matter) and tend to **soften** potential energy surfaces (underestimating phonon frequencies) — a known systematic error to check.

---

## 36.4 Building the training set and validating

**Active learning.** Start from a small set (perturbed crystals, short ab initio MD); run MD with the MLIP; flag configurations with high uncertainty (committee disagreement, Chapter 30; or extrapolation grades like D-optimality in ACE/MTP); compute DFT for them; retrain; repeat until MD runs without flags. Collect configurations relevant to the target phenomena (surfaces, defects, liquids, high temperature, strain).

**Validation beyond test RMSE.**
* Energies/forces on held-out configurations from **different** simulations (not frames of the same trajectory: they are correlated).
* Equation of state, elastic constants, phonon dispersions vs DFT (finite displacement), vacancy/interstitial formation energies, surface energies, stacking faults.
* MD stability over long runs (no unphysical collapse), radial distribution functions, diffusion coefficients, melting points, thermal conductivity (via Green–Kubo or Boltzmann transport with third-order force constants).
* Phase stability and transitions (free energies with thermodynamic integration).
Low force error does not guarantee good MD (Fu et al. 2023): evaluate the simulation.

**Magnetism, charge and spin.** Standard MLIPs ignore spin; magnetic materials need spin-dependent descriptors (magnetic ACE, spin-lattice models), constrained-DFT data, or explicit Heisenberg terms. Charged defects and ionic systems need long-range electrostatics (e.g. learned charges with Ewald sums; 4G-HDNNP).

---

## 36.5 ML for electronic structure

* **ML Hamiltonians.** Predict the DFT Hamiltonian in a localised basis, $H_{i\alpha,j\beta}(\mathcal{N}_{ij})$, with $E(3)$-equivariant networks (DeepH, PhiSNet, QHNet). Blocks between orbitals of angular momenta $l_1,l_2$ transform as $D^{l_1}HD^{l_2\dagger}$; equivariant outputs respect this. Diagonalising the predicted $H$ gives band structures, Berry curvature and topological invariants for large supercells (twisted bilayers, moiré systems) at a fraction of DFT cost.
* **ML tight-binding:** fit Slater–Koster parameters or Wannier Hamiltonians with networks; transferable to defects and strain.
* **Charge densities:** predict $\rho(\mathbf{r})$ (equivariant density coefficients or grid probes) to initialise or replace SCF.
* **Exchange–correlation functionals:** learn $E_{xc}[\rho]$ (DM21 trained on fractional-charge/spin constraints; Kohn–Sham regularisers); exact constraints (uniform-gas limit, scaling relations) as hard or soft constraints.
* **Properties:** band gaps, effective masses, dielectric tensors (equivariant rank-2 outputs), Born charges, superconducting $T_c$ estimates (with strong caveats), topological classification from symmetry indicators and band representations.
* **Experiment:** ML for spectra (XAS, ARPES, neutron scattering) — inverse problems mapping spectra to Hamiltonian parameters; autonomous microscopy and diffraction.

---

## 36.6 Materials discovery

**Screening funnel.** Enumerate candidates (substitutions, prototypes) → universal MLIP relaxation → predicted formation energy and **energy above the convex hull** $E_{\text{hull}}$ → DFT validation → properties → synthesis. Stability is measured against the hull of competing phases, not by formation energy alone.

**Generative models.** Crystal generation must handle periodicity, lattice, fractional coordinates and atom types jointly, with invariance to lattice/periodic translations and permutations: CDVAE, DiffCSP, MatterGen (diffusion over atom types, coordinates and lattice with property conditioning), FlowMM, and LLM-based CIF generation. Evaluate validity, stability (DFT $E_{\text{hull}}$), novelty (structure matching against databases), uniqueness and **synthesisability** — most "new stable materials" claims need experimental follow-up and careful novelty checks (Cheetham & Seshadri's critique of large discovery claims).

**Benchmarks.** Matbench (property prediction), Matbench Discovery (prospective stability prediction — classification metrics on $E_{\text{hull}}$), MD17/rMD17, OC20/OC22 (catalysis), phonon and thermal-conductivity benchmarks for MLIPs. Pitfalls: leakage between polymorphs/compositions in random splits; metrics on relaxed structures that the model would not have reached itself; comparing models trained on different functionals.

---

## 36.7 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

# Reference "DFT": Lennard-Jones energies and forces for a 13-atom cluster
def lj(R):
    d = R[:, None, :] - R[None, :, :]; r = np.linalg.norm(d, axis=-1)
    iu = np.triu_indices(len(R), 1); E = np.sum(4 * (r[iu] ** -12 - r[iu] ** -6))
    with np.errstate(divide="ignore", invalid="ignore"):
        dEdr = 4 * (-12 * r ** -13 + 6 * r ** -7); np.fill_diagonal(dEdr, 0)
        F = -np.sum((dEdr / np.where(r > 0, r, 1))[:, :, None] * d, axis=1)
    return E, F

def velocity_verlet(R, V, force, dt, steps):
    E, F = force(R); out = []
    for _ in range(steps):
        V = V + 0.5 * dt * F; R = R + dt * V; E, F = force(R); V = V + 0.5 * dt * F
        out.append((R.copy(), E, 0.5 * np.sum(V ** 2)))
    return out

n = 13
R = rng.normal(size=(n, 3)) * 0.9
for _ in range(3000):                                   # crude relaxation to a local minimum
    E, F = lj(R); R += 0.002 * np.clip(F, -50, 50)

def sample(T, steps=4000, stride=40):
    V = rng.normal(size=(n, 3)) * np.sqrt(T); V -= V.mean(0)
    return [c[0] for c in velocity_verlet(R.copy(), V, lj, 0.002, steps)[::stride]]
train = sample(0.1) + sample(0.3) + sample(0.5)          # "ab initio MD" at three temperatures
test_in, test_hot = sample(0.4), sample(1.0)             # in-distribution and hotter (extrapolation)

# Behler-Parrinello radial symmetry functions with smooth cutoff; atomic energy linear in descriptors
centers = np.linspace(0.85, 2.6, 24); eta = 1 / (2 * 0.1 ** 2); rc = 3.0
fc = lambda r: np.where(r < rc, 0.5 * (np.cos(np.pi * r / rc) + 1), 0.0)
dfc = lambda r: np.where(r < rc, -0.5 * np.pi / rc * np.sin(np.pi * r / rc), 0.0)
def descriptors(R):
    d = R[:, None, :] - R[None, :, :]; r = np.linalg.norm(d, axis=-1); np.fill_diagonal(r, 10.0)
    g = np.exp(-eta * (r[..., None] - centers) ** 2)
    G = g * fc(r)[..., None]                                                   # pair contributions
    dG = -2 * eta * (r[..., None] - centers) * G + g * dfc(r)[..., None]      # d/dr of each contribution
    u = d / r[..., None]                                                       # unit vectors
    Gsum = G.sum(1).sum(0)                                                     # sum over atoms of per-atom descriptors
    dGsum = 2 * np.einsum("ajk,ajx->axk", dG, u)                               # gradient wrt each atom position
    return Gsum, dGsum

# Fit weights to energies AND forces (forces are linear in the weights because F = -dE/dR)
rows, targets = [], []
for c in train:
    E, F = lj(c); Gs, dGs = descriptors(c)
    rows.append(Gs[None]); targets.append(E)
    rows.append(-dGs.reshape(-1, len(centers))); targets.extend(F.reshape(-1))
A = np.vstack(rows); y = np.array(targets)
w = np.linalg.solve(A.T @ A + 1e-6 * np.eye(len(centers)), A.T @ y)
def mlip(R):
    Gs, dGs = descriptors(R); return Gs @ w, -(dGs @ w)

for name, configs in [("test, T=0.4 (in range)", test_in), ("test, T=1.0 (hotter)", test_hot)]:
    eE = [abs(mlip(c)[0] - lj(c)[0]) for c in configs]; eF = [np.mean(np.abs(mlip(c)[1] - lj(c)[1])) for c in configs]
    print(f"{name:24s}: energy MAE {np.mean(eE):.4f}, force MAE {np.mean(eF):.4f}  (LJ units)")

# Forces are exact gradients of the learned energy: finite-difference check
c = test_in[3]; Em, Fm = mlip(c); h = 1e-5
Rp, Rm = c.copy(), c.copy(); Rp[0, 0] += h; Rm[0, 0] -= h
print(f"force check: analytic {Fm[0, 0]:.6f}, finite difference {-(mlip(Rp)[0] - mlip(Rm)[0]) / (2 * h):.6f}")

# Invariance check: rotate and permute the cluster
Q, _ = np.linalg.qr(rng.normal(size=(3, 3))); perm = rng.permutation(n)
print(f"energy change under rotation: {abs(mlip(c @ Q.T)[0] - Em):.1e}, under permutation: {abs(mlip(c[perm])[0] - Em):.1e}")

# MD with the learned potential: total energy is conserved because forces are conservative
V = rng.normal(size=(n, 3)) * np.sqrt(0.3); V -= V.mean(0)
traj = velocity_verlet(train[-1].copy(), V, mlip, 0.002, 5000)
Etot = np.array([e + k for _, e, k in traj])
print(f"MLIP MD, 5000 steps: total-energy fluctuation {Etot.max() - Etot.min():.4f}; "
      f"mean |E_MLIP - E_LJ| along trajectory {np.mean([abs(lj(r)[0] - e) for r, e, _ in traj[::100]]):.4f}")

# Committee (bootstrap) uncertainty flags the extrapolated configurations
W = []
for _ in range(8):
    idx = rng.integers(0, len(train), len(train)); rows, targets = [], []
    for i in idx:
        E, F = lj(train[i]); Gs, dGs = descriptors(train[i])
        rows.append(Gs[None]); targets.append(E); rows.append(-dGs.reshape(-1, len(centers))); targets.extend(F.reshape(-1))
    Ab, yb = np.vstack(rows), np.array(targets); W.append(np.linalg.solve(Ab.T @ Ab + 1e-6 * np.eye(len(centers)), Ab.T @ yb))
W = np.array(W)
for name, configs in [("T=0.4", test_in), ("T=1.0", test_hot)]:
    spread = np.mean([np.std(W @ descriptors(c)[0]) for c in configs])
    print(f"committee energy spread {name}: {spread:.4f}")
# The spread rises on the hotter data (a useful flag for active learning) but far less than the true error:
# bootstrap committees of one model class are overconfident under extrapolation, so calibrate (Chapter 30).
```

---

## 36.8 Worked problems

**Problem 1.** Show that forces computed as $-\nabla E$ from a sum of atomic energies satisfy Newton's third law in total: $\sum_i\mathbf{F}_i=0$.
*Solution.* $E$ depends only on relative positions $\mathbf{R}_j-\mathbf{R}_i$, so it is invariant under a uniform translation $\mathbf{R}_i\to\mathbf{R}_i+\mathbf{a}$: $0=\frac{d}{d\mathbf{a}}E=\sum_i\nabla_{\mathbf{R}_i}E=-\sum_i\mathbf{F}_i$. Total momentum is conserved in MD.

**Problem 2.** Why should test configurations come from separate MD runs rather than random frames of the training trajectory?
*Solution.* Consecutive frames are strongly correlated (the velocity autocorrelation time spans many steps); random frame splits put near-copies in train and test, underestimating error on genuinely new configurations. Use separate trajectories, different temperatures, or time-blocked splits.

**Problem 3.** A universal MLIP predicts phonon frequencies systematically 10% too low. What is a likely cause and a fix?
*Solution.* Training data dominated by near-equilibrium and relaxed structures with few large-force configurations, plus smoothing from regularisation, soften the PES curvature. Fine-tune on system-specific displaced supercells (finite-displacement or AIMD data) with force-weighted loss, then recompute phonons; check against DFPT.

---

## 36.9 Quiz

**Q1 (single).** The Behler–Parrinello locality ansatz writes the energy as

- (A) a product of atomic energies (B) a sum of atomic energies depending on neighbourhoods within a cutoff (C) a function of the total volume only (D) a sum over all pairs with no cutoff

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Justified by nearsightedness; long-range terms need special treatment.
</details>

**Q2 (single).** Predicting forces as $-\nabla E_\theta$ rather than directly

- (A) breaks rotational equivariance (B) guarantees conservative forces and energy conservation in MD (C) is always cheaper (D) prevents training on forces

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The lab's MD shows total energy conserved to ~$10^{-3}$ over 5000 steps.
</details>

**Q3 (single).** The SOAP power spectrum $p_{nn'l}=\sum_mc_{nlm}c^*_{n'lm}$ is rotation invariant because

- (A) spherical harmonics are real (B) Wigner D-matrices are unitary (C) the cutoff is smooth (D) $l$ is even

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $D^\top D^*=I$ cancels the rotation.
</details>

**Q4 (single).** ACE avoids exponential cost in body order by

- (A) truncating at 2-body terms (B) forming products of neighbour-summed atomic basis functions (the density trick) (C) random sampling of tuples (D) using only distances

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Products of sums replace sums over tuples.
</details>

**Q5 (single).** Thermodynamic stability of a predicted crystal is best assessed by

- (A) its formation energy alone (B) its energy above the convex hull of competing phases (C) its density (D) its band gap

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A negative formation energy can still lie above the hull, i.e. be unstable to decomposition.
</details>

**Q6 (multiple).** Good MLIP validation includes

- (A) phonon dispersions and elastic constants (B) long MD stability and radial distribution functions (C) only the training-set RMSE (D) configurations from separate simulations or conditions

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**
</details>

**Q7 (multiple).** Known limitations of standard (foundation) MLIPs

- (A) inherited errors of the reference functional (B) missing long-range electrostatics/dispersion without explicit terms (C) no treatment of magnetic degrees of freedom by default (D) inability to compute forces

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
</details>

**Q8 (multiple).** ML Hamiltonian models (e.g. DeepH)

- (A) predict Hamiltonian matrix blocks in a localised basis (B) must transform blocks equivariantly as $D^{l_1}HD^{l_2\dagger}$ (C) give band structures by diagonalisation (D) replace the need for any reference DFT data

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** They are trained on DFT Hamiltonians of smaller systems.
</details>

---

## 36.10 Projects

!!! example "Project 36.1 — An active-learned potential for a magnetic or topological material"
    Choose a material relevant to your research (e.g. a 2D magnet like CrI$_3$, a topological insulator like Bi$_2$Se$_3$, or a perovskite). Generate initial DFT data, train an equivariant MLIP (MACE/NequIP) and run committee-based active learning. Validate phonons, thermal expansion and one finite-temperature property (e.g. lattice thermal conductivity or a structural phase transition) against DFT and experiment. For magnets, compare a spin-agnostic potential with a spin-lattice model and quantify the error from ignoring spin.

!!! example "Project 36.2 — ML Hamiltonian for moiré band structures"
    Train an equivariant Hamiltonian model on DFT Hamiltonians of small twisted bilayer (or strained) supercells of a 2D material. Predict the Hamiltonian of a large-angle-sweep series of moiré supercells, compute flat-band widths, Berry curvature and Chern numbers, and compare with continuum models. Report where the model fails (relaxation effects, interlayer distances).

---

## 36.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Accurate, transferable universal potentials** | Better data (beyond PBE: r2SCAN, hybrid, CCSD(T)-corrected), fine-tuning protocols, multi-fidelity training | Nature, Nature Comms, npj Comput Mater, PRX |
| **Magnetism, charge transfer and excited states in MLIPs** | Spin-equivariant descriptors, learned charges with long-range terms, multi-state models | PRL, PRB, J. Chem. Phys. |
| **ML electronic structure at scale** | Equivariant Hamiltonians, learned XC functionals with exact constraints, moiré and defect physics | PRL, Nature Comp. Sci., Science |
| **Generative discovery that survives experiment** | Synthesisability models, closed-loop autonomous labs, rigorous novelty and stability benchmarks | Nature, Nature Materials, JACS |
| **Long-range and nonlocal effects** | Ewald message passing, reciprocal-space layers, latent long-range interactions | NeurIPS, PRL, JCTC |

---

## 36.12 Summary

* MLIPs learn Born–Oppenheimer surfaces as sums of local atomic energies; forces must be gradients for conservation.
* Descriptors (ACSF, SOAP, ACE) encode symmetry; ACE gives complete higher-body-order bases; equivariant message passing (NequIP, MACE) is the current standard.
* Active learning builds data; validation must use physical observables and separate simulations.
* ML for electronic structure (Hamiltonians, densities, XC) and generative discovery extend the toolbox; stability is judged against the convex hull and, ultimately, experiment.
