# Chapter 40 — Generative chemistry and reaction prediction

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. State what a molecular generator must deliver: validity, novelty, diversity, synthesisability and *distribution* fidelity, and measure each.
    2. Build autoregressive string generators and make them valid by construction with grammar-constrained decoding.
    3. Derive the molecular VAE objective and the DDPM forward/reverse equations, and explain equivariant 3D diffusion for molecule generation.
    4. Run goal-directed generation (genetic algorithms, RL, Bayesian optimisation) and recognise reward hacking when the optimiser leaves the data manifold.
    5. Set up retrosynthesis and reaction-outcome prediction, and design a closed-loop design–make–test campaign with honest evaluation.

**Prerequisites:** Chapters 18, 20, 23, 24, 25, 39.

---

## 40.1 What a generative model of molecules must deliver

Four properties, each measurable:

* **Validity** — the output parses as a molecule with legal valences. String models can emit nonsense; grammar or graph models cannot.
* **Uniqueness and novelty** — fraction of distinct samples, and fraction not in the training set. A model that memorises scores 100 % validity and 0 % novelty.
* **Distribution fidelity** — generated molecules should look like the target chemical space. Measured by Fréchet ChemNet Distance (FCD, the Fréchet distance between activations of a fixed network, Chapter 23), and by matching descriptor distributions.
* **Synthesisability and realism** — a molecule nobody can make is worthless. Proxies: SA score, retrosynthetic route found by a planner, substructure filters (PAINS, reactive groups), stability.

Two regimes differ fundamentally:

1. **Distribution learning** — sample from $p(\text{molecule})$ resembling a library (benchmarks: MOSES, GuacaMol distribution tasks).
2. **Goal-directed generation** — maximise an objective (predicted affinity, QED, multi-property) subject to constraints. Here **genetic algorithms over graphs (GraphGA) and simple MCMC remain brutally strong baselines**; many deep generators fail to beat them on GuacaMol. Always include GraphGA.

---

## 40.2 Autoregressive string models

Factorise the likelihood over characters (or tokens) $s_{1:T}$:
$$
\log p_\theta(s_{1:T})=\sum_{t=1}^{T}\log p_\theta(s_t\mid s_{<t}),
$$
and maximise it on a corpus (an RNN, or a decoder-only transformer, Chapter 26). Sampling draws $s_t\sim p_\theta(\cdot\mid s_{<t})$ until an end token.

**The validity problem.** Nothing in the likelihood forces balanced parentheses, paired ring-closure digits, or legal valences; small models emit 10–40 % invalid SMILES. Three cures:

1. **Better representation** — SELFIES, whose grammar makes every string decodable.
2. **Grammar/semantic constrained decoding** — at each step, zero out tokens that cannot be completed into a valid molecule, then renormalise:
   $$p'_\theta(s_t\mid s_{<t})=\frac{\mathbb 1[s_t\in A(s_{<t})]\,p_\theta(s_t\mid s_{<t})}{\sum_{a\in A(s_{<t})}p_\theta(a\mid s_{<t})},$$
   with $A(\cdot)$ the admissible set. Validity becomes 1 by construction. The lab implements exactly this.
3. **Graph generation** — build atoms and bonds step by step with valence checks (GraphAF, MolGPT variants, GCPN).

Note the subtlety: constrained decoding changes the sampled distribution (it is the model conditioned on validity), which is what we want, but likelihood comparisons must use the same constraint.

---

## 40.3 Variational autoencoders and latent-space optimisation

With encoder $q_\phi(z\mid x)$ and decoder $p_\theta(x\mid z)$, Jensen's inequality gives the ELBO (Chapter 23):
$$
\log p_\theta(x)=\log\int p_\theta(x\mid z)p(z)\,dz
=\log\mathbb E_{q_\phi}\!\left[\frac{p_\theta(x\mid z)p(z)}{q_\phi(z\mid x)}\right]
\ \ge\ \mathbb E_{q_\phi}[\log p_\theta(x\mid z)]-D_{\mathrm{KL}}(q_\phi\|p).
$$
For molecules $x$ is a SMILES/SELFIES string or a graph. A **jointly trained property predictor** $f_\psi(z)$ shapes the latent space so that optimisation in $z$ is meaningful (ChemVAE). Then:

1. Encode the library, fit a Gaussian process on $(z_i,y_i)$ (Chapter 10).
2. Maximise **expected improvement** over $z$: with $\mu(z),\sigma(z)$ from the GP and incumbent $y^\*$, letting $u=(\mu-y^\*)/\sigma$,
   $$\mathrm{EI}(z)=\sigma(z)\big[u\,\Phi(u)+\varphi(u)\big],$$
   which follows from $\mathbb E[\max(0,Y-y^\*)]$ for $Y\sim\mathcal N(\mu,\sigma^2)$ by integrating by parts.
3. Decode the chosen $z$ and (crucially) **check the decoded molecule**, because off-manifold $z$ decodes to junk.

**Failure modes.** Posterior collapse (KL $\to 0$, decoder ignores $z$) — cured by KL annealing, free bits, or weaker decoders; low reconstruction accuracy on long strings; a latent space whose "holes" decode to invalid or absurd structures.

---

## 40.4 Diffusion and flow models

**Forward process.** With $\alpha_t=1-\beta_t$ and $\bar\alpha_t=\prod_{s\le t}\alpha_s$,
$$
q(x_t\mid x_{t-1})=\mathcal N(\sqrt{\alpha_t}\,x_{t-1},\beta_t I)
\ \Longrightarrow\ q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}\,x_0,(1-\bar\alpha_t)I),
$$
by composing Gaussians: if $x_{t-1}=\sqrt{\bar\alpha_{t-1}}x_0+\sqrt{1-\bar\alpha_{t-1}}\,\epsilon'$ then
$x_t=\sqrt{\alpha_t\bar\alpha_{t-1}}x_0+\sqrt{\alpha_t(1-\bar\alpha_{t-1})}\epsilon'+\sqrt{\beta_t}\epsilon''$, and the two independent Gaussian terms add in variance: $\alpha_t(1-\bar\alpha_{t-1})+\beta_t=1-\bar\alpha_t$. ∎

**Reverse step.** Bayes' rule on Gaussians gives
$$
q(x_{t-1}\mid x_t,x_0)=\mathcal N\!\left(\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t,\ \tilde\beta_tI\right),\quad \tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t .
$$
Substituting $x_0=(x_t-\sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$ yields the sampler
$$
x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\hat\epsilon_\theta(x_t,t)\right)+\sigma_t z .
$$
The denoiser and the score are the same object: $\hat\epsilon_\theta=-\sqrt{1-\bar\alpha_t}\,\nabla_{x}\log p_t(x)$. The lab verifies the whole chain with an **analytic** score, so you see the equations work before trusting a network.

**Molecules.** Discrete diffusion over graphs (DiGress: noise node/edge categories with transition matrices) and **equivariant 3D diffusion** (EDM): the denoiser is E(3)-equivariant and the prior is placed on the zero-centre-of-mass subspace, so the generated distribution is invariant to rotation and translation (Chapter 36's symmetry argument). Flow matching gives a simpler regression objective and fewer sampling steps. Conditioning: classifier guidance (add $\lambda\nabla_x\log p(y\mid x)$ to the score) or classifier-free guidance (mix conditional and unconditional denoisers) — both skew the distribution, so always report the trade-off between property improvement and realism.

---

## 40.5 Goal-directed generation and reward hacking

**Reinforcement learning on strings.** Treat token choice as actions, reward $R$ = property of the finished molecule. REINFORCE (Chapter 25):
$$
\nabla_\theta\mathbb E[R]=\mathbb E\!\left[R\sum_t\nabla_\theta\log p_\theta(s_t\mid s_{<t})\right],
$$
usually with a baseline, and with a **KL penalty to the pretrained prior** $\;R_{\text{eff}}=R-\lambda\,\mathrm{KL}(p_\theta\|p_{\text{prior}})$ (REINVENT). Without that penalty the policy collapses onto a few reward-maximising strings.

**Genetic algorithms.** Mutate and crossover graphs with chemically sensible operators; keep an elite population. Cheap, parallel, and the baseline to beat.

**Bayesian optimisation** in latent or fingerprint space, as in §40.3; suited to expensive oracles (docking, DFT, assays).

**Reward hacking** is the central pathology: the surrogate oracle is trained on a library, the optimiser pushes outside that library, and the surrogate's errors become the optimum. Symptoms: implausible valences, giant lipophilic blobs, repeated motifs, scores far beyond anything in the data. Remedies:

* constrain to the data manifold (prior likelihood threshold, KL penalty, similarity constraint to a seed);
* multi-objective scoring with QED/SA/filters, and Pareto fronts rather than a single scalar;
* uncertainty-aware acquisition (penalise high-variance predictions, Chapter 30);
* **retrain the oracle on new data** — closed-loop design–make–test is the only real fix.

The lab reproduces the failure and the fix quantitatively.

---

## 40.6 Reactions, retrosynthesis and self-driving labs

**Forward prediction** — given reactants and conditions, predict products: template-based ranking, seq2seq on reaction SMILES (Molecular Transformer), or graph-edit prediction. Also **yield** and **selectivity** regression (small, noisy datasets: beware of leaking identical substrates across splits, and of HTE datasets whose chemistry is narrow).

**Retrosynthesis.**
* *Single step*: template classification (reaction rules extracted from databases) or template-free seq2seq generating reactants; evaluated by top-$k$ accuracy against the recorded route — a weak metric, since many valid disconnections differ from the record.
* *Multi-step*: tree search (MCTS, retro\*) over single-step proposals down to purchasable building blocks, with a value function estimating synthesisability. Evaluation: route solve rate against a building-block catalogue, and route quality judged by chemists.

**Conditions and procedures.** Predicting solvent, catalyst, temperature; extracting procedures from text; generating executable protocols.

**Closed loop.** Propose → plan synthesis → make (robotic platform or CRO) → test → retrain. Reported wins (antibiotics discovery, organic laser materials, photocatalysts) all share: a cheap oracle for triage, an expensive oracle for truth, and prospective validation. A generative paper without at least computational prospective validation (e.g. docking + MD, or DFT confirmation) is hard to place in a top venue today.

---

## 40.7 Code lab

```python
import numpy as np
from sklearn.linear_model import Ridge
rng = np.random.default_rng(0)
ATOMS, EXTRA = "CNO", "()1"
ALPH = ATOMS + EXTRA

# ---------- a toy molecular language (grammar: branches must be non-empty, ring digit paired) ----------
def is_valid(s):
    if not s or s[0] not in ATOMS: return False
    depth = 0
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
            if i + 1 >= len(s) or s[i + 1] not in ATOMS: return False
        elif ch == ")":
            depth -= 1
            if depth < 0 or s[i - 1] not in ATOMS: return False
        elif ch == "1":
            if s[i - 1] not in ATOMS: return False
    return depth == 0 and s.count("1") in (0, 2)

def sample_grammar(r, maxlen=16):                      # a "library" of valid molecules
    s, depth = str(r.choice(list(ATOMS))), 0
    while len(s) < maxlen:
        u = r.random()
        if u < 0.60: s += str(r.choice(list(ATOMS), p=[0.70, 0.15, 0.15]))
        elif u < 0.72 and depth < 2 and len(s) < maxlen - 3: s += "(" + str(r.choice(list(ATOMS), p=[0.70, 0.15, 0.15])); depth += 1
        elif u < 0.84 and depth > 0 and s[-1] in ATOMS: s += ")"; depth -= 1
        elif u < 0.92 and s.count("1") < 2 and s[-1] in ATOMS: s += "1"
        else: break
    while depth > 0:
        if s[-1] not in ATOMS: s += "C"
        s += ")"; depth -= 1
    if s.count("1") == 1: s += str(r.choice(list(ATOMS), p=[0.70, 0.15, 0.15])) + "1"
    return s

data = [sample_grammar(rng) for _ in range(4000)]
print("library valid:", np.mean([is_valid(s) for s in data]))

# ---------- autoregressive model: order-3 character model with add-alpha smoothing ----------
K, END = 3, "$"
counts = {}
for s in data:
    seq = "^" * K + s + END
    for i in range(K, len(seq)):
        ctx = seq[i - K:i]; counts.setdefault(ctx, np.full(len(ALPH) + 1, 0.1))[(ALPH + END).index(seq[i])] += 1
def next_probs(prefix):
    ctx = ("^" * K + prefix)[-K:]
    c = counts.get(ctx, np.full(len(ALPH) + 1, 1.0)); return c / c.sum()

def finish(s):                                          # close branches and an open ring (only used when constrained)
    while s.count("(") > s.count(")"):
        if s[-1] not in ATOMS: s += "C"
        s += ")"
    return s + "C1" if s.count("1") == 1 else s
def sample(r, constrained, maxlen=20):
    s = ""
    while len(s) < maxlen:
        p = next_probs(s).copy()
        if constrained:                                 # zero out tokens that cannot lead to a valid molecule
            p = p * np.array([admissible(s, ch) for ch in ALPH + END], float)
            if p.sum() == 0: return finish(s)
            p = p / p.sum()
        ch = (ALPH + END)[r.choice(len(p), p=p / p.sum())]
        if ch == END: return s
        s += ch
    return finish(s) if constrained else s
def admissible(s, ch):
    depth = s.count("(") - s.count(")"); rings = s.count("1"); last = s[-1] if s else ""
    if ch == END: return s != "" and depth == 0 and rings in (0, 2)
    if s == "": return ch in ATOMS
    if last == "(": return ch in ATOMS                  # branch must start with an atom
    if ch == ")": return depth > 0 and last in ATOMS
    if ch == "1": return rings < 2 and last in ATOMS
    if ch == "(": return len(s) < 17
    return True                                         # an atom is always allowed

free = [sample(rng, False) for _ in range(2000)]
cons = [sample(rng, True) for _ in range(2000)]
train = set(data)
for name, out in [("unconstrained", free), ("constrained  ", cons)]:
    ok = [s for s in out if is_valid(s)]
    print(f"{name}: validity {len(ok)/len(out):.3f}  uniqueness {len(set(ok))/max(len(ok),1):.3f}  "
          f"novelty {np.mean([s not in train for s in ok]) if ok else 0:.3f}")

# ---------- goal-directed optimisation and reward hacking ----------
def hetero_fraction(s):
    n = sum(s.count(a) for a in ATOMS); return (s.count("N") + s.count("O")) / max(n, 1)
def true_property(s):                                   # "assay": heteroatoms help, but a heteroatom-rich skeleton is unstable
    return 1.0 * s.count("N") + 0.7 * s.count("O") - 0.15 * len(s) - 30.0 * max(0.0, hetero_fraction(s) - 0.50)
def feat(s):                                            # 1-gram and 2-gram counts
    v = np.zeros(len(ALPH) + len(ALPH) ** 2)
    for i, a in enumerate(ALPH): v[i] = s.count(a)
    for i in range(len(s) - 1):
        a, b = s[i], s[i + 1]
        if a in ALPH and b in ALPH: v[len(ALPH) + ALPH.index(a) * len(ALPH) + ALPH.index(b)] += 1
    return v
Xd = np.array([feat(s) for s in data]); yd = np.array([true_property(s) for s in data])
print(f"library: heteroatom fraction {np.mean([hetero_fraction(s) for s in data]):.2f} "
      f"(above 0.50 in {np.mean([hetero_fraction(s) > 0.50 for s in data]):.3f} of molecules), best true property {yd.max():.2f}")

def mutate(r, s):                                       # chemically blind, but validity-preserving
    for _ in range(20):
        op = r.random(); i = r.integers(len(s))
        t = (s[:i] + str(r.choice(list(ALPH))) + s[i + 1:]) if op < 0.4 else \
            (s[:i] + str(r.choice(list(ALPH))) + s[i:]) if op < 0.8 else (s[:i] + s[i + 1:])
        if is_valid(t) and 2 <= len(t) <= 20: return t
    return s
def hill_climb(r, model, seed, steps=1500):
    best = seed; sb = model.predict(feat(best)[None])[0]
    for _ in range(steps):
        t = mutate(r, best); st = model.predict(feat(t)[None])[0]
        if st > sb: best, sb = t, st
    return best, sb

r = np.random.default_rng(1)
X, y, pool, best_so_far = list(Xd), list(yd), list(data), yd.max()
for rnd in range(1, 7):                                 # design -> make -> test -> retrain
    model = Ridge(alpha=1.0).fit(np.array(X), np.array(y))
    cands = sorted((hill_climb(r, model, pool[r.integers(len(pool))]) for _ in range(12)), key=lambda c: -c[1])
    mol, pred = cands[0][0], cands[0][1]
    best_so_far = max(best_so_far, max(true_property(m) for m, _ in cands))
    print(f"round {rnd}: proposal {mol!r:24s} predicted {pred:6.2f}  measured {true_property(mol):6.2f}"
          f"  gap {pred - true_property(mol):5.2f}  best measured so far {best_so_far:5.2f}")
    for m, _ in cands:
        X.append(feat(m)); y.append(true_property(m)); pool.append(m)

# ---------- diffusion with the exact score: do the DDPM equations really invert the noise? ----------
w = np.array([0.5, 0.3, 0.2]); mus = np.array([[-2.0, 0.0], [2.0, 1.0], [0.0, -2.5]]); s0 = 0.25
comp = rng.choice(3, 4000, p=w); X0 = mus[comp] + s0 * rng.normal(size=(4000, 2))
T = 200; beta = np.linspace(1e-3, 0.08, T); alpha = 1 - beta; abar = np.cumprod(alpha)
def eps_exact(x, t):                                    # score of the exactly known noised mixture
    m = np.sqrt(abar[t]) * mus; v = abar[t] * s0 ** 2 + (1 - abar[t])
    d = x[:, None, :] - m[None]; logp = -0.5 * np.sum(d ** 2, -1) / v + np.log(w)
    r = np.exp(logp - logp.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    score = -np.einsum("nk,nkd->nd", r, d) / v
    return -np.sqrt(1 - abar[t]) * score
x = rng.normal(size=(4000, 2))
for t in range(T - 1, -1, -1):
    x = (x - beta[t] / np.sqrt(1 - abar[t]) * eps_exact(x, t)) / np.sqrt(alpha[t])
    if t > 0: x += np.sqrt((1 - abar[t - 1]) / (1 - abar[t]) * beta[t]) * rng.normal(size=x.shape)
assign = np.argmin(np.linalg.norm(x[:, None] - mus[None], axis=-1), 1)
print("diffusion: cluster fractions", np.round(np.bincount(assign, minlength=3) / len(x), 3), "target", w)
print(f"diffusion: mean distance to nearest centre {np.mean(np.min(np.linalg.norm(x[:,None]-mus[None],axis=-1),1)):.3f}"
      f"   (data {np.mean(np.min(np.linalg.norm(X0[:,None]-mus[None],axis=-1),1)):.3f})")
```

**What you should see.** The library is valid by construction. The unconstrained character model emits a large fraction of invalid strings (unbalanced branches, a lone ring digit); masking inadmissible tokens makes validity exactly 1.000 while keeping novelty high — the cheapest win in molecular generation.

The optimisation loop is the lesson worth sitting with. In round 1 the surrogate predicts about 15.5 for its proposal while the assay measures about 6.7: a gap of roughly 8.8 units, larger than the entire property range of the library. The optimiser has not found a great molecule, it has found the direction in which the linear surrogate extrapolates, and the instability penalty is invisible to a model fitted on molecules that never incur it. Nothing in the search is wrong; the oracle is wrong off the data manifold, and bootstrap or ensemble variance barely registers it, because the error is bias rather than variance. What fixes it is making and testing: as each round's batch is measured and folded back into the training set, the gap falls to about 3 units (not monotonically: one round proposes an oxygen-rich skeleton and the gap jumps again before settling) and the best measured property reaches 7.0 — the true optimum of this objective, well above the library's best of 4.4. Report that gap per round; a goal-directed generation paper without it is reporting its oracle's optimism, not chemistry.

Finally, the DDPM sampler with the exact score reproduces the mixture weights and cluster tightness — evidence that the derivation in §40.4 is implemented correctly, so any failure in a real model is the network, not the mathematics.

---

## 40.8 Worked problems

**Problem 1.** Derive $\mathrm{EI}(z)$ for $Y\sim\mathcal N(\mu,\sigma^2)$ and incumbent $y^\*$.
*Solution.* $\mathbb E[\max(0,Y-y^\*)]=\int_{y^\*}^{\infty}(y-y^\*)\varphi\!\big(\tfrac{y-\mu}{\sigma}\big)\tfrac{dy}{\sigma}$. Substitute $v=(y-\mu)/\sigma$, so $y-y^\*=\sigma(v-(-u))$ with $u=(\mu-y^\*)/\sigma$: the integral is $\sigma\int_{-u}^{\infty}(v+u)\varphi(v)dv=\sigma\big[\int_{-u}^\infty v\varphi\,dv+u(1-\Phi(-u))\big]$. Since $\int_{-u}^{\infty}v\varphi(v)dv=\varphi(-u)=\varphi(u)$ (because $\varphi'(v)=-v\varphi(v)$) and $1-\Phi(-u)=\Phi(u)$, we get $\sigma[\varphi(u)+u\Phi(u)]$. ∎

**Problem 2.** A generator reports validity 0.99, uniqueness 0.15, novelty 0.98. Diagnose it.
*Solution.* Low uniqueness means mode collapse: it emits a few distinct molecules many times (common after unconstrained RL on a reward). Novelty is high only because those few molecules are not in the training set. Fix with a KL penalty to the prior, diversity-aware rewards or experience replay with similarity penalties; report the number of distinct scaffolds, not just unique SMILES.

**Problem 3.** Why can classifier-free guidance make generated molecules less realistic?
*Solution.* Guidance samples from $\propto p(x\mid y)\,[p(y\mid x)]^{\lambda}$, i.e. it sharpens the conditional beyond what the data support. The extra factor pushes mass to regions of high predicted property, where the property model is also least reliable, so realism (FCD, filters, valence) degrades as $\lambda$ grows. Report the property-vs-realism curve.

---

## 40.9 Quiz

**Q1 (single).** Grammar-constrained decoding guarantees validity because

- (A) it retrains the model (B) it renormalises over only admissible next tokens (C) it uses beam search (D) it samples at low temperature

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Masking inadmissible tokens makes every prefix extendable to a valid string; the lab reaches validity 1.000.
</details>

**Q2 (single).** In DDPM, $q(x_t\mid x_0)$ has variance

- (A) $\beta_t$ (B) $1-\bar\alpha_t$ (C) $\bar\alpha_t$ (D) $t\beta_t$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** From composing the Gaussians: $\alpha_t(1-\bar\alpha_{t-1})+\beta_t=1-\bar\alpha_t$.
</details>

**Q3 (single).** The relation between the denoiser and the score is

- (A) $\hat\epsilon=\nabla\log p_t$ (B) $\hat\epsilon=-\sqrt{1-\bar\alpha_t}\,\nabla\log p_t$ (C) $\hat\epsilon=\bar\alpha_t\nabla\log p_t$ (D) they are unrelated

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Differentiate $\log q(x_t\mid x_0)$ and take the posterior mean of $\epsilon$.
</details>

**Q4 (single).** A strong, often-winning baseline for goal-directed molecular generation is

- (A) a genetic algorithm over graphs (B) random sampling of SMILES characters (C) a linear model (D) nearest-neighbour search only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** GraphGA beats many deep generators on GuacaMol.
</details>

**Q5 (single).** Posterior collapse in a molecular VAE means

- (A) the decoder ignores $z$ and the KL term vanishes (B) the encoder diverges (C) validity drops to zero (D) the latent space is too large

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**
</details>

**Q6 (multiple).** Signs that an optimiser is hacking its surrogate oracle

- (A) predicted scores far beyond anything seen in training data (B) repeated unusual motifs (C) large gap between surrogate and measured property (D) high prior likelihood under the pretrained generator

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** High prior likelihood indicates the molecule is *on* the data manifold, the opposite symptom.
</details>

**Q7 (multiple).** Fair evaluation of a molecular generator includes

- (A) validity, uniqueness, novelty and a distribution metric such as FCD (B) synthesisability or a retrosynthetic route (C) comparison with GraphGA/MCMC baselines under equal oracle budget (D) reporting only the single best generated molecule

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** The best single sample is a lottery ticket; report budgets and distributions.
</details>

**Q8 (multiple).** Top-$k$ accuracy for single-step retrosynthesis is a weak metric because

- (A) several disconnections can be chemically valid (B) the recorded route is only one option (C) it ignores whether building blocks are purchasable (D) it cannot be computed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
</details>

---

## 40.10 Projects

!!! example "Project 40.1 — Goal-directed generation done honestly"
    Pick a GuacaMol goal-directed task. Implement (i) GraphGA, (ii) RL fine-tuning of a pretrained SMILES/SELFIES model with a KL penalty, (iii) latent-space Bayesian optimisation. Fix an identical oracle-call budget. Report score, diversity (distinct scaffolds), SA score, filter pass rate, and the property-vs-realism frontier. Then hold out a *different* oracle (a second predictor trained on disjoint data) and re-score the winners to quantify over-optimisation.

!!! example "Project 40.2 — Equivariant 3D generation and its validation"
    Train a small equivariant diffusion model on QM9 geometries (or reimplement with a modest budget) to generate 3D molecules. Validate: bond lengths and angles against reference distributions, stability (fraction of molecules with all-valid valences), energy after relaxation with a cheap force field or MLIP, and novelty. Add property conditioning (e.g. polarisability) and measure how guidance strength trades property accuracy against geometric realism.

---

## 40.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Over-optimisation of learned oracles** | Uncertainty-penalised acquisition, trust regions on the prior, theory from RLHF over-optimisation, held-out oracle evaluation | NeurIPS, ICML, Nature Machine Intelligence |
| **Synthesisability-aware generation** | Generate routes and molecules jointly, building-block–constrained generative models, planner-in-the-loop rewards | Nature, Chem. Sci., Digital Discovery |
| **3D and conformational generation at protein-scale** | Equivariant flow matching, coarse-to-fine hierarchies, physics-based refinement | ICLR, Nature Methods |
| **Prospective, reproducible validation** | Pre-registered design–make–test campaigns, public closed-loop datasets, shared robotic platforms | Science, Nature Synthesis |

---

## 40.12 Summary

* Measure validity, uniqueness, novelty, distribution fidelity and synthesisability; distribution learning and goal-directed generation are different tasks with different metrics.
* Constrained decoding or valid-by-construction representations solve the validity problem outright.
* VAEs, diffusion and flows all reduce to tractable objectives; diffusion's forward/reverse equations are exact and testable with an analytic score.
* Goal-directed search over-optimises surrogate oracles unless constrained to the data manifold and validated prospectively; genetic algorithms remain a baseline you must beat.
* Retrosynthesis and reaction prediction close the loop from proposal to molecule in hand.
