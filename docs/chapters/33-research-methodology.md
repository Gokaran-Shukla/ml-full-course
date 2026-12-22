# Chapter 33 — How to do and publish ML research

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Find and sharpen research problems worth solving, and judge novelty against the literature.
    2. Design experiments with strong baselines, ablations, proper splits and enough seeds, and analyse them with correct statistics (confidence intervals, paired tests, multiple-comparison corrections).
    3. Avoid the common ways ML results are invalid: leakage, test-set reuse, unfair tuning, cherry-picking.
    4. Write a paper that reviewers can evaluate quickly: claims, evidence, figures, related work, limitations.
    5. Choose venues across ML, physical sciences, biology and security, and handle reviews, rebuttals and revisions.

**Prerequisites:** all core chapters; this chapter is the bridge from learning to publishing. Every later chapter ends with a research-frontier table: use this chapter's method on those problems.

---

## 33.1 Choosing a problem

A good research problem is **important** (someone cares about the answer), **tractable** (you can make progress with your resources in months), and **you have an edge** (data, domain knowledge, compute, a method others lack). For a physicist entering ML, the edge is often domain knowledge: symmetries, conservation laws, known asymptotics, access to simulations or experiments, and judgement about what matters scientifically.

**Sources of problems.**
1. **Failure modes** of current methods on real data (extrapolation, long-range interactions, data scarcity, uncertainty).
2. **Missing capabilities** a field needs (e.g. MLIPs for magnetism or charged defects; inverse design with synthesisability).
3. **Theory–practice gaps**: something works and nobody knows why, or theory predicts something untested.
4. **Transfer of ideas** across fields (diffusion models → crystal generation; renormalisation → architectures).
5. The "future work" and "limitations" paragraphs of strong recent papers, and the research-frontier tables in this course.

**Sharpen to a question with a measurable answer.** "Better MLIPs" is not a question; "Can an equivariant potential trained on ≤ 500 DFT configurations predict the phonon dispersion of a new perovskite within 0.3 THz?" is. Write the abstract you hope to publish **before** starting; it forces you to name the claim and the evidence needed.

**Novelty check.** Search arXiv, Google Scholar, Semantic Scholar and domain journals with several phrasings; read the 10–20 closest papers carefully (abstract, figures, method, experiments, limitations). Your contribution must be stateable in one sentence that the closest prior work does not already satisfy.

**Reading efficiently (three passes).** Pass 1: title, abstract, figures, conclusion (5 min) — decide relevance. Pass 2: method and main results, noting claims and their evidence (1 h). Pass 3: re-derive key equations and reproduce one result (days) — for papers you will build on.

---

## 33.2 Designing experiments

**Claims drive experiments.** For each claim in the paper, list the experiment that would falsify it. Every figure should support a claim.

**Baselines.** Compare against (i) the strongest published method, run by you with equal tuning budget, (ii) simple baselines (linear models, kNN, gradient boosting, physics-based models, "predict the mean"), and (iii) ablations of your own method. Weak or untuned baselines are the most common reason for rejection at top venues and for irreproducible claims.

**Ablations.** Remove one component at a time; show each matters. If a component does not help, remove it from the method.

**Splits that match the claim.**
* Random splits test interpolation. For generalisation claims use **scaffold** splits (chemistry), **composition/structure-family** splits (materials), **sequence-identity** splits (proteins), **time** splits (forecasting), **subject/hospital** splits (medicine).
* Check for **near-duplicates** across splits (same molecule with different conformers; same crystal at different relaxation).
* Hold out a final test set and touch it once.

**Hyperparameter tuning.** Use a validation set or nested cross-validation; give baselines the same budget; report the search space and budget.

**Seeds and variance.** Run at least 3–5 seeds (more for small datasets or RL), report mean ± standard error or a confidence interval, and use paired comparisons when methods share data splits.

**Compute budgets.** Report hardware and time; compare methods at equal compute when efficiency is part of the claim.

---

## 33.3 Statistics of results

**Confidence intervals.** For $k$ seeds with scores $x_j$: mean $\bar x$, standard error $s/\sqrt k$, and a 95% interval $\bar x\pm t_{k-1,0.975}\,s/\sqrt k$ ($t_{4,0.975}=2.78$ — with 5 seeds the interval is wide).

**Paired tests.** When methods A and B are evaluated on the same splits/test examples, analyse differences $d_j=a_j-b_j$: paired $t$-test on $\bar d/(s_d/\sqrt k)$, or a **paired bootstrap** (resample test examples with replacement, recompute the metric difference, take quantiles), or a **permutation test** (randomly swap A/B labels within pairs; the $p$-value is the fraction of permuted differences at least as large as observed).
*Why pairing helps.* $\mathrm{Var}(\bar a-\bar b)=\frac{1}{k}(\sigma_a^2+\sigma_b^2-2\rho\sigma_a\sigma_b)$: positive correlation between A and B (shared split difficulty) reduces variance.

**Multiple comparisons.** Comparing $m$ methods or datasets at level $\alpha$ each gives family-wise error up to $1-(1-\alpha)^m$. Use Holm–Bonferroni: sort $p$-values $p_{(1)}\le\dots\le p_{(m)}$, reject $H_{(i)}$ while $p_{(i)}\le\alpha/(m-i+1)$. *Proof that Bonferroni controls FWER:* $P(\cup_i\{p_i\le\alpha/m\})\le\sum_iP(p_i\le\alpha/m)\le m\cdot\alpha/m=\alpha$ for true nulls (union bound).

**The winner's curse / test reuse.** If you evaluate $k$ equally good variants and report the best, the expected maximum of $k$ noisy scores exceeds the true score by about $\sigma\sqrt{2\ln k}$ (for Gaussian noise, large $k$). Repeated tuning on a public test set therefore inflates results; benchmark leaderboards drift upward partly for this reason. Remedy: held-out test sets, fresh test sets, reporting the selection process.

**Effect size and practical significance.** Report the size of improvements relative to seed variance and to what matters scientifically (e.g. chemical accuracy 1 kcal/mol; 1 meV/atom).

---

## 33.4 Common invalidating mistakes

1. **Leakage**: test information in training (normalisation fitted on all data; duplicates; features derived from the target; future data in time series).
2. **Test-set tuning** and selective reporting of seeds or datasets.
3. **Unequal tuning** of baselines.
4. **Wrong split** for the claim (random splits for out-of-distribution claims).
5. **Metric mismatch**: optimising a proxy that does not reflect the scientific goal (e.g. energy MAE when the claim is about MD stability — evaluate the simulation itself).
6. **Ignoring uncertainty**: single-seed results with no error bars.
7. **Overclaiming**: "solves", "discovers" without experimental validation; causal language from correlational analysis.

Run a **reproducibility checklist** (NeurIPS/ICML checklists are good templates): data and code availability, hyperparameters, compute, seeds, statistical tests, limitations, broader impact.

---

## 33.5 Writing the paper

**Structure (ML venue).** Title (the claim, not the method name) → Abstract (problem, gap, method, main quantitative result, implication; ≤ 200 words) → Introduction (why it matters, what is missing, what you do, contributions as 3–4 bullets with evidence pointers) → Background/related work (positioning, honest about overlaps) → Method (precise, with notation table, algorithm box) → Experiments (setup, baselines, main results table, ablations, analysis) → Limitations → Conclusion. Appendix for proofs, extra experiments, hyperparameters.

**Structure (Nature-family / PRL / PRX).** The scientific finding leads; ML is the tool. Abstract states the physical/chemical/biological result. Main text is shorter, figures carry the story, methods go to a Methods section; claims require experimental or first-principles validation; data and code availability statements are mandatory.

**Writing principles.**
* One idea per paragraph, first sentence states it.
* Define every symbol once; keep notation consistent with the field.
* Figure 1 explains the whole idea at a glance; each figure caption is self-contained and states the takeaway.
* Tables: bold the best result only when the difference is significant; give ± uncertainties.
* Related work: compare, don't list. Say how each closest work differs.
* Limitations are a strength: reviewers trust papers that state them.
* Proofs: state assumptions explicitly, give a proof sketch in the main text, full proof in the appendix.

**Figures for science.** Parity plots with error statistics, learning curves on log–log axes (to show scaling), uncertainty calibration plots, physical observables compared with reference methods (phonons, radial distribution functions, phase diagrams), and failure cases.

**Before submission.** Ask a colleague outside the project to read the abstract and Figure 1 and say what the paper claims. If they cannot, rewrite.

---

## 33.6 Venues, reviews and rebuttals

| Field | Venues (examples) | Notes |
|---|---|---|
| Core ML | NeurIPS, ICML, ICLR, COLT (theory), JMLR, TMLR | Conference cycles (~8-page limit); OpenReview public reviews at ICLR/TMLR |
| ML for science (ML venues) | NeurIPS/ICML/ICLR main tracks, AI4Science and ML4PS workshops, Machine Learning: Science and Technology | Workshops are good for early results |
| Physics | PRL, PRX, PRB, PRE, Nature Physics, npj Computational Materials, Physical Review Research | Physical insight required; PRL needs broad interest |
| Chemistry & materials | JACS, Nature Chemistry, J. Chem. Phys., JCTC, Chemical Science, Nature Materials, Digital Discovery | Validation against experiment/DFT |
| Biology & medicine | Nature Methods, Nature Biotechnology, Cell Systems, Bioinformatics, NEJM AI, Lancet Digital Health | Clinical validation and data governance |
| Broad | Nature, Science, Nature Machine Intelligence, Nature Communications, PNAS, Science Advances | Significance to a wide audience |
| Security | IEEE S&P, USENIX Security, ACM CCS, NDSS, SaTML | Threat model and responsible disclosure |

**Reviews.** Reviewers ask: is the claim important, novel, correct, and supported? Expect requests for baselines, ablations, statistics and clarity.

**Rebuttals.** Be brief, polite and concrete. Start with a summary of changes; answer each point with new evidence (numbers, a new experiment) rather than argument; concede valid points and say how the paper changes. Never be defensive about a reviewer's misunderstanding — it signals that the text needs clarification.

**After rejection.** Use the reviews to improve the paper; most strong papers are rejected at least once. Resubmit to the next appropriate venue.

**Open science and ethics.** Release code and data with licences; preprint on arXiv; consider dual-use risks (Chapters 45–47) and responsible disclosure; respect data privacy and consent (Chapter 43); report negative results when informative.

---

## 33.7 A 12-month plan for a research-scientist trajectory

1. Months 1–2: master the core (Parts I–IV of this course); reproduce two recent papers in your target area end to end.
2. Months 3–4: pick one frontier problem from the tables; write the target abstract; build baselines; find the failure mode.
3. Months 5–7: develop the method; ablate; run statistics; write as you go (methods section first).
4. Month 8: workshop paper or preprint; get feedback.
5. Months 9–11: strengthen with physics/chemistry validation or theory; submit to a top venue.
6. Month 12: rebuttal/revision; release code; start the next project from what you learned.

---

## 33.8 Code lab

```python
import numpy as np
from math import log, sqrt
rng = np.random.default_rng(0)

# 1) Seeds: confidence interval with 5 seeds, and why pairing matters
k = 5
split_difficulty = rng.normal(0, 1.0, k)                     # shared across methods (same splits)
a = 80.0 + split_difficulty + rng.normal(0, 0.3, k)          # method A, true mean 80.0
b = 79.5 + split_difficulty + rng.normal(0, 0.3, k)          # method B, true mean 79.5
t4 = 2.776
for name, s in [("A", a), ("B", b)]:
    print(f"{name}: {s.mean():.2f} +/- {t4 * s.std(ddof=1) / sqrt(k):.2f} (95% CI)")
d = a - b
print(f"unpaired: the two intervals overlap;  paired difference {d.mean():.2f} +/- {t4 * d.std(ddof=1) / sqrt(k):.2f}")

# 2) Paired permutation test on per-example correctness (same test set for both models)
n = 2000
truth_hard = rng.random(n) < 0.3                            # hard examples
pa = np.where(truth_hard, 0.55, 0.92); pb = np.where(truth_hard, 0.50, 0.91)
ca, cb = rng.random(n) < pa, rng.random(n) < pb
obs = ca.mean() - cb.mean()
diff = ca.astype(float) - cb.astype(float)
perm = np.array([np.mean(diff * rng.choice([-1, 1], n)) for _ in range(5000)])
p_value = np.mean(np.abs(perm) >= abs(obs))
boot = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(5000)])
print(f"accuracy A {ca.mean():.3f}, B {cb.mean():.3f}; difference {obs:+.3f}, "
      f"95% bootstrap CI [{np.quantile(boot, 0.025):+.3f}, {np.quantile(boot, 0.975):+.3f}], permutation p = {p_value:.4f}")

# 3) Winner's curse: best of k equally good variants overstates the true score
sigma = 1.0
for kk in [1, 5, 20, 100]:
    best = rng.normal(0, sigma, size=(20000, kk)).max(1).mean()
    print(f"k={kk:3d} variants: expected inflation of the best {best:.2f} sigma   (sqrt(2 ln k) = {sqrt(2 * log(kk)) if kk > 1 else 0:.2f})")

# 4) Multiple comparisons: 20 null comparisons at alpha=0.05
trials = 20000
p = rng.random((trials, 20))                                   # p-values under the null are uniform
fwer_naive = np.mean((p < 0.05).any(1))
sorted_p = np.sort(p, axis=1); thresholds = 0.05 / (20 - np.arange(20))
rejects_any = (sorted_p[:, 0] <= thresholds[0])
print(f"family-wise error: no correction {fwer_naive:.3f} (theory {1 - 0.95 ** 20:.3f}), Holm {rejects_any.mean():.3f}")

# 5) Leakage: normalising with test statistics and selecting features on all data inflates scores
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
X = rng.normal(size=(100, 5000)); y = rng.integers(0, 2, 100)         # pure noise: true accuracy 0.5
corr = np.abs((X - X.mean(0)).T @ (y - y.mean())); top = np.argsort(corr)[-20:]
leaky = cross_val_score(LogisticRegression(max_iter=1000), X[:, top], y, cv=5).mean()
accs = []
for tr, te in [(np.r_[0:80], np.r_[80:100])]:
    c = np.abs((X[tr] - X[tr].mean(0)).T @ (y[tr] - y[tr].mean())); tsel = np.argsort(c)[-20:]
    accs.append(LogisticRegression(max_iter=1000).fit(X[tr][:, tsel], y[tr]).score(X[te][:, tsel], y[te]))
print(f"noise data: CV accuracy with feature selection on ALL data {leaky:.2f} (leak!), selection inside training fold {accs[0]:.2f}")
```

---

## 33.9 Worked problems

**Problem 1.** Your method beats the baseline by 0.4% accuracy averaged over 3 seeds; seed standard deviations are 0.5%. Is the claim supported?
*Solution.* Unpaired standard error of the difference ≈ $\sqrt{0.5^2/3+0.5^2/3}=0.41\%$; the 95% interval $0.4\pm2.78\times0.41$ comfortably includes 0. Not supported. Use paired evaluation on the same splits, more seeds, or a larger test set; or claim parity with other benefits (speed, uncertainty).

**Problem 2.** Write a one-sentence contribution for a paper on equivariant potentials with uncertainty-driven active learning for magnetic materials.
*Solution (example).* "We show that a spin-aware equivariant potential trained by uncertainty-driven active learning on 800 DFT calculations reproduces magnon dispersions and Néel temperatures of four transition-metal oxides within 10% of experiment, where non-magnetic potentials fail qualitatively." It names the capability, the data efficiency, the scientific observable and the gap.

**Problem 3.** A reviewer says your baseline numbers are lower than in the original paper. How do you respond?
*Solution.* Check whether splits, preprocessing or training budgets differ; rerun the baseline with the original authors' code and hyperparameters; report both numbers and explain any difference; if the gap closes your advantage, revise the claim. Thank the reviewer — the paper is better for it.

---

## 33.10 Quiz

**Q1 (single).** The most common reason top ML venues reject empirical papers is

- (A) too many equations (B) weak or untuned baselines and insufficient evidence for claims (C) using PyTorch (D) the paper is too short

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Claims must be supported against strong, fairly tuned baselines with proper statistics.
</details>

**Q2 (single).** Pairing two methods on the same splits reduces the variance of their difference because

- (A) it increases the sample size (B) shared split difficulty creates positive correlation, which subtracts $2\rho\sigma_a\sigma_b$ (C) it removes all noise (D) it makes the test non-parametric

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\mathrm{Var}(a-b)=\sigma_a^2+\sigma_b^2-2\rho\sigma_a\sigma_b$.
</details>

**Q3 (single).** For out-of-distribution claims in molecular property prediction, the right split is

- (A) random (B) scaffold-based (C) by file name (D) the training set itself

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Random splits put near-identical molecules in train and test, measuring interpolation.
</details>

**Q4 (single).** With 20 independent tests at $\alpha=0.05$ under the null, the chance of at least one false positive is about

- (A) 5% (B) 20% (C) 64% (D) 100%

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $1-0.95^{20}\approx0.64$, matching the lab.
</details>

**Q5 (single).** The best of $k$ equally good noisy variants overstates the true score by roughly

- (A) $\sigma/k$ (B) $\sigma\sqrt{2\ln k}$ (C) $k\sigma$ (D) 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Extreme-value asymptotics of Gaussian maxima (the lab shows the finite-$k$ values approach it from below).
</details>

**Q6 (multiple).** Forms of leakage include

- (A) fitting normalisation statistics on train+test (B) feature selection on all data before cross-validation (C) near-duplicate structures in train and test (D) using a fixed random seed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** The lab shows feature selection on all data producing high "accuracy" on pure noise.
</details>

**Q7 (multiple).** A strong rebuttal

- (A) adds concrete new evidence (B) concedes valid points and states the revision (C) argues the reviewer is unqualified (D) is concise and organised by reviewer point

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**
</details>

**Q8 (multiple).** For a physics journal like PRX or Nature Physics, an ML paper typically needs

- (A) a physical insight or result, not only a benchmark improvement (B) validation against experiment or first-principles methods (C) data and code availability statements (D) at least 50 pages of appendices

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
</details>

---

## 33.11 Projects

!!! example "Project 33.1 — Reproduce, then extend"
    Pick a recent paper from one of this course's frontier tables. Reproduce its main table with its code; then rerun with five seeds, a stronger tuned baseline and a harder split. Write a 4-page report: what reproduced, what did not, and one concrete extension that addresses a limitation you found. Aim it at a workshop or a reproducibility track (e.g. ML Reproducibility Challenge).

!!! example "Project 33.2 — From question to submission"
    Choose a frontier problem in your domain. Within this project produce: a one-sentence contribution, the target abstract, a list of claims with falsifying experiments, a baseline suite, a statistical analysis plan, Figure 1 and a full draft following §33.5. Have a peer review it with the NeurIPS review form and write a rebuttal to that review.

---

## 33.12 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Benchmarks that predict deployment** | Construct validity studies, temporally structured and distribution-shifted benchmarks, decision-theoretic metrics tied to downstream outcomes | NeurIPS Datasets & Benchmarks, TMLR |
| **Reproducibility at frontier scale** | Cost-aware replication protocols, statistical reporting standards for single-run large models, artefact and compute disclosure norms | MLSys, TMLR, reproducibility tracks |
| **Reviewing that scales** | Studies of review reliability and bias, assisted review with provenance, experiments on incentive design in peer review | NeurIPS (meta-science track), PNAS |
| **Detecting invalid results at review time** | Automated leakage and overclaiming detection, re-analysis tooling, registered reports for ML | TMLR, ICLR Blogposts, policy venues |

---

## 33.13 Summary

* Choose important, tractable problems where you have an edge; write the target abstract first.
* Strong tuned baselines, ablations, claim-matched splits and several seeds are non-negotiable.
* Use paired tests, bootstrap intervals and multiple-comparison corrections; beware the winner's curse and leakage.
* Write claims first, evidence second; choose venues by audience; treat reviews as free expert feedback.
