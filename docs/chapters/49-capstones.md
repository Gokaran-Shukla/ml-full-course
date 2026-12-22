# Chapter 49 — Capstones: from course to publication

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Turn a research interest into a falsifiable claim with a pre-specified evaluation.
    2. Run a project to a publishable standard: baselines, ablations, error bars, artefacts.
    3. Report comparisons with bootstrap intervals, paired tests and multiplicity control, and know when a difference is noise.
    4. Choose a venue and write to its expectations, anticipating the objections a reviewer will raise.
    5. Execute one of twelve capstones end to end, each sized for a few months and aimed at a real venue.

**Prerequisites:** the track your capstone sits in, plus Chapters 29, 30, 31, 36.

---

## 49.1 What makes a project publishable

A paper is an argument: a claim, the evidence for it, and an honest account of what would have falsified it. Before writing any code, write the claim in one sentence, in the form

> For **[task family]**, **[method]** achieves **[measurable outcome]** compared with **[baseline]**, because **[mechanism]**.

If you cannot fill every slot, the project is not yet a project. Then write the evaluation that would convince a sceptic, and fix it *before* you look at results. Reviewers reject on a short list of things, nearly all preventable:

* **No real baseline.** A strong, tuned, simple baseline beaten fairly is worth more than a complicated method beaten unfairly. Tune the baseline with the same budget as your method, and say so.
* **No error bars.** Several seeds, with intervals, for every headline number (§49.5).
* **Leakage.** Temporal, group, duplicate, or preprocessing-on-the-whole-dataset leakage. Chapters 39, 41, 42, 48 each show a field-specific version.
* **The ablation that is missing is the one that matters.** Remove each component and report; if the gain survives removing your contribution, say so.
* **Claims beyond the evidence.** "Our method generalises" after one dataset is a hypothesis, not a result.
* **No artefact.** Code, configs, seeds, data pointers and the exact command that produced each table.

The test to apply to a draft: could a competent stranger, with your artefact, reproduce every number in your abstract, and could a sceptic name the experiment that would have shown you were wrong?

---

## 49.2 Running the project

1. **Weeks 0–1: shrink the problem.** Build the smallest experiment that can produce a signal — small model, small data, short runs. Most ideas die here, which is the point, and dying in week one costs a week.
2. **Week 1: freeze the evaluation.** Write the dataset split, the metric, the baselines and the decision rule ("the method is better if AUT improves by at least 0.03 with a non-overlapping 95 % interval") into the repository before producing results. This is pre-registration in all but name, and it is what stops the metric drifting towards whatever your method happens to win on.
3. **Weeks 2–6: scale carefully.** One variable at a time; keep a dated notebook of every run with its config hash and what you expected; log failures, which are often the result.
4. **Weeks 6–10: adversarial self-review.** Attack your own result: look for leakage, run the baseline harder, test the mechanism claim directly, and check the metric computes what you think on a case you can verify by hand.
5. **Weeks 10–12: write.** Draft the claim-evidence table first (each claim beside the figure or table that supports it, and the experiment that could have refuted it), then write around it.

**When to stop.** Stop when the claim is established at the strength you can defend, or when the evidence says the claim is false — and in the second case write that up, because a well-executed negative result in a field full of unreplicated positives is valuable and publishable (workshops and dedicated tracks exist precisely for this).

---

## 49.3 Writing, and where to send it

Structure the paper so the claim is readable from the abstract, the figures tell the story alone, and §Limitations is written by you rather than by reviewer 2. Anticipate in writing the three objections a specialist will raise; answering them in the paper converts a rejection into a revision.

| Track | Typical venues |
|---|---|
| Core ML methods | NeurIPS, ICML, ICLR; TMLR for thorough work without a novelty contest; JMLR for mature, complete contributions |
| ML for physics and materials | Physical Review X / PRL / PRB, npj Computational Materials, Nature Machine Intelligence, Machine Learning: Science and Technology, the NeurIPS ML4PS workshop |
| Chemistry and drug design | Journal of Chemical Information and Modeling, Chemical Science, Nature Machine Intelligence, Nature Chemistry |
| Genomics and proteins | Bioinformatics, Genome Biology, Nature Methods, PLOS Computational Biology, RECOMB, ISMB |
| Clinical ML | The Lancet Digital Health, npj Digital Medicine, JAMIA, MLHC, Nature Medicine; report to TRIPOD+AI |
| Information retrieval and recommendation | SIGIR, WSDM, RecSys, KDD, CIKM |
| Mathematics with ML | Experimental Mathematics, CPP/ITP for formalisation, Nature for landmark results |
| Security | IEEE S&P, USENIX Security, CCS, NDSS; artefact evaluation is expected |

Practical notes: preprint on arXiv when the field's norms allow; declare compute, data provenance and licences; name every author's contribution; for anything touching people, state the ethics review and the consent basis; and plan around review timelines — conference cycles run roughly nine months from submission to publication, journals longer with revisions.

---

## 49.4 Reproducibility

A reproducible artefact is a repository with: pinned dependencies (lockfile and container), a single entry point per table or figure, seeds and config files under version control, a data card stating provenance, licence and preprocessing, a model card stating intended use and known failure modes, and a `Makefile`-style map from `results/table2.csv` back to the command that made it. Budget a week for this; it is the difference between a paper people build on and a paper people cite once.

---

## 49.5 Code lab: an evaluation harness you can publish with

```python
import numpy as np
rng = np.random.default_rng(0)

# Two methods evaluated on the same test set, with 5 seeds each (paired by seed and example).
n_test, n_seed = 800, 5
truth = rng.normal(size=n_test)
def run(bias, seed_noise, seed):
    g = np.random.default_rng(seed)
    pred = truth + bias*g.normal(size=n_test) + seed_noise*g.normal()   # per-seed offset: a real effect
    return np.abs(pred - truth)                                        # per-example absolute error
A = np.array([run(0.60, 0.35, 10 + s) for s in range(n_seed)])         # method A: per-example errors
B = np.array([run(0.58, 0.35, 20 + s) for s in range(n_seed)])         # method B is truly slightly better

def ci_bootstrap(x, reps=10000, alpha=0.05):
    """Percentile bootstrap CI for the mean of a 1-D sample."""
    idx = rng.integers(0, len(x), (reps, len(x)))
    bs = x[idx].mean(1)
    return x.mean(), np.quantile(bs, alpha/2), np.quantile(bs, 1 - alpha/2)

def paired_permutation(a, b, reps=10000):
    """Two-sided p-value for a difference in paired means, by sign flipping."""
    dif = a - b; obs = dif.mean()
    signs = rng.choice([-1.0, 1.0], (reps, len(dif)))
    null = (signs*dif).mean(1)
    return obs, (np.sum(np.abs(null) >= abs(obs)) + 1)/(reps + 1)

def holm(pvals):
    """Holm-Bonferroni adjusted p-values: controls the family-wise error rate."""
    p = np.asarray(pvals); o = np.argsort(p); m = len(p)
    adj = np.minimum.accumulate(((m - np.arange(m))*p[o])[::-1])[::-1]
    out = np.empty(m); out[o] = np.clip(adj, 0, 1); return out

def mde(sd, n, alpha=0.05, power=0.8):
    """Minimum detectable effect for a paired test: the smallest true difference you could find."""
    from scipy.stats import norm
    return (norm.ppf(1 - alpha/2) + norm.ppf(power))*sd/np.sqrt(n)

print("per-seed mean absolute error")
for name, R in [("A", A), ("B", B)]:
    per_seed = R.mean(1)
    print(f"  {name}: seeds {np.round(per_seed, 4).tolist()}  mean {per_seed.mean():.4f}  sd {per_seed.std(ddof=1):.4f}")

print("\n1. one seed each, the way results are often reported")
d1 = A[0].mean() - B[0].mean()
_, p1 = paired_permutation(A[0], B[0])
print(f"   A - B = {d1:+.4f} on seed 0, paired permutation p = {p1:.3f}  <- significant over examples")

print("\n2. across seeds, which is the population we actually care about")
per_seed_diff = A.mean(1) - B.mean(1)
m, lo, hi = ci_bootstrap(per_seed_diff)
print(f"   A - B = {m:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}] over {n_seed} seeds")
print(f"   minimum detectable effect with {n_seed} seeds: {mde(per_seed_diff.std(ddof=1), n_seed):.4f}")
need = (1.96 + 0.84)**2*per_seed_diff.var(ddof=1)/max(m**2, 1e-12)
print(f"   seeds needed to detect an effect this small: {int(np.ceil(need)) if need < 1e6 else 'more than a million'}")

print("\n3. pooling examples and seeds, with the example pairing kept")
mm, lo2, hi2 = ci_bootstrap(A.mean(0) - B.mean(0))
_, p2 = paired_permutation(A.mean(0), B.mean(0))
print(f"   A - B = {mm:+.4f}, 95% CI [{lo2:+.4f}, {hi2:+.4f}], p = {p2:.4f}")

def two_sample_permutation(a, b, reps=20000):
    """Two-sided p-value for a difference in means of two independent groups."""
    obs = a.mean() - b.mean(); pool = np.concatenate([a, b]); na = len(a)
    null = np.empty(reps)
    for r in range(reps):
        q = rng.permutation(pool); null[r] = q[:na].mean() - q[na:].mean()
    return obs, (np.sum(np.abs(null) >= abs(obs)) + 1)/(reps + 1)

print("\n4. five 'variants' that are identical to A in expectation, differing only by seed")
V = [np.array([run(0.60, 0.35, 300 + 10*k + s) for s in range(10)]) for k in range(5)]
wrong = [paired_permutation(v.mean(0), A.mean(0))[1] for v in V]          # pooled over examples
right = [two_sample_permutation(v.mean(1), A.mean(1))[1] for v in V]      # over seeds
print(f"   example-level p-values   {np.round(wrong, 4).tolist()}")
print(f"   seed-level p-values      {np.round(right, 4).tolist()}")
print(f"   seed-level, Holm         {np.round(holm(right), 4).tolist()}")
print(f"   'significant' at 0.05: example-level {int(np.sum(np.array(wrong) < 0.05))}/5, "
      f"seed-level {int(np.sum(np.array(right) < 0.05))}/5, Holm {int(np.sum(holm(right) < 0.05))}/5")
```

**What you should see.**

*A single seed can be significant and wrong at the same time.* Method B is genuinely the better one by construction. On seed 0, A beats B by 0.0544 — the wrong direction — and a paired permutation test over 800 examples returns $p=0.027$, which most papers would print as a win. With 800 paired examples almost any systematic gap clears a threshold, but the question that test answers is "would this gap recur on new examples drawn for *these two particular training runs*", which is not the question anyone asked. Look at the per-seed table above it: A's runs range from 0.470 to 0.819. The run-to-run spread is twenty times the effect being claimed.

*Across seeds, the honest answer here is "we cannot tell".* The mean difference is $+0.0015$ with a 95 % interval from $-0.067$ to $+0.087$ — the right sign, and no evidence whatsoever. The minimum detectable effect at five seeds is 0.122, far larger than the true effect, and the printed estimate of seeds required is about 35 000. That number is not a suggestion to run 35 000 seeds; it is the experiment telling you that with this much run-to-run variance, this comparison cannot be made at all. The right response is to reduce the variance — pair the seeds across methods so the shared nuisance cancels, fix the data order and initialisation, average more — or to stop claiming a difference this small.

*Pooling helps the interval and not the inference.* Block 3 averages each method over its seeds before comparing per example, which narrows the interval to $[-0.017,+0.020]$ and gives $p=0.879$: consistent with block 2 and with no effect. A narrow interval around zero is a much better result than a confident interval around the wrong sign.

*No correction saves the wrong unit of analysis.* Block 4 compares five "variants" that are identical to A in expectation, differing only in their random seed. At the example level all five differ from the baseline with $p\approx10^{-4}$: five significant discoveries where there is nothing to discover, and Holm's correction cannot rescue that, because every one of those p-values is answering the wrong question. At the seed level the same five give p-values scattered across 0.2 to 0.64, and nothing is significant before or after correction. Multiplicity control is necessary once you have many *correct* tests; it is no substitute for choosing what the test is about.

Keep this file in your repository, point every table at it, and report the interval and the test alongside each headline number. A reviewer who sees intervals, a stated unit of analysis and a pre-specified decision rule reads the rest of the paper differently.

---

## 49.6 The twelve capstones

Each is sized for roughly three months of focused work, assumes the corresponding track's chapters, and names what would make it publishable rather than merely finished.

!!! example "C1 — Conservation-respecting neural operator (physics)"
    **Claim to establish:** for a parametric PDE family, enforcing a conservation law architecturally beats penalising its violation, in accuracy *and* in rollout stability. **Protocol:** train on a parameter range, test in-range and out-of-range; report rollout error against time, conserved-quantity drift, and failure time; baselines FNO/DeepONet with penalty terms, matched parameter count and tuning budget. **Failure mode:** the hard constraint costs accuracy at short horizons — report it. **Venues:** ICLR/NeurIPS, Machine Learning: Science and Technology.

!!! example "C2 — Uncertainty-driven active learning for interatomic potentials (materials)"
    **Claim:** committee-disagreement sampling reaches a target force error with substantially fewer DFT calls than random or distance-based selection, and yields stable long molecular-dynamics runs. **Protocol:** fixed DFT budget, several seeds, report energy/force MAE *and* MD stability (time to unphysical configuration) and property errors; ablate the acquisition function. **Failure mode:** low force error with unstable dynamics, the standard trap. **Venues:** npj Computational Materials, PRB, NeurIPS ML4PS.

!!! example "C3 — Closed-loop molecular design with a measured oracle gap (chemistry)"
    **Claim:** a design–make–test loop with explicit surrogate-gap tracking finds better candidates per oracle call than one-shot generation. **Protocol:** fixed oracle budget, scaffold splits, report predicted-versus-measured gap per round, best-measured property, validity/uniqueness/novelty, and a random-library baseline. **Failure mode:** reward hacking that the gap statistic exposes. **Venues:** JCIM, Chemical Science, NeurIPS AI4Science.

!!! example "C4 — Variant-effect prediction with matched negatives (genomics)"
    **Claim:** a model trained with composition- and accessibility-matched negatives generalises across cell types and species where a naively-trained model does not. **Protocol:** chromosome-held-out and cross-species test sets, report auPRC at realistic positive rates, calibration, and in-silico mutagenesis agreement with MPRA data. **Failure mode:** learning GC content; show the control. **Venues:** Genome Biology, Bioinformatics, RECOMB.

!!! example "C5 — Structure-conditioned protein design under homology splits (proteins)"
    **Claim:** a design method's advantage survives homology-aware evaluation, where sequence-identity-based splits exaggerate it. **Protocol:** cluster at several identity thresholds, report recovery, predicted-structure agreement (TM-score to target), and diversity; include an inverse-folding baseline. **Ethics:** state biosecurity screening for any generated sequence; do not pursue toxin or pathogen targets. **Venues:** Nature Methods, PLOS Comp Biol, ICLR MLSB.

!!! example "C6 — An externally validated prognostic model (medicine)"
    **Claim:** a model developed on one site transfers to another with calibration preserved after recalibration, and shows net benefit over treat-all across a clinically relevant threshold range. **Protocol:** TRIPOD+AI reporting, temporal and external validation, decision-curve analysis, subgroup calibration and shortcut probes. **Failure mode:** discrimination holds while calibration collapses. **Venues:** npj Digital Medicine, JAMIA, MLHC.

!!! example "C7 — Retrieval with unbiased click evaluation (informatics)"
    **Claim:** a reranker trained with inverse-propensity-corrected clicks beats naive click training on a held-out unbiased slice. **Protocol:** estimate position bias, train with and without correction, evaluate on randomised-exposure data and on full-catalogue (not sampled) metrics; report nDCG@10 and recall@50. **Failure mode:** sampled-metric distortion flattering the wrong model. **Venues:** SIGIR, WSDM, RecSys.

!!! example "C8 — Conjecture generation with formal verification (mathematics)"
    **Claim:** a search over a well-defined object class produces conjectures that a proof assistant verifies, including at least one not in the literature. **Protocol:** define the class and the search precisely, formalise statements in Lean or Coq, report the verified set and the false-positive rate of the generator. **Failure mode:** rediscovery; search the literature properly and report it. **Venues:** Experimental Mathematics, CPP/ITP, AITP.

!!! example "C9 — Certified poisoning defences at scale (security)"
    **Claim:** partition aggregation (or an improvement) gives useful certified accuracy at a stated poisoning budget on a realistic corpus, at a quantified compute cost. **Protocol:** certified accuracy against $m$ curves, clean accuracy loss, training cost, and empirical attacks including adaptive ones; compare with detection-based defences. **Venues:** IEEE S&P, CCS, ICML.

!!! example "C10 — An injection-resistant agent architecture (security)"
    **Claim:** separating untrusted content from the instruction channel and gating consequential actions reduces indirect-injection success by an order of magnitude at a measured usability cost. **Protocol:** a payload taxonomy across channels, four architectures, success rate per channel, benign-task completion rate, and a stated threat model. **Venues:** USENIX Security, IEEE S&P, ICLR.

!!! example "C11 — A scaling study with error bars (core ML)"
    **Claim:** for a specified task family, performance follows a power law in compute whose exponent differs between two design choices. **Protocol:** at least five compute scales, several seeds per scale, fitted exponents with bootstrap intervals, held-out extrapolation to a larger scale, and a pre-registered fitting procedure. **Failure mode:** fitting a line through three points with no intervals. **Venues:** TMLR, NeurIPS, ICML.

!!! example "C12 — A mechanistic account of one circuit (interpretability)"
    **Claim:** a specific, named computation in a small model is implemented by an identified set of components, established causally. **Protocol:** activation patching and ablation with proper controls, faithfulness measured by behaviour recovered, a stated hypothesis space, and a falsification attempt. **Failure mode:** a story that fits without predicting; show an intervention whose outcome you predicted in advance. **Venues:** ICLR, NeurIPS, TMLR.

---

## 49.7 Worked problems

**Problem 1.** Your method beats the baseline by 0.4 points on one seed. Per-seed standard deviation is 0.5. What can you claim?
*Solution.* Essentially nothing yet. With $\sigma=0.5$, the standard error at $k$ seeds is $0.5/\sqrt k$; detecting a true effect of 0.4 with 80 % power at $\alpha=0.05$ needs roughly $k\ge(2.8\times0.5/0.4)^2\approx12$ seeds. Report the interval, run the seeds, or reframe the contribution as something other than a 0.4-point gain.

**Problem 2.** A reviewer says your gain comes from the extra training compute, not your mechanism. How do you settle it before submission?
*Solution.* Match budgets: give the baseline the same total compute (more steps, larger width, or more seeds with best-of selection under the same rule) and tune it with the same search budget; then report a compute-matched comparison and a compute-versus-performance curve for both. If the gain survives at matched compute, the objection is answered with a figure; if it does not, you have learned the real result.

**Problem 3.** You discover a leakage bug after a paper is accepted. What now?
*Solution.* Rerun the affected experiments, quantify the change, and contact the chairs or editor immediately with a corrected version — a correction or withdrawal, as warranted. Update the preprint and the artefact with a clear note. The reputational cost of self-correction is small and brief; the cost of someone else finding it is neither.

---

## 49.8 Quiz

**Q1 (single).** The unit of analysis for "method A beats method B" is usually

- (A) test examples (B) training runs (seeds) (C) epochs (D) GPU hours

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Example-level tests answer a question about those particular trained models.
</details>

**Q2 (single).** Pre-specifying the evaluation before seeing results mainly prevents

- (A) overfitting the training set (B) metric drift towards whatever your method wins on (C) leakage (D) high variance

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Leakage needs separate controls; variance needs seeds.
</details>

**Q3 (single).** Holm–Bonferroni controls

- (A) the false discovery rate (B) the family-wise error rate (C) statistical power (D) the bootstrap interval width

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Benjamini–Hochberg controls FDR and is less conservative.
</details>

**Q4 (single).** A negative result is publishable when

- (A) never (B) the experiment was powered to detect the effect and the protocol was pre-specified (C) only in journals (D) only with a new method

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** An underpowered null is uninformative; a powered one is evidence.
</details>

**Q5 (single).** The strongest response to "your baseline is undertuned" is

- (A) citing the baseline's paper (B) a compute- and search-budget-matched comparison with a curve (C) adding another dataset (D) more seeds

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Match the budget and show it.
</details>

**Q6 (multiple).** A complete artefact includes

- (A) pinned dependencies and a container (B) seeds and configs under version control (C) a map from each table to the command that produced it (D) the reviewers' names

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
</details>

**Q7 (multiple).** Field-specific leakage traps met in this course

- (A) random splits of time-ordered malware (B) sequence-identity splits that ignore homology (C) scaffold-naive splits in molecular property prediction (D) chromosome-overlapping genomic splits

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** All four appeared, in Chapters 48, 42, 39 and 41.
</details>

**Q8 (multiple).** Before submitting, you should be able to state

- (A) the one-sentence claim (B) the experiment that would have falsified it (C) the three objections a specialist will raise (D) the expected citation count

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
</details>

---

## 49.9 Projects

!!! example "Project 49.1 — Run one capstone"
    Choose one of C1–C12, write the one-sentence claim and the frozen evaluation protocol in a repository on day one, and execute the twelve-week plan of §49.2. Deliverables: the artefact (§49.4), a claim–evidence table, a paper draft with a limitations section you wrote yourself, and a referee-style self-review naming the three strongest objections and your answers.

!!! example "Project 49.2 — Replicate and extend"
    Pick a recent paper in your track whose artefact is public. Reproduce its headline table (reporting what matched and what did not), then run the one experiment its authors most plausibly should have run — a missing ablation, a harder split, an adaptive attack, an external validation. Report the result either way. A careful replication with one decisive new experiment is a legitimate submission to TMLR, a reproducibility track, or a workshop, and it is the fastest way to learn a field's real standards.

---

## 49.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Evaluation that predicts deployment** | Benchmarks with temporal and distributional structure, decision-theoretic metrics, audits of benchmark validity | NeurIPS D&B, TMLR |
| **Reproducibility at scale** | Artefact standards, cost-aware replication, statistical reporting norms for very large models | MLSys, TMLR, reproducibility tracks |
| **Automated discovery loops** | Closed-loop experimentation with calibrated surrogates and verified claims, across chemistry, materials and mathematics | Nature Machine Intelligence, ICML, AITP |
| **Scientific integrity of ML-assisted research** | Detecting leakage and overclaiming at review time, provenance for ML-generated results, standards for AI-assisted authorship | Nature, PNAS, policy venues |

---

## 49.11 Summary

* A publishable project is a falsifiable claim with a pre-specified evaluation, a fairly tuned baseline, ablations, intervals and an artefact.
* Shrink the problem first, freeze the evaluation second, scale third, attack your own result fourth, write last.
* Report comparisons over seeds with bootstrap intervals and paired tests, correct for multiplicity, and compute the minimum detectable effect before spending compute.
* Choose the venue early and write to its expectations, answering the specialist's objections inside the paper.
* Twelve capstones are laid out here; finishing one to this standard is the point of the course.

---

!!! abstract "End of the course"
    You have worked through the mathematics, classical machine learning, deep learning, sequence and generative models, reinforcement learning, theory, systems and deployment, four science tracks and a security track — with the code for every chapter run and its output explained. What remains is not more reading. Pick a capstone, freeze its evaluation, and start.
