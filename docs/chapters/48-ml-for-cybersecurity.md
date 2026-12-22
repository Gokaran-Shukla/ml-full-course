# Chapter 48 — Machine learning for cybersecurity

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Compute the base rate arithmetic that decides whether a detector is deployable, and express targets as false positives per analyst-hour.
    2. Build malware and intrusion detectors with splits and metrics that survive contact with production: temporal splits, realistic class ratios, AUT.
    3. Name the standard evaluation biases in security ML and detect them in a paper or a dashboard.
    4. Reason about problem-space attacks, and prove why monotone models resist addition-only evasion.
    5. Design a detection pipeline around an analyst: ranking, enrichment, calibration, explanation and retraining cadence.

**Prerequisites:** Chapters 12, 19, 30, 44, 45, 47.

---

## 48.1 The base rate decides everything

Security data is extremely imbalanced: a large enterprise generates $10^6$–$10^9$ events a day of which a handful are malicious. Let $\pi=\Pr[\text{malicious}]$ and write the detector's true- and false-positive rates as $t$ and $f$. Then
$$
\Pr[\text{malicious}\mid\text{alert}]=\frac{t\pi}{t\pi+f(1-\pi)} .
$$
At $\pi=10^{-5}$, $t=0.99$ and $f=10^{-3}$ — a detector most papers would call excellent — precision is $0.99\cdot10^{-5}/(0.99\cdot10^{-5}+10^{-3})\approx 0.0098$: **99 alerts in 100 are false**, and on $10^6$ events that is about 1000 alerts a day. This is the base-rate fallacy, and it is the reason security teams speak about false positives per day rather than about accuracy or even AUC.

Consequences that should shape every design decision:

* The operational target is **FPR at a fixed TPR**, or better, **alerts per analyst-hour** at a required detection rate. Convert your metric into staffing before you believe it.
* **Ranking beats classification.** A model that sorts the day's events so the worst are at the top is useful at precision@50 even if its global precision is hopeless.
* **Enrichment and deduplication** (grouping 10 000 alerts into 12 incidents) often yield more than a better classifier.
* The cost matrix is asymmetric *and* unstable: a missed ransomware deployment is not comparable to a missed adware install, so a single threshold for a heterogeneous alert class is already a modelling error.

---

## 48.2 Network intrusion detection

Flow-level features (source/destination, ports, byte and packet counts, durations, inter-arrival statistics, TLS metadata, JA3/JA4 fingerprints, DNS patterns) feed either supervised classifiers for known attack families or anomaly detectors for the unknown.

Sommer and Paxson's argument for why anomaly detection is *harder here than almost anywhere else* is worth internalising, because it is still correct:

1. **The semantic gap.** An outlier is not an attack. Flagging "unusual" leaves the analyst with no actionable statement, and benign novelty (a new backup job, a new SaaS vendor) is constant.
2. **Enormous variability of normal.** Unlike character recognition, "normal traffic" has no stable distribution; it differs per network and per week.
3. **Error costs.** See §48.1.
4. **No ground truth.** Labels come from signatures, from AV consensus or from incident response — all biased towards what is already detectable.
5. **Adversaries adapt**, so yesterday's decision boundary is a published target.

What works in practice: narrow detectors with crisp semantics (beaconing periodicity, DGA-like domain character statistics, impossible-travel logins, data-volume anomalies on a specific channel), each with a meaningful alert text, rather than one global "anomaly" model.

---

## 48.3 Malware classification and concept drift

**Static features**: PE/ELF header fields, section entropies, imports and exports, printable strings, byte and opcode $n$-grams, and hashed histograms of all of these (the EMBER feature space is the standard public reference). **Dynamic features**: sandbox traces — API call sequences, file and registry operations, network contacts. Static is cheap and evadable by packing; dynamic is expensive, evadable by sandbox detection, and slow.

The defining difficulty is **concept drift**: the distribution of both malware and goodware changes weekly as families evolve, packers rotate and new software appears. Three consequences:

* **Temporal splits are mandatory.** Train on months $1..k$, test on $k+1..n$. A random split lets near-duplicate variants of the same family sit on both sides, which inflates performance enormously — the lab measures the gap.
* **Report decay.** The **area under the time-decay curve**, $\mathrm{AUT}(m,N)=\frac{1}{N-1}\sum_{i=1}^{N-1}\frac{m_i+m_{i+1}}{2}$ over the metric $m$ measured in each of $N$ test periods, summarises a detector's performance *as it ages* in one number.
* **Label noise.** AV-consensus labels churn: a file's verdict changes as vendors update, so labels assigned at collection time differ from labels a month later. Fix a labelling policy (e.g. $\ge k$ detections after a quarantine period) and report it.

Mitigations for drift: scheduled retraining, drift detection on inputs and on confidence, rejection ("I don't know" for low-confidence samples routed to analysts), and family-aware grouping so that evaluation is not dominated by one prolific family.

---

## 48.4 How security ML evaluations go wrong

A short checklist, drawn from the "dos and don'ts" literature, to apply to your own work and to anyone else's:

* **Temporal bias**: any training data newer than any test data. Includes subtler forms — feature scaling, vocabulary or hyperparameters fitted on the whole timeline.
* **Spatial bias**: an unrealistic malware-to-goodware ratio (50:50 in the lab, perhaps 1:100 in the field), which makes precision meaningless.
* **Sampling bias**: goodware drawn from a clean corpus and malware from a feed, so the classifier learns the *provenance* rather than the behaviour. The analogue of the composition-mismatched negatives of Chapter 41.
* **Label inaccuracy** and **near-duplicate leakage** (same binary, different hash; same family across the split).
* **Inappropriate baselines and metrics**: accuracy on imbalanced data; AUC when only the low-FPR region matters; no comparison against a signature or heuristic baseline that costs nothing.
* **Unavailable or unreproducible pipelines**: feature extraction that cannot be rerun is not a result.

Report instead: temporal split with dates, class ratio as deployed, FPR at the operating TPR, precision@k, AUT over the test periods, and the baseline you must beat to be worth deploying.

---

## 48.5 Adversaries in the problem space

Chapter 45's $\ell_p$ ball does not apply here. A malware author must produce a *file that still runs*, so the attack lives in the **problem space** (append sections, pad bytes, repack, insert dead code, add benign imports) and only induces a feature-space perturbation indirectly. The constraints — preserved semantics, plausibility, no side effects, realisability — are what make security evasion different from image attacks.

Two structural defences:

* **Monotonicity.** Suppose the score $s(x)$ is non-decreasing in every feature that an attacker can only *increase* (counts of suspicious imports, entropy, number of sections). If an attacker can only add material, then $x'\ge x$ componentwise, so $s(x')\ge s(x)$: anything already detected stays detected. ∎ Monotone gradient-boosted models trade a little accuracy for immunity to the whole class of addition-only evasions, which is most of the cheap ones. In the lab a non-monotone detector is switched off entirely by an attacker who only adds material, while the monotone one holds its detection rate to the digit.
* **Ensembles over feature views** (static + dynamic + network), so that an attacker must defeat several realisability constraints at once.

Remember also that the feedback loop is attackable: a detector retrained on analyst dispositions or on customer telemetry can be poisoned by submitting crafted samples (Chapter 47). Treat your retraining corpus as a security boundary.

---

## 48.6 Logs, sequences and the analyst

Log anomaly detection (DeepLog-style) parses lines into templates and models the sequence of template ids, flagging improbable continuations, with parameter-value models for numeric fields. It is genuinely useful for operational faults; for security, remember that rarity is not maliciousness, and that an analyst needs the *reason* for the alert. So:

* **Calibrate** (Chapter 30) and rank by calibrated probability times impact.
* **Explain** with the few features or log lines that drove the score, plus a nearest known incident.
* **Group** alerts into incidents before they reach a human.
* **Measure** the human-facing outcome: time to triage, dispositions per hour, and how often the explanation was the reason for the verdict.

---

## 48.7 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

# ---------- 1. the base rate, in alerts per day ----------
print("a 'great' detector at realistic prevalence (10^6 events/day)")
print("  prevalence   TPR    FPR     precision   alerts/day   true alerts/day")
for pi in [1e-2, 1e-3, 1e-5]:
    for t, f in [(0.99, 1e-3), (0.90, 1e-5)]:
        prec = t*pi/(t*pi + f*(1-pi)); al = (t*pi + f*(1-pi))*1e6
        print(f"  {pi:<12.0e} {t:<6} {f:<7.0e} {prec:<11.4f} {al:<12.0f} {t*pi*1e6:.0f}")

# ---------- 2. a drifting malware-like stream over 12 months ----------
d, M = 30, 12
u = rng.normal(size=d); u /= np.linalg.norm(u)
v = rng.normal(size=d); v -= (v @ u)*u; v /= np.linalg.norm(v)
def month(m, n=1500, seed=0):
    g = np.random.default_rng(1000*m + seed)
    y = (g.random(n) < 0.3).astype(int)                        # 30% malicious in the collected feed
    th = m*(np.pi/2)/(M - 1)                                   # the signature rotates away over a year
    sig = 3.0*(np.cos(th)*u + np.sin(th)*v)                    # by month 11 it is orthogonal to month 0
    X = g.normal(size=(n, d)) + y[:, None]*sig
    return X, y
def fit_logreg(X, y, steps=400, lr=0.5, nonneg=None):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(steps):
        p = 1/(1 + np.exp(-(X @ w + b))); g = (p - y)/len(y)
        w -= lr*(X.T @ g + 1e-3*w); b -= lr*g.sum()
        if nonneg is not None: w[nonneg] = np.maximum(w[nonneg], 0.0)   # monotone in those features
    return w, b
def score(wb, X): return X @ wb[0] + wb[1]
def tpr_at_fpr(s, y, target=0.01):
    thr = np.quantile(s[y == 0], 1 - target)
    return (s[y == 1] > thr).mean(), thr

Xs = [month(m) for m in range(M)]
Xall = np.vstack([x for x, _ in Xs]); yall = np.concatenate([y for _, y in Xs])

perm = rng.permutation(len(Xall)); cut = int(0.7*len(Xall))     # the wrong way: random split
wb_rand = fit_logreg(Xall[perm[:cut]], yall[perm[:cut]])
tr, _ = tpr_at_fpr(score(wb_rand, Xall[perm[cut:]]), yall[perm[cut:]])
print(f"\nrandom split (mixes future into training): TPR@1%FPR = {tr:.3f}")

Xtr = np.vstack([x for x, _ in Xs[:6]]); ytr = np.concatenate([y for _, y in Xs[:6]])
wb_t = fit_logreg(Xtr, ytr)
print("temporal split: train on months 0-5, test on each later month")
per_month = []
for m in range(6, M):
    Xm, ym = Xs[m]
    t_m, _ = tpr_at_fpr(score(wb_t, Xm), ym)
    per_month.append(t_m); print(f"  month {m}: TPR@1%FPR = {t_m:.3f}")
aut = np.mean([(per_month[i] + per_month[i+1])/2 for i in range(len(per_month)-1)])
print(f"  AUT(TPR@1%FPR, 6 periods) = {aut:.3f}   (random-split estimate was {tr:.3f})")

# retraining each month on everything up to the previous month
retr = []
for m in range(6, M):
    Xh = np.vstack([x for x, _ in Xs[:m]]); yh = np.concatenate([y for _, y in Xs[:m]])
    wb_m = fit_logreg(Xh, yh)
    Xm, ym = Xs[m]; t_m, _ = tpr_at_fpr(score(wb_m, Xm), ym); retr.append(t_m)
print(f"  with monthly retraining: per-month TPR {np.round(retr, 3).tolist()}, "
      f"AUT = {np.mean([(retr[i]+retr[i+1])/2 for i in range(len(retr)-1)]):.3f}")

# ---------- 3. operating point in analyst terms ----------
Xm, ym = Xs[6]
s = score(wb_t, Xm)
order = np.argsort(-s)
print(f"\noperating point on month 6: precision@50 = {ym[order[:50]].mean():.3f}, "
      f"precision@200 = {ym[order[:200]].mean():.3f}")
for fpr in [0.1, 0.01, 0.001]:
    t_m, thr = tpr_at_fpr(s, ym, fpr)
    print(f"  FPR {fpr:<6}: TPR {t_m:.3f}   -> at 10^6 events/day and prevalence 1e-5: "
          f"{(t_m*1e-5 + fpr*(1-1e-5))*1e6:.0f} alerts/day, {t_m*1e-5*1e6:.1f} of them real")

# ---------- 4. addition-only evasion, and monotone models ----------
ADDABLE = np.arange(10, 20)                                    # features an attacker can only increase
Xtr2 = np.vstack([x for x, _ in Xs[:6]]); ytr2 = np.concatenate([y for _, y in Xs[:6]])
wb_free = fit_logreg(Xtr2, ytr2)
wb_mono = fit_logreg(Xtr2, ytr2, nonneg=ADDABLE)               # non-negative weights on addable features
def evade(wb, X, budget=3.0, k=3):
    """Attacker may only ADD mass to addable features; spend it where the score drops most."""
    Xa = X.copy()
    gain = -wb[0][ADDABLE]                                     # score drop per unit added
    for j in ADDABLE[np.argsort(-gain)[:k]]:
        if -wb[0][j] > 0: Xa[:, j] += budget
    return Xa
Xev, yev = Xs[6]
mal = yev == 1
for name, wb in [("unconstrained", wb_free), ("monotone on addable features", wb_mono)]:
    s0 = score(wb, Xev); t0, thr = tpr_at_fpr(s0, yev, 0.01)
    s1 = score(wb, evade(wb, Xev))
    t1 = (s1[mal] > thr).mean()
    print(f"\n{name}: TPR@1%FPR before evasion {t0:.3f}, after addition-only evasion {t1:.3f}"
          f"   (min weight on addable features {wb[0][ADDABLE].min():+.3f})")
```

**What you should see.**

*The arithmetic, before the modelling.* Read the last two rows of the table together. A detector at 99 % TPR and 0.1 % FPR raises about 1010 alerts a day of which 10 are real — precision 0.0098, so an analyst works through a hundred alerts per true finding. The stricter detector at $10^{-5}$ FPR raises 19 alerts a day, 9 of them real, precision 0.47, at the cost of missing one intrusion in ten. Which of those is deployable is not a modelling question, and neither accuracy nor AUC appears anywhere in it. Note also how fast the picture changes with prevalence: the identical detector looks excellent at 1 % malice and useless at $10^{-5}$.

*Random splits lie, and here by two thirds.* The random split reports TPR@1%FPR of 0.595. The temporal split, training on the first six months, achieves 0.635 in month 6 and then decays steadily — 0.528, 0.362, 0.396, 0.158, 0.103 — as the malicious signature rotates away from the one the model learned, finishing at a sixth of its initial power. AUT over the six periods is 0.363. The random-split number is not merely optimistic; it describes a situation that never occurs, because it lets the model see the signature of months 7 to 11 while claiming to predict them. Monthly retraining on everything up to the previous month lifts AUT to 0.490 and flattens the decay, which is the quantitative case for treating retraining cadence as a design parameter with a budget.

*An operating point is a staffing decision.* The same model on the same month looks completely different depending on where you stand on its ROC. Precision@50 is 1.000 and precision@200 is 0.990 — the top of the queue is excellent, which is what ranking buys you. The FPR sweep converts the same curve into operations: at 1 % FPR the model catches 63.5 % of intrusions and raises about 10 000 alerts a day on a million events, of which six are real. Those are the numbers to put in front of a security team; "0.9 AUC" is not.

*Monotonicity is a structural defence with a visible price.* The unconstrained model carries weight as negative as $-1.16$ on features the attacker can only add, so spending a budget of 3 on each of the three most helpful of them collapses detection from 0.635 to 0.004 — the detector is effectively switched off by an attacker who never removes anything. Projecting those weights to be non-negative costs real accuracy, from 0.635 down to 0.482 before any attack, but the minimum weight on an addable feature is then exactly zero, and the post-evasion detection rate is 0.482: identical, to the digit, because adding material can only raise the score. This is the rare guarantee in adversarial ML that needs no noise, no abstention and no extra compute — it follows from the sign of a coefficient, and it holds against any addition-only strategy, including ones nobody has published.

---

## 48.8 Worked problems

**Problem 1.** You need to catch 90 % of intrusions and your SOC can process 40 alerts a day. There are $2\times10^6$ events a day and about 5 true intrusions. What FPR must the detector achieve?
*Solution.* Alerts $\approx t\cdot5+f\cdot2\times10^6\le40$ with $t=0.9$ gives $f\le(40-4.5)/2\times10^6\approx1.8\times10^{-5}$. Precision at that point is $4.5/40\approx0.11$ — one alert in nine is real, which is a *good* day in security operations. If your model cannot reach $2\times10^{-5}$ FPR at 90 % TPR, the answer is not a better threshold but grouping, enrichment or a narrower detector.

**Problem 2.** Show that a model monotone in addable features cannot be evaded by addition alone, and give two ways the guarantee can still fail.
*Solution.* If $s$ is non-decreasing in coordinates $A$ and the attacker's transformation satisfies $x'_j\ge x_j$ for $j\in A$ and $x'_j=x_j$ otherwise, then $s(x')\ge s(x)>\tau$, so detection is preserved. ∎ It fails if (i) the attacker can *decrease* some feature after all — packing reduces string counts, stripping removes imports — so the set $A$ was wrong; or (ii) feature extraction is not itself monotone (a hashed histogram where adding content changes other buckets, or a normalisation that divides by file size). The guarantee is only as good as the claim about what the attacker can do.

**Problem 3.** A vendor reports 99.5 % accuracy on a balanced malware benchmark with a random split. Write the three questions you would ask.
*Solution.* (1) What is the temporal split, and what is AUT over at least six months after the training window? (2) What is the class ratio in deployment, and what are FPR at the operating TPR and alerts per day at that ratio? (3) Where did goodware and malware come from, and what prevents the model from learning provenance — plus how were labels assigned and were near-duplicates and families kept on one side of the split?

---

## 48.9 Quiz

**Q1 (single).** At prevalence $10^{-5}$, TPR 0.99 and FPR $10^{-3}$, precision is about

- (A) 0.99 (B) 0.5 (C) 0.01 (D) 0.1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $0.99\times10^{-5}/(0.99\times10^{-5}+10^{-3})\approx0.0098$.
</details>

**Q2 (single).** Temporal splits are required in malware detection because

- (A) they are easier to compute (B) concept drift means future-to-past leakage inflates results (C) they balance classes (D) they reduce variance

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The lab quantifies the inflation.
</details>

**Q3 (single).** AUT summarises

- (A) area under the ROC (B) a metric's decay over consecutive test periods (C) alerts per analyst-hour (D) calibration error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It is the trapezoidal average of the metric across time periods.
</details>

**Q4 (single).** "Problem-space" attacks differ from $\ell_p$ attacks because

- (A) they are larger (B) they must yield a working artefact under realisability constraints (C) they need white-box access (D) they are always transferable

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The perturbation in feature space is a side effect of a valid file transformation.
</details>

**Q5 (single).** A model with non-negative weights on features an attacker can only increase

- (A) is more accurate (B) cannot be evaded by addition alone (C) is differentially private (D) needs no threshold

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Proved in Problem 2; accuracy usually drops slightly.
</details>

**Q6 (multiple).** Sources of inflated results in security ML papers

- (A) random splits across time (B) 50:50 class ratios (C) goodware and malware from different provenances (D) reporting FPR at a fixed TPR

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** D is the correct practice.
</details>

**Q7 (multiple).** Why anomaly detection is especially hard in network security

- (A) outliers are not necessarily attacks (B) normal traffic varies enormously (C) ground-truth labels are biased towards what is already detectable (D) networks produce too little data

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Data volume is the opposite of the problem.
</details>

**Q8 (multiple).** Interventions that improve an analyst's day more than a better classifier often does

- (A) grouping alerts into incidents (B) calibrated ranking by probability times impact (C) explanations naming the features that drove the score (D) raising the global accuracy by 0.3 %

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
</details>

---

## 48.10 Projects

!!! example "Project 48.1 — A detector that survives a year"
    Using EMBER (or a comparable public corpus with timestamps), train a malware detector and evaluate it properly: temporal split, deployment class ratio, FPR at the operating TPR, precision@k, and AUT over 12 monthly periods. Then compare four drift strategies — no retraining, monthly retraining, retraining with rejection of low-confidence samples, and incremental learning — on cost (training compute, analyst load from rejections) against AUT. Deliverable: the evaluation harness plus a one-page operating recommendation with a staffing estimate.

!!! example "Project 48.2 — Evasion in the problem space"
    Take a static malware classifier and implement three realisable transformations (section padding, benign import injection, packing) applied to real benign-labelled binaries so that functionality is preserved and verifiable. Measure the detection drop per transformation and per budget. Then train a monotone gradient-boosted model over the same features, repeat, and report the accuracy cost of monotonicity against the evasion resistance gained. Deliverable: the transformation toolkit with functionality tests, and a table of (attack, budget, model, detection rate).

---

## 48.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Drift-robust detection** | Continual learning with rejection, family-aware evaluation, drift detection with guarantees, self-training on telemetry without poisoning | USENIX Security, NDSS, ICLR |
| **Realisable robustness** | Certified monotone and interval-bounded detectors over real feature extractors, formal realisability models | IEEE S&P, CCS |
| **Labels at scale** | Weak supervision from incident response, label-churn-aware training, benchmarks with provenance and timestamps | NDSS, NeurIPS D&B |
| **LLMs in the SOC** | Triage and summarisation with provenance, injection-resistant agents over logs and tickets (Chapter 47), evaluation against analyst outcomes | USENIX Security, ACL |

---

## 48.12 Summary

* Compute the base rate first; express performance as FPR at a target TPR and as alerts per analyst-hour.
* Split temporally, use deployment class ratios, keep families and near-duplicates on one side, and report AUT so decay is visible.
* The standard biases — temporal, spatial, sampling, label noise — explain most of the gap between published and deployed performance.
* Attackers work in the problem space under realisability constraints; monotonicity in addable features gives a free, provable defence against addition-only evasion.
* The product is an analyst's queue: rank, calibrate, group, explain, and plan the retraining cadence.
