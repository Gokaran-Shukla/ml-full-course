# Chapter 43 — Clinical and health machine learning

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Frame a clinical question as a learning problem with an explicit intended use, population, prediction time and action.
    2. Evaluate with the measures clinicians and regulators accept: PPV at the real prevalence, calibration, decision curves, and time-to-event metrics.
    3. Derive the Cox partial likelihood and handle censoring correctly, including follow-up that depends on covariates.
    4. Detect and remove shortcuts and site effects, and know why external validation is mandatory.
    5. State fairness claims precisely, including the provable trade-off between calibration and equal error rates, and plan deployment, regulation and monitoring.

**Prerequisites:** Chapters 9, 10, 29, 30, 33, 41.

---

## 43.1 Framing a clinical problem

Before any model, write four lines down:

1. **Intended use** — who is predicted for, when in the care pathway, and what action the prediction changes. "Predicts sepsis" is not an intended use; "flags adult ED patients at triage so a nurse reviews within 30 minutes" is.
2. **Population** — inclusion and exclusion criteria, care setting, country, period.
3. **Prediction time** — the exact moment, with only data available *then*. Most clinical ML failures are time-travel: labs ordered because the clinician already suspected the diagnosis, medications given after it, or the label itself derived from the treatment.
4. **Outcome definition** — ICD codes, lab thresholds, adjudicated endpoint, with the ascertainment window.

Data types: imaging (X-ray, CT, MR, pathology slides, retinal photos), tabular EHR (demographics, labs, vitals, medications), waveforms (ECG, EEG, pulse oximetry), free text (notes, reports), and registries. Each has its own leakage traps: DICOM headers encode scanner and sometimes the diagnosis; note templates encode the care team's suspicion; billing codes appear only after the diagnosis is made.

---

## 43.2 Evaluation clinicians accept

### Prevalence and PPV

Sensitivity and specificity are properties of the test; **positive predictive value depends on who you test**. By Bayes' rule, with prevalence $\pi$,
$$
\mathrm{PPV}=\Pr(D\mid +)=\frac{\mathrm{Se}\,\pi}{\mathrm{Se}\,\pi+(1-\mathrm{Sp})(1-\pi)} .
$$
At $\mathrm{Se}=\mathrm{Sp}=0.99$ and $\pi=0.001$, PPV $=\frac{0.99\times0.001}{0.99\times0.001+0.01\times0.999}=0.09$: ten false alarms per true case. A "99 % accurate" screening model is useless if deployed at a prevalence it was never evaluated at, which is why the paper must report prevalence in the test set and in the deployment setting.

### Discrimination versus calibration

AUROC measures ranking; it says nothing about whether $\hat p = 0.3$ means 30 %. Clinical decisions use the probability, so **calibration is a separate, required claim**: report a calibration curve, calibration-in-the-large (mean predicted vs observed), calibration slope, and ECE (Chapter 30). Recalibration (Platt, isotonic) on a held-out set fixes calibration and leaves ranking essentially unchanged — the lab shows ECE falling from 0.12 to 0.03 with AUROC unmoved. Every recalibration must use data the model never trained on.

### Decision curve analysis

A threshold $t$ encodes an exchange rate. If treating a diseased patient gains benefit $B$ and treating a healthy one costs harm $H$, a clinician who treats exactly when $\hat p\ge t$ is indifferent at $p=t$:
$$
tB-(1-t)H=0\ \Longrightarrow\ \frac{H}{B}=\frac{t}{1-t}.
$$
Setting $B=1$, the **net benefit** at threshold $t$ is
$$
\mathrm{NB}(t)=\frac{\mathrm{TP}(t)}{N}-\frac{\mathrm{FP}(t)}{N}\cdot\frac{t}{1-t},
$$
compared against two default strategies: treat nobody ($\mathrm{NB}=0$) and treat everybody. A model is useful only over the threshold range where its curve is above both — and that range must contain the thresholds clinicians would actually use. In the lab the model beats treat-all from about $t=0.1$ upward, and below that a blanket policy is better: a result no AUROC can tell you.

### Time to event

Most clinical outcomes are times, with **censoring**: a patient who has not had the event by the end of follow-up contributes "survived at least this long". Treating censored patients as negatives throws away that distinction and biases everything.

Cox's model assumes a hazard $\lambda_i(t)=\lambda_0(t)\exp(z_i^\top\beta)$. The **partial likelihood** asks, at each event time $t_i$, which member of the risk set $R(t_i)=\{j: t_j\ge t_i\}$ failed:
$$
L(\beta)=\prod_{i:\ \delta_i=1}\frac{\exp(z_i^\top\beta)}{\sum_{j\in R(t_i)}\exp(z_j^\top\beta)},
$$
so the baseline hazard cancels; maximising $\log L$ gives $\hat\beta$ as log hazard ratios. The score is
$$
\nabla\log L=\sum_{i:\delta_i=1}\Big(z_i-\frac{\sum_{j\in R(t_i)}e^{z_j^\top\beta}z_j}{\sum_{j\in R(t_i)}e^{z_j^\top\beta}}\Big),
$$
computable in $O(n)$ with reverse cumulative sums after sorting by time (the lab does exactly this). Validity requires censoring independent of the event time *given covariates*, and proportional hazards (check with time-varying coefficients or Schoenfeld residuals).

Metrics: **Harrell's or Uno's concordance** (fraction of comparable pairs ordered correctly), time-dependent AUC, and the Brier score at fixed horizons. With competing risks (death before the event of interest), use cumulative incidence and Fine–Gray rather than Kaplan–Meier, which overstates risk.

---

## 43.3 Shortcuts, site effects and external validation

Models learn whatever predicts the label in the training data. Documented examples include chest-drain tubes predicting pneumothorax (the treatment, present because the diagnosis was already made), scanner and portable-radiograph markers, laterality tokens, text templates, and even the hospital of origin as a proxy for prevalence. The model is right in its own hospital and wrong everywhere else.

Defences:

* **External validation on data from other sites, scanners and periods** — not a random split. Report per-site performance.
* **Negative controls**: train on the shortcut alone (metadata only) and see how well it does; if metadata alone reaches 0.85 AUROC, your model's 0.90 means little.
* **Ablate and inspect**: remove suspect features or crop/mask image regions; use saliency to check the model looks at anatomy, not markers (with Chapter 31's caveats about saliency).
* **Temporal validation**, since practice and coding change; and **prospective, silent deployment** before any clinical use.
* **Expect the deployment shift**: once a model acts, it changes the data it later sees (clinicians intervene on flagged patients, so the outcome no longer occurs — the model appears to fail while it is in fact working). Plan the evaluation accordingly, ideally as a randomised trial.

The lab reproduces the pattern: a "treatment marker" present for 90 % of positives at the training hospital gives internal AUROC 0.97, external 0.78; drop that one feature and the model scores 0.83 internally and 0.81 externally. The weaker model is the better model.

---

## 43.4 Fairness, subgroups and proxies

Report performance by subgroup (age, sex, self-reported race/ethnicity, insurance, language, site, device), with confidence intervals and subgroup prevalences, because aggregate metrics hide underdiagnosis in small groups.

**Calibration and equal error rates are mathematically incompatible when base rates differ.** For group $g$ with prevalence $\pi_g$, at a given decision rule,
$$
\mathrm{PPV}_g=\frac{\mathrm{TPR}_g\,\pi_g}{\mathrm{TPR}_g\,\pi_g+\mathrm{FPR}_g(1-\pi_g)} .
$$
Suppose the scores are calibrated within both groups, so a positive decision carries the same posterior in each group, $\mathrm{PPV}_A=\mathrm{PPV}_B$. If also $\mathrm{TPR}_A=\mathrm{TPR}_B$ and $\mathrm{FPR}_A=\mathrm{FPR}_B$, the right-hand side is a strictly increasing function of $\pi_g$ whenever $\mathrm{FPR}>0$ and $\mathrm{TPR}>0$, so $\pi_A\ne\pi_B$ forces $\mathrm{PPV}_A\ne\mathrm{PPV}_B$ — a contradiction. Equality is possible only in the degenerate cases $\mathrm{FPR}=0$ with $\mathrm{TPR}=1$ (a perfect classifier) or equal prevalences. ∎ So "our model is fair" is not a claim; state *which* criterion you met, and which you therefore did not.

Two further cautions:

* **Label bias**: if the recorded outcome reflects access to care rather than disease (a cost-based risk score that under-served sicker patients is the canonical published example), equalising metrics on a biased label entrenches the bias. Interrogate the label first.
* **Race-based adjustments** (historical eGFR and spirometry corrections) encode social categories as biology; current practice removes them. If a group variable improves prediction, ask what it is a proxy for and whether using it is defensible for the intended action.

---

## 43.5 Treatment effects, not just prediction

A prognostic model says who is at risk; it does not say whom to treat. For that you need effects: $\tau(x)=\mathbb E[Y(1)-Y(0)\mid x]$ (Chapter 29). In observational clinical data, three standard traps:

* **Confounding by indication** — sicker patients get the aggressive treatment, so the treatment looks harmful.
* **Immortal time bias** — defining a group by something that requires surviving long enough to do it (e.g. "patients who received a transplant") guarantees survival time.
* **Prevalent-user bias** — enrolling people already on a drug selects the ones who tolerated it.

**Target trial emulation** is the discipline that avoids them: write the randomised trial you wish you could run (eligibility, treatment strategies, assignment, start of follow-up, outcome, analysis), then emulate each element with the observational data. It makes the untestable assumptions explicit, which is what reviewers in clinical journals demand.

---

## 43.6 Deployment, regulation and monitoring

* **Regulation**: clinical decision software is usually a medical device (SaMD). US FDA clearance (510(k), De Novo) and EU MDR CE marking require an intended-use statement, clinical evaluation and a quality system. Models that keep learning need a **Predetermined Change Control Plan** describing what may change and how it will be validated; otherwise the cleared model is locked.
* **Reporting standards**: TRIPOD+AI (prediction model reporting), CONSORT-AI and SPIRIT-AI (trials), DECIDE-AI (early live evaluation), PROBAST+AI (risk-of-bias appraisal), STARD-AI (diagnostic accuracy). Reviewers increasingly require the checklist; writing to it from the start saves a rewrite.
* **Monitoring**: input drift, prediction drift, calibration drift, subgroup performance, and action rates. Thresholds drift with case mix even when the model is fixed.
* **Human factors**: alert fatigue, automation bias, how the output is displayed, and what the clinician is supposed to do differently. A model that is right but ignored, or right but triggers an action no one can take, has no effect on patients.
* **Privacy and governance**: de-identification limits, HIPAA/GDPR bases, data-use agreements, and site-level governance for multi-centre work; federated learning and differential privacy (Chapter 46) where data cannot move.

---

## 43.7 Code lab

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

# ================= 1. PPV depends on prevalence =================
se, sp = 0.99, 0.99
for prev in [0.5, 0.1, 0.01, 0.001]:
    ppv = se * prev / (se * prev + (1 - sp) * (1 - prev))
    print(f"prevalence {prev:6.3f}: PPV {ppv:.3f}   false alarms per true case {(1 - ppv) / ppv:5.1f}")

# ================= 2. calibration is not discrimination =================
n, d = 6000, 8
X = rng.normal(size=(n, d)); w = rng.normal(size=d)
y = (rng.random(n) < 1 / (1 + np.exp(-(X @ w - 1.2)))).astype(float)
tr, cal, te = slice(0, 3000), slice(3000, 4000), slice(4000, n)      # train / calibration / test
gb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.3, random_state=0).fit(X[tr], y[tr])
pr = gb.predict_proba(X[te])[:, 1]
def ece(pv, yv, bins=10):
    e, idx = 0.0, np.clip((pv * bins).astype(int), 0, bins - 1)
    for b in range(bins):
        m = idx == b
        if m.sum(): e += m.mean() * abs(pv[m].mean() - yv[m].mean())
    return e
print(f"\nboosted model:            AUROC {roc_auc_score(y[te], pr):.3f}   ECE {ece(pr, y[te]):.3f}")
iso = IsotonicRegression(out_of_bounds="clip").fit(gb.predict_proba(X[cal])[:, 1], y[cal])
prc = iso.predict(pr)
print(f"after isotonic recalibration: AUROC {roc_auc_score(y[te], prc):.3f}   ECE {ece(prc, y[te]):.3f}")

# ================= 3. decision curve analysis =================
print("\nthreshold   net benefit: model | treat all | treat none")
for t in [0.05, 0.1, 0.2, 0.3, 0.5]:
    pred = prc >= t; N = len(pred)
    nb = np.sum(pred & (y[te] == 1)) / N - np.sum(pred & (y[te] == 0)) / N * t / (1 - t)
    nb_all = (y[te] == 1).mean() - (y[te] == 0).mean() * t / (1 - t)
    print(f"   {t:4.2f}       {nb:9.3f} | {nb_all:9.3f} | {0.0:10.3f}")

# ================= 4. calibrated, yet unequal error rates =================
for name, prev in [("group A", 0.30), ("group B", 0.10)]:
    m = 4000; Xg = rng.normal(size=(m, 2))
    sig = Xg @ np.array([1.2, -0.8]); off = np.log(prev / (1 - prev)) - np.mean(sig)
    yg = (rng.random(m) < 1 / (1 + np.exp(-(sig + off)))).astype(float)
    pg = 1 / (1 + np.exp(-(sig + off)))                               # the true (hence calibrated) risk
    dec = pg >= 0.5
    tpr = dec[yg == 1].mean(); fpr = dec[yg == 0].mean()
    print(f"\n{name}: prevalence {yg.mean():.2f}  ECE {ece(pg, yg):.3f}  TPR {tpr:.2f}  FPR {fpr:.2f}  "
          f"PPV {yg[dec].mean() if dec.sum() else float('nan'):.2f}")

# ================= 5. a shortcut that does not travel =================
rng = np.random.default_rng(1)
def hospital(m, marker_rate_if_positive):
    sev = rng.normal(size=(m, 3))
    logit = 1.1 * sev[:, 0] + 0.8 * sev[:, 1] - 0.6 * sev[:, 2] - 0.3
    yy = (rng.random(m) < 1 / (1 + np.exp(-logit))).astype(float)
    marker = (rng.random(m) < np.where(yy == 1, marker_rate_if_positive, 0.05)).astype(float)
    return np.c_[sev, marker], yy                         # the marker records the treatment, not the physiology
XA, yA = hospital(4000, 0.90)                             # training hospital
XB, yB = hospital(4000, 0.05)                             # another hospital, different documentation habit
f1 = LogisticRegression(max_iter=1000).fit(XA[:3000], yA[:3000])
f2 = LogisticRegression(max_iter=1000).fit(XA[:3000, :3], yA[:3000])
print(f"\nwith the marker:    internal AUROC {roc_auc_score(yA[3000:], f1.predict_proba(XA[3000:])[:, 1]):.3f}"
      f"   external AUROC {roc_auc_score(yB, f1.predict_proba(XB)[:, 1]):.3f}")
print(f"without the marker: internal AUROC {roc_auc_score(yA[3000:], f2.predict_proba(XA[3000:, :3])[:, 1]):.3f}"
      f"   external AUROC {roc_auc_score(yB, f2.predict_proba(XB[:, :3])[:, 1]):.3f}")
print(f"  marker coefficient {f1.coef_[0][3]:.2f} against physiology {np.round(f1.coef_[0][:3], 2)}")

# ================= 6. censoring: Cox partial likelihood vs an event flag =================
m = 3000; Z = rng.normal(size=(m, 3)); beta = np.array([0.8, -0.5, 0.3])
T = rng.exponential(1 / (0.1 * np.exp(Z @ beta)))
Cens = rng.exponential(1 / (0.05 * np.exp(0.9 * Z[:, 0])))           # follow-up depends on a covariate
t_obs = np.minimum(T, Cens); event = (T <= Cens).astype(float)
order = np.argsort(t_obs); Zs, es = Z[order], event[order]
b = np.zeros(3)
for _ in range(400):                                                  # gradient ascent on the partial log-likelihood
    wgt = np.exp(Zs @ b)
    S0 = np.cumsum(wgt[::-1])[::-1]; S1 = np.cumsum((wgt[:, None] * Zs)[::-1], axis=0)[::-1]
    b += 0.5 * ((Zs - S1 / S0[:, None]) * es[:, None]).sum(0) / es.sum()
naive = LogisticRegression(max_iter=1000).fit(Z, event)
def cindex(risk, tt, ev):
    i, j = np.triu_indices(len(tt), 1)
    comparable = ((tt[i] < tt[j]) & (ev[i] == 1)) | ((tt[j] < tt[i]) & (ev[j] == 1))
    agree = np.where(tt[i] < tt[j], risk[i] > risk[j], risk[j] > risk[i])
    return agree[comparable].mean()
print(f"\ncensored fraction {1 - event.mean():.2f}")
print(f"  Cox coefficients            {np.round(b, 2)}   (true {beta})")
print(f"  logistic on the event flag  {np.round(naive.coef_[0], 2)}")
print(f"  concordance: Cox {cindex(Z @ b, t_obs, event):.3f}   logistic {cindex(naive.decision_function(Z), t_obs, event):.3f}"
      f"   true risk {cindex(Z @ beta, t_obs, event):.3f}")
```

**What you should see.**

*Prevalence rules.* A test with 99 % sensitivity and 99 % specificity has PPV 0.99 at prevalence 50 %, 0.50 at 1 %, and 0.09 at 0.1 % — ten false alarms for every true case. Nothing about the model changed; only who was tested.

*Calibration is a separate claim.* The boosted model has AUROC ≈ 0.93 and ECE ≈ 0.12: it ranks patients well and its probabilities are wrong. Isotonic recalibration on a held-out slice cuts ECE to ≈ 0.03 and leaves AUROC essentially unchanged. If you report only AUROC, you have not reported whether the numbers a clinician reads mean anything.

*Decision curves locate the useful range.* The recalibrated model's net benefit stays above both defaults at every threshold shown, but the margin is what matters: at $t=0.05$ it beats treating everybody by only 0.011 (if the intervention is cheap and harmless, a blanket policy is almost as good), while at $t=0.3$ it returns 0.297 against 0.134 and at $t=0.5$ treating everybody is actively harmful ($-0.213$) and the model still returns 0.241. Read the curve over the thresholds clinicians would actually use; a model can win on AUROC and lose here.

*Calibration against equal error rates.* Both groups are scored by their **true** risk, so both are well calibrated (ECE 0.025 and 0.016), yet at the same 0.5 threshold the group with prevalence 0.36 gets TPR 0.54 and FPR 0.12 while the group at prevalence 0.17 gets TPR 0.23 and FPR 0.03. Nothing here is biased modelling: it is the impossibility result of §43.4 made concrete, since calibration in both groups plus different prevalences forces different error rates. An audit demanding calibration *and* equalised odds is demanding a perfect classifier.

*Shortcuts do not travel.* Internal AUROC 0.97, external 0.78, with a marker coefficient of 5.0 against physiology coefficients near 1 — the model mostly reads the treatment record. Delete that feature and performance becomes 0.83 internally, 0.81 externally: lower, honest, and the version that would help a patient at another hospital. Chase the internal number and you ship the first one.

*Censoring must be modelled.* With follow-up that depends on the first covariate, the Cox estimate recovers $(0.78,-0.51,0.27)$ against the truth $(0.8,-0.5,0.3)$, while a logistic regression on the event flag returns about $-0.11$ for the first coefficient — the sign is wrong, because high-risk patients were censored before their events were observed. Concordance falls from 0.73 (Cox, matching the true risk) to 0.61. This is not a small statistical nicety; it reverses the clinical conclusion.

---

## 43.8 Worked problems

**Problem 1.** A sepsis model has AUROC 0.88 at a development prevalence of 18 %. Deployed at triage, prevalence is 2 %. At a threshold giving Se 0.80, Sp 0.85, what fraction of alerts are true?
*Solution.* $\mathrm{PPV}=\frac{0.80\times0.02}{0.80\times0.02+0.15\times0.98}=\frac{0.016}{0.016+0.147}=0.098$. About one in ten alerts is a true case, so nine of ten reviews are wasted; the model may still be worth running if the review is cheap and the missed-case cost is high, which is exactly what a decision curve quantifies.

**Problem 2.** A reviewer asks why you did not simply drop patients lost to follow-up. Answer.
*Solution.* Dropping them conditions on being observed, which depends on covariates and on risk, biasing the estimates — the lab's sign reversal is this effect. Censored patients carry the information "event-free until $t$", which the partial likelihood uses through the risk set. Dropping them also shrinks the sample and inflates variance.

**Problem 3.** Your model is calibrated overall but not within a subgroup. What do you report and what do you do?
*Solution.* Report per-group calibration curves and calibration-in-the-large; overall calibration can hide offsetting errors. Options: group-specific recalibration (states explicitly that the model reads differently per group, which may be acceptable or not), a richer model, or more data for that group. Document whichever criterion you met and name the one you traded away.

---

## 43.9 Quiz

**Q1 (single).** A model with Se 0.99 and Sp 0.99 is deployed where prevalence is 0.1 %. PPV is about

- (A) 0.99 (B) 0.50 (C) 0.09 (D) 0.01

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $0.99\times0.001/(0.99\times0.001+0.01\times0.999)=0.09$.
</details>

**Q2 (single).** Isotonic recalibration on held-out data typically

- (A) raises AUROC a lot (B) improves calibration while leaving ranking nearly unchanged (C) lowers AUROC to 0.5 (D) changes nothing

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It is a monotone transform, so ranking is preserved up to ties; the lab shows ECE 0.12 → 0.03.
</details>

**Q3 (single).** Net benefit at threshold $t$ weights a false positive by

- (A) $t$ (B) $1-t$ (C) $t/(1-t)$ (D) $1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** From indifference at $p=t$: $H/B=t/(1-t)$.
</details>

**Q4 (single).** The Cox partial likelihood cancels the baseline hazard because

- (A) it is assumed constant (B) each factor is a conditional probability within the risk set, where $\lambda_0(t_i)$ appears in numerator and denominator (C) it is estimated separately first (D) censoring removes it

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**
</details>

**Q5 (single).** Chest drains predicting pneumothorax is an example of

- (A) class imbalance (B) a label derived from the treatment, i.e. leakage of the clinical decision (C) overfitting to noise (D) miscalibration

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**
</details>

**Q6 (multiple).** Required elements of a clinical prediction paper

- (A) intended use, population and prediction time (B) prevalence in test and deployment settings (C) calibration as well as discrimination (D) external or temporal validation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** TRIPOD+AI asks for all of them.
</details>

**Q7 (multiple).** Given different group prevalences, you cannot simultaneously have

- (A) calibration within groups (B) equal TPR across groups (C) equal FPR across groups (D) any two of these

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C** together are incompatible (unless the classifier is perfect). Any two can hold; the proof is in §43.4.
</details>

**Q8 (multiple).** Biases specific to observational treatment-effect studies

- (A) confounding by indication (B) immortal time bias (C) prevalent-user bias (D) censoring that depends on covariates

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** Target trial emulation is designed to expose all four.
</details>

---

## 43.10 Projects

!!! example "Project 43.1 — A prediction model, reported to standard"
    Using MIMIC-IV or eICU (credentialed access), build a model for a clearly specified task — say, 48-hour in-hospital mortality predicted at 24 hours after admission. Fix the prediction time rigorously and audit every feature for availability at that moment. Report AUROC, auPRC, calibration curve and slope, decision curves over clinically relevant thresholds, and subgroup performance with confidence intervals. Validate temporally (later years) and, if possible, across the two databases. Write the TRIPOD+AI checklist alongside, and include a leakage audit: which features would a metadata-only model exploit, and how well does that model do?

!!! example "Project 43.2 — Survival with competing risks, done right"
    Take a public survival dataset (SEER, SUPPORT) and compare Cox, regularised Cox, random survival forests and a discrete-time neural model. Evaluate with time-dependent AUC, Uno's C and integrated Brier score with inverse-probability-of-censoring weights. Test proportional hazards and show what breaks when it fails. Then redo the analysis as a competing-risks problem (Fine–Gray or cause-specific hazards) and quantify how much Kaplan–Meier overstated risk.

---

## 43.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Models that keep working after deployment** | Drift-aware monitoring, feedback-loop-aware evaluation, trial designs for continuously updated models, PCCP methodology | NEJM AI, Nature Medicine, JAMIA |
| **From prediction to decisions** | Treatment-effect estimation with clinical data, target trial emulation at scale, policy learning with safety constraints | JAMA, Biostatistics, NeurIPS |
| **Multimodal clinical foundation models** | Imaging + notes + labs + waveforms with honest, leakage-controlled benchmarks and subgroup reporting | Nature Medicine, ML4H, CHIL |
| **Fairness that improves outcomes** | Label-bias audits, allocation-aware objectives, prospective evaluation of equity effects | Lancet Digital Health, FAccT |
| **Evidence standards for generative models in care** | Hallucination and harm measurement, clinician-in-the-loop trials, documentation and monitoring frameworks | NEJM AI, Nature Medicine |

---

## 43.12 Summary

* Write the intended use, population, prediction time and outcome before modelling; most failures are decided there.
* Report PPV at the deployment prevalence, calibration alongside discrimination, and decision curves over the thresholds clinicians use.
* Model censoring with partial likelihood; follow-up that depends on covariates can reverse a coefficient's sign.
* Shortcuts and site effects are the norm: external, temporal and prospective validation, plus metadata-only negative controls.
* Fairness claims must name their criterion, because calibration and equal error rates cannot both hold across groups with different prevalence.
