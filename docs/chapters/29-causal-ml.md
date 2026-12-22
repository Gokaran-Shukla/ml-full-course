# Chapter 29 — Causal inference and causal ML

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Define causal effects with potential outcomes and state the assumptions (consistency, exchangeability, positivity) under which they are identifiable.
    2. Read causal DAGs: d-separation, confounders, colliders, mediators; apply the back-door criterion and know the three rules of do-calculus.
    3. Derive and compare estimators: regression adjustment, inverse propensity weighting, doubly robust (AIPW) and double/debiased ML, with proofs of unbiasedness.
    4. Explain how causal structure can be discovered from data (constraint-based, score-based, functional-model methods) and its limits.
    5. Use causal thinking for distribution shift, scientific discovery and fair ML.

**Prerequisites:** Chapters 4, 8, 11, 14.

---

## 29.1 Why causation

Prediction answers "what will I see?"; causation answers "what happens if I **do** something?". A model that predicts hospital mortality from treatment may learn that treated patients die more — because sicker patients are treated. Scientific questions (does a dopant raise $T_c$? does a mutation cause disease?) and decisions (which drug, which policy) are causal.

**Simpson's paradox.** A treatment can be better within every subgroup and worse overall, if the subgroups differ in size between arms and in baseline risk. The data alone cannot say which comparison is correct; the causal structure (is the grouping variable a confounder or a consequence of treatment?) decides. The lab builds an example.

---

## 29.2 Potential outcomes

For unit $i$ and binary treatment $T\in\{0,1\}$, the **potential outcomes** are $Y_i(1),Y_i(0)$. The individual effect $Y_i(1)-Y_i(0)$ is never observed (the **fundamental problem of causal inference**): we see only $Y_i=Y_i(T_i)$. Target the **average treatment effect** $\tau=\mathbb{E}[Y(1)-Y(0)]$ or the conditional effect $\tau(\mathbf{x})=\mathbb{E}[Y(1)-Y(0)\mid\mathbf{X}=\mathbf{x}]$ (CATE).

**Identification assumptions.**
1. **Consistency/SUTVA:** $Y=Y(T)$; no interference between units.
2. **Conditional exchangeability (no unmeasured confounding):** $(Y(0),Y(1))\perp T\mid\mathbf{X}$.
3. **Positivity:** $0<e(\mathbf{x})=P(T=1\mid\mathbf{X}=\mathbf{x})<1$ for all $\mathbf{x}$.

**Theorem (adjustment formula).** Under 1–3, $\mathbb{E}[Y(t)]=\mathbb{E}_\mathbf{X}\big[\mathbb{E}[Y\mid T=t,\mathbf{X}]\big]$.
*Proof.*
1. Tower rule: $\mathbb{E}[Y(t)]=\mathbb{E}_\mathbf{X}[\mathbb{E}[Y(t)\mid\mathbf{X}]]$.
2. Exchangeability: $\mathbb{E}[Y(t)\mid\mathbf{X}]=\mathbb{E}[Y(t)\mid T=t,\mathbf{X}]$.
3. Consistency: on $\{T=t\}$, $Y(t)=Y$, so $=\mathbb{E}[Y\mid T=t,\mathbf{X}]$.
4. Positivity ensures this conditional expectation is defined for every $\mathbf{x}$. ∎
In a randomised experiment, $T\perp(Y(0),Y(1))$ with no $\mathbf{X}$ needed, so $\tau=\mathbb{E}[Y\mid T=1]-\mathbb{E}[Y\mid T=0]$: the difference in means is unbiased.

---

## 29.3 Causal graphs

A **structural causal model (SCM)** assigns each variable $V_j:=f_j(\mathrm{pa}(V_j),U_j)$ with independent noises $U_j$; the graph of parent links is a DAG. An **intervention** $do(T=t)$ replaces $T$'s equation by the constant $t$ (cutting arrows into $T$).

**Three junctions.**
* Chain $A\to B\to C$ and fork $A\leftarrow B\to C$: $A$ and $C$ are dependent, but independent given $B$.
* Collider $A\to B\leftarrow C$: $A$ and $C$ are independent, but **become dependent** given $B$ (or a descendant of $B$). *Example:* talent and luck are independent; among famous people (conditioning on fame) they are negatively correlated. Conditioning on a collider creates **selection bias**.

**d-separation.** A path is blocked by a set $Z$ if it contains a chain/fork node in $Z$, or a collider not in $Z$ with no descendant in $Z$. If all paths between $A$ and $C$ are blocked, then $A\perp C\mid Z$ in every distribution compatible with the DAG (global Markov property).

**Back-door criterion.** A set $Z$ identifies the effect of $T$ on $Y$ if (i) no node in $Z$ is a descendant of $T$, and (ii) $Z$ blocks every path from $T$ to $Y$ that starts with an arrow into $T$. Then
$$
P(y\mid do(t))=\sum_zP(y\mid t,z)P(z).
$$
*Proof sketch.* In the mutilated graph (arrows into $T$ removed), $Z$'s distribution is unchanged by the intervention (condition i), and given $Z$ the remaining association between $T$ and $Y$ flows only along causal paths (condition ii), so $P(y\mid do(t),z)=P(y\mid t,z)$. Average over $P(z)$. ∎
**Good and bad controls.** Adjust for confounders. Do **not** adjust for mediators (blocks part of the effect), colliders or descendants of treatment (opens spurious paths). "Control for everything" is wrong.

**Do-calculus.** Pearl's three rules (insertion/deletion of observations, action/observation exchange, insertion/deletion of actions) are complete: an effect is identifiable from observational data iff the rules can remove all $do$ operators. The **front-door** formula is one consequence: it identifies effects even with unmeasured $T$–$Y$ confounding when a fully mediating, unconfounded variable is observed.

**Instrumental variables.** A variable $Z$ that affects $T$, affects $Y$ only through $T$, and shares no confounder with $Y$. In a linear model $Y=\tau T+U$, $\tau=\mathrm{Cov}(Z,Y)/\mathrm{Cov}(Z,T)$ — because $\mathrm{Cov}(Z,U)=0$.

---

## 29.4 Estimators

Let $\mu_t(\mathbf{x})=\mathbb{E}[Y\mid T=t,\mathbf{X}=\mathbf{x}]$ (outcome model) and $e(\mathbf{x})$ the propensity.

**Regression adjustment (g-formula):** $\hat\tau=\frac1n\sum_i(\hat\mu_1(\mathbf{x}_i)-\hat\mu_0(\mathbf{x}_i))$. Biased if $\hat\mu$ is misspecified.

**Inverse propensity weighting.** $\hat\tau_{IPW}=\frac1n\sum_i\left(\frac{T_iY_i}{e(\mathbf{x}_i)}-\frac{(1-T_i)Y_i}{1-e(\mathbf{x}_i)}\right)$.
*Unbiasedness.* $\mathbb{E}\left[\frac{TY}{e(\mathbf{X})}\right]=\mathbb{E}\left[\frac{\mathbb{E}[TY(1)\mid\mathbf{X}]}{e(\mathbf{X})}\right]$ (consistency: $TY=TY(1)$) $=\mathbb{E}\left[\frac{P(T=1\mid\mathbf{X})\mathbb{E}[Y(1)\mid\mathbf{X}]}{e(\mathbf{X})}\right]$ (exchangeability) $=\mathbb{E}[Y(1)]$. Same for the control term. Weighting creates a pseudo-population in which treatment is independent of $\mathbf{X}$. **Weakness:** high variance when $e$ is near 0 or 1 (practical positivity violations); trim or stabilise weights.

**Doubly robust (AIPW).**
$$
\hat\tau_{DR}=\frac1n\sum_i\Big[\hat\mu_1(\mathbf{x}_i)-\hat\mu_0(\mathbf{x}_i)+\frac{T_i(Y_i-\hat\mu_1(\mathbf{x}_i))}{\hat e(\mathbf{x}_i)}-\frac{(1-T_i)(Y_i-\hat\mu_0(\mathbf{x}_i))}{1-\hat e(\mathbf{x}_i)}\Big].
$$
*Double robustness (treated arm).* $\mathbb{E}\left[\hat\mu_1+\frac{T(Y-\hat\mu_1)}{\hat e}\right]-\mathbb{E}Y(1)=\mathbb{E}\left[(\mu_1-\hat\mu_1)\left(\frac{e}{\hat e}-1\right)\right]$ (condition on $\mathbf{X}$: $\mathbb{E}[T(Y-\hat\mu_1)\mid\mathbf{X}]=e(\mu_1-\hat\mu_1)$; then $\hat\mu_1+e(\mu_1-\hat\mu_1)/\hat e-\mu_1=(\mu_1-\hat\mu_1)(e/\hat e-1)$). The bias is a **product** of the two errors: zero if either the outcome model or the propensity is correct, and second-order small if both are merely good.

**Double/debiased ML (Chernozhukov et al. 2018).** Use flexible ML (forests, boosting, nets) for the nuisances $\mu_t,e$ — but (1) use the AIPW (Neyman-orthogonal) score, so first-order nuisance errors cancel, and (2) use **cross-fitting**: fit nuisances on folds $\neq k$, evaluate the score on fold $k$, average. Then $\sqrt n(\hat\tau-\tau)\to\mathcal{N}(0,\sigma^2)$ as long as nuisance errors are $o(n^{-1/4})$ — **valid confidence intervals with ML nuisances**. Without orthogonality, regularisation bias of the ML model leaks into $\hat\tau$.

**Partially linear model** (common DML form): $Y=\tau T+g(\mathbf{X})+\varepsilon$, $T=m(\mathbf{X})+\nu$. Residualise: $\tilde Y=Y-\hat{\mathbb{E}}[Y\mid\mathbf{X}]$, $\tilde T=T-\hat m(\mathbf{X})$; regress $\tilde Y$ on $\tilde T$: $\hat\tau=\sum\tilde T\tilde Y/\sum\tilde T^2$ (Frisch–Waugh–Lovell with ML).

**Heterogeneous effects.** T-learner (separate models per arm), S-learner (one model with $T$ as input), X-learner, R-learner (minimise $\sum[(\tilde Y-\tau(\mathbf{x})\tilde T)^2]$), causal forests (honest splits, valid intervals).

**Sensitivity analysis.** No-unmeasured-confounding is untestable. Report how strong an unmeasured confounder would have to be to overturn the conclusion (E-values, Rosenbaum bounds, omitted-variable-bias bounds).

---

## 29.5 Causal discovery

Learn the DAG from data.
* **Constraint-based (PC algorithm).** Start from a complete undirected graph; remove an edge $A-C$ if some set $S$ makes $A\perp C\mid S$; orient colliders $A\to B\leftarrow C$ when $A,C$ are non-adjacent and $B\notin S$; propagate orientations. Output: a Markov equivalence class (graphs with the same independences — e.g. chains and forks are indistinguishable from independences alone, colliders are not).
* **Score-based (GES), continuous optimisation (NOTEARS)**: maximise a penalised likelihood over DAGs, with acyclicity written as $\mathrm{tr}(e^{W\circ W})-d=0$, a smooth constraint enabling gradient methods.
* **Functional-model methods.** With additional assumptions the direction becomes identifiable from observational data: linear non-Gaussian noise (LiNGAM: in the causal direction the residual is independent of the cause, in the anti-causal direction it is not), additive-noise models with nonlinearity.
* **Interventions** (experiments, gene knockouts) resolve equivalence classes; active experimental design picks the most informative interventions.
* Caveat: discovery from purely observational data is fragile (faithfulness violations, hidden confounders, finite-sample CI tests). Benchmarks on real systems (e.g. gene perturbation screens) show modest performance; this is an open research area.

---

## 29.6 Causality and machine learning

* **Distribution shift.** Causal mechanisms are often stable across environments while spurious correlations are not. Invariant risk minimisation and invariant causal prediction exploit this: find features whose relation to $Y$ is the same in all training environments.
* **Fairness.** Counterfactual fairness asks whether a decision would change had a protected attribute been different, with effects through permitted paths allowed.
* **Science.** Causal ML for observational materials and biomedical data (e.g. which synthesis parameters cause better yield; which genes regulate which), climate attribution, and perturbation-response prediction (single-cell, Chapter 41).
* **Reinforcement learning and recommender systems.** Off-policy evaluation is causal inference with IPW/DR estimators (Chapter 25).

---

## 29.7 Code lab

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
rng = np.random.default_rng(0)

# 1) Simpson's paradox: severity S confounds treatment T and recovery Y
n = 200000
S = rng.random(n) < 0.5                                    # severe cases
T = rng.random(n) < np.where(S, 0.8, 0.2)                 # severe patients are treated more
pY = 0.3 + 0.4 * (~S) + 0.1 * T                            # treatment helps by +0.1 in both groups
Y = rng.random(n) < pY
naive = Y[T].mean() - Y[~T].mean()
strata = [Y[T & (S == s)].mean() - Y[~T & (S == s)].mean() for s in [False, True]]
adjusted = sum((S == s).mean() * d for s, d in zip([False, True], strata))
print(f"naive difference {naive:+.3f};  within mild {strata[0]:+.3f}, severe {strata[1]:+.3f};  adjusted {adjusted:+.3f} (true +0.100)")

# 2) Nonlinear confounding: compare estimators of the ATE (true tau = 2)
n = 4000
X = rng.normal(size=(n, 5))
e = 1 / (1 + np.exp(-(1.5 * np.sin(2 * X[:, 0]) + X[:, 1] ** 2 - 1)))
T = (rng.random(n) < e).astype(int)
g = 3 * np.sin(2 * X[:, 0]) + 2 * X[:, 1] ** 2 + X[:, 2]
Y = 2.0 * T + g + rng.normal(size=n)

print(f"naive difference in means: {Y[T == 1].mean() - Y[T == 0].mean():.3f}")
lin = LinearRegression().fit(np.c_[T, X], Y)
print(f"linear regression adjustment: {lin.coef_[0]:.3f}")

# Cross-fitted nuisances (2 folds) with gradient boosting, then IPW, AIPW and partially-linear DML
folds = rng.permutation(n) % 2
mu0, mu1, eh, mY = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
for k in [0, 1]:
    tr, te = folds != k, folds == k
    m0 = GradientBoostingRegressor(random_state=0).fit(X[tr & (T == 0)], Y[tr & (T == 0)])
    m1 = GradientBoostingRegressor(random_state=0).fit(X[tr & (T == 1)], Y[tr & (T == 1)])
    pc = GradientBoostingClassifier(random_state=0).fit(X[tr], T[tr])
    my = GradientBoostingRegressor(random_state=0).fit(X[tr], Y[tr])
    mu0[te], mu1[te] = m0.predict(X[te]), m1.predict(X[te])
    eh[te] = np.clip(pc.predict_proba(X[te])[:, 1], 0.02, 0.98); mY[te] = my.predict(X[te])
ipw = np.mean(T * Y / eh - (1 - T) * Y / (1 - eh))
score = mu1 - mu0 + T * (Y - mu1) / eh - (1 - T) * (Y - mu0) / (1 - eh)
aipw, se = score.mean(), score.std() / np.sqrt(n)
rT, rY = T - eh, Y - mY
dml = np.sum(rT * rY) / np.sum(rT ** 2)
print(f"IPW {ipw:.3f}   AIPW {aipw:.3f} +/- {1.96 * se:.3f}   partially-linear DML {dml:.3f}   (true 2.000)")

# 3) Collider bias: independent A, C become correlated after selecting on B = A + C + noise
A, C = rng.normal(size=100000), rng.normal(size=100000)
B = A + C + 0.5 * rng.normal(size=100000)
sel = B > 1.5
print(f"corr(A,C) overall {np.corrcoef(A, C)[0, 1]:+.3f};  among selected B>1.5: {np.corrcoef(A[sel], C[sel])[0, 1]:+.3f}")

# 4) LiNGAM idea: with non-Gaussian noise, the residual is independent of the cause only in the true direction
xc = rng.uniform(-1, 1, 20000); yc = 0.8 * xc + 0.4 * rng.uniform(-1, 1, 20000)
def dep(a, b):  # residual of b on a, then a simple higher-order dependence measure
    r = b - np.polyfit(a, b, 1)[0] * a
    return abs(np.corrcoef(a ** 2, r ** 2)[0, 1])
print(f"dependence(cause, residual): x->y {dep(xc, yc):.3f}   y->x {dep(yc, xc):.3f}  (smaller = causal direction)")
```

---

## 29.8 Worked problems

**Problem 1.** In the DAG $X\to T\to M\to Y$, $X\to Y$, $T\to Y$, which sets identify the total effect of $T$ on $Y$?
*Solution.* Back-door paths from $T$: $T\leftarrow X\to Y$. $\{X\}$ blocks it and contains no descendant of $T$: valid. $\{X,M\}$ is invalid because $M$ is a descendant (mediator) — it removes the indirect effect. $\varnothing$ is invalid (confounding by $X$).

**Problem 2.** Show that IPW estimates are exactly the difference in means under a randomised trial with $e=1/2$.
*Solution.* $\hat\tau=\frac1n\sum(2T_iY_i-2(1-T_i)Y_i)=\frac{2}{n}(\sum_{T=1}Y-\sum_{T=0}Y)$; with $n_1\approx n_0\approx n/2$ this is $\bar Y_1-\bar Y_0$ (exactly if the arms are balanced; the stabilised/Hájek version normalises by the sum of weights and is exactly the difference in means).

**Problem 3.** Derive the IV estimator in the linear model $T=\alpha Z+V$, $Y=\tau T+U$, with $\mathrm{Cov}(Z,U)=\mathrm{Cov}(Z,V)=0$ but $\mathrm{Cov}(U,V)\neq0$.
*Solution.* $\mathrm{Cov}(Z,Y)=\tau\mathrm{Cov}(Z,T)+\mathrm{Cov}(Z,U)=\tau\mathrm{Cov}(Z,T)$, and $\mathrm{Cov}(Z,T)=\alpha\mathrm{Var}(Z)\ne0$ if $\alpha\ne0$. So $\tau=\mathrm{Cov}(Z,Y)/\mathrm{Cov}(Z,T)$. OLS of $Y$ on $T$ is biased by $\mathrm{Cov}(T,U)/\mathrm{Var}(T)=\mathrm{Cov}(V,U)/\mathrm{Var}(T)$.

---

## 29.9 Quiz

**Q1 (single).** The fundamental problem of causal inference is that

- (A) samples are small (B) for each unit only one potential outcome is observed (C) treatments are binary (D) outcomes are noisy

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Individual effects $Y_i(1)-Y_i(0)$ are never directly observed; we rely on assumptions to identify averages.
</details>

**Q2 (single).** Conditioning on a collider

- (A) removes confounding (B) can create a spurious association between its causes (C) has no effect (D) identifies the effect by the front-door formula

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The lab shows independent $A,C$ acquiring correlation $\approx-0.5$ after selecting on $B$.
</details>

**Q3 (single).** The AIPW estimator is consistent if

- (A) both nuisance models are correct (B) at least one of the outcome model and the propensity model is correct (C) neither is correct (D) only if the treatment is randomised

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The bias equals $\mathbb{E}[(\mu-\hat\mu)(e/\hat e-1)]$, zero when either factor vanishes.
</details>

**Q4 (single).** Cross-fitting in double ML is used to

- (A) speed up training (B) avoid overfitting bias from evaluating the score on data used to fit nuisances (C) estimate the propensity exactly (D) remove the need for positivity

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Own-observation overfitting correlates nuisance errors with the noise, breaking the $\sqrt n$ asymptotics.
</details>

**Q5 (single).** From observational independences alone, the PC algorithm can distinguish

- (A) $A\to B\to C$ from $A\leftarrow B\leftarrow C$ (B) a collider $A\to B\leftarrow C$ from a chain $A\to B\to C$ (C) a chain from a fork (D) the direction of every edge

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Chains and forks imply the same independences; the collider implies $A\perp C$ marginally but not given $B$, a different pattern.
</details>

**Q6 (multiple).** Which are valid identification assumptions for the adjustment formula?

- (A) consistency (B) conditional exchangeability given $\mathbf{X}$ (C) positivity (D) the outcome is Gaussian

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** No distributional assumption on $Y$ is needed.
</details>

**Q7 (multiple).** Bad controls for estimating the total effect of $T$ on $Y$ include

- (A) a mediator on the path $T\to M\to Y$ (B) a common effect of $T$ and $Y$ (C) a pre-treatment common cause of $T$ and $Y$ (D) a descendant of the treatment

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** (C) is a confounder and should be adjusted for.
</details>

**Q8 (multiple).** About IPW

- (A) it is unbiased with the true propensity (B) it can have very high variance when propensities approach 0 or 1 (C) it needs no positivity (D) weight trimming trades bias for variance

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Positivity is essential: weights $1/e$ explode where $e\to0$.
</details>

---

## 29.10 Projects

!!! example "Project 29.1 — Causal effects of synthesis parameters"
    Using a public materials synthesis or process dataset (or a simulator you build with known ground truth), draw a causal DAG with domain knowledge, identify adjustment sets, and estimate the effect of one controllable parameter on a property with regression adjustment, AIPW and DML. Perform a sensitivity analysis to unmeasured confounding and design one experiment that would resolve the remaining uncertainty.

!!! example "Project 29.2 — Benchmarking causal discovery on a known system"
    Simulate a gene-regulatory or chemical-reaction network as an SCM with nonlinear mechanisms. Compare PC, a score-based method, NOTEARS-style continuous optimisation and an additive-noise method on observational data, then add interventional data. Report structural Hamming distance and orientation accuracy versus sample size, and analyse failure modes (hidden confounders, cycles from feedback).

---

## 29.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Causal discovery that works on real systems** | Combining interventions, priors from domain knowledge, foundation models for structure | NeurIPS, UAI, Nature Methods |
| **Causal representation learning** | Identifiability of latent causal variables from high-dimensional data (images, simulations) | ICML, CLeaR, JMLR |
| **Effects with high-dimensional treatments** | Molecules, materials compositions or text as treatments; causal embeddings | NeurIPS, AISTATS |
| **Causal ML for science** | Perturbation-response prediction, observational climate and materials data with physical constraints | Nature Comms, PNAS, NeurIPS |

---

## 29.12 Summary

* Causal effects are defined by potential outcomes; identification needs consistency, exchangeability and positivity.
* DAGs reveal confounders, mediators and colliders; the back-door criterion and do-calculus tell what to adjust for.
* AIPW and double ML give doubly robust, valid inference with flexible ML nuisances; IPW alone can be unstable.
* Causal discovery is possible under assumptions or with interventions, and causal invariance helps under distribution shift.
