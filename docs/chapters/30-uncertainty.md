# Chapter 30 — Uncertainty, calibration and conformal prediction

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Separate aleatoric from epistemic uncertainty and derive the law-of-total-variance decomposition used by ensembles.
    2. Build uncertainty estimates with deep ensembles, MC dropout and the Laplace approximation, and know their failure modes.
    3. Measure calibration (reliability diagrams, ECE, NLL, Brier, CRPS) and fix it with temperature scaling.
    4. Prove the finite-sample coverage guarantee of split conformal prediction and apply conformalised quantile regression and classification sets.
    5. Use uncertainty for active learning, out-of-distribution detection and decision-making in science.

**Prerequisites:** Chapters 4, 14, 15, 17.

---

## 30.1 Two kinds of uncertainty

* **Aleatoric**: irreducible noise in the data-generating process (measurement noise, intrinsic stochasticity). More data does not reduce it. Modelled by a predictive distribution $p(y\mid\mathbf{x},\boldsymbol\theta)$, e.g. a heteroscedastic Gaussian with mean $\mu_\theta(\mathbf{x})$ and variance $\sigma^2_\theta(\mathbf{x})$ trained by NLL.
* **Epistemic**: uncertainty about the model, from limited data. It shrinks with more data and is large far from the training distribution. Modelled by a distribution over parameters or models.

**Decomposition.** With a posterior (or ensemble) over $\boldsymbol\theta$, the law of total variance gives
$$
\mathrm{Var}(y\mid\mathbf{x})=\underbrace{\mathbb{E}_{\boldsymbol\theta}[\sigma^2_\theta(\mathbf{x})]}_{\text{aleatoric}}+\underbrace{\mathrm{Var}_{\boldsymbol\theta}[\mu_\theta(\mathbf{x})]}_{\text{epistemic}}.
$$
*Proof.* $\mathrm{Var}(y)=\mathbb{E}[y^2]-\mathbb{E}[y]^2$. Conditioning on $\boldsymbol\theta$: $\mathbb{E}[y^2]=\mathbb{E}_\theta[\sigma_\theta^2+\mu_\theta^2]$ and $\mathbb{E}[y]=\mathbb{E}_\theta\mu_\theta$. Subtract: $\mathbb{E}_\theta\sigma^2_\theta+(\mathbb{E}_\theta\mu^2_\theta-(\mathbb{E}_\theta\mu_\theta)^2)$. ∎ For classification, the analogue is the entropy decomposition: total predictive entropy $\mathcal{H}[\bar p]$ = expected entropy $\mathbb{E}_\theta\mathcal{H}[p_\theta]$ (aleatoric) + mutual information $I(y;\boldsymbol\theta\mid\mathbf{x})$ (epistemic; the "BALD" score for active learning).

---

## 30.2 Practical estimators

**Deep ensembles** (Lakshminarayanan et al. 2017). Train $M$ networks from different random initialisations (optionally on bootstrap samples), each predicting $(\mu_m,\sigma^2_m)$; combine as a uniform mixture: mean $\bar\mu=\frac1M\sum\mu_m$, variance $\frac1M\sum(\sigma^2_m+\mu_m^2)-\bar\mu^2$. Simple, strong baseline; captures multiple modes of the posterior that local methods miss. Cost: $M\times$ training and inference. In atomistic ML (Chapter 36), committee disagreement drives active learning of interatomic potentials.

**MC dropout** (Gal & Ghahramani). Keep dropout at test time and average $T$ stochastic passes; interpretable as approximate variational inference with a Bernoulli posterior. Cheap but often underestimates epistemic uncertainty, and the dropout rate controls the uncertainty level as a hyperparameter rather than a learned quantity.

**Laplace approximation** (Chapter 14). Gaussian around the MAP: $\boldsymbol\Sigma=(\nabla^2(-\log p(\boldsymbol\theta\mid\mathcal{D})))^{-1}$. For a network, use the generalised Gauss–Newton (GGN) $J^\top\Lambda J$ plus prior precision, often restricted to the last layer or with Kronecker factorisation (KFAC). Linearised predictive: $f(\mathbf{x})\sim\mathcal{N}(f_{\text{MAP}}(\mathbf{x}),J(\mathbf{x})\boldsymbol\Sigma J(\mathbf{x})^\top)$ — exactly a GP with the (empirical) NTK as kernel (Chapter 28). Post-hoc: no retraining.

**Gaussian processes** (Chapter 15) give principled epistemic uncertainty for small data; scale limits and kernel choice are the price.

**Evidential / distance-aware models** (e.g. SNGP: spectral normalisation plus GP output layer) make uncertainty grow with distance from training data, which ReLU networks do not do by default: far from data, a ReLU network is piecewise linear and becomes **arbitrarily confident** (Hein et al. 2019).

---

## 30.3 Calibration

A classifier is **calibrated** if $P(Y=\hat y\mid\hat p=p)=p$ for all $p$: among predictions made with 80% confidence, 80% are correct.

* **Reliability diagram:** bin predictions by confidence, plot accuracy vs mean confidence per bin.
* **ECE:** $\sum_b\frac{|B_b|}{n}|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)|$. Biased by binning; report with the number of bins, or use adaptive bins.
* **Proper scoring rules:** NLL $-\log p(y)$ and Brier score $\sum_k(p_k-\mathbb{1}[y=k])^2$ are minimised in expectation by the true distribution. *Proof for Brier (binary):* $\mathbb{E}_{y\sim q}[(p-y)^2]=p^2-2pq+q=(p-q)^2+q(1-q)$, minimised at $p=q$. Proper scores reward both calibration and sharpness.
* **Regression:** CRPS $=\int(F(z)-\mathbb{1}[y\le z])^2dz$, interval coverage and width, PIT histograms (values $F(y_i)$ should be uniform).

**Modern networks are overconfident** (Guo et al. 2017): large capacity and NLL training without enough regularisation push logits large.

**Temperature scaling.** Divide logits by a scalar $T>0$, fitted by minimising NLL on a held-out calibration set. It changes confidence but not the argmax (accuracy unchanged), has one parameter (hard to overfit), and is remarkably effective in-distribution. It does **not** fix calibration under distribution shift, where uncertainty typically degrades for all methods (Ovadia et al. 2019); ensembles degrade most gracefully.

---

## 30.4 Conformal prediction

Conformal prediction wraps **any** model to produce prediction sets with a guaranteed coverage, assuming only exchangeability.

**Split conformal regression.**
1. Train a predictor $\hat\mu$ on a training split.
2. On a calibration split of size $n$, compute scores $s_i=|y_i-\hat\mu(\mathbf{x}_i)|$.
3. Let $\hat q$ be the $\lceil(n+1)(1-\alpha)\rceil$-th smallest score.
4. For a new $\mathbf{x}$, output $C(\mathbf{x})=[\hat\mu(\mathbf{x})-\hat q,\hat\mu(\mathbf{x})+\hat q]$.

**Theorem.** If $(\mathbf{x}_i,y_i)_{i=1}^{n+1}$ are exchangeable, then $P(y_{n+1}\in C(\mathbf{x}_{n+1}))\ge1-\alpha$. If scores are almost surely distinct, coverage is also $\le1-\alpha+\frac{1}{n+1}$.
*Proof.*
1. $\hat\mu$ was fitted on separate data, so the scores $s_1,\dots,s_n,s_{n+1}$ are exchangeable (a fixed function applied to exchangeable points).
2. Exchangeability implies the rank of $s_{n+1}$ among the $n+1$ scores is uniform on $\{1,\dots,n+1\}$ (ties broken at random): every ordering is equally likely.
3. $y_{n+1}\in C(\mathbf{x}_{n+1})\iff s_{n+1}\le\hat q=s_{(k)}$, the $k$-th smallest calibration score, with $k=\lceil(n+1)(1-\alpha)\rceil$. Now $s_{n+1}\le s_{(k)}$ holds exactly when fewer than $k$ calibration scores lie below $s_{n+1}$, i.e. when the rank of $s_{n+1}$ among all $n+1$ scores is at most $k$. (If $k>n$, set $\hat q=\infty$; the claim is trivial.)
4. Hence $P=\frac{k}{n+1}\ge1-\alpha$, and $\frac{k}{n+1}<\frac{(n+1)(1-\alpha)+1}{n+1}=1-\alpha+\frac{1}{n+1}$. ∎
The guarantee is **marginal** (averaged over $\mathbf{x}$), finite-sample and distribution-free. Conditional coverage $P(y\in C\mid\mathbf{x})\ge1-\alpha$ for all $\mathbf{x}$ is impossible in general without assumptions.

**Adaptivity.** Absolute residuals give constant-width intervals. Better scores:
* Normalised residuals $|y-\hat\mu|/\hat\sigma(\mathbf{x})$ with a learned scale.
* **Conformalised quantile regression (CQR):** fit quantiles $\hat q_{lo},\hat q_{hi}$; score $s=\max(\hat q_{lo}(\mathbf{x})-y,\;y-\hat q_{hi}(\mathbf{x}))$; interval $[\hat q_{lo}-\hat q,\hat q_{hi}+\hat q]$. Adapts to heteroscedastic noise while keeping the guarantee.
* **Classification sets:** score $1-\hat p_y(\mathbf{x})$ gives sets $\{k:\hat p_k\ge1-\hat q\}$; APS/RAPS scores give more adaptive sets. Set size communicates uncertainty.

**Extensions.** Full/jackknife+/CV+ conformal (no split, more efficient); weighted conformal for covariate shift (weights $\propto$ density ratio); conformal risk control (bound expected loss other than miscoverage); online conformal for time series without exchangeability.

---

## 30.5 Using uncertainty

* **Active learning:** query points with highest epistemic uncertainty (variance, BALD), not aleatoric — noisy points teach little. Standard in building MLIPs and in Bayesian optimisation (Chapter 15).
* **OOD detection:** flag inputs with high epistemic uncertainty or low density; beware that likelihoods of deep generative models can be higher on OOD data (Chapter 22).
* **Selective prediction:** abstain when uncertain; plot risk vs coverage.
* **Science:** propagate model uncertainty into derived quantities (e.g. phase diagrams from MLIP-driven simulations), and report calibrated error bars in papers — reviewers in top journals increasingly ask for them.

---

## 30.6 Code lab

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import make_classification
rng = np.random.default_rng(0)

# 1) Split conformal and CQR on heteroscedastic data: coverage and adaptivity
def gen(n):
    x = rng.uniform(0, 5, n); y = np.sin(2 * x) + (0.1 + 0.3 * x) * rng.normal(size=n)
    return x[:, None], y
Xtr, ytr = gen(2000); Xcal, ycal = gen(1000); Xte, yte = gen(20000)
alpha = 0.1
mu = GradientBoostingRegressor(random_state=0).fit(Xtr, ytr)
s = np.abs(ycal - mu.predict(Xcal)); k = int(np.ceil((len(s) + 1) * (1 - alpha)))
q = np.sort(s)[k - 1]
cov = np.mean(np.abs(yte - mu.predict(Xte)) <= q)
lo = GradientBoostingRegressor(loss="quantile", alpha=alpha / 2, random_state=0).fit(Xtr, ytr)
hi = GradientBoostingRegressor(loss="quantile", alpha=1 - alpha / 2, random_state=0).fit(Xtr, ytr)
sc = np.maximum(lo.predict(Xcal) - ycal, ycal - hi.predict(Xcal)); qc = np.sort(sc)[k - 1]
L, U = lo.predict(Xte) - qc, hi.predict(Xte) + qc
cov_cqr = np.mean((yte >= L) & (yte <= U))
small, large = Xte[:, 0] < 1, Xte[:, 0] > 4
print(f"split conformal: coverage {cov:.3f}, width {2 * q:.2f} everywhere")
print(f"CQR: coverage {cov_cqr:.3f}, mean width for x<1: {np.mean((U - L)[small]):.2f}, for x>4: {np.mean((U - L)[large]):.2f}")
# One calibration draw can land slightly below 0.9: the guarantee is an average over calibration sets (next experiment).
print(f"CQR coverage for x<1: {np.mean(((yte >= L) & (yte <= U))[small]):.3f}, for x>4: {np.mean(((yte >= L) & (yte <= U))[large]):.3f}")

# Coverage over many random calibration sets lies in [1-alpha, 1-alpha+1/(n+1)] on average
covs = []
for _ in range(300):
    Xc, yc = gen(100); Xt, yt = gen(2000)
    sc_ = np.sort(np.abs(yc - mu.predict(Xc))); kk = int(np.ceil(101 * (1 - alpha)))
    covs.append(np.mean(np.abs(yt - mu.predict(Xt)) <= sc_[kk - 1]))
print(f"n_cal=100: mean coverage over 300 repeats {np.mean(covs):.4f}  (theory: between 0.9 and {0.9 + 1 / 101:.4f})")

# 2) Ensemble: epistemic uncertainty grows away from data, aleatoric does not
x = rng.uniform(-2, 2, 60); y = x ** 3 - x + 0.3 * rng.normal(size=60)
grid = np.linspace(-3, 3, 7)
preds = []
for m in range(20):
    idx = rng.integers(0, 60, 60)
    preds.append(np.polyval(np.polyfit(x[idx], y[idx], 5), grid))
preds = np.array(preds)
for g, sd in zip(grid, preds.std(0)):
    print(f"x={g:+.1f}: ensemble (epistemic) std {sd:7.3f}" + ("   <- outside training range" if abs(g) > 2 else ""))

# 3) Calibration: ECE before and after temperature scaling for an overconfident MLP
X, yc = make_classification(n_samples=6000, n_features=20, n_informative=6, n_classes=3, flip_y=0.1, random_state=0)
Xa, ya, Xv, yv, Xb, yb = X[:3000], yc[:3000], X[3000:4500], yc[3000:4500], X[4500:], yc[4500:]
clf = MLPClassifier(hidden_layer_sizes=(256, 256), alpha=0, max_iter=400, random_state=0).fit(Xa, ya)
def logits(M, Z):  # recover pre-softmax scores from the fitted MLP
    h = Z
    for W, b in zip(M.coefs_[:-1], M.intercepts_[:-1]):
        h = np.maximum(h @ W + b, 0)
    return h @ M.coefs_[-1] + M.intercepts_[-1]
def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def ece(p, yy, bins=15):
    conf, pred = p.max(1), p.argmax(1); edges = np.linspace(0, 1, bins + 1); tot = 0
    for a, b in zip(edges[:-1], edges[1:]):
        mk = (conf > a) & (conf <= b)
        if mk.any(): tot += mk.mean() * abs((pred[mk] == yy[mk]).mean() - conf[mk].mean())
    return tot
def nll(p, yy): return -np.mean(np.log(p[np.arange(len(yy)), yy] + 1e-12))
zv, zb = logits(clf, Xv), logits(clf, Xb)
Ts = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
T = Ts[np.argmin([nll(softmax(zv / t), yv) for t in Ts])]
p0, p1 = softmax(zb), softmax(zb / T)
print(f"temperature T = {T:.2f}; accuracy {np.mean(p0.argmax(1) == yb):.3f} -> {np.mean(p1.argmax(1) == yb):.3f}")
print(f"ECE {ece(p0, yb):.3f} -> {ece(p1, yb):.3f};  NLL {nll(p0, yb):.3f} -> {nll(p1, yb):.3f}")
```

---

## 30.7 Worked problems

**Problem 1.** An ensemble of 5 regressors predicts means $(1.0,1.2,0.8,1.1,0.9)$ with variances all $0.04$. Decompose the predictive variance.
*Solution.* Aleatoric $=0.04$. Epistemic $=$ variance of means: mean $1.0$, deviations $(0,0.2,-0.2,0.1,-0.1)$, squares sum $0.10$, divided by 5 gives $0.02$. Total $0.06$.

**Problem 2.** With $n=19$ calibration points and $\alpha=0.1$, which order statistic is $\hat q$, and what is the exact coverage?
*Solution.* $k=\lceil20\times0.9\rceil=18$; coverage $k/(n+1)=18/20=0.90$.

**Problem 3.** Why can a temperature-scaled model still be poorly calibrated on a new hospital's data?
*Solution.* $T$ was fitted to the calibration distribution; under covariate or label shift the relation between logits and correctness changes, and a single global scalar cannot correct input-dependent miscalibration. Weighted conformal prediction (with estimated density ratios) or recalibration on target data is needed.

---

## 30.8 Quiz

**Q1 (single).** Which uncertainty decreases with more training data?

- (A) aleatoric (B) epistemic (C) both equally (D) neither

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Epistemic uncertainty reflects limited knowledge of the model; aleatoric noise is a property of the data-generating process.
</details>

**Q2 (single).** Split conformal prediction guarantees

- (A) conditional coverage for every $\mathbf{x}$ (B) marginal coverage $\ge1-\alpha$ under exchangeability (C) coverage only for Gaussian noise (D) coverage only if the model is correct

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The rank argument needs only exchangeability; conditional coverage is not guaranteed (the lab shows CQR's subgroup coverage close to but not exactly 0.9).
</details>

**Q3 (single).** Temperature scaling changes

- (A) the predicted class (B) the confidence but not the argmax (C) the model weights (D) the training data

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Dividing all logits by $T>0$ preserves their order.
</details>

**Q4 (single).** Far from the training data, a standard ReLU classifier tends to be

- (A) maximally uncertain (B) arbitrarily confident (C) exactly calibrated (D) undefined

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Logits grow linearly along rays, so softmax saturates (Hein et al.).
</details>

**Q5 (single).** For active learning, the most useful acquisition score is usually

- (A) aleatoric variance (B) epistemic uncertainty, e.g. ensemble disagreement or BALD (C) the training loss (D) random

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Points with high irreducible noise teach little about the model.
</details>

**Q6 (multiple).** Proper scoring rules include

- (A) negative log-likelihood (B) Brier score (C) accuracy (D) CRPS

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Accuracy ignores probabilities beyond the argmax, so it is not strictly proper.
</details>

**Q7 (multiple).** The linearised Laplace approximation of a network

- (A) gives a Gaussian predictive with covariance $J\boldsymbol\Sigma J^\top$ (B) is a GP whose kernel is built from the network Jacobian (C) requires retraining from scratch (D) often uses GGN/KFAC Hessian approximations

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** It is post-hoc around the trained MAP.
</details>

**Q8 (multiple).** CQR

- (A) adapts interval width to heteroscedastic noise (B) keeps the finite-sample marginal guarantee (C) needs Gaussian noise (D) uses quantile regressors as base models

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** The guarantee is distribution-free; the lab shows wider intervals where noise is larger.
</details>

---

## 30.9 Projects

!!! example "Project 30.1 — Calibrated uncertainty for an interatomic potential"
    Train an ensemble (or last-layer Laplace) for a machine-learned potential on a small molecular or materials dataset. Assess calibration of force errors (reliability of predicted standard deviations vs true errors), apply conformal prediction to get guaranteed force intervals, and use uncertainty to drive active learning. Show how calibrated error bars propagate into a derived property (e.g. a phonon frequency or diffusion coefficient).

!!! example "Project 30.2 — Conformal prediction under distribution shift"
    For a property-prediction dataset with a natural shift (new chemical scaffolds, new crystal systems, new hospitals), measure how coverage of split conformal degrades. Implement weighted conformal with a learned density-ratio classifier and compare with recalibration on a few target points. Report coverage, width and conditional coverage per group.

---

## 30.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Reliable epistemic uncertainty for large models** | Scalable Laplace, function-space priors, ensembles via low-rank/LoRA members | NeurIPS, ICML, ICLR |
| **Conditional and group coverage** | Localised/Mondrian conformal, conformal with learned partitions, multi-calibration | JRSSB, NeurIPS, COLT |
| **Uncertainty under shift for science** | Weighted conformal, physics-based OOD scores, uncertainty in extrapolative materials discovery | Nature Comms, npj Comput Mater, ICML |
| **Calibrated LLMs** | Verbalised confidence, conformal factuality, abstention | ACL, NeurIPS |

---

## 30.11 Summary

* Total predictive variance = expected aleatoric variance + variance of model means (epistemic).
* Ensembles are a strong baseline; MC dropout is cheap; Laplace is post-hoc and NTK-like; ReLU nets are overconfident far from data.
* Calibration is measured with reliability diagrams, ECE and proper scores; temperature scaling fixes in-distribution miscalibration.
* Conformal prediction gives distribution-free finite-sample coverage via a rank argument; CQR adds adaptivity.
