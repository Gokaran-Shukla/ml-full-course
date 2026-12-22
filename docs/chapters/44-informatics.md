# Chapter 44 — Search, recommendation, forecasting and ML for code

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Derive BM25 from term statistics, build dense retrieval with dual encoders, and combine them; evaluate with nDCG, recall and MRR.
    2. Make retrieval fast with approximate nearest neighbours (IVF, HNSW, product quantisation) and quantify the recall you trade for speed.
    3. Build implicit-feedback recommenders (ALS, BPR, two-tower), correct for position and popularity bias, and avoid the evaluation traps that make papers irreproducible.
    4. Forecast with honest backtesting: strong classical baselines, rolling origins, quantile losses and hierarchical coherence.
    5. Evaluate code models with unbiased pass@k and apply ML to systems problems without losing worst-case guarantees.

**Prerequisites:** Chapters 10, 11, 19, 24, 26, 33.

---

## 44.1 From words to vectors

Sparse representations treat a document as counts over a vocabulary; **TF-IDF** weights a term by its frequency in the document and its rarity in the corpus. Dense representations embed text into $\mathbb R^d$. The two are more related than they look: skip-gram with negative sampling implicitly factorises a shifted pointwise mutual information matrix,
$$
w_i^\top c_j \approx \mathrm{PMI}(i,j)-\log k=\log\frac{\Pr(i,j)}{\Pr(i)\Pr(j)}-\log k,
$$
which is why word vectors capture co-occurrence structure and why truncated SVD of a TF-IDF matrix (latent semantic analysis) is a credible dense baseline — the lab uses exactly that, so the whole pipeline stays in NumPy.

Modern sentence embeddings are trained contrastively (Chapter 24) with in-batch negatives: the InfoNCE objective over (query, positive passage) pairs. Practical details that dominate quality: hard negative mining, the size of the in-batch negative pool, symmetric vs asymmetric encoders for queries and documents, and normalisation (cosine vs inner product).

---

## 44.2 Retrieval

### BM25

From the probabilistic relevance framework, with term frequency $f_{t,d}$, document length $|d|$, average length $\overline{|d|}$, and $n_t$ documents containing $t$:
$$
\mathrm{BM25}(q,d)=\sum_{t\in q}\underbrace{\ln\!\Big(1+\frac{N-n_t+0.5}{n_t+0.5}\Big)}_{\text{IDF}}\cdot\frac{f_{t,d}\,(k_1+1)}{f_{t,d}+k_1\big(1-b+b\frac{|d|}{\overline{|d|}}\big)} .
$$
Two design decisions are visible in the formula. The ratio **saturates**: as $f_{t,d}\to\infty$ the term contribution tends to $\mathrm{IDF}\cdot(k_1+1)$, so repeating a word fifty times is not fifty times the evidence ($k_1\approx1.2$ sets the knee). And $b\approx0.75$ interpolates between no length normalisation ($b=0$) and full normalisation ($b=1$), because long documents match more terms by chance.

BM25 is still the baseline to beat. It fails on **vocabulary mismatch**: a query that uses different words from the document scores zero, no matter how relevant.

### Dense and hybrid retrieval

Dual encoders map query and document separately, so documents are indexed once and retrieval is a nearest-neighbour search; cross-encoders score (query, document) jointly and are far more accurate but must run per candidate, so the standard architecture is **retrieve with a bi-encoder or BM25, then rerank the top 50–200 with a cross-encoder**.

Hybrid systems win because the two signals fail differently. Reciprocal rank fusion needs no score calibration:
$$
\mathrm{RRF}(d)=\sum_{s\in\text{systems}}\frac{1}{\kappa+\mathrm{rank}_s(d)},\qquad \kappa\approx60 .
$$
The lab reproduces the usual pattern: BM25 strong on literal matches, LSA strong under vocabulary mismatch, fusion better than either.

### Approximate nearest neighbours

Exact search over $n$ vectors costs $O(nd)$ per query. Three families:

* **IVF** — cluster into $K$ lists (k-means), probe the $p$ nearest lists. Cost drops by $K/p$; recall drops when the answer sits in an unprobed list.
* **Graph-based (HNSW)** — greedy descent on a navigable small-world graph; the best recall/latency trade-off for memory-resident indexes.
* **Product quantisation** — split a $d$-dimensional vector into $m$ subvectors, quantise each with its own codebook of 256 centroids, store $m$ bytes per vector. Distances are approximated by table lookups: $\|q-x\|^2\approx\sum_{j=1}^{m}\|q^{(j)}-c^{(j)}_{\text{code}_j(x)}\|^2$, precomputing each subspace's $256$ distances once per query.

Always report recall@k *of the approximate index against exact search*, separately from end-task quality: a 0.9-recall index silently caps your retrieval metrics.

### Metrics

With graded relevance $rel_i$ at rank $i$: $\mathrm{DCG@}k=\sum_{i=1}^{k}\frac{2^{rel_i}-1}{\log_2(i+1)}$ and $\mathrm{nDCG@}k=\mathrm{DCG@}k/\mathrm{IDCG@}k$. Use recall@k for the retriever (what the reranker can still fix), nDCG for the final ranking, MRR for known-item search. For RAG, retrieval metrics are necessary but not sufficient: also measure answer groundedness (is every claim supported by a retrieved passage?), and the failure mode where a correct passage is retrieved and the generator still ignores it.

---

## 44.3 Recommendation

Implicit feedback (clicks, plays) has no negatives, only unobserved pairs. Two canonical objectives:

* **Weighted matrix factorisation (ALS)**: minimise $\sum_{u,i}c_{ui}(p_{ui}-x_u^\top y_i)^2+\lambda(\|X\|^2+\|Y\|^2)$ with $p_{ui}=\mathbb 1[r_{ui}>0]$ and confidence $c_{ui}=1+\alpha r_{ui}$. Fixing $Y$, the objective is quadratic in each $x_u$, so
  $$x_u=(Y^\top C_uY+\lambda I)^{-1}Y^\top C_up_u,\qquad Y^\top C_uY=Y^\top Y+\sum_{i:\,r_{ui}>0}(c_{ui}-1)y_iy_i^\top,$$
  where the decomposition makes each update $O(|\text{items of }u|\,d^2)$ rather than $O(n_{\text{items}}d^2)$ — the trick that made implicit ALS practical.
* **BPR**: maximise $\sum\log\sigma(x_u^\top y_i-x_u^\top y_j)$ over observed $i$ and sampled $j$ — a ranking objective rather than a regression one.

Scaling up, **two-tower** models embed user context and item features with neural encoders, trained with sampled softmax and a **logQ correction** $\;s'(u,i)=s(u,i)-\log Q(i)$ that removes the bias from sampling negatives proportionally to popularity. Retrieval then uses ANN over item embeddings, followed by a ranking model.

**Biases you must handle.**

* *Position bias*: users click what they see. With propensity $\pi_i$ of examining position $i$, the inverse-propensity estimator $\hat R=\frac1n\sum \frac{c_i}{\pi_i}$ is unbiased for the relevance-weighted reward, because $\mathbb E[c_i/\pi_i]=\mathbb E[rel_i]$; estimate $\pi$ by result randomisation or intervention harvesting.
* *Popularity bias and feedback loops*: a recommender trained on its own logs reinforces what it already showed. Keep an exploration slice, and evaluate off-policy with IPS/doubly robust estimators (Chapter 29) and clipped weights.
* *Cold start*: content features and meta-learning for new items; do not let a new-item bucket hide in an average.

**Evaluation traps** (this is where most published gains evaporate):

1. **Sampled metrics distort.** Scoring the held-out item against ~100 random negatives inflates every number and compresses differences — in the lab, recall@10 goes from 0.08 to 0.40 for a popularity baseline and 0.39 to 0.84 for ALS, turning a 5× gap into a 2× one; with other model pairs the ordering itself reverses. Rank against the full catalogue.
2. **Temporal leakage.** Leave-one-out splits let the model see the user's future. Split by time.
3. **Weak baselines.** Tuned popularity, item-kNN and ALS are hard to beat; several famous neural results do not survive a tuned ALS comparison.
4. **Offline–online gap.** Offline metrics are a filter, not a verdict; the decision is an A/B test with a pre-registered metric.

---

## 44.4 Forecasting

Start from baselines that are genuinely hard to beat: **seasonal naive** ($\hat y_{t+h}=y_{t+h-m}$), exponential smoothing (ETS), ARIMA, and theta. The M4/M5 competitions showed that simple statistical methods and gradient-boosted trees on calendar and lag features beat most deep models on tabular business series; the winners were ensembles.

**Honest backtesting** uses a **rolling origin**: fit on $[1,T]$, forecast $h$ steps, roll forward, average errors over many origins. Never shuffle time; never standardise using statistics from the future; and never use a feature not computable at forecast time (a lag shorter than the horizon is the classic leak).

**Probabilistic forecasts.** The **pinball (quantile) loss** at level $\tau$,
$$
L_\tau(y,\hat q)=\max\big(\tau(y-\hat q),\,(\tau-1)(y-\hat q)\big),
$$
is minimised by the true $\tau$-quantile: differentiating $\mathbb E[L_\tau]$ gives $-\tau\Pr(Y>\hat q)+(1-\tau)\Pr(Y\le\hat q)=0$, i.e. $\Pr(Y\le\hat q)=\tau$. Averaging over many $\tau$ approximates the CRPS. Report calibration of intervals (does the 80 % interval contain 80 %?) as well as point error.

**Hierarchies.** Forecasts for items, stores and regions must add up. Write the hierarchy as $y=S b$ for bottom-level series $b$; given base forecasts $\hat y$, reconciliation projects them: $\tilde y=S(S^\top W^{-1}S)^{-1}S^\top W^{-1}\hat y$, the generalised-least-squares projection onto the coherent subspace (MinT). Reconciliation usually *improves* accuracy as well as coherence, because it pools information across levels.

**Foundation models for time series** (Chronos, TimesFM, Moirai, Lag-Llama) give useful zero-shot forecasts and are a strong cold-start option, but on well-studied series with history, tuned local models remain competitive; publish both comparisons and watch for benchmark contamination, since these models were pretrained on public datasets.

---

## 44.5 ML for code and systems

**Code models.** Evaluate functional correctness, not text similarity. Generating $n$ samples and counting $c$ correct gives the unbiased estimator
$$
\widehat{\mathrm{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}},
$$
the probability that a random $k$-subset contains at least one correct sample; estimating it as $\mathbb 1[c>0]$ with $n=k$ is high variance, which is why $n\gg k$ is standard. Beyond benchmarks: execution-based evaluation, test generation, repository-level context, and contamination checks (the benchmark may be in the training data).

**Systems.** Learned components appear in query optimisers (cardinality estimation), index structures (a model that predicts a key's position), caching and prefetching, scheduling and congestion control, and compiler heuristics. The engineering rule is to keep a **safety net**: a learned index needs a bounded error with a fallback search; a learned cache policy needs a worst-case bound; a learned optimiser needs a timeout and a classical plan to fall back to. Report tail latency (p99), not just the mean, and measure under distribution shift of the workload.

---

## 44.6 Code lab

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
rng = np.random.default_rng(0)

# ================= 1. retrieval: BM25, LSA and fusion under vocabulary mismatch =================
V, ntopic, ndoc = 600, 30, 1200
topic_words = [rng.choice(V, 40, replace=False) for _ in range(ntopic)]       # each topic's vocabulary
doc_topic = rng.integers(0, ntopic, ndoc)
counts = np.zeros((ndoc, V))
for d in range(ndoc):
    tw = topic_words[doc_topic[d]]
    counts[d, rng.choice(tw[:30], 60)] += 1                                    # the topic's everyday vocabulary
    if rng.random() < 0.15: counts[d, rng.choice(tw[30:], 6)] += 1              # only 15% use its synonyms
    counts[d, rng.choice(V, 25)] += 1                                          # background noise
# queries are phrased with the synonyms plus one everyday word: literal matching sees only 15% of relevant docs
queries = [(t, np.r_[rng.choice(topic_words[t][30:], 3, replace=False), rng.choice(topic_words[t][:30], 1)])
           for t in range(ntopic) for _ in range(4)]
df = (counts > 0).sum(0); idf = np.log(1 + (ndoc - df + 0.5) / (df + 0.5))
dl = counts.sum(1); avgdl = dl.mean(); k1, bpar = 1.2, 0.75
def bm25_scores(q):
    tf = counts[:, q]
    denom = tf + k1 * (1 - bpar + bpar * dl[:, None] / avgdl)
    return (idf[q] * tf * (k1 + 1) / denom).sum(1)
tfidf = counts / np.maximum(dl[:, None], 1) * np.log(ndoc / np.maximum(df, 1))[None, :]
Umat, sv, Vt = np.linalg.svd(tfidf - tfidf.mean(0), full_matrices=False)
Dvec = Umat[:, :64] * sv[:64]                                                  # LSA document vectors
Dn = Dvec / (np.linalg.norm(Dvec, axis=1, keepdims=True) + 1e-9)
proj = Vt[:64].T
def lsa_scores(q):
    qv = np.zeros(V); qv[q] = 1
    e = ((qv / max(len(q), 1)) * np.log(ndoc / np.maximum(df, 1))) @ proj
    return Dn @ (e / (np.linalg.norm(e) + 1e-9))
def ndcg_at(order, rel, kk=10):
    g = rel[order[:kk]]; dcg = np.sum((2 ** g - 1) / np.log2(np.arange(2, kk + 2)))
    ideal = np.sort(rel)[::-1][:kk]; idcg = np.sum((2 ** ideal - 1) / np.log2(np.arange(2, kk + 2)))
    return dcg / idcg if idcg > 0 else 0.0
def recall_at(order, rel, kk=50): return rel[order[:kk]].sum() / rel.sum()
res = {"BM25": [], "LSA": [], "fusion (RRF)": []}
rec50 = {"BM25": [], "LSA": [], "fusion (RRF)": []}
for t, q in queries:
    rel = (doc_topic == t).astype(float)
    sb, sl = bm25_scores(q), lsa_scores(q)
    ob, ol = np.argsort(-sb), np.argsort(-sl)
    rr = np.zeros(ndoc)
    for o in (ob, ol):
        rank = np.empty(ndoc); rank[o] = np.arange(1, ndoc + 1); rr += 1 / (60 + rank)
    of = np.argsort(-rr)
    res["BM25"].append(ndcg_at(ob, rel)); res["LSA"].append(ndcg_at(ol, rel)); res["fusion (RRF)"].append(ndcg_at(of, rel))
    rec50["BM25"].append(recall_at(ob, rel)); rec50["LSA"].append(recall_at(ol, rel)); rec50["fusion (RRF)"].append(recall_at(of, rel))
for nme in res: print(f"{nme:14s} nDCG@10 {np.mean(res[nme]):.3f}   recall@50 {np.mean(rec50[nme]):.3f}")

# product quantisation: memory and speed against exact search
m, nbits = 8, 16                                                               # 8 subvectors, 16 centroids each
sub = np.split(Dn, m, axis=1); codebooks, codes = [], []
for part in sub:
    c = part[rng.choice(len(part), nbits, replace=False)].copy()
    for _ in range(15):
        assign = np.argmin(((part[:, None, :] - c[None]) ** 2).sum(-1), 1)
        for j in range(nbits):
            if np.any(assign == j): c[j] = part[assign == j].mean(0)
    codebooks.append(c); codes.append(np.argmin(((part[:, None, :] - c[None]) ** 2).sum(-1), 1))
codes = np.stack(codes, 1)
rec = []
for t, q in queries[:40]:
    e = lsa_scores(q)                                                          # exact cosine scores
    qv = np.zeros(V); qv[q] = 1
    qe = ((qv / len(q)) * np.log(ndoc / np.maximum(df, 1))) @ proj; qe /= np.linalg.norm(qe) + 1e-9
    qs = np.split(qe, m)
    approx = sum(np.array([qs[j] @ codebooks[j][c] for c in codes[:, j]]) for j in range(m))
    rec.append(len(np.intersect1d(np.argsort(-e)[:10], np.argsort(-approx)[:10])) / 10)
print(f"product quantisation: recall@10 vs exact {np.mean(rec):.2f}, "
      f"{m} bytes/vector against {Dn.shape[1] * 4} bytes for floats")

# ================= 2. recommendation: sampled metrics distort =================
rng = np.random.default_rng(0)
nu, ni, d = 800, 1200, 12
Ufac, Vfac = rng.normal(size=(nu, d)), rng.normal(size=(ni, d))
pop = np.exp(rng.normal(0, 1.2, ni))
R = (rng.random((nu, ni)) < 1 / (1 + np.exp(-(Ufac @ Vfac.T + 1.5 * np.log(pop)[None, :] - 7)))).astype(float)
held = np.full(nu, -1)
for u in range(nu):
    idx = np.flatnonzero(R[u])
    if len(idx) > 2: held[u] = idx[rng.integers(len(idx))]; R[u, held[u]] = 0.0
users = np.flatnonzero(held >= 0); seen = R > 0
def als(Rm, dd=16, reg=0.05, alpha=20.0, iters=12):
    Xu, Yi = rng.normal(0, 0.1, (nu, dd)), rng.normal(0, 0.1, (ni, dd))
    for _ in range(iters):
        for A, Bm, Rr in [(Xu, Yi, Rm), (Yi, Xu, Rm.T)]:
            G = Bm.T @ Bm + reg * np.eye(dd)
            for i in range(len(A)):
                c = alpha * Rr[i]; nz = c > 0
                A[i] = np.linalg.solve(G + (Bm[nz] * c[nz, None]).T @ Bm[nz], (Bm[nz] * (c[nz] + 1)[:, None]).sum(0))
    return Xu, Yi
Xu, Yi = als(R)
S_pop, S_als = np.tile(R.sum(0), (nu, 1)), Xu @ Yi.T
def recall_full(S, kk=10):
    S = np.where(seen, -np.inf, S); top = np.argpartition(-S[users], kk, axis=1)[:, :kk]
    return np.mean([held[u] in top[i] for i, u in enumerate(users)])
def recall_sampled(S, kk=10, nneg=99):
    hits = []
    for u in users:
        cand = rng.choice(ni, nneg + 20, replace=False)
        cand = cand[(cand != held[u]) & (~seen[u][cand])][:nneg]
        sc = np.r_[S[u, held[u]], S[u, cand]]
        hits.append(bool((np.argsort(-sc)[:kk] == 0).any()))
    return np.mean(hits)
print(f"\nrecall@10, full catalogue:   popularity {recall_full(S_pop):.3f}   ALS {recall_full(S_als):.3f}")
print(f"recall@10, 99 sampled negs:  popularity {recall_sampled(S_pop):.3f}   ALS {recall_sampled(S_als):.3f}")

# ================= 3. forecasting: rolling-origin backtest and quantile loss =================
T, m_season = 730, 7
t_idx = np.arange(T)
y = 50 + 0.03 * t_idx + 6 * np.sin(2 * np.pi * t_idx / m_season) + 3 * np.sin(2 * np.pi * t_idx / 365) \
    + rng.normal(0, 2.5, T) + 8 * (rng.random(T) < 0.02)
def features(ix):
    return np.c_[np.ones_like(ix, float), ix % 7 == 0, ix % 7 == 6, np.sin(2 * np.pi * ix / 7),
                 np.cos(2 * np.pi * ix / 7), np.sin(2 * np.pi * ix / 365), np.cos(2 * np.pi * ix / 365), ix / 365.0]
H = 14
errs = {"seasonal naive": [], "ridge on calendar": [], "gradient boosting": []}
pin = {"gradient boosting q10-q90": []}
for origin in range(400, T - H, 20):                                            # rolling origin
    tr_ix, te_ix = t_idx[:origin], t_idx[origin:origin + H]
    ytr, yte = y[:origin], y[origin:origin + H]
    errs["seasonal naive"].append(np.mean(np.abs(y[te_ix - m_season] - yte)))
    Ftr, Fte = features(tr_ix), features(te_ix)
    wls = np.linalg.solve(Ftr.T @ Ftr + 1e-3 * np.eye(Ftr.shape[1]), Ftr.T @ ytr)
    errs["ridge on calendar"].append(np.mean(np.abs(Fte @ wls - yte)))
    gb = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(Ftr, ytr)
    errs["gradient boosting"].append(np.mean(np.abs(gb.predict(Fte) - yte)))
    lo = HistGradientBoostingRegressor(loss="quantile", quantile=0.1, max_iter=200, random_state=0).fit(Ftr, ytr)
    hi = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, max_iter=200, random_state=0).fit(Ftr, ytr)
    ql, qh = lo.predict(Fte), hi.predict(Fte)
    pl = np.mean(np.maximum(0.1 * (yte - ql), -0.9 * (yte - ql)) + np.maximum(0.9 * (yte - qh), -0.1 * (yte - qh)))
    pin["gradient boosting q10-q90"].append((pl, np.mean((yte >= ql) & (yte <= qh))))
print("\nrolling-origin MAE over", len(errs["seasonal naive"]), "origins:")
for nme, v in errs.items(): print(f"  {nme:20s} {np.mean(v):.2f}")
pl = np.array([p[0] for p in pin["gradient boosting q10-q90"]]); cv = np.array([p[1] for p in pin["gradient boosting q10-q90"]])
print(f"  quantile forecasts: mean pinball loss {pl.mean():.2f}, 80% interval covers {cv.mean():.2f} of points")
```

**What you should see.**

*Retrieval.* Only 15 % of each topic's documents contain the synonyms the queries are phrased with, and the split in the numbers is exactly the one you see in production. BM25 wins at the top of the ranking (nDCG@10 ≈ 0.40 against 0.35) because a literal match is strong evidence, but it finds only 20 % of the relevant documents in the top 50, since four fifths of them never use the query's words at all. LSA gives up a little precision and retrieves 33 % — two thirds more of the relevant set — because it sees which words co-occur across the corpus. Fusion keeps nearly all of BM25's top-rank quality (0.398) while lifting recall to 0.28. For a reranked or RAG pipeline recall@50 is the number that bounds everything downstream, which is why hybrid retrieval is standard: the components fail on different queries.

*Quantisation.* Eight bytes per vector in place of 256 bytes of floats, a 32× memory saving, and recall@10 against exact search of roughly 0.4–0.6 with only 16 centroids per subspace. Real systems use 256 centroids per subspace and re-rank the shortlist with exact distances for precisely this reason: the quantised index is a candidate generator, never the final ranking.

*Recommendation.* Against the full catalogue, popularity reaches recall@10 ≈ 0.08 and ALS ≈ 0.39, a fivefold difference. Score the same models against 99 random negatives and the numbers become ≈ 0.40 and ≈ 0.84: both inflate, and the gap shrinks to about twofold. Any paper reporting the sampled version is reporting a different quantity from the one that matters, and the distortion is not a constant factor, so it can and does reorder models.

*Forecasting.* Over 16 rolling origins, the ridge regression on calendar features gives MAE 2.14, gradient boosting 2.68 and seasonal naive 3.10. The flexible learner loses to eight hand-chosen features, because the series really is a trend plus two sinusoids plus noise, and boosting spends its capacity fitting the spikes. That is the M-competition result in miniature, and it is also why a single train/test split is not evidence: across individual origins the ranking changes, and you could report whichever winner you preferred.

The quantile models are the sharper lesson. Their nominal 80 % interval covers only 61 % of future points — nominal coverage is a property of the training data, not a promise about the future, and quantile regression gives no finite-sample guarantee. If you need the interval to mean what it says, calibrate it on held-out data with conformal prediction (Chapter 30), and report empirical coverage beside the pinball loss. A sharp interval covering 61 % is not better than a wide one covering 80 %; only the coverage figure tells you which you are holding.

---

## 44.7 Worked problems

**Problem 1.** Show the pinball loss is minimised at the $\tau$-quantile.
*Solution.* $\mathbb E[L_\tau(Y,q)]=\tau\int_q^\infty (y-q)dF+(1-\tau)\int_{-\infty}^q(q-y)dF$. Differentiating with respect to $q$: $-\tau(1-F(q))+(1-\tau)F(q)=F(q)-\tau$. Setting to zero gives $F(q)=\tau$. The second derivative is $f(q)\ge0$, so it is a minimum. ∎

**Problem 2.** A team reports HR@10 = 0.72 on 100 sampled negatives, up from 0.68. What do you ask?
*Solution.* For full-catalogue metrics, and for the sampling procedure. Sampled metrics compress and can reorder differences (the lab shows a 5× gap turning into 2×), and 0.72 vs 0.68 is well inside the range such distortions produce. Also ask for the split (temporal or leave-one-out), the baselines (tuned ALS, item-kNN, popularity) and the variance over seeds.

**Problem 3.** Your learned cardinality estimator improves mean query latency 20 % but p99 is 3× worse. What do you do?
*Solution.* Keep the classical plan as a fallback and bound the damage: run the learned estimate only when its predicted uncertainty is low, cap plan cost with a timeout, and re-plan with the classical optimiser on timeout. Report p50, p95 and p99 before and after. A mean improvement paid for in the tail is usually a regression in production.

---

## 44.8 Quiz

**Q1 (single).** In BM25, the term-frequency factor saturates because

- (A) of the IDF term (B) $f/(f+k_1(\cdot))$ tends to a constant as $f$ grows (C) documents are normalised to unit length (D) stop words are removed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The contribution tends to $\mathrm{IDF}\cdot(k_1+1)$.
</details>

**Q2 (single).** The standard way to use a cross-encoder is

- (A) to index all documents with it (B) to rerank a shortlist retrieved by BM25 or a bi-encoder (C) to replace the embedding model (D) to compress vectors

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It scores pairs, so it cannot be precomputed per document.
</details>

**Q3 (single).** Product quantisation with $m$ subvectors and 256 centroids stores each vector in

- (A) $m$ bytes (B) $4m$ bytes (C) $256m$ bytes (D) $d$ bytes

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** One byte per subvector code.
</details>

**Q4 (single).** The logQ correction in sampled-softmax two-tower training removes bias from

- (A) position bias (B) sampling negatives proportionally to popularity (C) label noise (D) cold start

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**
</details>

**Q5 (single).** Rolling-origin evaluation exists because

- (A) it is faster (B) a single split gives a high-variance, easily cherry-picked estimate (C) it removes seasonality (D) it allows shuffling

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**
</details>

**Q6 (multiple).** Legitimate parts of a recommender evaluation

- (A) full-catalogue ranking metrics (B) temporal splits (C) tuned popularity/ALS/item-kNN baselines (D) an online A/B test for the final decision

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**
</details>

**Q7 (multiple).** True of hierarchical forecast reconciliation

- (A) it enforces that levels add up (B) MinT is a weighted least-squares projection onto the coherent subspace (C) it often improves accuracy, not just coherence (D) it requires deep models

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
</details>

**Q8 (multiple).** Why pass@k is estimated with $n\gg k$ samples

- (A) $1-\binom{n-c}{k}/\binom{n}{k}$ is unbiased for the probability that $k$ samples contain a correct one (B) using $n=k$ and a 0/1 indicator has high variance (C) it allows reporting several $k$ from one run (D) it makes the benchmark easier

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**
</details>

---

## 44.9 Projects

!!! example "Project 44.1 — A retrieval stack measured end to end"
    On BEIR or MS MARCO, build BM25, a dense bi-encoder (fine-tuned with in-batch and hard negatives), fusion, and a cross-encoder reranker. Report nDCG@10 and recall@100 per dataset, latency and index size, plus ANN recall against exact search at several operating points. Then attach a generator and measure RAG groundedness: how often an answer's claims trace to a retrieved passage, and how often a correct passage is retrieved but ignored. The interesting result is which component the errors actually come from.

!!! example "Project 44.2 — Reproducing a recommender claim"
    Take a published neural recommender with available code. Reproduce it, then evaluate it against tuned ALS, item-kNN and popularity using full-catalogue metrics and a temporal split. Report the same numbers under 100-sampled negatives to quantify the distortion, run several seeds, and write the comparison honestly — including the case where the baseline wins, which is a publishable reproducibility result in its own right.

---

## 44.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Retrieval that reasons** | Multi-hop and query-decomposition retrieval, learned sparse–dense hybrids, end-to-end trained RAG with retrieval supervision | SIGIR, ICLR, TREC |
| **Evaluation of generative search** | Groundedness and attribution metrics, human-aligned judges, contamination-resistant benchmarks | SIGIR, NeurIPS D&B |
| **Breaking recommender feedback loops** | Off-policy learning with exploration guarantees, long-term-value objectives, simulators validated against A/B tests | RecSys, KDD, WWW |
| **Time-series foundation models worth the name** | Contamination-free evaluation, probabilistic calibration, hierarchical and covariate-aware pretraining | ICML, International Journal of Forecasting |
| **Reliable ML in systems** | Bounded-error learned structures, uncertainty-gated fallbacks, tail-latency-aware training | SOSP/OSDI, VLDB, MLSys |

---

## 44.11 Summary

* BM25's saturation and length normalisation make it a baseline that still wins on literal matching; dense retrieval fixes vocabulary mismatch, and hybrids hedge between them.
* ANN indexes trade recall for speed: measure that recall explicitly and re-rank shortlists exactly.
* Implicit-feedback recommenders need bias correction and full-catalogue, time-split evaluation; sampled metrics distort comparisons.
* Forecasting demands rolling-origin backtests, strong classical baselines, quantile losses with coverage, and reconciliation across hierarchies.
* Code models are judged by execution with unbiased pass@k; learned systems components need bounded error and a classical fallback.
