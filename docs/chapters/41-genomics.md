# Chapter 41 — Genomics, regulatory DNA and single-cell biology

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Translate the biology you need — genes, regulation, chromatin, RNA-seq, single-cell assays, variants — into learning problems with well-posed inputs and labels.
    2. Derive the position weight matrix log-odds score, show that scanning it *is* a convolution with max-pooling, and train a filter that recovers a planted motif.
    3. Build and evaluate deep models of regulatory DNA, and interpret them with in-silico mutagenesis for variant effect prediction.
    4. Analyse single-cell count data: negative-binomial noise, normalisation, PCA, clustering, and batch effects that otherwise masquerade as biology.
    5. Avoid the failures that sink genomics papers: composition shortcuts, homology leakage, double dipping, class imbalance and batch confounding.

**Prerequisites:** Chapters 9, 10, 14, 17, 19, 33.

---

## 41.1 The biology you actually need

DNA is a string over $\{A,C,G,T\}$, about $3\times10^9$ letters in a human genome, read in two complementary strands. **Genes** are transcribed into RNA; protein-coding RNAs are translated into proteins (Chapter 42). Most of the genome is non-coding, and much of it is **regulatory**: promoters next to genes, enhancers up to a megabase away, insulators and silencers. **Transcription factors** (TFs) bind short, degenerate sequence **motifs** (6–20 bp); their binding, together with chromatin state (nucleosome positioning, DNA methylation, histone marks), determines how much each gene is expressed in each cell type.

Measurements that become datasets:

| Assay | What it measures | Typical ML target |
|---|---|---|
| ChIP-seq / CUT&RUN | where a TF or histone mark sits | binary peak per genomic window |
| ATAC-seq / DNase-seq | open (accessible) chromatin | accessibility per window, per cell type |
| RNA-seq (bulk) | transcript abundance | expression level, differential expression |
| scRNA-seq | per-cell counts, thousands of genes | cell type, state, trajectory |
| Hi-C / Micro-C | 3D contacts | contact maps, loop calling |
| MPRA / STARR-seq | activity of thousands of synthetic sequences | regression on sequence |
| GWAS / eQTL | variants associated with traits or expression | variant effect prediction, fine-mapping |

Two structural facts drive methodology. First, the **genome is one object**: nearby windows are correlated and paralogous regions are near-duplicates, so random splits leak. Split by **chromosome**, and for cross-species or gene-family work, by homology cluster. Second, **positives are rare**: a TF binds maybe $10^4$ of $10^6$ windows, so accuracy is meaningless and auPRC with an explicit positive rate is the honest metric (Chapter 9).

---

## 41.2 Motifs: PWMs are convolutions

Model a motif of length $k$ by per-position base probabilities $p_{j,b}$ and the background by $q_b$. For a window $x_{1:k}$, assuming independence across positions,
$$
\text{score}(x)=\log\frac{\Pr(x\mid \text{motif})}{\Pr(x\mid \text{background})}
=\log\prod_{j=1}^{k}\frac{p_{j,x_j}}{q_{x_j}}
=\sum_{j=1}^{k}\underbrace{\log\frac{p_{j,x_j}}{q_{x_j}}}_{W_{j,x_j}} .
$$
So the log-odds is **additive across positions**: with a one-hot encoding $X\in\{0,1\}^{L\times4}$, the score at offset $t$ is $\sum_{j}\sum_b W_{j,b}X_{t+j,b}$ — exactly a 1-D convolution of $X$ with kernel $W$. Asking "is the motif present anywhere?" takes the maximum over offsets: **max-pooling**. A convolutional layer with max-pooling is therefore a *learnable set of PWM scanners*, which is why CNNs were the natural first architecture for regulatory genomics, and why their first-layer filters can be read as motifs and compared with databases (JASPAR, HOCOMOCO) by tools such as TOMTOM.

Two consequences used throughout:

* **Information content** of column $j$: $\mathrm{IC}_j = 2+\sum_b p_{j,b}\log_2 p_{j,b}$ bits (2 bits = fully determined, 0 bits = uniform). Sequence logos plot letters with heights $p_{j,b}\mathrm{IC}_j$.
* **Shift and strand ambiguity**: a learned filter recovers a motif only up to an offset and possibly as its reverse complement, since both strands are bound. Compare motifs by the best alignment over shifts and strand — the lab does this, and finds its filter shifted by one base.

**Reverse-complement equivariance.** A sensible model satisfies $f(x)=f(\mathrm{rc}(x))$. Enforce it by scanning both strands with the same filters and pooling, or by averaging predictions over the two strands. Models without it give two different answers for the same biology.

---

## 41.3 Deep models of regulatory DNA

The lineage: **DeepBind/Basset/DeepSEA** (CNN on 0.5–1 kb windows, multi-task over hundreds of ChIP/DNase tracks) → **Basenji/Enformer** (dilated convolutions and transformers over 100 kb–200 kb inputs to capture distal enhancers, predicting binned coverage profiles) → **Borzoi**-style models predicting RNA-seq coverage, splicing and polyadenylation. Key design choices:

* **Receptive field** must cover the regulatory distance you care about; dilated convolutions grow it exponentially with depth, attention makes it global but quadratic in length.
* **Output heads** are many tracks at once (multi-task), often Poisson or multinomial likelihoods on coverage rather than squared error, because the data are counts.
* **Augmentation**: reverse complement and small shifts; they encode real symmetries.
* **Evaluation**: correlation *across genes held out by chromosome*, and crucially correlation *across individuals* for personal-genome prediction — a model can score well across genes while explaining almost none of the variation between people, a published failure mode worth knowing before you claim variant effect prediction.

**DNA language models** (DNABERT, Nucleotide Transformer, GENA-LM, Evo) pretrain on genomes with masked or autoregressive objectives. They help most where labelled data are scarce and in cross-species transfer; on well-resourced regulatory tasks, supervised CNNs with good augmentation remain competitive. Report both.

---

## 41.4 Variant effect prediction

A variant changes one or a few letters. Given a sequence model $f$, the predicted effect is the difference between alleles:
$$
\Delta(\text{variant}) = f(x_{\text{alt}})-f(x_{\text{ref}}),
$$
evaluated with the variant centred in the window, averaged over strands and small shifts. **In-silico mutagenesis** (ISM) applies this to every position and base, giving an $L\times4$ importance map; it is model-agnostic, costs $3L$ forward passes, and is the interpretation method of record in genomics (gradient × input and DeepLIFT/DeepSHAP are cheaper approximations; Chapter 31).

Benchmarks and traps:

* **eQTL / MPRA / saturation mutagenesis** provide measured effects; correlate predictions with them.
* **Linkage disequilibrium** means the causal variant is correlated with many neighbours; a model that "predicts" an associated variant may just be predicting its haplotype. Use fine-mapped sets and report performance within LD blocks.
* **Coding variants** are a different problem: structure- and conservation-based models (AlphaMissense, ESM-based scores, Chapter 42) predict pathogenicity; beware that ClinVar labels are themselves partly derived from such predictors — circularity inflates reported accuracy.
* **Calibration** matters clinically: report calibrated probabilities and the operating point, not only AUC (Chapter 30).

---

## 41.5 Single-cell data

Each cell gives a vector of counts over genes, with heavy technical noise. Counts are well modelled by a **negative binomial**, which arises as a Gamma–Poisson mixture: if $\lambda\sim\mathrm{Gamma}(r,\theta)$ (shape $r$, scale $\theta$) and $k\mid\lambda\sim\mathrm{Poisson}(\lambda)$, then
$$
\Pr(k)=\int_0^\infty \frac{\lambda^ke^{-\lambda}}{k!}\frac{\lambda^{r-1}e^{-\lambda/\theta}}{\Gamma(r)\theta^{r}}d\lambda
=\frac{\Gamma(k+r)}{k!\,\Gamma(r)}\left(\frac{\theta}{1+\theta}\right)^{k}\left(\frac{1}{1+\theta}\right)^{r},
$$
using $\int_0^\infty\lambda^{k+r-1}e^{-\lambda(1+1/\theta)}d\lambda=\Gamma(k+r)(1+1/\theta)^{-(k+r)}$. With mean $\mu=r\theta$ the variance is $\mu+\mu^2/r$: **overdispersion** relative to Poisson. This is why scVI and friends use an NB (or zero-inflated NB) likelihood instead of Gaussian noise on log counts.

A standard pipeline, and what each step is for:

1. **Quality control** — drop cells with few genes or high mitochondrial fraction (dying cells), and detect doublets.
2. **Normalisation** — divide by library size (counts per 10 000) because sequencing depth varies by an order of magnitude, then $\log(1+x)$ to stabilise variance.
3. **Feature selection** — highly variable genes.
4. **PCA** to 20–50 components, then a $k$-NN graph, then **Leiden** community detection; UMAP only for display.
5. **Batch integration** — Harmony, BBKNN, Scanorama, or scVI with a batch covariate.
6. **Annotation** — marker genes, label transfer from references.

**Batch effects usually dominate.** In the lab, clustering after a textbook normalisation recovers *batches*, not cell types (ARI 0.16 against type, 0.76 against batch); a one-line per-batch centring of the PCA space restores the biology (ARI 0.98). Any claim of a "novel cell population" must survive integration and, better, replication in an independent sample.

**Double dipping.** Clustering cells and then testing marker genes *on the same data* inflates significance: the clustering chose the genes that separate the groups, so the test is conditioned on the hypothesis. Fixes: split cells, use selective-inference corrections (e.g. tests for post-clustering differential expression), or validate markers in held-out samples.

**Trajectories and velocity** (pseudotime, RNA velocity) rest on assumptions — a tree-like topology, constant splicing kinetics — that are often violated; treat their directions as hypotheses and verify with time-course or lineage-tracing data.

---

## 41.6 Code lab

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, adjusted_rand_score
rng = np.random.default_rng(0)
B = "ACGT"; IDX = {b: i for i, b in enumerate(B)}

# ---------------- regulatory sequences with a planted motif ----------------
CONS = "AGATAAGA"; k = len(CONS)
pwm = np.full((k, 4), 0.05)
for j, c in enumerate(CONS): pwm[j, IDX[c]] = 0.85
pwm /= pwm.sum(1, keepdims=True)
L, N = 200, 1500
def background(n, gc):
    p = np.array([(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]); return rng.choice(4, size=(n, L), p=p)
def plant(seqs):
    out, where = seqs.copy(), np.zeros(len(seqs), int)
    for i in range(len(out)):
        p = rng.integers(0, L - k); where[i] = p
        out[i, p:p + k] = [rng.choice(4, p=pwm[j]) for j in range(k)]
    return out, where
pos, pos_at = plant(background(N, 0.55))          # motif-bearing, and GC-richer
neg_gc = background(N, 0.40)                      # naive negatives: different composition
neg_matched = np.array([rng.permutation(s) for s in pos])   # composition-matched controls

def kmer_feats(S, kk=4):
    pw = 4 ** np.arange(kk); F = np.zeros((len(S), 4 ** kk))
    for i, s in enumerate(S):
        F[i] = np.bincount(np.array([s[j:j + kk] @ pw for j in range(L - kk + 1)]), minlength=4 ** kk)
    return F
Fp, Fg, Fm = kmer_feats(pos), kmer_feats(neg_gc), kmer_feats(neg_matched)
def fit_eval(Fneg, name):
    clf = LogisticRegression(max_iter=2000).fit(np.vstack([Fp[:1000], Fneg[:1000]]), np.r_[np.ones(1000), np.zeros(1000)])
    yte = np.r_[np.ones(500), np.zeros(500)]
    own = roc_auc_score(yte, clf.predict_proba(np.vstack([Fp[1000:], Fneg[1000:]]))[:, 1])
    matched = roc_auc_score(yte, clf.predict_proba(np.vstack([Fp[1000:], Fm[1000:]]))[:, 1])
    top = np.argsort(clf.coef_[0])[::-1][:3]
    print(f"{name}: AUC on its own negatives {own:.3f} | AUC vs composition-matched {matched:.3f} | "
          f"top 4-mers {['' .join(B[(t // 4 ** d) % 4] for d in range(4)) for t in top]}")
fit_eval(Fg, "composition-mismatched negatives")
fit_eval(Fm, "composition-matched negatives   ")

# ---------------- a single convolutional filter trained by hand = a learned PWM ----------------
def onehot(S):
    X = np.zeros((len(S), L, 4)); X[np.arange(len(S))[:, None], np.arange(L)[None], S] = 1; return X
Xtr = onehot(np.vstack([pos[:1000], neg_matched[:1000]])); ytr = np.r_[np.ones(1000), np.zeros(1000)]
Xte = onehot(np.vstack([pos[1000:], neg_matched[1000:]])); yte = np.r_[np.ones(500), np.zeros(500)]
beta, P = 2.0, L - k + 1
def pooled(X, W):                                  # soft max-pool over offsets: log-sum-exp/beta
    s = np.zeros((len(X), P))
    for j in range(k): s += X[:, j:j + P, :] @ W[j]
    s *= beta; m = s.max(1, keepdims=True); w = np.exp(s - m); Z = w.sum(1, keepdims=True)
    return (m[:, 0] + np.log(Z[:, 0])) / beta, w / Z
W, a, b = rng.normal(0, 0.1, (k, 4)), 1.0, 0.0
state = {n: [0.0, 0.0] for n in "Wab"}
def adam(p, g, n, t, lr=0.05):
    m, v = state[n]; m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g ** 2; state[n] = [m, v]
    return p - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
for t in range(1, 501):
    sp, wts = pooled(Xtr, W); pr = 1 / (1 + np.exp(-(a * sp + b))); g = (pr - ytr) / len(ytr)
    dW = np.stack([(g * a) @ np.einsum("np,npd->nd", wts, Xtr[:, j:j + P, :]) for j in range(k)])
    W = adam(W, dW, "W", t); a = adam(a, np.sum(g * sp), "a", t); b = adam(b, np.sum(g), "b", t)
sp_te, _ = pooled(Xte, W)
print(f"learned filter: AUC {roc_auc_score(yte, a * sp_te + b):.3f}")
rec = "".join(B[i] for i in W.argmax(1))
def best_alignment(x, y):                          # motifs match only up to shift and strand
    rc = "".join({"A": "T", "C": "G", "G": "C", "T": "A"}[c] for c in reversed(y))
    best = (0, "", 0)
    for tgt, tag in [(y, "forward"), (rc, "revcomp")]:
        for sh in range(-len(y) + 1, len(y)):
            m = sum(x[i] == tgt[i - sh] for i in range(len(x)) if 0 <= i - sh < len(tgt))
            if m > best[0]: best = (m, tag, sh)
    return best
m, tag, sh = best_alignment(rec, CONS)
print(f"planted {CONS}  recovered {rec}  best alignment {m}/{k} matches ({tag}, shift {sh})")

# ---------------- in-silico mutagenesis: does importance land on the motif? ----------------
sub, at = pos[1000:1100], pos_at[1000:1100]
Xs = onehot(sub); ref, _ = pooled(Xs, W); imp = np.zeros((len(sub), L))
for p_ in range(L):
    for b_ in range(4):
        Xa = Xs.copy(); Xa[:, p_, :] = 0.0; Xa[:, p_, b_] = 1.0
        alt, _ = pooled(Xa, W); imp[:, p_] = np.maximum(imp[:, p_], ref - alt)
inside = np.array([[at[i] <= p_ < at[i] + k for p_ in range(L)] for i in range(len(sub))])
top = np.argsort(-imp, axis=1)[:, :k]
hit = np.mean([inside[i, top[i]].mean() for i in range(len(sub))])
print(f"ISM: mean importance inside motif {imp[inside].mean():.3f} vs outside {imp[~inside].mean():.3f}; "
      f"top-{k} positions inside the planted motif: {hit:.2f}")

# ---------------- single-cell counts: normalisation, batch effects, clustering ----------------
rng = np.random.default_rng(1)
G, ncell, nm = 300, 900, 30
prog = np.tile(rng.gamma(1.0, 1.0, G), (3, 1))                       # same baseline programme...
for c in range(3): prog[c, c * nm:(c + 1) * nm] *= 2.0                # ...plus type-specific markers
ctype, batch = rng.integers(0, 3, ncell), rng.integers(0, 2, ncell)
depth = rng.lognormal(np.where(batch == 0, 8.4, 7.2), 0.3)            # batches differ in depth...
gain = np.where(rng.random(G) < 0.4, 3.0, 1.0)                        # ...and inflate 40% of genes
mu = prog[ctype] * np.where(batch[:, None] == 0, 1.0, gain[None, :])
mu = mu / mu.sum(1, keepdims=True) * depth[:, None]
counts = rng.poisson(mu * rng.gamma(4.0, 0.25, mu.shape))             # Gamma-Poisson = negative binomial
print(f"counts: mean {counts.mean():.2f}, variance {counts.var():.2f} (Poisson would have them equal)")
def cluster(Z, n=3): return KMeans(n, n_init=10, random_state=0).fit_predict(Z)
pcs = PCA(20, random_state=0).fit_transform(np.log1p(counts / counts.sum(1, keepdims=True) * 1e4))
corrected = pcs.copy()
for bb in (0, 1): corrected[batch == bb] -= corrected[batch == bb].mean(0)
lab_raw, lab_pcs, lab_corr = cluster(counts), cluster(pcs), cluster(corrected)
print(f"ARI vs cell type: raw counts {adjusted_rand_score(ctype, lab_raw):.2f} | "
      f"CP10K+log1p+PCA {adjusted_rand_score(ctype, lab_pcs):.2f} | +per-batch centring {adjusted_rand_score(ctype, lab_corr):.2f}")
print(f"ARI vs batch label of those same CP10K+log1p+PCA clusters: {adjusted_rand_score(batch, lab_pcs):.2f}")
```

**What you should see.** Four lessons, each a published failure mode.

*Composition shortcut.* Against GC-mismatched negatives the $k$-mer model scores AUC ≈ 0.99 and looks superb — until you score it against composition-matched controls, where it drops to ≈ 0.54, barely better than chance, and its top-weighted 4-mers are GC-rich junk (`GGCG`, `GCGC`) rather than the motif. Trained against matched controls it scores ≈ 0.74 on *both* test sets and its top 4-mers are `GATA`, `TAAG` — the planted motif. Equal performance on both negative sets is the signature of a model that learned biology; a large gap is the signature of a composition detector.

*Convolution = PWM.* The hand-trained single filter beats the $k$-mer model (AUC ≈ 0.84) with eight parameters per position, and its consensus matches the planted motif on 7 of 8 positions once you allow a one-base shift. Had it locked onto the reverse complement, the alignment check would say so; without that check you would wrongly report a failure.

*ISM.* Mean mutation importance inside the planted window is about 1.0 against 0.007 in the flanks — more than two orders of magnitude — and roughly two thirds of each sequence's top-8 positions fall inside the eight-base window. The missing third is not noise: the filter sits one base off, so its scoring window overlaps a flanking base, and within the motif the degenerate columns contribute little, which lets a neighbouring position outrank them. Real ISM maps look the same, which is why they are read as profiles over a region rather than as a ranked list of single bases. This is the mechanism behind variant effect prediction: $f(x_{\text{alt}})-f(x_{\text{ref}})$ with nothing but forward passes.

*Single cell.* The simulated counts are strongly overdispersed: mean ≈ 10 against variance ≈ 342, where Poisson noise would make them equal. Clustering raw counts recovers nothing about cell type (ARI 0.00) and instead sorts cells by sequencing depth — the three clusters have mean library sizes of roughly 1 500, 4 200 and 6 400; clustering after a textbook normalisation gives ARI ≈ 0.16 against cell type but ≈ 0.76 against **batch** — the clusters are batches wearing biology's clothes. One line of per-batch centring lifts the type ARI to ≈ 0.98. Run integration before you name a cluster.

---

## 41.7 Worked problems

**Problem 1.** A column of a PWM is $(p_A,p_C,p_G,p_T)=(0.7,0.1,0.1,0.1)$. Compute its information content.
*Solution.* $\mathrm{IC}=2+\sum_bp_b\log_2p_b = 2+[0.7\log_20.7+3(0.1\log_20.1)]=2+[0.7(-0.5146)+3(0.1)(-3.3219)]=2-0.360-0.997=0.64$ bits. A fairly degenerate position: a 2-bit column would be a single fixed base.

**Problem 2.** Your TF-binding model reports accuracy 0.99 on windows where 1 % are positive. What does that tell you?
*Solution.* Nothing: predicting "no binding" everywhere achieves 0.99. Report auPRC against the 0.01 baseline, plus recall at a usable precision. With 1 % positives, a precision of 0.5 at recall 0.3 is a far stronger claim than any accuracy figure.

**Problem 3.** A collaborator clusters 20 000 cells, finds a new cluster, and reports marker genes with $p<10^{-30}$ from a $t$-test on the same cells. What is wrong and how would you fix it?
*Solution.* Double dipping: the clustering selected exactly the genes that split those cells, so the $p$-values are computed on the hypothesis they generated and are invalid. Fixes: split the cells and test markers on the held-out half; use post-clustering selective inference; or replicate the cluster and its markers in an independent sample. Also check that the cluster is not a batch, a doublet population, or dying cells.

---

## 41.8 Quiz

**Q1 (single).** Scanning a PWM across a sequence and taking the best hit is equivalent to

- (A) a recurrent layer (B) a convolution followed by max-pooling (C) a graph convolution (D) PCA

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The log-odds score is additive over positions, so it is a convolution; "anywhere in the sequence" is a maximum over offsets.
</details>

**Q2 (single).** A regulatory-sequence classifier scores AUC 0.99 against GC-mismatched negatives and 0.54 against composition-matched ones. It has learned

- (A) the motif (B) base composition (C) chromatin state (D) nothing at all

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The lab reproduces exactly this collapse; matched controls are the diagnostic.
</details>

**Q3 (single).** Genomic data should be split for evaluation by

- (A) random windows (B) chromosome (or homology cluster) (C) alphabetical order of gene names (D) read depth

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Neighbouring windows and paralogues are near-duplicates; random splits leak them.
</details>

**Q4 (single).** The negative binomial arises for counts as

- (A) a Gaussian limit (B) a Gamma–Poisson mixture with variance $\mu+\mu^2/r$ (C) a Bernoulli sum (D) a uniform mixture

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Derived in §41.5.
</details>

**Q5 (single).** In-silico mutagenesis computes

- (A) gradients of the loss with respect to weights (B) the model's score change for every substitution at every position (C) the attention map (D) the Hessian

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** About $3L$ forward passes, model-agnostic.
</details>

**Q6 (multiple).** Reasons a learned filter may not literally equal the planted motif

- (A) it can be shifted by a few bases (B) it can be the reverse complement (C) it mixes two motifs into one filter (D) convolutions cannot represent PWMs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Compare by best alignment over shift and strand, as the lab does.
</details>

**Q7 (multiple).** Good practice before naming a new single-cell population

- (A) run batch integration and check the cluster survives (B) test markers on held-out cells or an independent sample (C) check doublet and mitochondrial scores (D) report $p$-values from the same cells used for clustering

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** D is the double-dipping error.
</details>

**Q8 (multiple).** Pitfalls in variant effect prediction

- (A) linkage disequilibrium makes neighbours look causal (B) ClinVar labels can be partly derived from predictors, causing circularity (C) good across-gene correlation can coexist with near-zero across-individual correlation (D) centring the variant in the window is unnecessary

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Position within the receptive field changes the prediction, so centring and shift-averaging matter.
</details>

---

## 41.9 Projects

!!! example "Project 41.1 — A regulatory CNN with honest controls"
    Take ENCODE DNase or ATAC peaks for one cell type. Build three negative sets: random genomic windows, GC- and repeat-matched windows, and dinucleotide-shuffled positives (implement the Altschul–Erikson Euler-path shuffle, which preserves dinucleotide counts exactly — the mononucleotide shuffle in the lab is the weaker control). Train a CNN with reverse-complement augmentation, split by chromosome, and report auPRC against each negative set. Extract first-layer filters, convert to PWMs, and match them against JASPAR with TOMTOM. Then run ISM on the strongest predictions and check whether importance concentrates on the matched motifs.

!!! example "Project 41.2 — Single-cell integration and a defensible cluster"
    Take two scRNA-seq datasets of the same tissue from different studies. Run the standard pipeline, then compare integration methods (Harmony, scVI, Scanorama) using both batch-mixing metrics (kBET, iLISI) and biological-conservation metrics (ARI/NMI against reference labels) — the trade-off is the result. Pick one cluster and defend it: markers tested on held-out cells, presence in both studies, and a doublet/QC analysis. Write the negative result too if it dissolves after integration.

---

## 41.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Predicting expression differences between individuals** | Personal-genome training data, variance-aware objectives, better handling of LD and rare variants | Nature Genetics, Nature Methods, ICML |
| **Long-range regulation and 3D genome** | Models over megabase contexts, joint sequence–contact prediction, perturbation data (CRISPRi screens) as supervision | Nature, Cell Systems |
| **Foundation models for DNA and cells that actually transfer** | Rigorous benchmarks against supervised baselines, scaling studies, evaluation on perturbation prediction | NeurIPS Datasets & Benchmarks, Genome Biology |
| **From association to mechanism** | Causal inference with CRISPR perturbations, Mendelian randomisation done carefully, in-silico mutagenesis validated by MPRA | Nature Genetics, eLife |

---

## 41.11 Summary

* Regulatory genomics is sequence-to-function learning; PWM scanning is convolution plus max-pooling, which is why CNNs read out as motifs.
* Negative controls decide whether you learned biology or base composition; split by chromosome or homology, and use auPRC under class imbalance.
* ISM turns any sequence model into a variant effect predictor; beware LD, label circularity and the across-individual gap.
* Single-cell counts are overdispersed (negative binomial), and batch effects are usually the largest signal: integrate before you interpret, and never test markers on the cells that defined the cluster.
