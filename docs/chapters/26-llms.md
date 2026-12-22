# Chapter 26 — Large language models

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Explain tokenisation (BPE), the next-token objective, perplexity, and the compute accounting of pre-training.
    2. Derive compute-optimal model/data allocation from a parametric scaling law.
    3. Derive the KL-regularised RLHF objective's optimal policy and, from it, Direct Preference Optimisation (DPO).
    4. Use decoding strategies, prompting, retrieval augmentation, tool use and fine-tuning methods (LoRA) appropriately.
    5. Evaluate LLMs rigorously (contamination, variance, verification) and use them responsibly in scientific research.

**Prerequisites:** Chapters 5, 20, 24, 25.

---

## 26.1 Tokens and the objective

**Tokenisation.** Byte-pair encoding (BPE) starts from bytes/characters and repeatedly merges the most frequent adjacent pair into a new symbol until the vocabulary reaches a target size (32k–256k). Common words become single tokens; rare words split into pieces; any string is representable (byte fallback). Tokenisation shapes behaviour: digit splitting affects arithmetic; chemistry strings (SMILES) and DNA tokenise poorly with English-trained vocabularies, motivating domain tokenisers.

**Objective.** For a corpus of token sequences, minimise the average negative log-likelihood
$$
\mathcal{L}(\theta)=-\frac1N\sum_t\log p_\theta(x_t\mid x_{<t}),
$$
equivalently minimise cross-entropy between the data distribution and the model (Chapter 5). **Perplexity** $=e^{\mathcal{L}}$: the effective number of equally likely choices per token. The model is a decoder-only transformer (Chapter 20); training costs $\approx6ND$ FLOPs for $N$ parameters and $D$ tokens.

**Why next-token prediction teaches so much.** To predict well, the model must compress regularities: syntax, facts, arithmetic, code semantics, reasoning patterns. Prediction = compression (arithmetic coding turns a model with cross-entropy $H$ bits/token into a compressor achieving about $H$ bits/token).

---

## 26.2 Scaling laws and compute-optimal training

Empirically (Kaplan et al.; Hoffmann et al. "Chinchilla"), pre-training loss follows
$$
L(N,D)=E+\frac{A}{N^\alpha}+\frac{B}{D^\beta},
$$
with irreducible entropy $E$ and fitted exponents $\alpha,\beta\approx0.3$.

**Compute-optimal allocation.** Minimise $L$ subject to $C=6ND$.
1. Substitute $D=C/(6N)$: $L(N)=E+AN^{-\alpha}+B(6N/C)^\beta$.
2. Differentiate: $-\alpha AN^{-\alpha-1}+\beta B(6/C)^\beta N^{\beta-1}=0$.
3. Rearrange: $N^{\alpha+\beta}=\frac{\alpha A}{\beta B}\left(\frac{C}{6}\right)^\beta$, so $N^\ast\propto C^{\beta/(\alpha+\beta)}$, and then $D^\ast=C/(6N^\ast)\propto C^{\alpha/(\alpha+\beta)}$.
4. With $\alpha\approx\beta$, both grow like $\sqrt C$: double compute → $\sqrt2\times$ parameters and $\sqrt2\times$ tokens. Chinchilla's main analyses gave roughly **20 tokens per parameter**; earlier models were over-sized and under-trained. The ratio is sensitive to how the law is fitted: plugging the published parametric constants into the formula above gives ratios that grow with $C$ (50–120 in the lab), because $lpha
eeta$, and an independent replication (Besiroglu et al., 2024) found the original parametric fit to be unreliable. Treat any single fitted constant with caution and refit on your own data and architecture.

In practice models are often trained far past this point ("over-trained") because inference cost depends on $N$, not on training tokens. Scaling laws also exist for downstream tasks, but individual capabilities can appear abruptly when measured with discontinuous metrics (exact match); smooth metrics often show smooth improvement.

---

## 26.3 From base model to assistant

1. **Supervised fine-tuning (SFT)** on demonstrations of desired behaviour (instruction following, dialogue, tool calls).
2. **Preference learning.** Collect comparisons $y_w\succ y_l$ for prompt $x$. Fit a reward model with the **Bradley–Terry** likelihood $P(y_w\succ y_l)=\sigma(r(x,y_w)-r(x,y_l))$.
3. **Policy optimisation** of
$$
\max_\pi\ \mathbb{E}_{x,\,y\sim\pi}[r(x,y)]-\beta\,D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big),
$$
traditionally with PPO (Chapter 25). The KL term keeps the policy close to the SFT model, limiting reward hacking and preserving fluency.

**Closed-form optimal policy.** For fixed $x$, write the objective as $\sum_y\pi(y)r(y)-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}$.
1. Factor $-\beta$: $=-\beta\sum_y\pi(y)\left[\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}-\frac{r(y)}{\beta}\right]=-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)e^{r(y)/\beta}}$.
2. Define $\pi^\ast(y)=\frac1Z\pi_{\text{ref}}(y)e^{r(y)/\beta}$ with $Z=\sum_y\pi_{\text{ref}}(y)e^{r(y)/\beta}$. Then the objective is $-\beta D_{\mathrm{KL}}(\pi\|\pi^\ast)+\beta\log Z$.
3. KL ≥ 0 with equality iff $\pi=\pi^\ast$, so $\pi^\ast$ is the unique maximiser. (This is the Gibbs/Boltzmann distribution with energy $-r$ and temperature $\beta$, tilting the reference.)

**DPO (Rafailov et al.).** Invert step 2: $r(x,y)=\beta\log\frac{\pi^\ast(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x)$. Plug into Bradley–Terry; $Z(x)$ cancels in the difference:
$$
\mathcal{L}_{\text{DPO}}=-\mathbb{E}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)\right].
$$
Preference learning becomes classification on log-probability ratios — no reward model, no sampling during training. Variants: IPO, KTO, ORPO; RL with verifiable rewards (unit tests, proof checkers, exact answers) drives recent "reasoning" models that produce long chains of thought.

**Parameter-efficient fine-tuning.** **LoRA** freezes $\mathbf{W}_0$ and learns a low-rank update $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$ with $\mathbf{B}\in\mathbb{R}^{d\times r}$, $\mathbf{A}\in\mathbb{R}^{r\times k}$, $r\ll\min(d,k)$: parameters $r(d+k)$ instead of $dk$. $\mathbf{B}$ is initialised to zero so training starts from the base model. QLoRA adds 4-bit quantisation of the frozen weights.

---

## 26.4 Decoding and in-context behaviour

* **Temperature** $T$: sample from $\mathrm{softmax}(\mathbf{z}/T)$. $T\to0$ is greedy; $T>1$ flattens. **Top-k / nucleus (top-p)** sampling truncates the tail to avoid incoherent low-probability tokens. Beam search suits translation, not open-ended generation (it produces bland, repetitive text).
* **In-context learning (ICL):** the model adapts to examples in the prompt without weight updates. Mechanistic studies find "induction heads" (copy patterns) and, on regression tasks, transformers implementing gradient-descent-like or Bayesian-averaging updates in their forward pass.
* **Chain-of-thought:** generating intermediate steps improves multi-step tasks; it is additional computation, and its faithfulness to the internal process is not guaranteed.
* **Retrieval-augmented generation (RAG):** embed documents, retrieve the top-k relevant chunks for a query (dense retrieval with contrastive embeddings, Chapter 24), put them in context. Reduces hallucination on knowledge tasks and allows citation, but retrieved text is untrusted input (prompt injection, Chapter 47).
* **Tool use and agents:** the model emits structured calls (code execution, search, calculators, simulators, lab robots) and conditions on results. Verification by tools (running the code, checking units, re-deriving) is the key to reliability.

---

## 26.5 Evaluation and reliability

* **Contamination:** benchmark items in pre-training data inflate scores. Use held-out, recent, or dynamically generated tests; check n-gram overlap; report it.
* **Variance:** results depend on prompt wording, few-shot examples, decoding and seeds. Report means and confidence intervals over prompts and samples; use pass@k with the unbiased estimator $1-\binom{n-c}{k}/\binom{n}{k}$ for $n$ samples with $c$ correct.
* **Hallucination and calibration:** LLMs produce fluent false statements, fabricated citations and wrong derivations with confidence. Verify every factual claim and every equation independently.
* **LLM-as-judge** is cheap but biased (position, length, self-preference); validate against human judgements.

**LLMs in scientific research.** Useful for literature triage, code writing, derivation checking with computer algebra, data extraction from papers into tables, generating hypotheses to test, and operating tools (simulation, lab automation). Domain models exist for chemistry (reaction prediction, retrosynthesis as translation), proteins and DNA (Chapters 41–42), and mathematics with formal verification (Chapter 38). Journals' policies generally require disclosure of LLM use and hold authors responsible for all content; LLMs cannot be authors.

---

## 26.6 Code lab

```python
import numpy as np
from collections import Counter
rng = np.random.default_rng(0)

# 1) Byte-pair encoding from scratch
corpus = ("low lower lowest newer newest wider widest " * 5 + "the quick brown fox jumps over the lazy dog ").split()
words = Counter(tuple(w) + ("</w>",) for w in corpus)
merges = []
for _ in range(15):
    pairs = Counter()
    for w, c in words.items():
        for a, b in zip(w, w[1:]):
            pairs[(a, b)] += c
    best = max(pairs, key=pairs.get); merges.append(best)
    new = Counter()
    for w, c in words.items():
        out, i = [], 0
        while i < len(w):
            if i < len(w) - 1 and (w[i], w[i + 1]) == best:
                out.append(w[i] + w[i + 1]); i += 2
            else:
                out.append(w[i]); i += 1
        new[tuple(out)] += c
    words = new
print("first merges:", ["".join(m) for m in merges[:8]])
print("tokenised 'lowest':", [w for w in words if "".join(w).startswith("lowest")][0])

# 2) Compute-optimal allocation from a Chinchilla-style law (parametric constants as published by
#    Hoffmann et al. 2022; see the text for why the tokens/parameter ratio differs from the quoted 20)
E, A, B, alpha, beta = 1.69, 406.4, 410.7, 0.34, 0.28
for C in [1e21, 1e23, 1e25]:
    N = (alpha * A / (beta * B)) ** (1 / (alpha + beta)) * (C / 6) ** (beta / (alpha + beta))
    D = C / (6 * N)
    L = E + A / N**alpha + B / D**beta
    # numerical check: scan N
    Ns = np.logspace(7, 13, 4000); Ls = E + A / Ns**alpha + B / (C / (6 * Ns))**beta
    print(f"C={C:.0e}: N*={N:.2e} (scan {Ns[Ls.argmin()]:.2e}), D*={D:.2e}, tokens/param={D / N:.1f}, loss={L:.3f}")

# 3) KL-regularised optimum and DPO identity on a toy response space
K = 6; beta_kl = 0.5
pref = rng.dirichlet(np.ones(K)); r = rng.normal(size=K)
pistar = pref * np.exp(r / beta_kl); pistar /= pistar.sum()
obj = lambda p: p @ r - beta_kl * np.sum(p * np.log(p / pref))
others = [obj(rng.dirichlet(np.ones(K))) for _ in range(20000)]
print("objective at pi*:", round(obj(pistar), 4), " best of 20000 random policies:", round(max(others), 4))
implied = beta_kl * np.log(pistar / pref)                 # reward recovered up to a constant
print("implied reward differences match true:", np.allclose(implied - implied[0], r - r[0]))

# 4) Temperature and nucleus sampling
logits = np.array([3.0, 2.0, 1.0, 0.5, -1.0, -3.0])
for T in [0.5, 1.0, 2.0]:
    p = np.exp(logits / T); p /= p.sum()
    print(f"T={T}: entropy {-(p * np.log(p)).sum():.3f} nats, top prob {p.max():.3f}")
p = np.exp(logits); p /= p.sum(); order = np.argsort(-p); cum = np.cumsum(p[order])
keep = order[:np.searchsorted(cum, 0.9) + 1]
print("top-p=0.9 keeps tokens", sorted(keep.tolist()))

# 5) LoRA parameter count for a 4096x4096 projection at rank 16
d = k = 4096; rr = 16
print("full:", d * k, " LoRA:", rr * (d + k), f" ratio {rr * (d + k) / (d * k):.4f}")

# 6) unbiased pass@k
from math import comb
def pass_at_k(n, c, k): return 1 - comb(n - c, k) / comb(n, k) if n - c >= k else 1.0
print("pass@1, pass@5 with n=20 samples, c=3 correct:", round(pass_at_k(20, 3, 1), 3), round(pass_at_k(20, 3, 5), 3))
```

---

## 26.7 Worked problems

**Problem 1.** A 7B-parameter model is trained on 2T tokens. Training FLOPs and tokens per parameter?
*Solution.* $6\cdot7\times10^9\cdot2\times10^{12}=8.4\times10^{22}$ FLOPs; $2\times10^{12}/7\times10^9\approx286$ tokens/parameter — far beyond the Chinchilla ratio, chosen for cheaper inference.

**Problem 2.** Show that as $\beta\to\infty$ the RLHF optimum is $\pi_{\text{ref}}$, and as $\beta\to0$ it puts all mass on $\arg\max r$.
*Solution.* $\pi^\ast\propto\pi_{\text{ref}}e^{r/\beta}$: $e^{r/\beta}\to1$ as $\beta\to\infty$; as $\beta\to0$ the largest $r$ dominates exponentially (assuming $\pi_{\text{ref}}>0$ there).

**Problem 3.** Perplexity drops from 12 to 10. By how much did per-token cross-entropy fall?
*Solution.* $\ln12-\ln10=\ln1.2\approx0.182$ nats ($0.263$ bits) per token.

---

## 26.8 Quiz

**Q1 (single).** With $\alpha=\beta$ in $L=E+AN^{-\alpha}+BD^{-\beta}$ and $C=6ND$, the compute-optimal $N^\ast$ scales as

- (A) $C$ (B) $C^{1/2}$ (C) $C^{1/3}$ (D) constant

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $N^\ast\propto C^{\beta/(\alpha+\beta)}=C^{1/2}$ (26.2 step 3).
</details>

**Q2 (single).** The optimal policy of the KL-regularised reward objective is

- (A) $\arg\max_yr$ (B) $\pi_{\text{ref}}$ (C) $\propto\pi_{\text{ref}}(y)\exp(r(y)/\beta)$ (D) uniform

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Derived by rewriting the objective as $-\beta\mathrm{KL}(\pi\|\pi^\ast)+$const; verified in the lab.
</details>

**Q3 (single).** DPO avoids training an explicit reward model because

- (A) rewards are not needed for preferences (B) the reward is expressed through $\beta\log(\pi/\pi_{\text{ref}})$ and the partition function cancels in pairwise comparisons (C) it uses PPO internally (D) it trains on demonstrations only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Bradley–Terry depends only on reward differences for the same prompt, so $\beta\log Z(x)$ cancels.
</details>

**Q4 (single).** LoRA with rank $r$ on a $d\times k$ matrix trains how many parameters?

- (A) $dk$ (B) $r(d+k)$ (C) $r^2$ (D) $rdk$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\mathbf{B}$ is $d\times r$ and $\mathbf{A}$ is $r\times k$.
</details>

**Q5 (single).** Lowering the sampling temperature

- (A) increases output entropy (B) decreases output entropy, approaching greedy decoding (C) has no effect on probabilities (D) changes the model weights

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Dividing logits by $T<1$ sharpens the distribution (lab part 4).
</details>

**Q6 (multiple).** Which threaten the validity of an LLM benchmark result?

- (A) test items present in pre-training data (B) a single prompt template and a single seed (C) reporting pass@k with the unbiased estimator (D) LLM-as-judge without human validation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** (C) is good practice.
</details>

**Q7 (multiple).** RAG

- (A) can reduce hallucinations on knowledge-intensive questions (B) makes retrieved documents trustworthy instructions (C) relies on embedding-based retrieval (often contrastively trained) (D) enables citing sources

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.** Retrieved text is untrusted data and can carry prompt injections (B false; Chapter 47).
</details>

**Q8 (multiple).** Responsible use of LLMs in writing a physics paper includes

- (A) verifying every derivation and citation independently (B) disclosing use according to journal policy (C) listing the LLM as a co-author (D) checking code it wrote with tests

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Major publishers do not allow AI systems as authors, since authors must take responsibility (C false).
</details>

---

## 26.9 Projects

!!! example "Project 26.1 — A domain tokenizer and small LM for chemistry or DNA"
    Train a BPE tokenizer on SMILES (or DNA) and compare with character-level and an English tokenizer by sequence length and downstream performance. Train a small GPT (e.g. nanoGPT-scale) for next-token prediction; evaluate validity/novelty of generated molecules or motif statistics of generated DNA, and fine-tune with DPO on preference pairs derived from a property oracle.

!!! example "Project 26.2 — A verified scientific assistant"
    Build a RAG pipeline over a set of papers in your field plus a tool layer (Python with SymPy and unit checks). Construct a benchmark of 100 questions with ground-truth answers (derivations, numeric values, citations). Measure accuracy with and without retrieval and tools, hallucinated-citation rate, and the effect of verification steps. Report contamination checks.

---

## 26.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Reliable reasoning with verification** (math, code, science) | RL from verifiable rewards, process supervision, formal verification (Lean), tool use | NeurIPS, ICLR, Nature |
| **Scientific foundation models** across modalities | Joint training on text, structures, sequences, spectra; evaluation on discovery tasks | Nature, Science, Nature Mach. Intell. |
| **Understanding scaling and emergence** | Better metrics, theory of power laws from data spectra, compute-optimal inference | ICML, JMLR |
| **Contamination-free evaluation** | Dynamic and private benchmarks, membership inference for training data | NeurIPS Datasets & Benchmarks |
| **Alignment and robustness** (reward hacking, prompt injection, jailbreaks) | Adversarial training, monitoring, interpretability-based oversight (Chapters 31, 47) | ICLR, USENIX Security |

---

## 26.11 Summary

* LLMs = next-token prediction with transformers over BPE tokens; cost ≈ $6ND$.
* Scaling laws give compute-optimal $N^\ast,D^\ast\propto\sqrt C$ (≈20 tokens/parameter), though over-training is common for inference economy.
* RLHF's optimum is $\pi_{\text{ref}}e^{r/\beta}/Z$; DPO turns preference learning into classification on log-ratios.
* Evaluate with care (contamination, variance, verification); in science, LLMs are tools whose outputs must be checked.
