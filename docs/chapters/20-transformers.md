# Chapter 20 — Attention and transformers

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Derive scaled dot-product attention, including the $1/\sqrt{d_k}$ factor, and its gradient.
    2. Build multi-head self-attention, the transformer block (pre-norm), and causal masking, with shapes and costs.
    3. Prove that self-attention without positions is permutation-equivariant, and derive sinusoidal and rotary positional encodings.
    4. Explain efficient attention (FlashAttention, linear/sparse attention, KV cache, grouped-query attention).
    5. Use encoder, decoder and encoder–decoder transformers and vision transformers, and know where they apply in science.

**Prerequisites:** Chapters 16, 17, 19.

---

## 20.1 Scaled dot-product attention

Given queries $\mathbf{Q}\in\mathbb{R}^{n\times d_k}$, keys $\mathbf{K}\in\mathbb{R}^{m\times d_k}$, values $\mathbf{V}\in\mathbb{R}^{m\times d_v}$:
$$
\mathrm{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V})=\mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V},
$$
softmax taken over each row. Row $i$ of the output is a convex combination of value vectors, weighted by how well query $i$ matches each key: a differentiable, content-addressed lookup.

**Why $1/\sqrt{d_k}$.** Suppose components of $\mathbf{q}$ and $\mathbf{k}$ are independent with mean 0 and variance 1.
1. $\mathbf{q}^\top\mathbf{k}=\sum_{j=1}^{d_k}q_jk_j$, a sum of $d_k$ independent terms.
2. Each term has mean $\mathbb{E}[q_j]\mathbb{E}[k_j]=0$ and variance $\mathbb{E}[q_j^2]\mathbb{E}[k_j^2]=1$.
3. So $\mathrm{Var}(\mathbf{q}^\top\mathbf{k})=d_k$ and the logits have standard deviation $\sqrt{d_k}$.
4. Large logits push softmax towards one-hot, where its Jacobian $\mathrm{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$ is nearly zero: vanishing gradients. Dividing by $\sqrt{d_k}$ restores unit variance.

**Gradient through softmax.** For $\mathbf{p}=\mathrm{softmax}(\mathbf{s})$, $\partial p_i/\partial s_j=p_i(\delta_{ij}-p_j)$ (Chapter 16). For one query, with $\mathbf{o}=\sum_jp_j\mathbf{v}_j$ and upstream gradient $\mathbf{g}=\partial\mathcal{L}/\partial\mathbf{o}$: $\partial\mathcal{L}/\partial p_j=\mathbf{g}^\top\mathbf{v}_j$, hence
$$
\frac{\partial\mathcal{L}}{\partial s_j}=p_j\left(\mathbf{g}^\top\mathbf{v}_j-\sum_kp_k\,\mathbf{g}^\top\mathbf{v}_k\right)=p_j\big(\mathbf{g}^\top\mathbf{v}_j-\mathbf{g}^\top\mathbf{o}\big).
$$
Keys whose values point along the gradient (better than the current average) gain weight.

---

## 20.2 Self-attention, heads and the block

**Self-attention** sets $\mathbf{Q}=\mathbf{X}\mathbf{W}_Q$, $\mathbf{K}=\mathbf{X}\mathbf{W}_K$, $\mathbf{V}=\mathbf{X}\mathbf{W}_V$ from the same sequence $\mathbf{X}\in\mathbb{R}^{n\times d}$. **Multi-head** attention runs $h$ attentions with $d_k=d/h$ in parallel and concatenates: $\mathrm{MHA}(\mathbf{X})=[\mathrm{head}_1,\dots,\mathrm{head}_h]\mathbf{W}_O$. Different heads can attend to different relations (syntax, position, chemistry bonds).

**Causal mask.** For autoregressive models, add $-\infty$ to logits where $j>i$ before softmax, so position $i$ only sees $\le i$. Then $p(\mathbf{x})=\prod_ip(x_i\mid x_{<i})$ is computed for all $i$ in one parallel pass (training), unlike an RNN.

**Pre-norm transformer block.**
$$
\mathbf{X}\leftarrow\mathbf{X}+\mathrm{MHA}(\mathrm{LN}(\mathbf{X})),\qquad\mathbf{X}\leftarrow\mathbf{X}+\mathrm{FFN}(\mathrm{LN}(\mathbf{X})),
$$
with $\mathrm{FFN}(\mathbf{x})=\mathbf{W}_2\,\phi(\mathbf{W}_1\mathbf{x})$, hidden size $4d$ (GELU) or a gated SwiGLU variant $\mathbf{W}_2(\mathrm{SiLU}(\mathbf{W}_1\mathbf{x})\odot\mathbf{W}_3\mathbf{x})$. Attention mixes information *across positions*; the FFN processes each position (and is where much "knowledge" is stored).

**Cost per layer** (sequence length $n$, width $d$): projections $O(nd^2)$, attention scores $O(n^2d)$, memory $O(n^2)$ for the attention matrix (per head). Parameters per layer $\approx12d^2$ ($4d^2$ attention + $8d^2$ FFN). Training FLOPs for a model with $N$ parameters on $D$ tokens $\approx6ND$ (2 for forward, 4 for backward).

---

## 20.3 Symmetry and positions

**Proposition.** Without positional information, self-attention is permutation-equivariant: $\mathrm{SA}(\mathbf{P}\mathbf{X})=\mathbf{P}\,\mathrm{SA}(\mathbf{X})$ for any permutation matrix $\mathbf{P}$.
*Proof.* $\mathbf{Q}'=\mathbf{P}\mathbf{Q}$, $\mathbf{K}'=\mathbf{P}\mathbf{K}$, $\mathbf{V}'=\mathbf{P}\mathbf{V}$. Logits $\mathbf{Q}'\mathbf{K}'^\top=\mathbf{P}\mathbf{Q}\mathbf{K}^\top\mathbf{P}^\top$ (rows and columns permuted alike). Row-wise softmax commutes with permuting rows, and permuting columns of the weights is matched by permuting the rows of $\mathbf{V}$: $\mathrm{softmax}(\mathbf{P}\mathbf{S}\mathbf{P}^\top)\mathbf{P}\mathbf{V}=\mathbf{P}\,\mathrm{softmax}(\mathbf{S})\mathbf{P}^\top\mathbf{P}\mathbf{V}=\mathbf{P}\,\mathrm{softmax}(\mathbf{S})\mathbf{V}$. The FFN and LayerNorm act per position, so the whole stack is equivariant. ∎

This makes transformers natural for **sets** (point clouds, atoms in a molecule, particles in a jet) — and means that for **sequences** we must inject order.

**Sinusoidal encodings.** $\mathrm{PE}(t)_{2i}=\sin(t\,\omega_i)$, $\mathrm{PE}(t)_{2i+1}=\cos(t\,\omega_i)$, $\omega_i=10000^{-2i/d}$. Shifting by $k$ is a rotation of each pair: $\begin{pmatrix}\sin(t+k)\omega\\\cos(t+k)\omega\end{pmatrix}=\begin{pmatrix}\cos k\omega&\sin k\omega\\-\sin k\omega&\cos k\omega\end{pmatrix}\begin{pmatrix}\sin t\omega\\\cos t\omega\end{pmatrix}$, so relative offsets are linear functions of the encoding.

**Rotary embeddings (RoPE).** Rotate each 2-D pair of $\mathbf{q}_t$ and $\mathbf{k}_s$ by angle $t\omega_i$ and $s\omega_i$ respectively. Since rotations are orthogonal, $(\mathbf{R}_t\mathbf{q})^\top(\mathbf{R}_s\mathbf{k})=\mathbf{q}^\top\mathbf{R}_t^\top\mathbf{R}_s\mathbf{k}=\mathbf{q}^\top\mathbf{R}_{s-t}\mathbf{k}$: the attention logit depends only on the **relative** position $s-t$. RoPE is the default in modern LLMs; context extension rescales $\omega_i$.

---

## 20.4 Efficiency

* **KV cache.** In autoregressive decoding, keys and values of past tokens are stored, so each new token costs $O(nd)$ instead of recomputing everything. Memory $=2\times\text{layers}\times n\times d$ per sequence — the main inference bottleneck.
* **Multi-query / grouped-query attention (GQA):** share K/V across groups of heads, shrinking the cache by the group factor.
* **FlashAttention:** exact attention computed in tiles that fit in on-chip SRAM, using an online softmax (keep a running max and normaliser: when a new block arrives with max $m'$, rescale previous sums by $e^{m-m'}$). Memory $O(n)$ instead of $O(n^2)$, and faster because it is IO-bound, not FLOP-bound.
* **Sparse/local attention** (sliding windows, block-sparse), **linear attention** (replace $\exp(\mathbf{q}^\top\mathbf{k})$ by $\phi(\mathbf{q})^\top\phi(\mathbf{k})$ so $\sum_j\phi(\mathbf{k}_j)\mathbf{v}_j^\top$ can be accumulated: $O(n)$, a recurrent form like Chapter 19's SSMs), and **mixture-of-experts** FFNs (route each token to $k$ of $E$ experts: parameters grow, per-token compute does not).

---

## 20.5 Architectures

| Type | Masking | Pre-training | Examples / uses |
|---|---|---|---|
| Encoder-only | bidirectional | masked-token prediction | BERT; embeddings, classification, protein ESM models |
| Decoder-only | causal | next-token prediction | GPT/LLMs (Chapter 26); code, chemistry and DNA generation |
| Encoder–decoder | cross-attention from decoder to encoder | denoising / seq2seq | T5; translation, reaction prediction (reactants → products) |
| Vision transformer (ViT) | bidirectional over image patches | supervised, MAE, DINO | images; $16\times16$ patches as tokens |

**ViT.** Split an image into $P\times P$ patches, flatten and project each to $d$, add positional embeddings and a [CLS] token. Weak locality prior → needs large data or strong augmentation/self-supervision (Chapter 24); scales very well.

**Transformers in science.** Protein language models and AlphaFold's Evoformer (Chapter 42); molecular transformers on SMILES or atom sets (Chapters 39–40); particle-physics jet tagging with particle transformers (permutation equivariance!); weather foundation models; symbolic mathematics and theorem proving (Chapter 38); neural-network wavefunctions with attention (Chapter 35).

---

## 20.6 Code lab

```python
import numpy as np
rng = np.random.default_rng(0)

def softmax(S, axis=-1):
    S = S - S.max(axis, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis, keepdims=True)

def mha(X, Wq, Wk, Wv, Wo, h, causal=False, pos=None):
    n, d = X.shape; dk = d // h
    if pos is not None:
        X = X + pos
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    out = []
    for i in range(h):
        sl = slice(i * dk, (i + 1) * dk)
        S = Q[:, sl] @ K[:, sl].T / np.sqrt(dk)
        if causal:
            S = S + np.triu(np.full((n, n), -np.inf), 1)
        out.append(softmax(S) @ V[:, sl])
    return np.concatenate(out, 1) @ Wo

n, d, h = 7, 16, 4
X = rng.normal(size=(n, d))
Ws = [rng.normal(0, d**-0.5, (d, d)) for _ in range(4)]

# 1) permutation equivariance without positions; broken with positions
P = np.eye(n)[rng.permutation(n)]
print("equivariant (no positions):", np.allclose(mha(P @ X, *Ws, h), P @ mha(X, *Ws, h)))
t = np.arange(n)[:, None]; om = 10000 ** (-np.arange(0, d, 2) / d)
pe = np.zeros((n, d)); pe[:, 0::2] = np.sin(t * om); pe[:, 1::2] = np.cos(t * om)
print("equivariant (with sinusoidal positions):", np.allclose(mha(P @ X, *Ws, h, pos=pe), P @ mha(X, *Ws, h, pos=pe)))

# 2) causal mask: output at position i does not change when future tokens change
X2 = X.copy(); X2[5:] = rng.normal(size=(2, d))
print("causal: first 5 outputs unchanged:", np.allclose(mha(X, *Ws, h, causal=True)[:5], mha(X2, *Ws, h, causal=True)[:5]))

# 3) the 1/sqrt(d_k) argument: logit std and softmax entropy with and without scaling
for dk in [16, 256]:
    q = rng.normal(size=(1000, dk)); k = rng.normal(size=(64, dk))
    raw = q @ k.T
    ent = lambda S: -(softmax(S) * np.log(softmax(S) + 1e-30)).sum(1).mean()
    print(f"d_k={dk}: logit std raw {raw.std():.1f}, scaled {raw.std() / np.sqrt(dk):.2f};"
          f" softmax entropy raw {ent(raw):.2f}, scaled {ent(raw / np.sqrt(dk)):.2f} (max log64 = {np.log(64):.2f})")

# 4) RoPE: logits depend only on relative position
def rope(x, pos):
    x2 = x.reshape(-1, 2); ang = pos * 10000 ** (-np.arange(len(x2)) * 2 / len(x))
    c, s = np.cos(ang), np.sin(ang)
    return np.stack([x2[:, 0] * c - x2[:, 1] * s, x2[:, 0] * s + x2[:, 1] * c], 1).ravel()
q, k = rng.normal(size=d), rng.normal(size=d)
print("RoPE logit (t=3,s=7) vs (t=10,s=14):", round(rope(q, 3) @ rope(k, 7), 6), round(rope(q, 10) @ rope(k, 14), 6))

# 5) online (streaming) softmax as in FlashAttention equals the exact result
s_ = rng.normal(size=100) * 3; v_ = rng.normal(size=(100, 5))
m, l, acc = -np.inf, 0.0, np.zeros(5)
for blk in range(0, 100, 16):
    sb, vb = s_[blk:blk + 16], v_[blk:blk + 16]
    m_new = max(m, sb.max())
    acc = acc * np.exp(m - m_new) + (np.exp(sb - m_new)[:, None] * vb).sum(0)
    l = l * np.exp(m - m_new) + np.exp(sb - m_new).sum()
    m = m_new
print("online softmax matches exact:", np.allclose(acc / l, softmax(s_) @ v_))
```

---

## 20.7 Worked problems

**Problem 1.** Parameters and training FLOPs of a 12-layer decoder with $d=768$, vocabulary 50k, trained on $10^{10}$ tokens.
*Solution.* Blocks $\approx12\cdot12d^2=12\cdot12\cdot589{,}824\approx85$M; embeddings $50{,}000\cdot768\approx38$M; total $\approx123$M. FLOPs $\approx6\cdot1.23\times10^8\cdot10^{10}\approx7.4\times10^{18}$.

**Problem 2.** KV-cache memory for 32 layers, $d=4096$, 8k context, fp16, batch 1.
*Solution.* $2\cdot32\cdot8192\cdot4096\cdot2$ bytes $=4.3\times10^9$ bytes $\approx4.3$ GB. With GQA sharing K/V across 4 heads per group: $\approx1.1$ GB.

**Problem 3.** Show the online-softmax update is exact.
*Solution.* Invariant: after processing a prefix, $l=\sum_je^{s_j-m}$ and $\mathbf{a}=\sum_je^{s_j-m}\mathbf{v}_j$ with $m$ the running max. When $m\to m'$, multiply both by $e^{m-m'}$ to change the reference, then add the new block's terms with reference $m'$. At the end $\mathbf{a}/l=\sum_je^{s_j}\mathbf{v}_j/\sum_je^{s_j}$; the reference cancels.

---

## 20.8 Quiz

**Q1 (single).** The scaling $1/\sqrt{d_k}$ keeps the attention logits' variance at

- (A) $d_k$ (B) 1 (C) $1/d_k$ (D) 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Raw dot products have variance $d_k$ (20.1); dividing by $\sqrt{d_k}$ divides variance by $d_k$.
</details>

**Q2 (single).** The memory cost of a naive attention matrix for sequence length $n$ is

- (A) $O(n)$ (B) $O(n\log n)$ (C) $O(n^2)$ (D) $O(n^3)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** An $n\times n$ score matrix per head. FlashAttention avoids materialising it (memory $O(n)$) while still doing $O(n^2)$ compute.
</details>

**Q3 (single).** With RoPE, the logit between query at position $t$ and key at $s$ depends on

- (A) $t$ and $s$ separately (B) only $s-t$ (and the content) (C) only $t$ (D) neither

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\mathbf{R}_t^\top\mathbf{R}_s=\mathbf{R}_{s-t}$ for rotations; verified in the lab.
</details>

**Q4 (single).** A decoder-only LLM is trained with

- (A) masked-token prediction with bidirectional attention (B) next-token prediction with a causal mask (C) contrastive image–text loss (D) reconstruction of image patches

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** (A) is BERT-style encoders; (C) CLIP; (D) MAE.
</details>

**Q5 (single).** Roughly how many parameters does one transformer block of width $d$ (FFN $4d$) have?

- (A) $4d^2$ (B) $8d^2$ (C) $12d^2$ (D) $d^3$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $\mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V,\mathbf{W}_O$: $4d^2$; FFN $d\cdot4d+4d\cdot d=8d^2$.
</details>

**Q6 (multiple).** Which are true of self-attention without positional encodings?

- (A) permutation-equivariant (B) suitable for sets such as atoms or particles (C) can distinguish "dog bites man" from "man bites dog" (D) its output at a token depends on all tokens

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Without positions the two sentences are the same multiset of tokens, so per-token outputs are just permuted (C false).
</details>

**Q7 (multiple).** Techniques that reduce inference memory or cost of LLMs

- (A) KV cache (B) grouped-query attention (C) increasing the context window (D) mixture-of-experts FFNs (per-token compute)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** KV caching avoids recomputation; GQA shrinks the cache; MoE keeps per-token compute fixed while adding parameters. A longer context increases cost (C).
</details>

**Q8 (multiple).** Vision transformers compared with CNNs

- (A) have weaker locality priors (B) typically need more data or self-supervised pre-training (C) cannot handle images of different resolution at all (D) treat image patches as tokens

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Different resolutions are handled by interpolating positional embeddings (C false).
</details>

---

## 20.9 Projects

!!! example "Project 20.1 — A transformer for jets or molecules as sets"
    Build a small permutation-equivariant transformer (no positions; or pairwise-distance biases added to logits) for a public jet-tagging dataset or for QM9 property prediction. Compare with a DeepSets baseline and an MLP on sorted inputs. Verify invariance numerically, and analyse attention maps physically (do heads track nearby particles/bonded atoms?).

!!! example "Project 20.2 — Implement FlashAttention-style tiling"
    Implement attention forward and backward with tiling and online softmax in NumPy (or Triton if available). Verify exactness, measure peak memory vs naive attention for $n$ up to 16k, and write a short technical report deriving the backward recomputation.

---

## 20.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Length generalisation** (train short, test long) | Positional schemes (RoPE scaling, ALiBi, NoPE), algorithmic tasks with exact evaluation | ICLR, NeurIPS |
| **Attention for physical systems with geometry** | Equivariant attention (SE(3)-transformers, Equiformer), distance-biased attention, long-range electrostatics | ICML, Nature Comput. Sci. |
| **What computations do transformers implement?** | Mechanistic interpretability, RASP/circuit analysis (Chapter 31) | ICLR, Distill-style venues, TMLR |
| **Sub-quadratic models matching attention quality** | Hybrids of SSMs and attention; theory of recall vs state size | NeurIPS, COLT |

---

## 20.11 Summary

* Attention = softmax-weighted average of values by query–key similarity; scale by $1/\sqrt{d_k}$.
* Transformer block: pre-norm MHA + FFN with residuals; cost $O(n^2d+nd^2)$, parameters $\approx12d^2$ per layer.
* Self-attention is permutation-equivariant; positions (sinusoidal, RoPE) inject order, RoPE gives relative positions.
* KV cache, GQA, FlashAttention and MoE make large models practical.
