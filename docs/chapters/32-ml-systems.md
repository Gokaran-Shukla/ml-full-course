# Chapter 32 — ML systems and MLOps

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Estimate memory and compute for training and inference from first principles (parameters, optimiser states, activations, FLOPs).
    2. Reason about hardware limits with the roofline model and arithmetic intensity.
    3. Explain mixed-precision formats, loss scaling and why bf16 replaced fp16 for training.
    4. Derive data, tensor, pipeline and sequence parallelism and ZeRO/FSDP sharding, with their communication costs.
    5. Build reproducible, monitored ML pipelines: experiment tracking, data versioning, evaluation, serving and drift detection.

**Prerequisites:** Chapters 1, 16, 17, 20, 26.

---

## 32.1 Counting compute

**Matrix multiply.** $C=AB$ with $A\in\mathbb{R}^{m\times k}$, $B\in\mathbb{R}^{k\times n}$: each of $mn$ outputs needs $k$ multiplies and $k$ adds, so $2mnk$ FLOPs.

**Dense layer, forward and backward.** Forward $Y=XW$ ($X$: $b\times d_{in}$): $2bd_{in}d_{out}$. Backward needs $\partial L/\partial X=G W^\top$ and $\partial L/\partial W=X^\top G$, each another $2bd_{in}d_{out}$. Total **≈ 6 × (batch tokens) × (parameters)**. For a transformer with $N$ parameters trained on $D$ tokens: $C\approx6ND$ FLOPs (the attention score term adds $\approx6\,n_{\text{layers}}\,\text{ctx}\,d$ per token, small unless contexts are long). Inference: $\approx2N$ FLOPs per generated token.

**Example.** 7B parameters on 2T tokens: $6\times7\times10^9\times2\times10^{12}=8.4\times10^{22}$ FLOPs. At 40% utilisation of an accelerator delivering $10^{15}$ bf16 FLOP/s, that is $8.4\times10^{22}/(4\times10^{14})=2.1\times10^8$ s ≈ 6.7 accelerator-years, i.e. about 3.5 days on 700 devices. **Model FLOPs utilisation (MFU)** = achieved useful FLOP/s ÷ peak; 35–55% is good for large training.

---

## 32.2 Counting memory

Training with Adam in mixed precision, per parameter:
* bf16 weights: 2 bytes; bf16 gradients: 2 bytes;
* fp32 master weights: 4; Adam first and second moments: 4 + 4.
Total **16 bytes/parameter** (often quoted; 18–20 with extra copies). A 7B model needs $\approx112$ GB before activations — more than one 80 GB device.

**Activations.** Stored for backward: per transformer layer roughly $s\,b\,h\,(34+5\,a\,s/h)$ bytes in fp16 (Korthikanti et al. 2022; $s$ sequence length, $b$ batch, $h$ hidden size, $a$ heads). They grow with batch × sequence and dominate at long context. Remedies: **activation checkpointing** (store only layer inputs, recompute inside the layer during backward: memory per layer drops to $O(sbh)$ at the cost of one extra forward, ≈ +33% compute), FlashAttention (never materialise the $s\times s$ attention matrix, Chapter 20), and sequence parallelism.

**Inference memory.** Weights ($2N$ bytes in bf16, $N/2$ in 4-bit) plus the **KV cache**: $2\times n_{\text{layers}}\times n_{\text{kv heads}}\times d_{\text{head}}\times\text{ctx}\times b\times$ bytes. Grouped-query attention reduces $n_{\text{kv heads}}$; paged attention allocates the cache in blocks to avoid fragmentation.

---

## 32.3 The roofline model

A kernel performs $F$ FLOPs and moves $Q$ bytes between memory and compute. Its **arithmetic intensity** is $I=F/Q$. With peak compute $\pi$ (FLOP/s) and memory bandwidth $\beta$ (B/s), attainable performance is
$$
P=\min(\pi,\;\beta I).
$$
*Reason:* time is at least $F/\pi$ (compute) and at least $Q/\beta$ (data movement); with perfect overlap time $=\max(F/\pi,Q/\beta)$, so $P=F/\text{time}=\min(\pi,\beta F/Q)$. The **ridge point** $I^\ast=\pi/\beta$ (≈ 100–300 FLOP/byte on modern accelerators) separates memory-bound ($I<I^\ast$) from compute-bound kernels.
* Square matmul, $n\times n$, fp16: $F=2n^3$, $Q\approx3\cdot2n^2$ bytes, so $I\approx n/3$: compute-bound for $n\gtrsim1000$.
* Elementwise ops (activation, layer norm, residual add): $I\approx0.1$–$1$: memory-bound. **Kernel fusion** (do several elementwise ops while data is in registers) is a major speed-up — compilers (XLA, torch.compile, Triton) do this.
* LLM decoding with batch 1: each weight is read once per token for 2 FLOPs, $I\approx1$: memory-bound. Batching many requests raises $I$ — why serving systems batch continuously.

---

## 32.4 Numerical precision

| Format | Exponent bits | Mantissa bits | Max | Smallest normal | Use |
|---|---|---|---|---|---|
| fp32 | 8 | 23 | $3.4\times10^{38}$ | $1.2\times10^{-38}$ | master weights, reductions |
| fp16 | 5 | 10 | 65504 | $6.1\times10^{-5}$ | inference, older training |
| bf16 | 8 | 7 | $3.4\times10^{38}$ | $1.2\times10^{-38}$ | training default |
| fp8 (E4M3/E5M2) | 4/5 | 3/2 | 448/57344 | — | matmuls with per-tensor scaling |

**fp16 problems.** Small gradients ($<6\times10^{-8}$ even counting subnormals) underflow to zero; large activations overflow. **Loss scaling:** multiply the loss by $S$ (e.g. $2^{16}$) so gradients are representable, unscale before the optimiser step, and reduce $S$ dynamically when infs appear. **bf16** has fp32's exponent range, so no loss scaling is needed, at the price of fewer mantissa bits (relative precision $2^{-8}\approx0.4\%$) — fine for matmul inputs if accumulation is in fp32.

**Accumulation.** Summing many small numbers in low precision loses them: in bf16, $1+2^{-9}=1$. Hence fp32 accumulators in matmuls, fp32 master weights (an update $\eta g$ can be smaller than the bf16 spacing of $w$), and Kahan or pairwise summation in reductions. The lab demonstrates all three effects.

**Quantisation for inference.** Post-training int8/int4 weight quantisation with per-channel or group scales (GPTQ, AWQ) keeps quality for LLMs; outlier channels require special handling (LLM.int8, SmoothQuant). Quantisation-aware training simulates rounding during training with the straight-through estimator.

---

## 32.5 Parallelism

**Data parallelism (DP).** Replicate the model on $P$ devices; each processes $b/P$ examples; **all-reduce** gradients, then all take the same step. Correctness: the full-batch gradient is the average of shard gradients, $\nabla\frac1b\sum_i\ell_i=\frac1P\sum_p\nabla\frac{P}{b}\sum_{i\in p}\ell_i$. Communication: a ring all-reduce sends $2\frac{P-1}{P}\times$(gradient bytes) per device, nearly independent of $P$; overlap it with backward by bucketing.

**ZeRO / FSDP.** DP replicates 16 bytes/param on every device. Shard instead: stage 1 shards optimiser states ($4+4+4$ bytes → divided by $P$), stage 2 also gradients, stage 3 also parameters (gathered layer by layer just in time, then freed). Memory per device for stage 3 ≈ $16N/P$ plus activations, at ~1.5× DP communication.

**Tensor parallelism (TP).** Split individual matmuls. In an MLP $Y=\mathrm{GeLU}(XA)B$, split $A$ by columns $[A_1,A_2]$: each device computes $\mathrm{GeLU}(XA_i)$ independently (GeLU is elementwise); split $B$ by rows, each computes $\mathrm{GeLU}(XA_i)B_i$; one all-reduce sums the partial outputs (Megatron-LM). Attention splits by heads. Needs fast interconnect (within a node).

**Pipeline parallelism (PP).** Put consecutive layers on different devices; split the batch into $m$ micro-batches to keep devices busy. With $p$ stages, the idle "bubble" fraction is $\frac{p-1}{m+p-1}$ (GPipe; 1F1B schedules reduce memory). *Derivation:* the pipeline needs $m+p-1$ time slots to process $m$ micro-batches through $p$ stages; each stage is busy for $m$ of them.

**Sequence/context parallelism** splits long sequences across devices (ring attention). **Expert parallelism** places mixture-of-experts experts on different devices with all-to-all token routing. Large runs combine them ("3D/4D parallelism"): TP within nodes, PP across a few nodes, DP/FSDP across the rest.

**Gradient accumulation** simulates a large batch on small memory: sum gradients over $k$ micro-batches (each loss divided by $k$) before stepping; identical to one big batch except for batch-norm statistics.

---

## 32.6 Reproducibility, MLOps and serving

**Reproducibility.** Fix and log seeds; record versions of code (git hash), data (content hash, DVC or similar), environment (lockfile/container) and hardware. Know which operations are nondeterministic (atomic adds in GPU reductions) and enable deterministic modes when you need bitwise reproducibility. Report variability over seeds (Chapter 33).

**Experiment tracking.** Log configs, metrics, artifacts and checkpoints automatically (e.g. MLflow, Weights & Biases, plain JSON + git). Never select hyperparameters on the test set.

**Data pipelines.** Validation of schemas and statistics; deduplication; train/test leakage checks (near-duplicates across splits — a frequent source of inflated results in materials and bio datasets); dataset cards documenting provenance and licences.

**Serving.** Export (ONNX, TorchScript, compiled graphs); batch dynamically; quantise; cache (KV cache, embedding cache); set latency SLOs and measure p50/p99, not just the mean. For LLMs: continuous batching, paged KV cache, speculative decoding (a small draft model proposes tokens, the large model verifies them in one pass; exact sampling via rejection).

**Monitoring.** Track input distributions (population stability index, KS tests), prediction distributions, and delayed labels; alert on drift; retrain with care (feedback loops). Shadow deployment and A/B tests before full rollout.

**Scientific computing specifics.** ML models inside simulations (MLIPs in molecular dynamics, surrogates in solvers) need: energy conservation checks, precision choices (fp64 sometimes needed for forces/integration), deterministic results for publication, and couplings to codes like LAMMPS, ASE, VASP/Quantum ESPRESSO workflows.

---

## 32.7 Code lab

```python
import numpy as np, time
rng = np.random.default_rng(0)

# 1) Memory and compute calculator for transformer training
def train_budget(N, tokens, devices, mfu=0.4, peak=1e15, zero_stage=0):
    bytes_per_param = {0: 16, 1: 4 + 12 / devices, 2: 2 + 14 / devices, 3: 16 / devices}[zero_stage]
    flops = 6 * N * tokens
    days = flops / (devices * mfu * peak) / 86400
    return bytes_per_param * N / 1e9, flops, days
for stage in [0, 1, 2, 3]:
    mem, flops, days = train_budget(7e9, 2e12, 512, zero_stage=stage)
    print(f"7B params, 2T tokens, 512 devices, ZeRO-{stage}: model+optimizer {mem:6.1f} GB/device, {flops:.1e} FLOPs, {days:.1f} days")

# 2) Roofline: measured matmul throughput rises with size (intensity n/3), elementwise stays low
for n in [64, 256, 1024]:
    A = rng.normal(size=(n, n)).astype(np.float32); B = rng.normal(size=(n, n)).astype(np.float32)
    reps = max(1, int(2e8 / n ** 3)); t = time.perf_counter()
    for _ in range(reps): A @ B
    dt = (time.perf_counter() - t) / reps
    print(f"matmul n={n:5d}: {2 * n ** 3 / dt / 1e9:7.1f} GFLOP/s  (arithmetic intensity ~{n / 3:.0f} FLOP/byte at fp16)")
x = rng.normal(size=10_000_000).astype(np.float32); t = time.perf_counter(); y = np.maximum(x, 0) * 1.5 + 0.1
dt = time.perf_counter() - t
print(f"elementwise relu*a+b on 1e7 floats: {3e7 / dt / 1e9:.2f} GFLOP/s (memory-bound, intensity ~0.4 FLOP/byte)")

# 3) Precision effects
print("fp16 underflow: 1e-8 ->", np.float16(1e-8), "; with loss scale 2^16 and unscale in fp32:",
      np.float32(np.float16(1e-8 * 2 ** 16)) / 2 ** 16)
with np.errstate(over="ignore"):
    print("fp16 overflow: 70000 ->", np.float16(70000.0))
bf16 = lambda v: (np.asarray(v, np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32)   # truncate to bf16
print("bf16: 1 + 2^-9 ->", float(bf16(1 + 2 ** -9)), "; 1e-30 representable:", float(bf16(1e-30)) > 0)
w = np.float32(1.0); upd = 1e-4
w_bf = bf16(w)
for _ in range(1000): w_bf = bf16(w_bf + upd)          # updates applied directly in bf16 are lost
w32 = w + 1000 * upd
print(f"1000 updates of 1e-4 to w=1: bf16 weights -> {float(w_bf):.4f}, fp32 master weights -> {w32:.4f}")
vals = np.full(100000, 0.1, np.float32)
s16 = np.float16(0)
for v_ in vals[:20000]: s16 = np.float16(s16 + np.float16(v_))
print(f"sum of 20000 x 0.1: naive fp16 accumulation {float(s16):.1f}, fp32 {float(vals[:20000].sum()):.1f}")

# 4) Data parallelism and gradient accumulation give the same gradient as one big batch
X = rng.normal(size=(64, 10)); y = rng.normal(size=64); wv = rng.normal(size=10)
grad = lambda Xs, ys: Xs.T @ (Xs @ wv - ys) / len(ys)
full = grad(X, y)
dp = np.mean([grad(X[p::4], y[p::4]) for p in range(4)], axis=0)       # 4 devices, equal shards, all-reduce mean
acc = sum(grad(X[i:i + 16], y[i:i + 16]) / 4 for i in range(0, 64, 16))  # 4 micro-batches accumulated
print(f"max |DP - full| = {np.abs(dp - full).max():.1e}, max |accumulated - full| = {np.abs(acc - full).max():.1e}")

# 5) Pipeline bubble fraction (p-1)/(m+p-1)
for p, m in [(4, 4), (4, 16), (8, 64)]:
    print(f"pipeline stages p={p}, micro-batches m={m}: bubble {(p - 1) / (m + p - 1):.1%}")
```

---

## 32.8 Worked problems

**Problem 1.** How much KV cache does a 32-layer model with 8 KV heads of dimension 128 need for a batch of 16 sequences of 8,192 tokens in bf16?
*Solution.* $2\times32\times8\times128\times8192\times16\times2$ bytes $=2\times32\times8\times128=65{,}536$ values per token; $\times8192\times16=8.6\times10^9$ values; $\times2$ bytes $=17.2$ GB.

**Problem 2.** A 70B model must be trained with Adam in mixed precision on 80 GB devices. What is the minimum number of devices to fit model and optimiser state with ZeRO-3 (ignoring activations)?
*Solution.* $16\times70\times10^9=1.12$ TB. Divided by 80 GB = 14 devices; in practice leave ≥ 30% for activations and buffers, so ~20–32.

**Problem 3.** Why is LLM decoding memory-bound, and why does batching help?
*Solution.* Each token step reads all $N$ weights ($2N$ bytes) to do $2N$ FLOPs per sequence: intensity ≈ 1 FLOP/byte, far below the ridge (~200). With batch $b$, the same weight read serves $b$ sequences: intensity ≈ $b$, approaching compute-bound for $b$ in the hundreds (until the KV cache reads dominate).

---

## 32.9 Quiz

**Q1 (single).** Training FLOPs for a dense transformer with $N$ parameters on $D$ tokens are approximately

- (A) $2ND$ (B) $6ND$ (C) $N^2D$ (D) $ND/6$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** 2 for the forward matmuls and 4 for the two backward matmuls per parameter per token.
</details>

**Q2 (single).** A kernel with arithmetic intensity below the ridge point is

- (A) compute-bound (B) memory-bandwidth-bound (C) latency-free (D) impossible

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $P=\beta I<\pi$.
</details>

**Q3 (single).** bf16 needs no loss scaling because

- (A) it has more mantissa bits than fp16 (B) it has the same exponent range as fp32 (C) gradients are always large (D) it is integer-based

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It has fewer mantissa bits than fp16 (7 vs 10); the 8-bit exponent prevents underflow.
</details>

**Q4 (single).** ZeRO stage 3 shards

- (A) only optimiser states (B) optimiser states and gradients (C) optimiser states, gradients and parameters (D) activations only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Parameters are gathered just in time for each layer.
</details>

**Q5 (single).** The pipeline bubble with 8 stages and 64 micro-batches is about

- (A) 1% (B) 10% (C) 50% (D) 88%

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $(8-1)/(64+8-1)=7/71\approx9.9\%$.
</details>

**Q6 (multiple).** Why keep fp32 master weights in mixed-precision training?

- (A) small updates would be rounded away in bf16 (B) fp32 matmuls are faster (C) accumulated updates stay accurate (D) optimiser states need range and precision

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.** The lab shows 1000 updates of $10^{-4}$ vanishing in bf16. fp32 matmuls are slower than bf16 on accelerators.
</details>

**Q7 (multiple).** Activation memory can be reduced by

- (A) activation checkpointing (B) FlashAttention (C) sequence parallelism (D) increasing the batch size

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Larger batches increase activation memory.
</details>

**Q8 (multiple).** Good reproducibility practice includes

- (A) logging the git hash, data hash and environment (B) reporting results over several seeds (C) selecting hyperparameters on the test set (D) enabling deterministic kernels when exact reproduction matters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Tuning on the test set invalidates the reported result.
</details>

---

## 32.10 Projects

!!! example "Project 32.1 — Profile and speed up a scientific ML training loop"
    Take a GNN interatomic potential or neural operator training script. Profile it (time per step broken down by data loading, forward, backward, optimiser), compute MFU, and apply in order: data-loader fixes, mixed precision (check force accuracy in bf16 vs fp32), kernel fusion/compilation, activation checkpointing, and multi-device data parallelism. Report speed-ups and any accuracy changes in a table with error bars.

!!! example "Project 32.2 — A reproducible, monitored research pipeline"
    Build a pipeline that downloads a public dataset with a pinned hash, checks for train/test near-duplicates, trains a model with tracked configs, evaluates over five seeds, and produces a report automatically. Add drift monitoring by simulating a distribution shift and alerting via a PSI threshold. Package it in a container and verify a colleague can reproduce the numbers exactly.

---

## 32.11 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Low-precision training (fp8, fp4) without quality loss** | Scaling strategies, stochastic rounding, outlier-aware formats | MLSys, ICML, NeurIPS |
| **Efficient long-context training and inference** | Sequence parallelism, KV compression, sparse/linear attention | MLSys, OSDI, ICLR |
| **ML surrogates inside HPC simulations** | Coupling MLIPs/neural operators to HPC codes, error control, exascale workflows | SC, J. Chem. Phys., npj Comput Mater |
| **Energy and carbon efficiency of ML** | Measurement standards, hardware-aware architecture search | MLSys, NeurIPS D&B |

---

## 32.12 Summary

* Training costs ≈ $6ND$ FLOPs and ≈16 bytes/parameter for Adam in mixed precision, plus activations.
* The roofline model separates memory-bound from compute-bound kernels; fusion and batching raise arithmetic intensity.
* bf16 with fp32 accumulation and master weights is the training default; fp16 needs loss scaling.
* DP, ZeRO/FSDP, TP, PP and sequence/expert parallelism combine to train large models; reproducibility and monitoring make results trustworthy.
