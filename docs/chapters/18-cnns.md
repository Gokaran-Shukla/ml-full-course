# Chapter 18 — Convolutional networks

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Define discrete convolution/cross-correlation, compute output shapes, parameters and receptive fields.
    2. Prove translation equivariance of convolution and explain how pooling gives approximate invariance.
    3. Derive the backward pass of a convolution layer (it is again a convolution).
    4. Explain the design of modern CNN families (VGG, ResNet, U-Net, EfficientNet/ConvNeXt) and when CNNs beat transformers.
    5. Apply CNNs to scientific images and grids: microscopy, lattice configurations, spectra, PDE fields.

**Prerequisites:** Chapters 2, 16, 17.

---

## 18.1 Convolution as weight sharing

For a 2-D input with $C_{\text{in}}$ channels and a kernel $\mathbf{K}\in\mathbb{R}^{C_{\text{out}}\times C_{\text{in}}\times k\times k}$, deep-learning "convolution" is cross-correlation:
$$
Y_{o,i,j}=b_o+\sum_{c=1}^{C_{\text{in}}}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1}K_{o,c,u,v}\,X_{c,\,si+u-p,\,sj+v-p},
$$
with stride $s$ and zero padding $p$. (True convolution flips the kernel; since kernels are learned, the distinction is irrelevant.)

**Output size.** $H_{\text{out}}=\left\lfloor\frac{H+2p-k}{s}\right\rfloor+1$. *Derivation:* the kernel's top-left corner can sit at padded positions $0,s,2s,\dots$ as long as it fits: $si\le H+2p-k$.

**Parameters** $C_{\text{out}}C_{\text{in}}k^2+C_{\text{out}}$, independent of image size — compared with a dense layer on a $224\times224\times3$ image ($\sim150$k inputs per unit), a $3\times3$ conv with 64 filters has 1,792 parameters. Two priors are built in: **locality** (each output depends on a small neighbourhood) and **weight sharing** (the same detector everywhere).

**Receptive field** of a stack: $r_\ell=r_{\ell-1}+(k_\ell-1)\prod_{m<\ell}s_m$, $r_0=1$. Three $3\times3$ stride-1 layers see $7\times7$ with $3\cdot9C^2=27C^2$ weights instead of $49C^2$ for one $7\times7$ layer, with more non-linearities (the VGG argument). Dilation $d$ multiplies the kernel's extent: $k_{\text{eff}}=d(k-1)+1$.

---

## 18.2 Equivariance and invariance

Let $(T_\mathbf{t}X)(\mathbf{x})=X(\mathbf{x}-\mathbf{t})$ be a translation (on an infinite or periodic grid).

**Theorem.** Convolution commutes with translation: $\mathrm{conv}(T_\mathbf{t}X)=T_\mathbf{t}\,\mathrm{conv}(X)$.
*Proof.* $(\mathrm{conv}\,T_\mathbf{t}X)(\mathbf{x})=\sum_\mathbf{u}K(\mathbf{u})X(\mathbf{x}+\mathbf{u}-\mathbf{t})=(\mathrm{conv}\,X)(\mathbf{x}-\mathbf{t})=(T_\mathbf{t}\,\mathrm{conv}X)(\mathbf{x})$. Pointwise non-linearities also commute with $T_\mathbf{t}$, so a stack of stride-1 conv + activation layers is equivariant. ∎

**Converse (why convolution is *the* answer).** Any linear map $L$ on signals over a periodic grid that commutes with all translations is a convolution. *Proof sketch:* let $\mathbf{e}_0$ be the delta at the origin and $K=L\mathbf{e}_0$. Any signal is $X=\sum_\mathbf{t}X(\mathbf{t})T_\mathbf{t}\mathbf{e}_0$, so $LX=\sum_\mathbf{t}X(\mathbf{t})T_\mathbf{t}K$, a convolution with $K$. This is the starting point of geometric deep learning (Chapter 21): equivariance to a group forces a convolution-like structure on that group.

**Invariance.** Global average pooling $\frac{1}{|\Omega|}\sum_\mathbf{x}Y(\mathbf{x})$ is exactly translation-invariant on periodic grids. Strided convolution and max-pooling break exact equivariance (aliasing); anti-aliased downsampling (blur before subsampling) restores much of it. On non-periodic grids, zero padding leaks absolute position information near borders.

**Physics connection.** For lattice models with periodic boundary conditions (Ising, Hubbard configurations), use **circular padding** to keep exact translation symmetry; add rotation/reflection augmentation or group convolutions for point-group symmetry.

---

## 18.3 Backward pass

Take one channel, stride 1, valid padding: $Y_{ij}=\sum_{u,v}K_{uv}X_{i+u,j+v}$. With $G_{ij}=\partial\mathcal{L}/\partial Y_{ij}$:
1. **Kernel gradient.** $\frac{\partial\mathcal{L}}{\partial K_{uv}}=\sum_{i,j}G_{ij}X_{i+u,j+v}$: the cross-correlation of the input with the output gradient.
2. **Input gradient.** $X_{ab}$ appears in $Y_{ij}$ when $i=a-u$, $j=b-v$: $\frac{\partial\mathcal{L}}{\partial X_{ab}}=\sum_{u,v}G_{a-u,b-v}K_{uv}$ (terms outside $G$'s range are zero) — a **full convolution** of $G$ with $K$ (equivalently, cross-correlation with the kernel flipped by 180°, after zero padding $G$ by $k-1$).
3. With channels: sum over $o$ for the input gradient, and over batch for the kernel gradient. With stride $s$, the input gradient is a "transposed convolution" (insert $s-1$ zeros between gradient entries), the same operation used for learned upsampling in decoders.

**Implementation.** im2col unrolls each $k\times k\times C_{\text{in}}$ patch into a row, turning convolution into one GEMM: $(HW)\times(C_{\text{in}}k^2)$ times $(C_{\text{in}}k^2)\times C_{\text{out}}$. FFT convolution is $O(N\log N)$ and wins for large kernels; Winograd minimises multiplications for $3\times3$.

---

## 18.4 Architectures

| Family | Key idea | Why it worked |
|---|---|---|
| LeNet, AlexNet | conv–pool stacks, ReLU, dropout, GPUs | first large-scale wins |
| VGG | only $3\times3$ convs, depth 16–19 | simplicity; receptive field via depth |
| Inception | parallel multi-scale branches, $1\times1$ bottlenecks | compute efficiency |
| ResNet | residual blocks, BatchNorm | trainable at 100+ layers (Chapter 17) |
| U-Net | encoder–decoder with skip connections at each scale | dense prediction (segmentation) with fine detail |
| MobileNet | depthwise-separable convs ($k^2C+C^2$ vs $k^2C^2$ per position) | mobile efficiency |
| EfficientNet | compound scaling of depth, width, resolution | Pareto-optimal scaling |
| ConvNeXt | modernised ResNet (large kernels, LayerNorm, GELU, inverted bottleneck) | matches vision transformers |

**CNN vs transformer.** CNNs have strong locality/translation priors and win in low-data regimes and on high-resolution dense tasks; vision transformers (Chapter 20) win with large data and pre-training. Hybrids are common.

**$1\times1$ convolution** is a per-pixel dense layer mixing channels: used to change width cheaply.

---

## 18.5 CNNs in science

* **Microscopy and imaging:** U-Nets segment cells (biology), grains and defects (materials, electron microscopy), and denoise cryo-EM micrographs (Chapter 42).
* **Lattice physics:** classify phases of the Ising model from spin configurations; a CNN trained on $T\ll T_c$ vs $T\gg T_c$ locates $T_c$ (Carrasquilla & Melko, Chapter 37).
* **Fields on grids:** surrogate solvers for PDEs (flow fields, climate), jet images in particle physics, gravitational-wave spectrograms, astronomical images (galaxy morphology, lensing).
* **1-D signals:** spectra (XRD, Raman, NMR), genomics sequences with 1-D convolutions detecting motifs (Chapter 41).

---

## 18.6 Code lab

```python
import numpy as np
from scipy.signal import correlate2d
rng = np.random.default_rng(0)

def conv2d(X, K, b=None, stride=1, pad=0, circular=False):
    """X: (C_in, H, W), K: (C_out, C_in, k, k). im2col + matmul."""
    Cin, H, W = X.shape
    Cout, _, k, _ = K.shape
    if pad:
        X = np.pad(X, ((0, 0), (pad, pad), (pad, pad)), mode="wrap" if circular else "constant")
    Hp, Wp = X.shape[1:]
    Ho, Wo = (Hp - k) // stride + 1, (Wp - k) // stride + 1
    cols = np.empty((Ho * Wo, Cin * k * k))
    r = 0
    for i in range(0, Ho * stride, stride):
        for j in range(0, Wo * stride, stride):
            cols[r] = X[:, i:i + k, j:j + k].ravel(); r += 1
    Y = cols @ K.reshape(Cout, -1).T
    if b is not None:
        Y = Y + b
    return Y.T.reshape(Cout, Ho, Wo)

# 1) correctness vs scipy, and output-size formula
X = rng.normal(size=(3, 12, 10)); K = rng.normal(size=(4, 3, 3, 3))
Y = conv2d(X, K)
ref = np.stack([sum(correlate2d(X[c], K[o, c], mode="valid") for c in range(3)) for o in range(4)])
print("matches scipy:", np.allclose(Y, ref), " shape:", Y.shape)
print("stride 2, pad 1 output:", conv2d(X, K, stride=2, pad=1).shape, " formula:", ((12 + 2 - 3) // 2 + 1, (10 + 2 - 3) // 2 + 1))

# 2) exact translation equivariance with circular padding
Xs = np.roll(X, shift=(2, 3), axis=(1, 2))
eq = np.allclose(conv2d(Xs, K, pad=1, circular=True), np.roll(conv2d(X, K, pad=1, circular=True), (2, 3), axis=(1, 2)))
eq0 = np.allclose(conv2d(Xs, K, pad=1), np.roll(conv2d(X, K, pad=1), (2, 3), axis=(1, 2)))
print("equivariant with circular padding:", eq, "| with zero padding:", eq0)

# 3) backward pass: kernel and input gradients vs finite differences (1 channel)
x = rng.normal(size=(1, 6, 6)); k = rng.normal(size=(1, 1, 3, 3)); G = rng.normal(size=(1, 4, 4))
L = lambda x, k: np.sum(G * conv2d(x, k))
dK = correlate2d(x[0], G[0], mode="valid")                     # step 1
dX = np.zeros((6, 6))                                          # step 2: full convolution
for u in range(3):
    for v in range(3):
        dX[u:u + 4, v:v + 4] += G[0] * k[0, 0, u, v]
e = 1e-6
numK = np.array([[(L(x, k + e * np.eye(9)[3*u+v].reshape(1,1,3,3)) - L(x, k - e * np.eye(9)[3*u+v].reshape(1,1,3,3))) / (2*e) for v in range(3)] for u in range(3)])
numX = np.array([[(L(x + e * np.eye(36)[6*a+bb].reshape(1,6,6), k) - L(x - e * np.eye(36)[6*a+bb].reshape(1,6,6), k)) / (2*e) for bb in range(6)] for a in range(6)])
print("kernel grad error:", np.abs(numK - dK).max(), " input grad error:", np.abs(numX - dX).max())

# 4) receptive field calculator
def rf(layers):
    r, jump = 1, 1
    for k_, s_ in layers:
        r += (k_ - 1) * jump; jump *= s_
    return r
print("RF of three 3x3 stride-1 convs:", rf([(3, 1)] * 3), "| ResNet-like stem (7x7 s2, 3x3 pool s2) + 4 3x3 convs:", rf([(7, 2), (3, 2)] + [(3, 1)] * 4))
```

---

## 18.7 Worked problems

**Problem 1.** Input $32\times32\times3$, conv with 16 filters $5\times5$, stride 1, no padding; then $2\times2$ max-pool stride 2. Output shape and parameter count?
*Solution.* Conv: $(32-5)/1+1=28$ → $28\times28\times16$, params $16\cdot3\cdot25+16=1216$. Pool: $14\times14\times16$, no params.

**Problem 2.** Compare multiply-accumulates for a standard $3\times3$ conv and a depthwise-separable one with $C_{\text{in}}=C_{\text{out}}=256$ at $56\times56$.
*Solution.* Standard: $56^2\cdot9\cdot256^2\approx1.85\times10^9$. Depthwise $56^2\cdot9\cdot256\approx7.2\times10^6$ plus pointwise $56^2\cdot256^2\approx2.06\times10^8$; total $\approx2.13\times10^8$, about $8.7\times$ cheaper ($\approx1/(1/C+1/k^2)$).

**Problem 3.** A CNN trained to detect a defect fails when the defect is near the image border. Why?
*Solution.* Zero padding changes the statistics at borders and breaks equivariance there; the training set may also lack border examples. Fixes: reflective/circular padding where physical, random crops/translations, or tiling with overlap.

---

## 18.8 Quiz

**Q1 (single).** Output width for $W=64$, $k=5$, $s=2$, $p=2$:

- (A) 30 (B) 31 (C) 32 (D) 64

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $\lfloor(64+4-5)/2\rfloor+1=\lfloor31.5\rfloor+1=32$.
</details>

**Q2 (single).** A conv layer with $C_{\text{in}}=64$, $C_{\text{out}}=128$, $k=3$, with bias, has how many parameters?

- (A) 73,728 (B) 73,856 (C) 1,152 (D) 8,192

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $128\cdot64\cdot9=73{,}728$ weights $+128$ biases.
</details>

**Q3 (single).** The gradient of the loss with respect to a conv layer's input is

- (A) a pooling of the gradient (B) a full convolution of the output gradient with the kernel (180°-flipped correlation) (C) the kernel itself (D) zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Derived in 18.3 step 2 and verified in the lab.
</details>

**Q4 (single).** Which operation is exactly translation-invariant on a periodic grid?

- (A) max-pool with stride 2 (B) global average pooling (C) a dense layer on flattened pixels (D) zero-padded convolution

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Summing over all positions is unchanged by any shift. Strided pooling aliases (A); dense layers have no symmetry (C); zero padding breaks equivariance at borders (D).
</details>

**Q5 (single).** The receptive field of two stacked $3\times3$ stride-2 convolutions is

- (A) 5 (B) 7 (C) 9 (D) 6

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $r_1=1+2\cdot1=3$; $r_2=3+2\cdot2=7$ (the second layer's step is multiplied by the first stride).
</details>

**Q6 (multiple).** Which priors are built into a standard CNN?

- (A) locality (B) translation equivariance (C) rotation equivariance (D) weight sharing across positions

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Rotation equivariance requires group convolutions or steerable filters (Chapter 21); otherwise it is only learned from augmentation.
</details>

**Q7 (multiple).** For classifying phases of a 2-D Ising model with periodic boundaries, good choices are

- (A) circular padding (B) global average pooling before the classifier (C) augmenting with spin flip $s\to-s$ when the task is symmetric (D) random crops that break periodicity

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** These respect the lattice's translation and $\mathbb{Z}_2$ symmetries. Crops (D) destroy the periodic structure and change finite-size statistics.
</details>

**Q8 (multiple).** Depthwise-separable convolutions

- (A) factor spatial and channel mixing (B) cut compute by roughly $1/(1/C+1/k^2)$ (C) increase parameter count (D) are used in MobileNet and ConvNeXt-like blocks

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** They reduce parameters as well as compute (C false).
</details>

---

## 18.9 Projects

!!! example "Project 18.1 — Learning the Ising critical temperature"
    Generate 2-D Ising configurations with Metropolis or Wolff for $L\in\{16,32,64\}$ and many temperatures. Train a CNN (circular padding, global pooling) on $T<2.0$ vs $T>2.6$ only, then evaluate the predicted ordered-phase probability across $T$. Use the crossing point of curves for different $L$ with finite-size scaling to estimate $T_c$ and compare with Onsager's $2/\ln(1+\sqrt2)\approx2.269$. Probe what the network learned (is it the magnetisation?).

!!! example "Project 18.2 — Segmenting microscopy images with few labels"
    Train a U-Net on a public microscopy segmentation dataset (cells or nanoparticles). Compare training from scratch, ImageNet pre-training and self-supervised pre-training (Chapter 24) with 10, 50 and 200 labelled images. Report Dice/IoU with confidence intervals and failure analysis.

---

## 18.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Exact symmetry beyond translation** on grids (rotations, scale, gauge) | Group and steerable CNNs, gauge-equivariant convolutions for lattice field theory | ICML, PRD, PRL |
| **Resolution-independent operators** for scientific fields | Neural operators (Fourier, wavelet) vs CNN surrogates; discretisation invariance (Chapter 34) | NeurIPS, J. Comput. Phys. |
| **Aliasing and robustness** of strided CNNs | Signal-processing-aware downsampling; certified shift invariance | CVPR, ICLR |
| **Label-efficient scientific imaging** | Self-supervised pre-training on unlabelled micrographs, physics-informed augmentations | Nature Methods, npj Comput. Mater. |

---

## 18.11 Summary

* Convolution = locality + weight sharing; output size $\lfloor(H+2p-k)/s\rfloor+1$.
* Convolutions are exactly the translation-equivariant linear maps; pooling yields invariance.
* Backward passes of convolutions are convolutions (full/transposed).
* Residual, U-Net and separable designs dominate; CNNs remain strong for scientific images and lattices.
