# Chapter 1 — Python and scientific computing for ML

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    After this chapter you can:

    1. represent data as NumPy arrays and reason about shape, dtype, strides and memory layout;
    2. replace Python loops by vectorised, broadcast expressions and predict the resulting shapes;
    3. explain floating-point error, catastrophic cancellation and the log-sum-exp trick, and write numerically stable code;
    4. make experiments reproducible with explicit random generators and seeds;
    5. measure where time goes in a program and speed up the bottleneck.

**Prerequisites:** basic Python (functions, lists, loops). No prior ML.

---

## 1.1 Why arrays?

Machine learning is linear algebra on large tables of numbers. A data set of $n$ examples with $d$ features is a matrix $\mathbf{X}\in\mathbb{R}^{n\times d}$; a batch of images is a 4-D array (batch, channel, height, width); attention weights in a transformer are a 4-D array (batch, heads, queries, keys). Python lists store pointers to boxed objects scattered in memory, so a loop over a million floats does a million dictionary look-ups and type checks. A NumPy array stores raw numbers **contiguously** and dispatches whole-array operations to compiled C/Fortran code (BLAS, LAPACK). The speed-up is typically 10–1000×.

### Anatomy of an array

An `ndarray` is four things:

| Attribute | Meaning |
|---|---|
| `data` | pointer to a block of raw bytes |
| `dtype` | how to interpret each element (e.g. `float64` = 8 bytes) |
| `shape` | tuple of sizes per axis, e.g. `(3, 4)` |
| `strides` | bytes to jump to move one step along each axis |

For a C-ordered (row-major) `float64` array of shape `(3, 4)` the strides are `(32, 8)`: moving one row skips 4 elements × 8 bytes = 32 bytes; moving one column skips 8 bytes. **Transposing does not copy data**: it swaps the strides to `(8, 32)`. Many operations (`reshape`, slicing with steps, `transpose`) return *views* that share memory; others (fancy indexing with integer arrays, boolean masks) return *copies*.

```python
import numpy as np
A = np.arange(12, dtype=np.float64).reshape(3, 4)
print(A.strides)            # (32, 8)
print(A.T.strides)          # (8, 32): a view, no copy
B = A[:, ::2]               # slicing -> view
B[0, 0] = 100.0
print(A[0, 0])              # 100.0, A changed too
C = A[[0, 2]]               # fancy indexing -> copy
C[0, 0] = -1.0
print(A[0, 0])              # still 100.0
print(np.shares_memory(A, B), np.shares_memory(A, C))   # True False
```

---

## 1.2 Broadcasting

Broadcasting lets you combine arrays of different shapes without copying. **Rule:** align shapes from the right; two sizes are compatible if they are equal or one of them is 1; a missing axis counts as size 1. The result has, on each axis, the larger size.

**Example.** Shapes `(5, 1, 3)` and `(4, 3)`:

```
(5, 1, 3)
(   4, 3)   -> pad on the left -> (1, 4, 3)
result      -> (5, 4, 3)
```

### Derivation: all pairwise squared distances without a loop

Given $\mathbf{X}\in\mathbb{R}^{n\times d}$ and $\mathbf{Y}\in\mathbb{R}^{m\times d}$ we want $D_{ij}=\|\mathbf{x}_i-\mathbf{y}_j\|^2$.

1. Expand the square: $\|\mathbf{x}_i-\mathbf{y}_j\|^2=(\mathbf{x}_i-\mathbf{y}_j)^\top(\mathbf{x}_i-\mathbf{y}_j)$.
2. Multiply out: $=\mathbf{x}_i^\top\mathbf{x}_i-\mathbf{x}_i^\top\mathbf{y}_j-\mathbf{y}_j^\top\mathbf{x}_i+\mathbf{y}_j^\top\mathbf{y}_j$.
3. The two middle terms are equal scalars (a scalar equals its transpose), so $=\|\mathbf{x}_i\|^2-2\,\mathbf{x}_i^\top\mathbf{y}_j+\|\mathbf{y}_j\|^2$.
4. In matrix form: let $\mathbf{a}=(\|\mathbf{x}_i\|^2)_i$ (shape $n$), $\mathbf{b}=(\|\mathbf{y}_j\|^2)_j$ (shape $m$). Then $\mathbf{D}=\mathbf{a}\mathbf{1}^\top-2\mathbf{X}\mathbf{Y}^\top+\mathbf{1}\mathbf{b}^\top$.
5. In NumPy, `a[:, None]` has shape `(n,1)`, `b[None, :]` has shape `(1,m)`, and `X @ Y.T` has shape `(n,m)`; broadcasting adds them to shape `(n,m)`.

```python
import numpy as np
rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 16)), rng.normal(size=(300, 16))
a = (X**2).sum(1); b = (Y**2).sum(1)
D = a[:, None] - 2 * X @ Y.T + b[None, :]
D = np.maximum(D, 0.0)          # round-off can make tiny negatives
D_loop = np.array([[((x - y)**2).sum() for y in Y] for x in X])
print(np.abs(D - D_loop).max())  # ~1e-13
```

The `np.maximum(D, 0)` line matters: step 3 subtracts large nearly equal numbers when $\mathbf{x}_i\approx\mathbf{y}_j$, which leads us to floating point.

---

## 1.3 Floating point and numerical stability

A `float64` stores $x=(-1)^s\,(1.f)_2\times 2^{e-1023}$ with a 52-bit fraction $f$. Two facts follow.

* **Machine epsilon** $\varepsilon=2^{-52}\approx2.2\times10^{-16}$ is the gap between 1 and the next representable number. Every arithmetic operation is exact up to a relative error of at most $\varepsilon/2$: $\mathrm{fl}(a\circ b)=(a\circ b)(1+\delta)$ with $|\delta|\le\varepsilon/2$.
* **Range** is about $10^{\pm308}$. `float32` has $\varepsilon\approx1.2\times10^{-7}$ and range $10^{\pm38}$; `float16` has $\varepsilon\approx10^{-3}$ and range up to 65504. This is why mixed-precision training (Chapter 32) needs care.

### Catastrophic cancellation

Suppose $a$ and $b$ are stored with relative errors $\delta_a,\delta_b$ of size $\varepsilon$. Then

$$
\frac{|(a(1+\delta_a)-b(1+\delta_b))-(a-b)|}{|a-b|}=\frac{|a\delta_a-b\delta_b|}{|a-b|}\le\varepsilon\,\frac{|a|+|b|}{|a-b|}.
$$

When $a\approx b$ the factor $(|a|+|b|)/|a-b|$ is huge and the relative error explodes. Example: the one-pass variance formula $\mathrm{Var}=\mathbb{E}[x^2]-(\mathbb{E}[x])^2$ fails for data like $10^9+\{1,2,3\}$. The fix is to subtract the mean first (two-pass) or use Welford's update.

### The log-sum-exp trick (used in every softmax)

We need $\mathrm{LSE}(\mathbf{z})=\log\sum_i e^{z_i}$. If some $z_i=1000$, $e^{1000}$ overflows to `inf`. Derivation of the stable form:

1. Let $m=\max_i z_i$.
2. $\sum_i e^{z_i}=\sum_i e^{m}e^{z_i-m}=e^m\sum_i e^{z_i-m}$.
3. Take logs: $\mathrm{LSE}(\mathbf{z})=m+\log\sum_i e^{z_i-m}$.
4. Now every exponent $z_i-m\le0$, so $e^{z_i-m}\in(0,1]$: no overflow; and the largest term equals 1, so the sum is $\ge1$ and its log is finite: no underflow to $\log 0$.

The softmax $\sigma(\mathbf{z})_i=e^{z_i}/\sum_j e^{z_j}=e^{z_i-\mathrm{LSE}(\mathbf{z})}$ inherits the stability.

```python
import numpy as np
def logsumexp(z, axis=-1):
    m = np.max(z, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(z - m), axis=axis, keepdims=True))).squeeze(axis)

def softmax(z, axis=-1):
    return np.exp(z - np.expand_dims(logsumexp(z, axis), axis))

z = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(over="ignore", invalid="ignore"):
    naive = np.exp(z) / np.exp(z).sum()
print(naive)            # [nan nan nan]
print(softmax(z))       # [0.090 0.245 0.665]
print(logsumexp(z))     # 1002.4076
```

Other stable primitives you will meet: `np.log1p(x)` for $\log(1+x)$ at small $x$, `np.expm1`, and computing $\log\sigma(x)=-\log(1+e^{-x})$ as `-np.logaddexp(0, -x)`.

---

## 1.4 Randomness and reproducibility

Use **explicit generator objects**, never the global state:

```python
import numpy as np
rng = np.random.default_rng(seed=42)    # PCG64 bit generator
x = rng.normal(size=3)
rng2 = np.random.default_rng(seed=42)
print(np.allclose(x, rng2.normal(size=3)))     # True

# Independent streams for parallel workers:
ss = np.random.SeedSequence(42)
child_rngs = [np.random.default_rng(s) for s in ss.spawn(4)]
print([r.integers(0, 100) for r in child_rngs])
```

`SeedSequence.spawn` produces statistically independent streams; seeding workers with `seed+i` does not guarantee independence. For deep learning you must also seed the framework, set deterministic kernels where available, and record library versions (Chapter 32).

---

## 1.5 Profiling and performance

Rules of thumb, in order:

1. **Measure first** (`time.perf_counter`, `%timeit`, `cProfile`). Intuition about bottlenecks is usually wrong.
2. **Vectorise** inner loops.
3. **Use the right algorithm**: solving $\mathbf{A}\mathbf{x}=\mathbf{b}$ with `np.linalg.solve` ($\tfrac{2}{3}n^3$ flops, stable) instead of `inv(A) @ b` (about $2n^3$ flops and less accurate).
4. **Mind memory traffic**: modern CPUs and GPUs are usually limited by memory bandwidth, not arithmetic. Contiguous access is fast; strided access is slow.
5. Only then reach for `numba`, Cython, JAX `jit`, or GPU kernels.

```python
import numpy as np, time
rng = np.random.default_rng(1)
x = rng.normal(size=1_000_000)
t = time.perf_counter(); s = 0.0
for v in x: s += v * v
t_loop = time.perf_counter() - t
t = time.perf_counter(); s2 = float(x @ x); t_vec = time.perf_counter() - t
print(f"loop {t_loop:.3f}s  vectorised {t_vec:.5f}s  speed-up {t_loop/t_vec:.0f}x")
```

---

## 1.6 Code lab: k-nearest-neighbour classifier from scratch

We combine broadcasting, stable numerics and reproducibility into a first ML algorithm. The k-NN rule predicts the majority label among the $k$ training points closest to a query.

```python
import numpy as np
from sklearn.datasets import load_digits

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)          # 1797 images, 8x8 = 64 features
idx = rng.permutation(len(X)); X, y = X[idx], y[idx]
Xtr, ytr, Xte, yte = X[:1400], y[:1400], X[1400:], y[1400:]

def pairwise_sq_dists(A, B):
    d = (A**2).sum(1)[:, None] - 2 * A @ B.T + (B**2).sum(1)[None, :]
    return np.maximum(d, 0)

def knn_predict(Xtr, ytr, Xq, k=3):
    D = pairwise_sq_dists(Xq, Xtr)                 # (n_query, n_train)
    nn = np.argpartition(D, k, axis=1)[:, :k]      # O(n) partial sort per row
    votes = ytr[nn]                                # (n_query, k)
    counts = np.apply_along_axis(np.bincount, 1, votes, minlength=10)
    return counts.argmax(1)

for k in (1, 3, 5, 9):
    acc = (knn_predict(Xtr, ytr, Xte, k) == yte).mean()
    print(f"k={k}: test accuracy {acc:.3f}")
```

**Exercise.** Replace `argpartition` by `argsort` and time both for 10× more queries. Explain the difference using their complexities ($O(n)$ vs $O(n\log n)$ per row).

---

## 1.7 Worked problems

**Problem 1.** What is the shape of `A[:, None, :] - B[None, :, :]` if `A` is `(n, d)` and `B` is `(m, d)`? How much memory does it need for $n=m=10^4$, $d=100$ in float64?

*Solution.* `A[:, None, :]` is `(n,1,d)`; `B[None,:,:]` is `(1,m,d)`. Aligning from the right: $d=d$; $1$ vs $m\to m$; $n$ vs $1\to n$. Result `(n,m,d)`. Memory $=10^4\cdot10^4\cdot100\cdot8$ bytes $=8\times10^{10}$ bytes $=80$ GB. This is why Section 1.2 used the expansion trick, which needs only the $(n,m)$ result: 800 MB.

**Problem 2.** Show that computing $\sqrt{x+1}-\sqrt{x}$ for $x=10^{12}$ loses precision and give a stable formula.

*Solution.* Both roots are $\approx10^6$ and differ by $\approx5\times10^{-7}$: cancellation factor $\approx(2\times10^6)/(5\times10^{-7})=4\times10^{12}$, so the relative error can reach $4\times10^{12}\varepsilon\approx10^{-3}$. Multiply by the conjugate: $(\sqrt{x+1}-\sqrt{x})\frac{\sqrt{x+1}+\sqrt{x}}{\sqrt{x+1}+\sqrt{x}}=\frac{(x+1)-x}{\sqrt{x+1}+\sqrt{x}}=\frac{1}{\sqrt{x+1}+\sqrt{x}}$, which adds two positive numbers: no cancellation.

**Problem 3.** Derive Welford's online mean and variance update.

*Solution.* Let $\bar x_n=\frac1n\sum_{i\le n}x_i$ and $M_n=\sum_{i\le n}(x_i-\bar x_n)^2$.
1. $\bar x_n=\frac{(n-1)\bar x_{n-1}+x_n}{n}=\bar x_{n-1}+\frac{x_n-\bar x_{n-1}}{n}$.
2. Write $M_n=\sum_{i\le n}x_i^2-n\bar x_n^2$ and $M_{n-1}=\sum_{i<n}x_i^2-(n-1)\bar x_{n-1}^2$.
3. Subtract: $M_n-M_{n-1}=x_n^2-n\bar x_n^2+(n-1)\bar x_{n-1}^2$.
4. Substitute $n\bar x_n=(n-1)\bar x_{n-1}+x_n$ and simplify (expand $n\bar x_n^2=\bar x_n\,[(n-1)\bar x_{n-1}+x_n]$):
   $M_n-M_{n-1}=x_n^2-\bar x_n x_n-(n-1)\bar x_{n-1}(\bar x_n-\bar x_{n-1})$.
5. Using step 1, $(n-1)(\bar x_n-\bar x_{n-1})=(n-1)\frac{x_n-\bar x_{n-1}}{n}=x_n-\bar x_n$ (check: $x_n-\bar x_n=x_n-\bar x_{n-1}-\frac{x_n-\bar x_{n-1}}{n}=\frac{n-1}{n}(x_n-\bar x_{n-1})$ ✓).
6. So $M_n-M_{n-1}=x_n^2-\bar x_nx_n-\bar x_{n-1}(x_n-\bar x_n)=(x_n-\bar x_{n-1})(x_n-\bar x_n)$.
The update $M_n=M_{n-1}+(x_n-\bar x_{n-1})(x_n-\bar x_n)$ only multiplies deviations from the mean, so it avoids cancellation. Sample variance is $M_n/(n-1)$.

---

## 1.8 Quiz

**Q1 (single).** `A` has shape `(4, 1, 6)` and `B` has shape `(5, 6)`. What is the shape of `A * B`?

- (A) `(4, 5, 6)`  (B) `(4, 1, 6)`  (C) error  (D) `(5, 4, 6)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

1. Right-align: `(4,1,6)` and `(5,6)` → pad `B` to `(1,5,6)`.
2. Last axis: 6 and 6 equal → 6.
3. Middle axis: 1 and 5 → 1 broadcasts → 5.
4. First axis: 4 and 1 → 4.
5. Result `(4,5,6)`. (B) ignores broadcasting; (C) would need a pair of unequal sizes neither equal to 1; (D) swaps axes, which broadcasting never does.
</details>

**Q2 (single).** Which operation returns a view (no copy)?

- (A) `A[[0, 2, 3]]`  (B) `A[A > 0]`  (C) `A[::2, 1:]`  (D) `A.flatten()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

1. Basic slicing with `start:stop:step` can always be described by a new offset and new strides, so NumPy returns a view.
2. (A) Integer-array (fancy) indexing selects arbitrary rows that cannot in general be described by constant strides → copy.
3. (B) Boolean masking selects an irregular set → copy.
4. (D) `flatten` always copies by specification (`ravel` returns a view when possible).
</details>

**Q3 (single).** The stable form of $\log\sum_i e^{z_i}$ subtracts $m=\max_i z_i$. Why choose the *maximum* rather than, say, the mean?

- (A) It makes the sum exactly 1.
- (B) It guarantees every exponent is $\le 0$ (no overflow) and at least one term equals 1 (no $\log 0$).
- (C) It is faster to compute.
- (D) The mean would change the value of the function.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

1. The identity $\log\sum e^{z_i}=c+\log\sum e^{z_i-c}$ holds for *any* constant $c$ (factor $e^c$ out of the sum), so (D) is false: no choice changes the value.
2. With $c=\max z_i$: $z_i-c\le0\Rightarrow e^{z_i-c}\le1$, no overflow.
3. The term with $z_i=c$ contributes $e^0=1$, so the sum $\ge1$ and the log is $\ge0$, never $-\infty$.
4. With the mean, a large positive deviation could still overflow. (A) is false: the sum lies in $[1,n]$. (C) is irrelevant.
</details>

**Q4 (single).** In float64, what is the result of `(1e16 + 1.0) - 1e16`?

- (A) 1.0  (B) 0.0  (C) 2.0  (D) NaN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

1. Near $10^{16}$ the spacing of float64 numbers is $2^{\lfloor\log_2 10^{16}\rfloor}\cdot\varepsilon=2^{53}\cdot2^{-52}=2$.
2. $10^{16}+1$ lies exactly halfway between $10^{16}$ and $10^{16}+2$; round-to-nearest-even picks $10^{16}$ (even mantissa).
3. Subtracting $10^{16}$ gives 0.0. The 1 has been absorbed: a classic loss of significance.
</details>

**Q5 (single).** To solve $\mathbf{A}\mathbf{x}=\mathbf{b}$ for one right-hand side you should use

- (A) `np.linalg.inv(A) @ b`  (B) `np.linalg.solve(A, b)`  (C) `np.linalg.pinv(A) @ b` always  (D) a Python loop of Gaussian elimination

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

1. `solve` performs one LU factorisation ($\approx\tfrac23n^3$ flops) and two triangular solves ($\approx2n^2$).
2. Forming the inverse costs about $2n^3$ flops (LU plus $n$ solves) and then a matrix–vector product; it is about 3× slower and its rounding error bound is worse by a factor of the condition number.
3. `pinv` uses an SVD ($\sim 10n^3$): correct for singular or least-squares problems but wasteful for square well-posed ones.
4. A Python loop is orders of magnitude slower and not pivoted for stability.
</details>

**Q6 (multiple).** Which statements about reproducibility are true?

- (A) `np.random.default_rng(0)` and `np.random.default_rng(0)` produce identical streams.
- (B) Seeding parallel workers with `seed + worker_id` guarantees statistically independent streams.
- (C) `SeedSequence(seed).spawn(k)` is designed to produce independent child streams.
- (D) Recording library versions is part of reproducibility, because algorithms and defaults change between versions.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

1. (A) The generator is a deterministic function of its seed. True.
2. (B) Nearby seeds are not guaranteed to give uncorrelated streams for every bit generator; NumPy's documentation recommends `SeedSequence.spawn`. False as a *guarantee*.
3. (C) `spawn` hashes the parent entropy with a spawn key, giving high-quality independent seeds. True.
4. (D) Defaults (e.g. a solver tolerance) and random algorithms change across versions; without versions you cannot reproduce. True.
</details>

**Q7 (multiple).** Which expressions are numerically stable for large positive `x` (say `x = 800`)?

- (A) `np.log(1 + np.exp(x))`  (B) `np.logaddexp(0, x)`  (C) `x + np.log1p(np.exp(-x))`  (D) `np.log(np.exp(x))`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.**

1. The target is softplus $\log(1+e^x)$.
2. (A) and (D) compute $e^{800}$ first, which overflows to `inf` (float64 max $\approx e^{709.8}$); the result is `inf`, not 800.
3. (B) `logaddexp(a,b)` is implemented with the max-subtraction trick: $\max(a,b)+\log(1+e^{-|a-b|})$. Stable.
4. (C) Factor $e^x$: $\log(1+e^x)=\log(e^x(e^{-x}+1))=x+\log(1+e^{-x})$; $e^{-800}$ underflows harmlessly to 0 and `log1p(0)=0`, result 800. Stable.
</details>

**Q8 (multiple).** A float32 array of shape `(1024, 1024)` in C order. Which are true?

- (A) It occupies 4 MiB.
- (B) Its strides are `(4096, 4)`.
- (C) `A.T` copies 4 MiB of data.
- (D) Summing along axis 1 reads memory contiguously.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

1. (A) $1024^2\times4$ bytes $=4\,194\,304$ bytes $=4$ MiB. True.
2. (B) One row step skips 1024 elements × 4 bytes = 4096 bytes; one column step 4 bytes. True.
3. (C) Transpose returns a view with swapped strides; no data copied. False.
4. (D) Axis 1 runs along a row, i.e. consecutive addresses. True.
</details>

---

## 1.9 Projects

!!! example "Project 1.1 — A NumPy autograd-free logistic-regression trainer that is fast and stable"
    Implement binary logistic regression trained by gradient descent using only NumPy, with (i) a stable loss using `logaddexp`, (ii) fully vectorised gradients, (iii) deterministic seeding. Benchmark against `sklearn.linear_model.LogisticRegression` on a 1-million-row synthetic data set. Deliverables: wall-clock comparison, accuracy match to 3 decimals, and a profile showing where time is spent. *Stretch:* add mini-batching and show the speed/accuracy trade-off curve.

!!! example "Project 1.2 — Floating-point forensics"
    Write a test suite that finds inputs where common ML formulas break in float16, float32 and float64: softmax, cross-entropy, variance, cosine similarity, layer normalisation. For each failure, derive a stable rewrite (as in Section 1.3) and prove its error bound with the $\mathrm{fl}(a\circ b)=(a\circ b)(1+\delta)$ model. Package it as a small library with tests.

!!! example "Project 1.3 — Memory-bandwidth roofline"
    Measure achieved GFLOP/s for vector add, dot product, matrix–vector and matrix–matrix products for sizes $10^2$–$10^4$. Plot against arithmetic intensity (flops per byte) to build a roofline plot of your machine. Explain why `A @ B` reaches near-peak speed while `A + B` does not.

---

## 1.10 Research frontier

Numerical computing looks finished, but several questions are active and publishable.

| Open problem | Why it matters | Line of attack | Where it is published |
|---|---|---|---|
| **Low-precision training (FP8, FP4, integer)** — when does it match FP32 quality? | Halves memory and doubles throughput for large models | Derive error-propagation bounds through a transformer block using the $(1+\delta)$ model; identify which operations (softmax, normalisation, accumulation) need higher precision; test per-tensor vs per-block scaling | NeurIPS, ICML, ICLR, MLSys |
| **Deterministic GPU computation** — floating-point addition is not associative, so parallel reductions differ run to run | Reproducibility of science results; debugging | Design order-invariant reductions (e.g. compensated/Kahan or fixed-point accumulation) and measure their cost | SC, PPoPP, MLSys |
| **Randomised numerical linear algebra for ML** | Sketching makes $O(n^3)$ problems tractable | Combine random projections (Chapter 2) with preconditioning for kernel and GP problems; prove error bounds | SIAM J. Matrix Anal. Appl., NeurIPS, JMLR |
| **Automatic stability analysis of ML code** | Most NaN bugs are numerical | Static analysis that flags cancellation-prone expressions in computational graphs and suggests rewrites | PLDI, OOPSLA, MLSys |

**How to start:** reproduce a published low-precision training result on a small transformer, then vary one design choice (e.g. accumulation precision) and measure its effect over five seeds. A careful negative result with a theoretical explanation is publishable at a workshop and often grows into a main-track paper.

---

## 1.11 Summary

* Arrays are pointer + dtype + shape + strides; know when you get views vs copies.
* Broadcasting aligns shapes from the right; size-1 axes stretch.
* Floating point has relative precision $\varepsilon$; avoid subtracting nearly equal numbers; always use log-sum-exp.
* Use explicit `default_rng` generators and `SeedSequence.spawn`.
* Measure, vectorise, choose better algorithms, then optimise memory traffic.
