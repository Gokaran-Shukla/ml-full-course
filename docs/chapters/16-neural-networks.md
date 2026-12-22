# Chapter 16 — Neural networks and backpropagation

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

!!! abstract "Learning outcomes"
    1. Write a multilayer perceptron as a composition of affine maps and non-linearities, with shapes.
    2. Derive backpropagation for an MLP with softmax cross-entropy, line by line, and implement it from scratch.
    3. Explain reverse-mode automatic differentiation as a computational-graph algorithm and its cost.
    4. State and prove a simple universal approximation result and explain depth separation.
    5. Choose activations and output layers, and verify gradients numerically.

**Prerequisites:** Chapters 2, 3, 6, 9.

---

## 16.1 The multilayer perceptron

An $L$-layer MLP maps $\mathbf{x}=\mathbf{h}^{(0)}\in\mathbb{R}^{d_0}$ through
$$
\mathbf{z}^{(\ell)}=\mathbf{W}^{(\ell)}\mathbf{h}^{(\ell-1)}+\mathbf{b}^{(\ell)},\qquad\mathbf{h}^{(\ell)}=\sigma(\mathbf{z}^{(\ell)}),\qquad\ell=1,\dots,L,
$$
with $\mathbf{W}^{(\ell)}\in\mathbb{R}^{d_\ell\times d_{\ell-1}}$, and the last layer usually without $\sigma$ (logits). For a minibatch we stack examples as rows: $\mathbf{Z}^{(\ell)}=\mathbf{H}^{(\ell-1)}\mathbf{W}^{(\ell)\top}+\mathbf{1}\mathbf{b}^{(\ell)\top}\in\mathbb{R}^{B\times d_\ell}$.

**Why non-linearities?** A composition of affine maps is affine: $\mathbf{W}_2(\mathbf{W}_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2=(\mathbf{W}_2\mathbf{W}_1)\mathbf{x}+(\mathbf{W}_2\mathbf{b}_1+\mathbf{b}_2)$. Without $\sigma$, depth adds nothing.

**Activations.**

| Name | $\sigma(z)$ | $\sigma'(z)$ | Notes |
|---|---|---|---|
| Sigmoid | $1/(1+e^{-z})$ | $\sigma(1-\sigma)\le1/4$ | saturates; vanishing gradients in deep nets |
| tanh | $\tanh z$ | $1-\tanh^2z\le1$ | zero-centred, still saturates |
| ReLU | $\max(0,z)$ | $\mathbb{1}[z>0]$ | cheap, non-saturating for $z>0$; "dead" units |
| GELU | $z\Phi(z)$ | $\Phi(z)+z\varphi(z)$ | smooth; default in transformers |
| SiLU/Swish | $z\,\mathrm{sigmoid}(z)$ | smooth | common in modern CNNs and ML potentials (smooth forces) |

For ML interatomic potentials (Chapter 36), activations must be smooth ($C^1$ at least) so forces $-\nabla E$ are continuous; ReLU is avoided there.

**Output layers and losses** (Chapter 9): regression → linear output + squared error (Gaussian likelihood); binary → sigmoid + BCE; $K$-class → softmax + cross-entropy; counts → exp + Poisson NLL.

---

## 16.2 Backpropagation, derived

Single example, loss $\mathcal{L}$. Define the error signal $\boldsymbol\delta^{(\ell)}=\partial\mathcal{L}/\partial\mathbf{z}^{(\ell)}\in\mathbb{R}^{d_\ell}$.

**Step 1: output layer (softmax cross-entropy).** $\mathcal{L}=-\sum_ky_k\log p_k$, $p_k=e^{z_k}/\sum_je^{z_j}$ (with $\mathbf{z}=\mathbf{z}^{(L)}$, one-hot $\mathbf{y}$).
1. $\log p_k=z_k-\log\sum_je^{z_j}$, so $\partial\log p_k/\partial z_m=\mathbb{1}[k=m]-p_m$.
2. $\partial\mathcal{L}/\partial z_m=-\sum_ky_k(\mathbb{1}[k=m]-p_m)=-y_m+p_m\sum_ky_k=p_m-y_m$.
3. So $\boldsymbol\delta^{(L)}=\mathbf{p}-\mathbf{y}$. (The same clean form holds for sigmoid+BCE and identity+squared error: a property of canonical links, Chapter 9.)

**Step 2: recursion.** $\mathbf{z}^{(\ell+1)}=\mathbf{W}^{(\ell+1)}\sigma(\mathbf{z}^{(\ell)})+\mathbf{b}^{(\ell+1)}$. By the chain rule,
$$
\delta^{(\ell)}_j=\sum_i\frac{\partial\mathcal{L}}{\partial z^{(\ell+1)}_i}\frac{\partial z^{(\ell+1)}_i}{\partial z^{(\ell)}_j}=\sum_i\delta^{(\ell+1)}_iW^{(\ell+1)}_{ij}\sigma'(z^{(\ell)}_j),
$$
i.e. $\boldsymbol\delta^{(\ell)}=\big(\mathbf{W}^{(\ell+1)\top}\boldsymbol\delta^{(\ell+1)}\big)\odot\sigma'(\mathbf{z}^{(\ell)})$.

**Step 3: parameter gradients.** $z^{(\ell)}_i=\sum_jW^{(\ell)}_{ij}h^{(\ell-1)}_j+b^{(\ell)}_i$, so $\partial z_i/\partial W_{ij}=h^{(\ell-1)}_j$:
$$
\frac{\partial\mathcal{L}}{\partial\mathbf{W}^{(\ell)}}=\boldsymbol\delta^{(\ell)}\mathbf{h}^{(\ell-1)\top},\qquad\frac{\partial\mathcal{L}}{\partial\mathbf{b}^{(\ell)}}=\boldsymbol\delta^{(\ell)}.
$$
**Minibatch form** (mean loss over $B$ rows): $\boldsymbol\Delta^{(L)}=(\mathbf{P}-\mathbf{Y})/B$; $\nabla_{\mathbf{W}^{(\ell)}}=\boldsymbol\Delta^{(\ell)\top}\mathbf{H}^{(\ell-1)}$; $\nabla_{\mathbf{b}^{(\ell)}}=\mathbf{1}^\top\boldsymbol\Delta^{(\ell)}$; $\boldsymbol\Delta^{(\ell)}=(\boldsymbol\Delta^{(\ell+1)}\mathbf{W}^{(\ell+1)})\odot\sigma'(\mathbf{Z}^{(\ell)})$.

**Shape check** (always do this): $\boldsymbol\Delta^{(\ell)}$ is $B\times d_\ell$, $\mathbf{H}^{(\ell-1)}$ is $B\times d_{\ell-1}$, so $\boldsymbol\Delta^\top\mathbf{H}$ is $d_\ell\times d_{\ell-1}$, matching $\mathbf{W}^{(\ell)}$. ✓

**Cost.** The backward pass is two matrix products per layer, the forward pass one; total backward ≈ 2× forward. This is the "cheap gradient principle": the gradient of a scalar costs a small constant times the function.

---

## 16.3 Automatic differentiation

**Forward mode** propagates tangents $\dot v=\partial v/\partial x$ alongside values; one pass gives the derivative of all outputs with respect to one input direction (a Jacobian-vector product, JVP). **Reverse mode** records the computation graph, then propagates adjoints $\bar v=\partial\mathcal{L}/\partial v$ from the output backwards: $\bar v_j=\sum_{i:\,j\to i}\bar v_i\,\partial v_i/\partial v_j$. One reverse pass gives the gradient with respect to *all* inputs (a vector-Jacobian product, VJP).

For $f:\mathbb{R}^n\to\mathbb{R}^m$: a full Jacobian costs $n$ JVPs or $m$ VJPs. Loss functions have $m=1$ and $n\sim10^9$, so reverse mode wins. The price is memory: intermediate values must be stored (or recomputed: **gradient checkpointing** trades compute for $O(\sqrt L)$ memory). Higher derivatives (Hessian-vector products, forces of ML potentials, physics-informed losses) compose these modes: $\mathbf{H}\mathbf{v}=\nabla(\nabla f\cdot\mathbf{v})$ costs a few gradients.

A minimal reverse-mode engine fits in thirty lines (see lab); PyTorch, JAX and TensorFlow are industrial versions.

---

## 16.4 Expressivity

**Theorem (universal approximation, 1-D constructive version).** Any continuous $f$ on $[0,1]$ can be approximated uniformly to accuracy $\varepsilon$ by a one-hidden-layer ReLU network.
*Proof.* (1) $f$ is uniformly continuous on a compact set, so there is $N$ with $|f(x)-f(x')|<\varepsilon$ whenever $|x-x'|\le1/N$. (2) Let $g$ be the piecewise-linear interpolant of $f$ at knots $t_k=k/N$. On each interval $g$ lies between the endpoint values, both within $\varepsilon$ of $f$ there, so $|f-g|<2\varepsilon$ (a careful bound gives $\varepsilon$ with half the mesh). (3) Any continuous piecewise-linear $g$ with knots $t_k$ equals $g(0)+s_0x+\sum_{k=1}^{N-1}(s_k-s_{k-1})\mathrm{ReLU}(x-t_k)$, where $s_k$ is the slope on interval $k$: each ReLU switches on at $t_k$ and changes the slope by exactly the jump. The term $s_0x=s_0\mathrm{ReLU}(x)$ on $[0,1]$. So $g$ is a one-hidden-layer ReLU network with $N$ units. ∎
The general $d$-dimensional theorem (Cybenko, Hornik, Leshno et al.) holds for any non-polynomial activation.

**Width needed can be exponential.** Universal approximation says nothing about size. Approximating a generic $C^s$ function in $d$ dimensions to accuracy $\varepsilon$ needs on the order of $\varepsilon^{-d/s}$ parameters — the curse of dimensionality. Neural networks succeed when targets have **structure** (compositionality, symmetry, low intrinsic dimension).

**Depth separation.** The "sawtooth" $g^{\circ k}$, with $g$ the tent map $g(x)=2\min(x,1-x)$, has $2^k$ linear pieces and is computed by a depth-$2k$ network with $O(k)$ units (each tent is two ReLUs). A one-hidden-layer ReLU net with $m$ units has at most $m+1$ pieces in 1-D, so it needs $\ge2^k-1$ units to represent it exactly — depth can buy exponential efficiency (Telgarsky).

---

## 16.5 Code lab: an MLP from scratch, with a gradient check and a tiny autodiff

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(0)

X, y = load_digits(return_X_y=True)
X = X / 16.0
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
K = 10
Y = np.eye(K)[ytr]

def init(sizes):
    # He initialisation for ReLU layers (Chapter 17)
    return [(rng.normal(0, np.sqrt(2 / a), (b, a)), np.zeros(b)) for a, b in zip(sizes[:-1], sizes[1:])]

def forward(params, X):
    Hs, Zs = [X], []
    for i, (W, b) in enumerate(params):
        Z = Hs[-1] @ W.T + b
        Zs.append(Z)
        Hs.append(np.maximum(Z, 0) if i < len(params) - 1 else Z)
    return Hs, Zs

def loss_grad(params, X, Y):
    Hs, Zs = forward(params, X)
    Zl = Hs[-1] - Hs[-1].max(1, keepdims=True)
    P = np.exp(Zl); P /= P.sum(1, keepdims=True)
    B = len(X)
    loss = -np.sum(Y * np.log(P + 1e-12)) / B
    D = (P - Y) / B
    grads = [None] * len(params)
    for l in range(len(params) - 1, -1, -1):
        W, b = params[l]
        grads[l] = (D.T @ Hs[l], D.sum(0))
        if l > 0:
            D = (D @ W) * (Zs[l - 1] > 0)
    return loss, grads

# gradient check on a small random problem (finite differences, central)
p_small = init([64, 8, 10])
lval, g = loss_grad(p_small, Xtr[:5], Y[:5])
W0 = p_small[0][0]
num = np.zeros(6)
idx = [(0, 3), (2, 10), (5, 40), (7, 63), (1, 1), (4, 20)]
for t, (i, j) in enumerate(idx):
    e = 1e-5
    W0[i, j] += e; lp, _ = loss_grad(p_small, Xtr[:5], Y[:5])
    W0[i, j] -= 2 * e; lm, _ = loss_grad(p_small, Xtr[:5], Y[:5])
    W0[i, j] += e
    num[t] = (lp - lm) / (2 * e)
ana = np.array([g[0][0][i, j] for i, j in idx])
print("max relative gradient error:", np.max(np.abs(num - ana) / (np.abs(num) + np.abs(ana) + 1e-12)))

# train with minibatch SGD + momentum
params = init([64, 128, 64, K])
vel = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
for epoch in range(40):
    perm = rng.permutation(len(Xtr))
    for s in range(0, len(Xtr), 64):
        ib = perm[s:s + 64]
        _, grads = loss_grad(params, Xtr[ib], Y[ib])
        for l in range(len(params)):
            vW = 0.9 * vel[l][0] - 0.1 * grads[l][0]
            vb = 0.9 * vel[l][1] - 0.1 * grads[l][1]
            vel[l] = (vW, vb)
            params[l] = (params[l][0] + vW, params[l][1] + vb)
pred = forward(params, Xte)[0][-1].argmax(1)
print("test accuracy:", round((pred == yte).mean(), 4))

# a 25-line reverse-mode autodiff engine for scalars
class V:
    def __init__(self, val, parents=()):
        self.val, self.parents, self.grad = val, parents, 0.0
    def __add__(self, o):
        o = o if isinstance(o, V) else V(o)
        return V(self.val + o.val, [(self, 1.0), (o, 1.0)])
    def __mul__(self, o):
        o = o if isinstance(o, V) else V(o)
        return V(self.val * o.val, [(self, o.val), (o, self.val)])
    def tanh(self):
        t = np.tanh(self.val)
        return V(t, [(self, 1 - t * t)])
    def backward(self):
        order, seen = [], set()
        def visit(v):
            if id(v) not in seen:
                seen.add(id(v))
                for p, _ in v.parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            for p, local in v.parents:
                p.grad += v.grad * local

a, b = V(0.7), V(-1.3)
f = (a * b + a.tanh()) * a
f.backward()
# analytic: f = a^2 b + a tanh(a); df/da = 2ab + tanh a + a(1 - tanh^2 a); df/db = a^2
print("autodiff:", round(a.grad, 6), round(b.grad, 6),
      " analytic:", round(2*0.7*-1.3 + np.tanh(0.7) + 0.7*(1 - np.tanh(0.7)**2), 6), round(0.49, 6))
```

---

## 16.6 Worked problems

**Problem 1.** Count the parameters of an MLP $784\to256\to128\to10$.
*Solution.* $784\cdot256+256=200{,}960$; $256\cdot128+128=32{,}896$; $128\cdot10+10=1{,}290$; total $235{,}146$.

**Problem 2.** Show that for a deep sigmoid network the gradient at layer 1 contains a product of $L-1$ factors each at most $\frac14\|\mathbf{W}\|$.
*Solution.* Unrolling Step 2: $\boldsymbol\delta^{(1)}=\mathbf{D}_1\mathbf{W}_2^\top\mathbf{D}_2\mathbf{W}_3^\top\cdots\mathbf{D}_{L-1}\mathbf{W}_L^\top\boldsymbol\delta^{(L)}$ with diagonal $\mathbf{D}_\ell=\mathrm{diag}(\sigma'(\mathbf{z}^{(\ell)}))$, $\|\mathbf{D}_\ell\|\le\frac14$. Submultiplicativity gives $\|\boldsymbol\delta^{(1)}\|\le\prod_\ell(\frac14\|\mathbf{W}_\ell\|)\|\boldsymbol\delta^{(L)}\|$: exponentially small unless weights are large — the vanishing-gradient problem (Chapter 17).

**Problem 3.** Why is $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$ equal to $x$, and what does this mean for expressivity?
*Solution.* For $x\ge0$: $x-0$; for $x<0$: $0-(-x)=x$. Two ReLU units represent the identity, so a ReLU network can always pass information unchanged through a layer (a "skip" in disguise) — deeper ReLU nets can represent everything shallower ones can, at width cost 2×.

---

## 16.7 Quiz

**Q1 (single).** For softmax with cross-entropy, $\partial\mathcal{L}/\partial\mathbf{z}$ equals

- (A) $\mathbf{p}\odot(1-\mathbf{p})$ (B) $\mathbf{p}-\mathbf{y}$ (C) $-\mathbf{y}/\mathbf{p}$ (D) $\mathbf{y}-\mathbf{p}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Derived in 16.2 Step 1. (C) is the gradient with respect to $\mathbf{p}$, before the softmax Jacobian; (D) has the wrong sign.
</details>

**Q2 (single).** In a minibatch, the gradient of $\mathbf{W}^{(\ell)}\in\mathbb{R}^{d_\ell\times d_{\ell-1}}$ is

- (A) $\mathbf{H}^{(\ell-1)\top}\boldsymbol\Delta^{(\ell)}$ (B) $\boldsymbol\Delta^{(\ell)\top}\mathbf{H}^{(\ell-1)}$ (C) $\boldsymbol\Delta^{(\ell)}\mathbf{H}^{(\ell-1)\top}$ (D) $\boldsymbol\Delta^{(\ell)}\odot\mathbf{H}^{(\ell-1)}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Shapes: $(d_\ell\times B)(B\times d_{\ell-1})$. (A) is the transpose ($d_{\ell-1}\times d_\ell$); (C) is $B\times B$; (D) is undefined for $d_\ell\ne d_{\ell-1}$.
</details>

**Q3 (single).** For $f:\mathbb{R}^{10^6}\to\mathbb{R}$, the full gradient is cheapest with

- (A) forward mode (B) reverse mode (C) finite differences (D) symbolic differentiation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** One VJP gives all $10^6$ partials; forward mode needs $10^6$ JVPs, finite differences $10^6+1$ evaluations plus truncation error.
</details>

**Q4 (single).** A network with only linear activations and 10 layers is equivalent to

- (A) a 10-layer non-linear network (B) a single affine map (C) a kernel machine with RBF kernel (D) a decision tree

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Composition of affine maps is affine (16.1).
</details>

**Q5 (single).** Why are smooth activations (SiLU, softplus) preferred in neural interatomic potentials?

- (A) faster training (B) forces are derivatives of energy and should be continuous (C) ReLU cannot represent energies (D) they reduce parameter count

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** With ReLU the energy is piecewise linear in features, so forces jump discontinuously, breaking energy conservation in MD and making force training ill-posed (second derivatives vanish).
</details>

**Q6 (multiple).** Which are true of backpropagation?

- (A) It is reverse-mode autodiff applied to the network.
- (B) Its cost is a small constant multiple of the forward pass.
- (C) It requires storing (or recomputing) forward activations.
- (D) It computes exact gradients up to floating-point error.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** All four: backprop is reverse-mode AD; cost ≈ 2–3× forward; activations are needed for $\sigma'(\mathbf{z})$ and $\mathbf{h}$ in the gradient formulas; it is exact (no truncation error, unlike finite differences).
</details>

**Q7 (multiple).** The universal approximation theorem

- (A) guarantees that SGD will find the approximating network
- (B) says one hidden layer suffices to approximate continuous functions on compact sets
- (C) bounds the number of units needed independent of dimension
- (D) holds for any non-polynomial continuous activation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.** It is an existence result only (A false) and the size can grow exponentially with dimension (C false).
</details>

**Q8 (multiple).** A gradient check reports relative error $10^{-2}$. Plausible causes:

- (A) a bug in the backward pass (B) a ReLU kink crossed by the finite-difference step (C) using $\epsilon=10^{-5}$ with float64 (D) a non-differentiable operation like max-pooling ties

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Kinks (B, D) make the two-sided difference straddle a non-differentiable point. (C) is the recommended setting in float64 (error ~$10^{-7}$ or better); in float32 it would be a problem.
</details>

---

## 16.8 Projects

!!! example "Project 16.1 — Your own autograd library"
    Extend the scalar engine to tensors (NumPy arrays) with broadcasting-aware gradients (sum gradients over broadcast axes), support matmul, exp, log, ReLU, softmax-cross-entropy. Train an MLP on MNIST with it and match PyTorch's gradients to $10^{-6}$. Add a Hessian-vector product via double backward and test it.

!!! example "Project 16.2 — Depth vs width on structured functions"
    Construct targets with compositional structure (e.g. $f(\mathbf{x})=h_3(h_2(h_1(x_1,x_2),h_1(x_3,x_4)))$) and unstructured random smooth functions. Measure, as a function of parameter count, the test error of shallow-wide vs deep-narrow MLPs. Relate your findings to depth-separation theory and write a short paper-style discussion.

---

## 16.9 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| **Which function classes do deep nets learn efficiently?** (beyond existence) | Hierarchical/compositional models, staircase and multi-index functions, SGD sample complexity | COLT, NeurIPS, JMLR |
| **Memory-efficient differentiation** for very deep or physics-coupled models | Reversible layers, adjoint methods, optimal checkpointing, differentiable simulators | ICML, J. Comput. Phys. |
| **Architectures with built-in physical structure** (conservation, smoothness, symmetries) | Hamiltonian/Lagrangian networks, equivariant layers (Chapter 21), PDE-constrained layers | NeurIPS, PRL, Nature Machine Intelligence |

---

## 16.10 Summary

* MLPs alternate affine maps and non-linearities; without non-linearity depth is useless.
* Backprop: $\boldsymbol\delta^{(L)}=\mathbf{p}-\mathbf{y}$, $\boldsymbol\delta^{(\ell)}=(\mathbf{W}^\top\boldsymbol\delta^{(\ell+1)})\odot\sigma'$, $\nabla\mathbf{W}=\boldsymbol\delta\mathbf{h}^\top$; check shapes and gradients.
* Reverse-mode AD gives gradients of scalars at the cost of a few forward passes.
* Shallow nets are universal approximators; depth can be exponentially more efficient on structured functions.
