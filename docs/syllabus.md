# Syllabus and learning paths

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

This course runs from "I can write a Python loop" to "I can find an open problem, attack it, and publish the result in a top venue". It has **54 chapters in 12 parts** plus three appendices. Every chapter follows the same template, described in [How to use this course](how-to-use.md):

1. learning outcomes and prerequisites,
2. theory with **complete, line-by-line derivations**,
3. a runnable code lab that needs nothing but NumPy, SciPy and scikit-learn, and runs on a laptop in minutes (PyTorch and domain libraries appear only in the projects),
4. worked problems with full solutions,
5. a quiz with **single-answer** and **multiple-answer** questions, each answer explained step by step,
6. two or three **challenging projects**,
7. a **research frontier** section: open problems, a concrete line of attack for each, and where such work is published.

---

## Dependency map

```
Part I  Foundations (1–6) ──► Part II Classical ML (7–15) ──► Part III Deep learning (16–25)
                                                                   │
                                   ┌───────────────────────────────┼────────────────────────────┐
                                   ▼                               ▼                            ▼
                    Part IV Advanced / research (26–33)   Parts V–IX Science tracks (34–44)   Part X Security (45–48)
                                   └───────────────────────────────┴────────────────────────────┘
                                                                   ▼
                                                    Part XI Capstone research projects (49)
```

---

## Part I — Foundations

| Ch. | Title | Core content | Prerequisites |
|---|---|---|---|
| 1 | Python & scientific computing | NumPy arrays, broadcasting, vectorisation, floating point, random number generation and reproducibility, profiling | High-school algebra |
| 2 | Linear algebra for ML | Vector spaces, norms, inner products, projections, eigendecomposition, spectral theorem, SVD, low-rank approximation (Eckart–Young), pseudo-inverse, matrix calculus | Ch. 1 |
| 3 | Calculus & the geometry of optimisation | Derivatives, gradients, Jacobians, Hessians, multivariate Taylor expansion, chain rule as matrix products, convexity, Lagrange multipliers, KKT conditions | Ch. 2 |
| 4 | Probability & statistics | Random variables, expectation, covariance, Gaussian algebra, law of large numbers, central limit theorem, estimators, bias/variance, MLE, MAP, conjugacy, hypothesis tests, bootstrap | Ch. 3 |
| 5 | Information theory | Entropy, cross-entropy, KL divergence, mutual information, data-processing inequality, maximum entropy, coding interpretation | Ch. 4 |
| 6 | Optimisation algorithms | Gradient descent convergence proofs (smooth, strongly convex), SGD, momentum, Nesterov, AdaGrad/RMSProp/Adam, Newton and quasi-Newton, line search, proximal methods, constrained optimisation | Ch. 3–4 |

## Part II — Classical machine learning

| Ch. | Title | Core content |
|---|---|---|
| 7 | The learning problem | Risk and empirical risk, bias–variance decomposition (proved), overfitting, cross-validation, metrics (ROC, PR, calibration), data leakage, experimental hygiene |
| 8 | Linear regression & regularisation | Least squares (three derivations), geometry, Gauss–Markov, ridge, lasso, elastic net, Bayesian linear regression, basis functions |
| 9 | Linear classification & GLMs | Logistic regression, softmax, exponential family, GLMs, Newton/IRLS, LDA/QDA, perceptron convergence proof |
| 10 | Kernel methods & SVMs | Max-margin, duality, KKT, kernel trick, Mercer, RKHS, representer theorem (proved), kernel ridge regression |
| 11 | Trees, ensembles & boosting | CART, impurity, bagging variance reduction, random forests, AdaBoost as exponential-loss minimisation, gradient boosting, XGBoost second-order trick |
| 12 | Clustering, mixtures & EM | k-means (convergence), Gaussian mixtures, EM derivation via ELBO, spectral clustering, DBSCAN, hierarchical clustering |
| 13 | Dimensionality reduction | PCA (variance and reconstruction views), probabilistic PCA, kernel PCA, ICA, MDS, Isomap, t-SNE, UMAP, autoencoders |
| 14 | Bayesian inference & graphical models | Bayesian networks, Markov random fields, d-separation, belief propagation, MCMC (Metropolis–Hastings, Gibbs, HMC), variational inference |
| 15 | Gaussian processes & Bayesian optimisation | GP regression derived from Gaussian conditioning, kernels, marginal likelihood, sparse GPs, acquisition functions (EI, UCB), active learning |

## Part III — Deep learning

| Ch. | Title | Core content |
|---|---|---|
| 16 | Neural networks & backpropagation | Universal approximation, computational graphs, reverse-mode autodiff (build a mini autograd), backprop derived |
| 17 | Training deep networks | Initialisation (Xavier/He derived), normalisation layers, residual connections, dropout, weight decay vs L2, learning-rate schedules, debugging |
| 18 | Convolutional networks | Convolution, equivariance, receptive fields, pooling, classic and modern architectures, ViT comparison |
| 19 | Recurrent & sequence models | RNNs, BPTT, vanishing gradients (proved), LSTM/GRU, seq2seq, state-space models (S4/Mamba ideas) |
| 20 | Attention & transformers | Scaled dot-product attention, multi-head, positional encodings (sinusoidal, RoPE), the transformer block, complexity, efficient attention |
| 21 | Graph & geometric deep learning | Message passing, GCN derivation from spectral filters, GAT, WL expressivity limit, E(3)-equivariant networks, group theory basics |
| 22 | VAEs & normalising flows | ELBO derivation, reparameterisation trick, posterior collapse, change of variables, coupling flows, continuous flows |
| 23 | GANs, diffusion & flow matching | GAN game and JS divergence, Wasserstein GAN, DDPM derivation, score matching, SDE view, classifier-free guidance, flow matching |
| 24 | Self-supervised learning | Contrastive learning (InfoNCE bound proved), BYOL/SimSiam, masked modelling, CLIP, foundation models |
| 25 | Reinforcement learning | MDPs, Bellman equations, value/policy iteration (contraction proof), Q-learning, policy gradient theorem (proved), actor–critic, PPO, model-based RL |

## Part IV — Advanced and research-level ML

| Ch. | Title | Core content |
|---|---|---|
| 26 | Large language models | Tokenisation, pretraining objective, scaling laws, fine-tuning, LoRA, RLHF and DPO (derived), retrieval-augmented generation, agents, evaluation |
| 27 | Statistical learning theory | PAC learning, finite-class bound, VC dimension, Rademacher complexity, PAC-Bayes, stability, no-free-lunch |
| 28 | Deep learning theory | Neural tangent kernel (derived), lazy vs feature learning, mean-field limit, implicit bias of GD, double descent, loss landscapes, grokking |
| 29 | Causal inference & causal ML | Potential outcomes, DAGs, do-calculus, back-door criterion, propensity scores, double ML, causal discovery |
| 30 | Uncertainty, calibration & conformal prediction | Aleatoric vs epistemic, ensembles, MC dropout, Laplace, calibration metrics, conformal prediction with coverage proof |
| 31 | Interpretability | Feature attribution (integrated gradients, SHAP axioms), probing, mechanistic interpretability, superposition, sparse autoencoders |
| 32 | ML systems & MLOps | GPU memory arithmetic, mixed precision, data/tensor/pipeline parallelism, ZeRO, profiling, serving, monitoring, reproducibility |
| 33 | How to do and publish ML research | Finding problems, reading papers, baselines, ablations, statistics of results, writing, reviews and rebuttals, choosing venues |

## Part V — ML for physics

| Ch. | Title | Core content |
|---|---|---|
| 34 | Physics-informed ML & neural operators | PINNs, failure modes, DeepONet, Fourier neural operators, symmetry-preserving models, Hamiltonian/Lagrangian networks |
| 35 | Neural quantum states | Variational principle, variational Monte Carlo, RBM and autoregressive wavefunctions, stochastic reconfiguration (derived), fermionic nets |
| 36 | ML for condensed matter & materials | Descriptors (SOAP, ACE), ML interatomic potentials (GAP, NequIP, MACE), active learning, ML Hamiltonians and tight-binding, DFT surrogates, inverse design, topological and magnetic materials |
| 37 | ML in statistical, particle & astro physics | Phase-transition detection, renormalisation group and ML, simulation-based inference, jet tagging, anomaly detection, symbolic regression |

## Part VI — ML for mathematics

| Ch. | Title | Core content |
|---|---|---|
| 38 | ML for mathematics & scientific computing | Neural ODEs (adjoint derived), learned solvers, conjecture discovery, neural theorem proving, symbolic integration, ML-guided search |

## Part VII — ML for chemistry

| Ch. | Title | Core content |
|---|---|---|
| 39 | Molecular machine learning | SMILES, graphs, fingerprints, message-passing networks, equivariant molecular models, property prediction, scaffold splits |
| 40 | Generative chemistry & reactions | Molecular VAEs, autoregressive and diffusion generators, 3D generation, retrosynthesis, reaction-yield prediction, closed-loop discovery |

## Part VIII — ML for biology and medicine

| Ch. | Title | Core content |
|---|---|---|
| 41 | Genomics & bioinformatics | DNA sequence models, regulatory genomics, single-cell analysis, variant effect prediction |
| 42 | Proteins | Protein structure prediction ideas (MSA, pair representations, invariant point attention), protein language models, diffusion-based design |
| 43 | Medical & health ML | Medical imaging, survival analysis, fairness, distribution shift, clinical validation and regulation |

## Part IX — ML for informatics

| Ch. | Title | Core content |
|---|---|---|
| 44 | NLP, retrieval, recommenders & time series | Embeddings, information retrieval (BM25 vs dense), matrix factorisation, two-tower recommenders, time-series forecasting, ML for code and systems |

## Part X — Security and ML

| Ch. | Title | Core content |
|---|---|---|
| 45 | Adversarial machine learning | Threat models, FGSM/PGD, transfer attacks, adversarial training as robust optimisation, certified robustness (randomised smoothing proved) |
| 46 | Privacy-preserving ML | Membership inference, model inversion, differential privacy (definitions, composition, DP-SGD), federated learning, secure aggregation |
| 47 | Poisoning, backdoors & LLM security | Data poisoning, backdoor triggers and defences, model supply chain, prompt injection, jailbreaks, red-teaming methodology |
| 48 | ML for cybersecurity | Intrusion detection, malware classification, anomaly detection, adversarial robustness of security classifiers, evaluation pitfalls |

## Part XI — Capstones

| Ch. | Title | Core content |
|---|---|---|
| 49 | Capstone research projects | Twelve research-grade projects across tracks, each with a problem statement, milestones, evaluation protocol and a target venue |

---


## Part XII — More from the books

These chapters fill the gaps that appeared when the course was compared, chapter by chapter, with twenty standard books. They need Parts I and II, and can be read in any order.

| Ch. | Title | Core content |
|---|---|---|
| 50 | Smooth curves and additive models | Regression splines, smoothing splines (optimality proved), effective degrees of freedom, GCV, local regression, GAMs, backfitting |
| 51 | Survival analysis and multiple testing | Censoring, hazard, Kaplan–Meier, Cox regression, concordance, Bonferroni, Holm (proved), Benjamini–Hochberg |
| 52 | Hidden states over time | Hidden Markov models, forward–backward, Viterbi, Baum–Welch, Kalman filter and smoother (derived), particle filters |
| 53 | Online learning and bandits | Regret, exponential weights (proved), online gradient descent (proved), UCB, Thompson sampling, contextual bandits, off-policy evaluation |
| 54 | Working with real data | Missing values, multiple imputation, target encoding, rare classes and costs, isolation forests, association rules |

## Suggested learning paths

| Goal | Path | Time (at ~10 h/week) |
|---|---|---|
| Solid ML practitioner | 1–13, 16–20, 32 | 5–6 months |
| Research scientist (core ML) | 1–33, then capstones | 12–15 months |
| Physicist / materials scientist | 1–8, 10, 15–17, 21, 22–23, 28, 30, 34–37 | 8–10 months |
| Computational chemist | 1–9, 15–17, 21, 23, 39–40 | 7–9 months |
| Computational biologist | 1–9, 16–21, 24, 41–43 | 7–9 months |
| Security researcher | 1–9, 16–20, 26, 45–48 | 6–8 months |
| Fast track for those strong in maths | skim 1–6, then 7–33 | 6–8 months |

---

## How chapters build the research skill

Every chapter ends with a **Research frontier** section. Read these in order and you get a graded apprenticeship:

* Parts I–II: frontier sections teach you to **recognise** open questions in mature areas (e.g. why does SGD generalise?).
* Part III: you learn to **reproduce** a recent result and find where it breaks.
* Part IV: you learn to **formulate** a question as a falsifiable claim and design the experiment.
* Parts V–X: you learn to **transfer** methods into a science or security domain, where much of today's high-impact work happens.
* Chapter 33 and the capstones: you **write and submit**.
