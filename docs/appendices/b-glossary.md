# Appendix B — Notation and glossary

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

## B.1 Notation

| Symbol | Meaning |
|---|---|
| $x\in\mathbb R^d$, $X\in\mathbb R^{n\times d}$ | one input; a design matrix of $n$ rows |
| $y$, $\hat y$ | target; prediction |
| $\theta$, $w$, $b$ | parameters; weights; bias |
| $f_\theta$, $h$ | model; hypothesis |
| $\ell(\cdot,\cdot)$, $\mathcal L$ | per-example loss; objective |
| $R(h)$, $\hat R(h)$ | risk (expected loss); empirical risk |
| $\mathcal D$, $\mathcal H$ | data distribution; hypothesis class |
| $\eta$, $\alpha$ | learning rate; step size or significance level |
| $\lambda$ | regularisation strength, or a Lagrange multiplier, or an eigenvalue |
| $\mathbb E$, $\mathrm{Var}$, $\mathrm{Cov}$ | expectation, variance, covariance |
| $\mathcal N(\mu,\Sigma)$ | Gaussian with mean $\mu$, covariance $\Sigma$ |
| $\mathrm{KL}(p\|q)$, $D_\alpha$ | Kullback–Leibler, Rényi divergence of order $\alpha$ |
| $\|\cdot\|_p$ | $\ell_p$ norm |
| $\odot$, $\otimes$ | elementwise product; tensor/Kronecker product |
| $\nabla_x$, $\nabla^2$ | gradient with respect to $x$; Hessian |
| $\Pi_{\mathcal S}$ | projection onto set $\mathcal S$ |
| $\varepsilon$ | perturbation budget (Ch. 45) or privacy parameter (Ch. 46) — context distinguishes them |
| $\delta$ | DP failure probability, or a perturbation |
| $q$, $C$, $\sigma$ | sampling rate, clipping norm, noise multiplier (DP-SGD) |
| $\pi$ | policy (RL) or prevalence (Ch. 48) |
| $\gamma$ | discount factor |
| $\mathbb 1[\cdot]$ | indicator |
| $\sim$, $\propto$ | distributed as; proportional to |
| $\Phi$, $\Phi^{-1}$ | standard normal CDF and its inverse |
| $\blacksquare$ / ∎ | end of proof |

Vectors are columns. Indices $i$ run over examples, $j$ over features, $t$ over time or steps, $k$ over classes or components. "Log" is natural log unless a base is given.

---

## B.2 Glossary

**Ablation.** Removing one component of a method to measure its contribution. (Ch. 33, 49)

**Adversarial example.** An input perturbed within a stated set to change a model's prediction. (45)

**Adversarial training.** Minimising the loss against a worst-case perturbation, justified by Danskin's theorem. (45)

**Alignment (sequence).** A correspondence between positions of related sequences; the basis of MSAs and coevolution signals. (42)

**Amortised inference.** Learning one network that outputs posterior parameters for any input, instead of optimising per datapoint. (22)

**Attention.** A weighted average over positions with weights computed from queries and keys. (20)

**AUT.** Area under the time-decay curve: a metric's trapezoidal average over consecutive test periods. (48)

**Backdoor.** A trigger-conditioned misbehaviour implanted at training time, with clean accuracy preserved. (47)

**Base rate.** The prior probability of the positive class; it dominates precision when small. (43, 48)

**Bias–variance decomposition.** Expected squared error as squared bias plus variance plus noise. (7)

**Calibration.** Agreement between predicted probabilities and observed frequencies. (30, 43)

**Certified robustness.** A proof that no perturbation in a set changes the prediction. (45, 47)

**Clean-label attack.** A poison whose label is correct and whose appearance is unremarkable. (47)

**Concept drift.** Change over time in the relationship between inputs and labels. (48)

**Conformal prediction.** Distribution-free prediction sets with finite-sample coverage. (30)

**Contrastive learning.** Learning representations by pulling positives together and pushing negatives apart. (24)

**Coverage.** The fraction of cases in which a prediction set contains the truth. (30)

**Curse of dimensionality.** Exponential growth of required samples, and concentration of distances, in high dimension. (7, 13)

**DDPM.** Denoising diffusion probabilistic model: learn to reverse a fixed noising process. (23, 40)

**Differential privacy.** An algorithmic guarantee bounding how much any output can depend on one record. (46)

**DP-SGD.** SGD with per-example gradient clipping, Gaussian noise and privacy accounting. (46)

**Double descent.** Non-monotone test error as capacity passes the interpolation threshold. (28)

**ELBO.** Evidence lower bound: $\log p(x)\ge\mathbb E_q[\log p(x,z)-\log q(z)]$. (22)

**Equivariance.** $f(g\cdot x)=g\cdot f(x)$ for a group action; invariance is the special case where $g$ acts trivially on outputs. (21, 41)

**Expressivity.** What functions a model class can represent, as opposed to what training finds. (28)

**FGSM.** One-step $\ell_\infty$ attack using the sign of the input gradient. (45)

**Federated learning.** Training by exchanging model updates rather than data. (46)

**Fine-tuning.** Adapting a pretrained model on task data, fully or with adapters/LoRA. (24, 26)

**Flow (normalising).** An invertible map with tractable Jacobian giving exact likelihoods. (22)

**Gradient inversion.** Reconstructing training inputs from gradients. (46)

**Gaussian process.** A distribution over functions with Gaussian finite-dimensional marginals, specified by a kernel. (15)

**Grokking.** Delayed generalisation long after training loss has converged. (28)

**Hallucination.** Fluent output unsupported by the input or by fact. (26)

**Identifiability.** Whether a parameter or causal quantity is determined by the available distribution. (29)

**Influence function.** The derivative of a parameter estimate with respect to upweighting one example. (31, 47)

**Inductive bias.** The assumptions that make a model prefer some hypotheses over others. (7, 21)

**Interpolation threshold.** The capacity at which training error first reaches zero. (28)

**Jailbreak.** Input designed to make a model violate its policy. (47)

**Kernel trick.** Replacing inner products with a kernel to work implicitly in a feature space. (10)

**LiRA.** Likelihood-ratio membership inference using shadow models. (46)

**Markov decision process.** States, actions, transitions, rewards and a discount; the RL formalism. (25)

**Membership inference.** Deciding whether a record was in the training set. (46)

**Message passing.** Updating node states from neighbours' states; the GNN primitive. (21, 39)

**Monotone model.** A model whose score is non-decreasing in given features; immune to addition-only evasion. (48)

**MSA.** Multiple sequence alignment. (42)

**Neural operator.** A model mapping functions to functions, used for PDE families. (34)

**Neural scaling law.** Power-law dependence of loss on data, parameters or compute. (26, 31)

**Normalisation (batch, layer, RMS).** Rescaling activations to stabilise optimisation. (17)

**Overparameterisation.** More parameters than training examples. (28)

**PAC learning.** Probably approximately correct: sample-complexity framework for learnability. (27)

**PGD.** Projected gradient descent/ascent; the standard iterative attack. (45)

**Poisoning.** Corrupting training data to change the learned model. (47)

**Positional encoding.** Injecting order information into a permutation-equivariant architecture. (20)

**Posterior predictive.** $p(y\mid x,\mathcal D)=\int p(y\mid x,\theta)p(\theta\mid\mathcal D)\,\mathrm d\theta$. (14)

**Prompt injection.** Instructions placed in data that a model reads as commands. (47)

**Propensity score.** Probability of treatment (or exposure) given covariates. (29, 44)

**Randomised smoothing.** Certifying a classifier by majority vote under Gaussian noise. (45)

**Reparameterisation trick.** Writing a sample as a deterministic function of noise to get pathwise gradients. (22)

**Representation collapse.** Degenerate embeddings in self-supervised learning. (24)

**Reward hacking.** Optimising a proxy objective in ways that violate the intended goal. (25, 40)

**Scaffold split.** A chemistry split by molecular core, to avoid analogue leakage. (39)

**Shortcut learning.** Relying on a spurious feature that predicts well in-distribution. (29, 43)

**Spectral signature.** A representation-space direction along which poisons concentrate. (47)

**Structural causal model.** Variables, structural equations and noise terms; supports interventions and counterfactuals. (29)

**Surrogate gap.** The discrepancy between a learned oracle's prediction and the real measurement. (40)

**Teacher forcing.** Training an autoregressive model on ground-truth prefixes. (19)

**Temporal split.** Train on the past, test on the future; mandatory under drift. (48)

**Tokenisation.** Mapping text to discrete units (BPE, unigram, byte-level). (26)

**Transfer attack.** An attack crafted on one model that succeeds on another. (45)

**Unlearning.** Producing a model as if a record had never been in training. (46)

**Variational inference.** Approximating a posterior by optimising a divergence over a tractable family. (14, 22)

**VC dimension.** The largest set a hypothesis class can shatter. (27)

**Weak supervision.** Training from noisy, programmatic or indirect labels. (24, 48)
