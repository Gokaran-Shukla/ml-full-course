# Machine Learning — From Foundations to Research Frontiers

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

A complete, self-contained machine learning course: from Python and linear algebra to the open problems people are publishing on now, with four science tracks (physics, mathematics, chemistry, biology and medicine), an informatics track, and a security track.

It is written for one purpose: to take a reader who can write a Python loop and leave them able to find a real open problem, attack it, and publish the result in a serious venue.

[Start with the syllabus](syllabus.md){ .md-button .md-button--primary }
[How to use this course](how-to-use.md){ .md-button }

---

## What is here

**54 chapters in 12 parts, plus three appendices.** Every chapter has the same shape:

* **Theory with complete derivations.** Every result used later is proved here, line by line. You should not need another document open.
* **One runnable code lab**, NumPy, SciPy and scikit-learn only, that runs on a laptop in minutes — followed by a paragraph that interprets the numbers the code actually printed, including the ones that disappoint.
* **Worked problems** with full solutions.
* **A quiz**: single-answer and multiple-answer questions, each answer explained with its derivation rather than asserted.
* **Two or three challenging projects**, sized for real work rather than an afternoon.
* **A research frontier table**: open problems, a concrete line of attack for each, and the venues where such work appears.

Chapter 49 is twelve capstone projects, each with a claim to establish, an evaluation protocol, failure modes and target venues — and a statistics harness for reporting results the way a reviewer expects.

---

<!-- books -->

---

## The twelve parts

| Part | Chapters | What you get |
|---|---|---|
| **I — Mathematical foundations** | 1–6 | Scientific Python, linear algebra, calculus, probability, information theory, optimisation |
| **II — Classical machine learning** | 7–15 | The learning problem, linear models, kernels and SVMs, trees and ensembles, clustering and EM, dimensionality reduction, Bayesian inference, Gaussian processes |
| **III — Deep learning** | 16–21 | Networks and backpropagation, training at depth, CNNs, sequence models, transformers, geometric deep learning |
| **IV — Generative models, RL and theory** | 22–33 | VAEs and flows, GANs and diffusion, self-supervision, reinforcement learning, large language models, learning theory, deep-learning theory, causal ML, uncertainty, interpretability, systems, research methodology |
| **V — ML for physics** | 34–37 | Physics-informed learning and neural operators, neural quantum states, condensed matter and materials, statistical and particle physics |
| **VI — ML for mathematics** | 38 | Conjecture generation, formalisation, symbolic and numerical hybrids |
| **VII — ML for chemistry** | 39–40 | Molecular representations and property prediction, generative chemistry and retrosynthesis |
| **VIII — ML for biology and medicine** | 41–43 | Genomics, proteins, clinical prediction done to clinical standards |
| **IX — ML for informatics** | 44 | NLP, retrieval, recommendation and forecasting |
| **X — Security and ML** | 45–48 | Adversarial robustness, privacy, poisoning and LLM security, machine learning for cybersecurity |
| **XI — Capstones** | 49 | Twelve research projects, and how to report them |
| **XII — More from the books** | 50–54 | Smooth curves and additive models, survival analysis and multiple testing, hidden states over time, online learning and bandits, working with real data |

---

## How it is written

Three commitments shape every page.

**Nothing is asserted that can be derived.** Proofs are given in full, with each step justified, including the ones usually left as exercises — the Gaussian mechanism, Danskin's theorem, the randomised-smoothing radius, the certificate for partition aggregation, the monotonicity argument for addition-only evasion.

**Every number in the text was printed by the code next to it.** The labs were run; the interpretations were written afterwards. Where a method underperformed, the chapter says so and explains why, because the failures are where the understanding is. You will find a product-quantised index at 41 % recall, a quantile model whose 80 % interval covers 61 %, a contact-map reconstruction stuck at 5.8 Å with the wrong handedness, and an uncertainty estimate that does not fix an oracle's bias.

**Every chapter ends at the research frontier.** Not "further reading", but open problems with a line of attack and a venue, so that the path from reading to publishing is visible from the first chapter.

---

## Who it is for

* **Researchers from another field** — physics, chemistry, biology, mathematics — who want to use machine learning well enough to publish with it, and who want the assumptions and failure modes rather than a library tour.
* **ML practitioners** who want the theory behind what they already use, and the evaluation discipline that separates a result from an artefact.
* **Graduate students** looking for a capstone with a real claim, a real protocol and a real venue.

The only prerequisites are undergraduate calculus and linear algebra, and enough Python to write a loop. Appendix A collects every mathematical result the course uses; Appendix B fixes the notation; Appendix C sets up the environment.

---

!!! tip "Start here"
    Read [How to use this course](how-to-use.md) — ten minutes, and it explains the chapter template and the quiz conventions — then pick your path from the [syllabus](syllabus.md). The fastest useful route is Chapters 1–9, then the track you came for, then Chapter 49.
