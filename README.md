# Machine Learning — From Foundations to Research Frontiers

**🌐 Website: <https://gokaran-shukla.github.io/ml-full-course/>**

A complete, self-contained machine learning course: from Python and linear algebra to the open problems people are publishing on now, with tracks for physics, mathematics, chemistry, biology and medicine, informatics, and security.

**54 chapters in 12 parts, plus three appendices.** Every chapter contains full derivations, one runnable code lab, worked problems, a quiz with single-answer and multiple-answer questions (each answer explained line by line), two or three challenging projects, and a research-frontier table of open problems with a line of attack and target venues.

---

## Read it

**Read online:** **<https://gokaran-shukla.github.io/ml-full-course/>** — the full course website, with search, rendered equations and chapter navigation.

The course is written as a [MkDocs](https://www.mkdocs.org/) site. To read it locally:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt mkdocs-material
mkdocs serve           # http://127.0.0.1:8000
```

Or read the Markdown directly in `docs/` — start with [`docs/index.md`](docs/index.md), then [`docs/syllabus.md`](docs/syllabus.md) and [`docs/how-to-use.md`](docs/how-to-use.md).

---

## Run the code

Every lab needs NumPy, SciPy, scikit-learn and Matplotlib — nothing else, no GPU, no downloads — and runs on a laptop in seconds to a few minutes.

```bash
pip install -r requirements.txt
python tools/check_code.py docs/chapters                        # run every lab
python tools/check_code.py docs/chapters/45-adversarial-ml.md   # run one
```

Each lab seeds its own generator, so results reproduce run to run. The "What you should see" paragraph after each lab describes the numbers the code actually printed, including the ones that disappoint.

---

## Contents

| Part | Chapters | Topics |
|---|---|---|
| I — Mathematical foundations | 1–6 | scientific Python, linear algebra, calculus, probability, information theory, optimisation |
| II — Classical machine learning | 7–15 | learning theory basics, linear models, kernels and SVMs, trees and ensembles, clustering and EM, dimensionality reduction, Bayesian inference, Gaussian processes |
| III — Deep learning | 16–21 | networks and backpropagation, training at depth, CNNs, sequence models, transformers, geometric deep learning |
| IV — Generative models, RL and theory | 22–33 | VAEs and flows, GANs and diffusion, self-supervision, reinforcement learning, LLMs, learning theory, deep-learning theory, causal ML, uncertainty, interpretability, ML systems, research methodology |
| V — ML for physics | 34–37 | physics-informed learning and neural operators, neural quantum states, condensed matter and materials, statistical and particle physics |
| VI — ML for mathematics | 38 | conjecture generation, formalisation, symbolic–numeric hybrids |
| VII — ML for chemistry | 39–40 | molecular representations and property prediction, generative chemistry and retrosynthesis |
| VIII — ML for biology and medicine | 41–43 | genomics, proteins, clinical prediction |
| IX — ML for informatics | 44 | NLP, retrieval, recommendation, forecasting |
| X — Security and ML | 45–48 | adversarial robustness, privacy-preserving ML, poisoning and LLM security, ML for cybersecurity |
| XI — Capstones | 49 | twelve research projects with protocols, failure modes and venues |
| XII — More from the books | 50–54 | smooth curves and additive models, survival analysis and multiple testing, hidden states over time, online learning and bandits, working with real data |
| Appendices | A–C | mathematical reference, notation and glossary, environment setup |

---

## Twenty books, one course

The course merges what twenty standard books teach, chapter by chapter: Bishop, Murphy (both volumes), *ISLP*, *ESL*, Géron, Goodfellow and others, Prince, *Dive into Deep Learning*, Sutton and Barto, Shalev-Shwartz and Ben-David, Mohri and others, MacKay, Barber, *Mathematics for Machine Learning*, Rasmussen and Williams, Hamilton, Peters and others, Huyen, and Kuhn and Johnson. Each chapter begins in plain words and ends with a comparison: what the books agree on, what each one adds, and where they differ. The [book map](https://gokaran-shukla.github.io/ml-full-course/book-map/) shows where each of their chapters is taught, and the [glossary](https://gokaran-shukla.github.io/ml-full-course/glossary/) explains the words.

The texts are original. The books were used through their tables of contents, and nothing is copied from them. The sources of this layer are plain files in `course/`, added to the pages by `tools/mkbook.py`.

---

## How it is written

* **Nothing is asserted that can be derived.** Proofs are complete, including the ones usually left as exercises: the Gaussian mechanism, Danskin's theorem, the randomised-smoothing radius, the certificate for partition aggregation, the monotonicity argument against addition-only evasion.
* **Every number in the text was printed by the code beside it.** The labs were run first and the commentary written afterwards. Where a method underperformed, the chapter says so and explains why.
* **Every chapter ends at the research frontier** — open problems, a concrete line of attack, and the venues where such work appears.

---

## Structure

```
docs/
  index.md, syllabus.md, how-to-use.md
  chapters/01-… 49-…          # the course
  appendices/a-… b-… c-…      # reference material
tools/check_code.py           # extracts and runs every lab
mkdocs.yml                    # site configuration
requirements.txt              # what the labs need
```

---

## Contributing

Corrections are welcome, especially: a derivation with a gap, a lab whose output no longer matches its commentary, a research-frontier entry that has been solved, or a claim that needs a citation. Open an issue describing what is wrong and where, or a pull request with the fix and — if it touches a lab — the new output.

---

## Licence

MIT, see [`LICENSE`](LICENSE). Use it for teaching, adapt it, build on it; attribution is appreciated.

## Author

**Gokaran Shukla** — computational condensed matter physicist

[GitHub](https://github.com/Gokaran-Shukla) · [Website](https://gokaran-shukla.github.io) · [Google Scholar](https://scholar.google.com/citations?user=ChR9ktYAAAAJ) · [ORCID](https://orcid.org/0000-0001-9332-3332)
