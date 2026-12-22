# How to use this course

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

## The chapter template

Each chapter is written so that you **never need another document** to follow it. Every claim used later is derived in the text, and every quiz answer is explained line by line.

| Section | What it gives you | How to use it |
|---|---|---|
| **Learning outcomes** | What you can do after the chapter | Re-read them at the end; if one is not true for you, re-do that section |
| **Prerequisites** | Chapters you need first | Follow the links if a step feels unfamiliar |
| **Theory** | Definitions, theorems and derivations, each step justified | Re-derive every boxed result on paper before moving on |
| **Code lab** | Runnable code: NumPy, SciPy and scikit-learn only, so it runs anywhere | Type it yourself; then change one thing and predict the effect |
| **Worked problems** | Problems solved in full | Cover the solution, try for 15 minutes, then compare |
| **Quiz** | Single-answer (exactly one correct option) and multiple-answer (one or more correct options) questions | Commit to an answer before opening the explanation |
| **Projects** | Two or three hard, open-ended projects | Pick at least one per chapter; keep a lab notebook |
| **Research frontier** | Open problems, a line of attack for each, and venues | Collect the ones that excite you; they seed your capstone |

## Reading the quizzes

* **Single-answer** questions are marked `(single)`. Exactly one option is correct.
* **Multiple-answer** questions are marked `(multiple)`. Any non-empty subset of options may be correct. Score yourself as correct only if you select *exactly* the right set.
* Every answer is hidden in a collapsible block. Inside it you will find the correct choice, then a numbered, line-by-line justification, and a note on why each wrong option fails.

## Notation

Vectors are bold lower-case ($\mathbf{x}$), matrices bold upper-case ($\mathbf{A}$), scalars italic ($a$). $\mathbb{E}$ is expectation, $\nabla$ the gradient, $\|\cdot\|$ the Euclidean norm unless stated. A full list is in [Appendix B](appendices/b-glossary.md).

## Working style that leads to publications

1. **Keep a research log.** Date every entry; record hypotheses *before* running experiments.
2. **Reproduce before you extend.** Every project begins by matching a known number.
3. **Ablate everything.** If a component matters, removing it must hurt.
4. **Report uncertainty.** Several seeds, confidence intervals, and honest negative results.
5. **Write early.** Draft the abstract on day one; it tells you which experiment is missing.

## Running the code

See [Appendix C](appendices/c-setup.md). Every block that uses only NumPy, SciPy and scikit-learn is tested automatically by `tools/check_code.py` on each push.
