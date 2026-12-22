# Appendix C — Environment setup

Course website: [https://gokaran-shukla.github.io/ml-full-course/](https://gokaran-shukla.github.io/ml-full-course/)

Every code lab in this course runs on a laptop with CPU only, using NumPy, SciPy, scikit-learn and Matplotlib. Nothing in the main text requires a GPU, a cluster, or a download. Where a chapter points at real data (EMBER, QM9, CIFAR-10), that is in a project, not in the lab.

---

## C.1 Minimal environment

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins what the labs need:

```
numpy>=1.26
scipy>=1.11
scikit-learn>=1.4
matplotlib>=3.8
```

With conda instead:

```bash
conda create -n mlcourse python=3.11 numpy scipy scikit-learn matplotlib
conda activate mlcourse
```

Check it works:

```bash
python -c "import numpy, scipy, sklearn; print(numpy.__version__, scipy.__version__, sklearn.__version__)"
```

---

## C.2 Running a lab

Each chapter has exactly one Python block, self-contained and seeded. Copy it into a file and run it, or extract every lab from the repository:

```bash
python tools/check_code.py docs/chapters          # runs every lab, reports failures
python tools/check_code.py docs/chapters/45-adversarial-ml.md   # just one chapter
```

Runtimes are seconds to a couple of minutes per lab on a laptop; the slowest (Chapters 40, 46, 49) are a few minutes because they repeat experiments over seeds. If you change a lab, change the "What you should see" paragraph too — the numbers in the text are the numbers the code printed.

**Reproducibility.** Every lab constructs its own `np.random.default_rng(seed)`, so results are reproducible run to run on the same NumPy version. Small differences across BLAS builds or NumPy versions are expected in the last digits; if a *qualitative* conclusion changes, that is a bug worth reporting.

---

## C.3 Optional extras for the projects

The projects use real datasets and sometimes a GPU. Install only what a project needs:

```bash
pip install torch torchvision          # deep-learning projects (see pytorch.org for the right build)
pip install rdkit                      # cheminformatics (Chapters 39, 40)
pip install biopython                  # sequences (Chapters 41, 42)
pip install lifelines                  # survival analysis (Chapter 43)
pip install opacus                     # DP-SGD at scale (Chapter 46)
pip install lief                       # binary parsing (Chapter 48)
pip install mkdocs-material            # build this site locally
```

Install into the same virtual environment, one package at a time, and record versions in the project's own lockfile. A project is not reproducible because the code is public; it is reproducible because the versions are pinned.

---

## C.4 Building the site

```bash
pip install mkdocs-material
mkdocs serve                 # live preview at http://127.0.0.1:8000
mkdocs build --strict        # fails on broken links or bad nav entries
```

Mathematics is written with `pymdownx.arithmatex` and rendered by MathJax 3 (`docs/javascripts/mathjax.js`). Quiz answers use collapsible `<details>` blocks, so they must carry `markdown="1"` for the content inside to be formatted.

---

## C.5 Working on a cluster

For the heavier projects, a typical SLURM submission looks like this. Adjust the partition, account, time and memory to the ones your site actually grants — the values below are placeholders, not recommendations.

```bash
#!/bin/bash
#SBATCH --job-name=mlcourse
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

module load python/3.11          # or: source ~/.venv/bin/activate
srun python experiments/run.py --config configs/exp01.yaml --seed $SLURM_ARRAY_TASK_ID
```

Submit an array over seeds (`sbatch --array=0-9`), write one result file per run, and aggregate afterwards — the harness in Chapter 49 expects per-seed results. Log the config hash and the git commit in every output file; a result you cannot trace to a commit is not a result.

---

## C.6 Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError` after installing | the shell is not in the virtual environment; `source .venv/bin/activate` |
| Numbers differ in the last digits | different BLAS or NumPy version; expected, and harmless |
| A lab is much slower than stated | BLAS is single-threaded or oversubscribed; try `OMP_NUM_THREADS=4` |
| `np.trapezoid` missing | NumPy older than 2.0; use `np.trapz`, or upgrade |
| MathJax not rendering | opening the Markdown directly instead of the built site; use `mkdocs serve` |
| `mkdocs build --strict` fails | a nav entry points at a file that does not exist, or a link is broken; the error names it |
| Out of memory in a project | reduce batch size first, then model width; check you are not holding the whole dataset in a list |
