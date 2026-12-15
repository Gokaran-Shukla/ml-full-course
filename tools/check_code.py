"""Run every self-contained Python code block in the course chapters.

A block is checked when it is fenced as ```python and does not contain the
marker ``# no-check`` (used for blocks that need PyTorch, RDKit, a GPU, a
dataset download or a long run). Each block runs in a fresh interpreter with a
timeout, so every checked block must be self-contained.

Usage:  python tools/check_code.py docs/chapters
"""
import pathlib
import re
import subprocess
import sys
import tempfile

FENCE = re.compile(r"^```python\s*\n(.*?)^```", re.S | re.M)
HEAVY = ("import torch", "from torch", "import jax", "rdkit", "torch_geometric",
         "transformers", "pennylane", "import gym")


def blocks(path):
    text = path.read_text(encoding="utf-8")
    for i, m in enumerate(FENCE.finditer(text), 1):
        code = m.group(1)
        if "# no-check" in code or any(h in code for h in HEAVY):
            continue
        yield i, code


def main(root):
    files = sorted(pathlib.Path(root).glob("*.md"))
    failures, ran = [], 0
    for f in files:
        for i, code in blocks(f):
            ran += 1
            with tempfile.TemporaryDirectory() as d:
                script = pathlib.Path(d) / "block.py"
                script.write_text("import matplotlib\nmatplotlib.use('Agg')\n" if "matplotlib" in code else "")
                script.write_text(script.read_text() + code)
                try:
                    r = subprocess.run([sys.executable, "-I", str(script)], cwd=d,
                                       capture_output=True, text=True, timeout=180)
                    ok = r.returncode == 0
                    err = r.stderr[-800:]
                except subprocess.TimeoutExpired:
                    ok, err = False, "timeout"
            status = "ok  " if ok else "FAIL"
            print(f"{status} {f.name} block {i}")
            if not ok:
                failures.append((f.name, i, err))
    print(f"\n{ran} blocks run, {len(failures)} failed")
    for name, i, err in failures:
        print(f"\n--- {name} block {i} ---\n{err}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/chapters")
