---
name: Bug report
about: Report a reproducible problem in EVHost
---

**Describe the bug**

A clear and concise description of what the bug is.

**To Reproduce**

Steps to reproduce the behavior:

1. Clone the repository and set up the environment as described in the README.
2. Run `...`
3. See the error

If applicable, paste the exact command and the full error output or traceback:

```bash
# command and output
```

**Expected behavior**

What you expected to happen.

**Actual behavior**

What actually happened, including full error messages or tracebacks where possible.

**Environment**

- OS: (e.g., Ubuntu 22.04, macOS 15, Windows 11)
- Python version: (output of `python --version`)
- EVHost version: (e.g., 0.1.0, or the commit you are on)
- Installation: (git clone with `pip install -r requirements.txt` and `pip install -e .`, or other)
- Device: (CPU only, or GPU with CUDA version)
- Checkpoint SHA-256: (output of `sha256sum models/evhost_best.pt` or `Get-FileHash`, if the model is involved)

**Additional context**

Add any other context about the problem here, such as the input files used (without attaching private data, checkpoints, or credentials).
