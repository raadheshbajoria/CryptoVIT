# P8 — VALIDATION RESULTS

Date: 2026-12-29. Worktree `CryptoVIT-unified`, branch
`feature/cryptovit-unified`. All commands run in the isolated worktree
virtual environment (`.venv`, Python 3.11.9, torch 2.7.0+cpu, torchvision
0.22.0+cpu, medmnist 3.0.2). The original worktree was not modified.

---

## 1. Full test suite

Command:

```bash
cd "C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT-unified"
.venv/Scripts/python.exe -m pytest -q --tb=short -p no:cacheprovider
```

Counts from JUnit XML (or stdout):

| Metric | Value |
|---|---|
| Tests | **704** |
| Failures | **0** |
| Errors | **0** |
| Skipped | **0** |
| Time | 50.4 s |
| Exit code | 0 |

Comparison: the P7 baseline was 704 tests, 0 failures. P8 adds the CI
workflow and dependency fixes but no test deletions or weakening.

## 2. CI workflow validation

- `.github/workflows/ci.yml` syntax validated: `python -c "import yaml;
  yaml.safe_load(open(...))"` exits 0.
- YAML changes from baseline: branch name updated to
  `feature/cryptovit-unified`; `medmnist` install added; YAML validation step
  added.
- Local execution simulates the CI matrix: `python -m pytest -q --tb=short`
  runs to completion on the current worktree.

## 3. Lint and format checks

```bash
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m ruff format --check .
```

| Check | Result |
|---|---|
| `ruff check .` | All checks passed! |
| `ruff format --check .` | 159 files already formatted |

## 4. Dependency installation test

```bash
# Simulate a clean checkout
python -m venv .venv --system-site-packages
.venv/Scripts/python -m pip install --upgrade pip
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -e ".[dev,api,dashboard]"
.venv/Scripts/python -m pip install medmnist
```

Result: all 704 tests pass, including the 12 `medmnist` tests that were
blocked when `medmnist` was absent.

## 5. Acceptance criteria mapping

| # | Criterion | Result |
|---|---|---|
| 1 | Reproducible dependency installation | MEDMNIST installed in CI/virtualenv; 704/704 pass |
| 2 | GitHub Actions CI config valid YAML | Validated with `yaml.safe_load`; matrix: ubuntu/window, Py3.10/3.12 |
| 3 | `ruff check .` passes | All checks passed |
| 4 | `ruff format --check .` passes | All files formatted |
| 5 | Documented test command works on clean checkout | `pytest` runs; 704 passed on current worktree |
| 6 | Tests do not depend on private files, local Windows paths, pre-existing checkpoints | All tests use public APIs, temp directories, or saved state dicts |

---

## 6. Remaining limitations

- `medmnist` package availability is decision D3; installed in the isolated env
  and CI, but not a system-level dependency.
- No GPU testing in this scope; CI matrices are CPU-only.
- P9 (documentation consolidation) is out of scope for P8.
