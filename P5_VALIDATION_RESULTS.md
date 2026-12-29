# P5 — VALIDATION RESULTS

Status: **P5 validated within the plan's scope.** Full suite 577 tests, 12 known
`medmnist` failures, 0 errors, 0 skipped. New P5 module: 50 tests, 0 fail.
Date: 2026-12-13. Worktree `CryptoVIT-unified`, branch `feature/cryptovit-unified`,
HEAD `eea10c4`. No commit, no push.

Environment: Python 3.11.9 at
`C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT/.venv/Scripts/python.exe`,
numpy 2.4.6, torch 2.5.1+cu121, Windows, Git Bash.

---

## 1. Exact commands

```bash
cd "C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT-unified"
PY="C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT/.venv/Scripts/python.exe"

# P5 module
PYTHONPATH="$(pwd)/src" "$PY" -m pytest -q --tb=short -p no:cacheprovider \
  tests/unit/test_input_specs.py --junit-xml="$TMPD/p5.xml"

# nearest existing dataset and config tests
PYTHONPATH="$(pwd)/src" "$PY" -m pytest -q --tb=short -p no:cacheprovider \
  tests/unit/test_dataset.py tests/unit/test_config.py \
  tests/unit/test_medmnist_dataset.py tests/unit/test_medmix_dataset.py \
  tests/unit/test_encrypted_loaders.py

# full suite (gate command); counts from the JUnit XML
PYTHONPATH="$(pwd)/src" "$PY" -m pytest -q --tb=no -p no:cacheprovider \
  --junit-xml="$TMPD/full.xml"

# loader and model smoke, read-only CIFAR-10 path, no training
PYTHONPATH="$(pwd)/src" "$PY" "$TMPD/p5_loader_smoke.py"
```

The smoke script loaded `cifar10_96.yaml` on base with `num_workers=0` and batch size
8, built the loaders from `../CryptoVIT/data/raw` with `download=False`, drew 32
samples, and ran one forward pass. It did not create an optimizer, call the trainer or
write a checkpoint.

---

## 2. Full suite

| Point | Tests | Failures | Errors | Skipped | Time |
|---|---|---|---|---|---|
| P4 finalization | 527 | 12 | 0 | 0 | 51.2 s |
| **P5** | **577** | **12** | **0** | **0** | 38.7 s |

New: 50 tests in `tests/unit/test_input_specs.py`. No existing test changed.

The 12 failures are the same names and causes as Stage 0, P2, P3 and P4:

11 `ModuleNotFoundError: No module named 'medmnist'`
(`test_api_medical` x4, `test_encryption_scheme_block` x1, `test_medical_smoke` x4,
`test_medmix_dataset` x1, `test_medmnist_dataset` x1), plus
`test_api_medical::test_compare_includes_only_loaded_variants` -> `KeyError:
'plaintext'`.

---

## 3. P5 test module (50 tests, 0 fail)

| Group | Tests | What it proves |
|---|---|---|
| Token derivation | 5 | 32 -> 5, 96 -> 37, 224 -> 197; all registered specs; `as_dict()` carries the derived value |
| Registry | 5 | the four P5 names; unknown names rejected; duplicate registration rejected; unique and ambiguous geometry handling |
| Mismatch rejection | 11 | `assert_matches` raises with "Do not resize silently"; 10 invalid constructions raise at build time |
| Trained-run mapping | 7 | six recorded 96 px runs resolve to a registered spec with 37 tokens |
| Config consistency | 12 | all six merged configs: equal image sizes, patch divisibility, registered geometry, equal class counts, stated sizes, scheme unchanged or selected |
| Scheme identifiers | 5 | `v1`, `v2`, `block2`, `cv_chaos_v3` resolve and are available; block2 config selects block2 |
| Transform arguments | 3 | `spec.transform_args()` feeds `build_encrypted_transform`; its signature is unchanged |
| Model geometry | 2 | 96 px: 36 patches, 37 positions, 525,994 params, logits `(2, 10)`; 224 px: 196 patches, 197 positions, logits `(1, 10)` |

The exact `--junit-xml` count is 50 tests, 0 failures, 0 errors, 0 skipped.

---

## 4. Dataset and config regression

| Module | Result |
|---|---|
| `test_dataset.py` | pass |
| `test_config.py` | pass |
| `test_encrypted_loaders.py` | pass |
| `test_medmnist_dataset.py` | 1 fail (`medmnist` absent) |
| `test_medmix_dataset.py` | 1 fail (`medmnist` absent) |

The two failures are the known environment failures. No test was edited, skipped or
relaxed.

---

## 5. Loader and model smoke (CPU, 32 samples)

```
splits: 45000 5000 10000
samples drawn: 32 batches: 4 shape: (8, 3, 96, 96)
logits: (8, 10) finite: True
tokens: 37
dermamnist blocked: The 'medmnist' package is required: pip install medmnist
```

| Check | Result |
|---|---|
| CIFAR-10 96 px splits | 45,000 train / 5,000 val / 10,000 test |
| image shape after transform | `(8, 3, 96, 96)` |
| label range | 0 to 9 |
| forward pass | `(8, 10)`, all finite |
| spec check | `cifar10_96.assert_matches(96, 16)` passes |
| DermaMNIST 224 px | blocked, package absent |

This is a loader and geometry check, not a training epoch. The plan's wording asks for
a full epoch; the mission forbids training, so no optimizer step and no checkpoint were
run. See deviation P5-D3.

---

## 6. Configuration load results

`load_config(extra_files=[name])` for each file, then the six checks of the inventory
report:

| File | Loads | dataset.size == model.size | patch divides size | spec exists | classes equal | scheme resolves |
|---|---|---|---|---|---|---|
| `cifar10_96.yaml` | yes | 96 = 96 | yes (16) | `cifar10_96` | 10 = 10 | `v1` |
| `cifar10_224.yaml` | yes | 224 = 224 | yes (16) | `cifar10_224` | 10 = 10 | `v1` |
| `cifar100.yaml` | yes | 224 = 224 | yes (16) | 224 family | 100 = 100 | `v1` |
| `dermamnist.yaml` | yes | 224 = 224 | yes (16) | `medmnist_224` | 7 = 7 | `v1` |
| `medmix.yaml` | yes | 224 = 224 | yes (16) | `medmix_224` | 56 = 56 | `v1` |
| `block2.yaml` | yes | 224 = 224 | yes (16) | 224 family | 10 = 10 | `block2` |

No configuration was edited to make it load.

---

## 7. Model geometry

| Config | Model | Patches | Positions | Params | Logits |
|---|---|---|---|---|---|
| `cifar10_96.yaml` | `vit_tiny` 96/4/3 | 36 | 37 | 525,994 | `(2, 10)` |
| `cifar10_224.yaml` | `vit_small` 192/6/3 | 196 | 197 | not pinned (no artifact) | `(1, 10)` |

525,994 is the parameter count recorded by the three 96 px `vit_tiny` runs, so the
config reproduces the trained geometry.

---

## 8. File hashes of this stage

| File | Lines | SHA-256 (first 16) |
|---|---|---|
| `src/cryptovit/datasets/specs.py` (new) | 288 | `4e9221cf69328c73` |
| `src/cryptovit/datasets/__init__.py` (+58) | 83 | `b3dd8fa827c0000a` |
| `tests/unit/test_input_specs.py` (new) | 305 | `1bfa0111be6718f0` |
| `configs/cifar10_96.yaml` (new) | 28 | `cb9ed897e5dc644f` |
| `configs/cifar10_224.yaml` (new) | 25 | `a39e676a4357f465` |
| `configs/dermamnist.yaml` (+2) | 18 | `cf31a2a89668eb07` |
| `configs/medmix.yaml` (+2) | 30 | `184e71a97a40755a` |

---

## 9. Safety checks

| Check | Before | After | Verdict |
|---|---|---|---|
| Original HEAD | `b5f6392` | same | unchanged |
| Original status | 23 modified, 35 untracked | same | unchanged |
| Original `git diff` SHA-256 | `58388788930e372c…` | same | unchanged |
| Original `git diff --cached` | empty | empty | unchanged |
| Snapshot | 35 rows, 0 mismatches, 37 files, 546,971 bytes | same | unchanged |
| S2 pilot manifest | `b01f10e115171254…` | same (read only) | unchanged |
| Unified | 0 modified, 36 untracked | **3 modified, 40 untracked** | intended: 3 config/export edits, 4 new files |
| Staged | 0 | 0 | unchanged |
| Cipher files | untouched | untouched | unchanged |
| KEEP dataset modules | untouched | untouched | unchanged |
| `data/`, `experiments/` in the unified tree | absent | absent | unchanged |

The four new untracked entries are `specs.py`, `test_input_specs.py`,
`cifar10_96.yaml` and `cifar10_224.yaml`. The three modified tracked files are
`datasets/__init__.py`, `configs/dermamnist.yaml` and `configs/medmix.yaml`.

---

## 10. Verdict

| Criterion | Result |
|---|---|
| New `test_input_specs.py` | MET: 50 tests, 0 fail |
| Token count derived and checked | MET: 37 and 197, plus 5 for 32 px |
| Every recorded trained run has a valid spec | MET: six runs, all 96 px -> `cifar10_96` |
| Mismatched spec raises | MET |
| `test_dataset`, `test_medmnist_dataset` unchanged | MET; same 2 environment failures |
| CIFAR-10 96 px, 32 samples | MET as loader and forward check |
| DermaMNIST 224 px, 32 samples | NOT MET: `medmnist` absent (decision D3) |
| No regression | MET: 527 -> 577 tests, same 12 failures, 0 errors, 0 skipped |
| No KEEP or HOLD file modified | MET: only the three files the P5 section names |
| No training, dataset generation or download | MET |

P5 stops at the review gate. P6 needs explicit owner approval.
