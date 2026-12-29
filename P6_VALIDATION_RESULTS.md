# P6 — VALIDATION RESULTS

Date: 2026-12-13. Worktree `CryptoVIT-unified`, HEAD `eea10c4`.
Python: `CryptoVIT/.venv/Scripts/python.exe` 3.11.9, numpy 2.4.6,
torch 2.5.1+cu121, CUDA available (1 device, RTX 2050).

Every command below was run from `CryptoVIT-unified`. `PY` is the interpreter
above and `PYTHONPATH` is always `$(pwd)/src`, because the editable install in the
venv points at the main tree.

---

## 1. Preflight

```
git rev-parse --abbrev-ref HEAD      -> feature/cryptovit-unified
git rev-parse HEAD                   -> eea10c49d92e600fd63f37377cb1068f6dd9da11
git status --porcelain               -> 3 M, 44 ??, 0 staged
git diff --stat                      -> 3 files, +62 lines
```

P5 deliverables present: `P5_IMPLEMENTATION_REPORT.md`,
`P5_CONFIGURATION_INVENTORY.md`, `P5_PROVENANCE_REPORT.md`,
`P5_VALIDATION_RESULTS.md`, `datasets/specs.py`, `test_input_specs.py`,
`configs/cifar10_96.yaml`, `configs/cifar10_224.yaml`.

Original worktree, before any P6 edit:

```
HEAD b5f6392, 23 modified, 35 untracked
git diff | sha256sum  -> 58388788930e372c…  (matches P5)
git diff --cached     -> empty
```

---

## 2. Focused P6 tests

```
PYTHONPATH=src "$PY" -m pytest -q --tb=short -p no:cacheprovider \
  tests/unit/test_model_contract.py tests/unit/test_cryptovit_key_contract.py \
  tests/unit/test_trainer_key_embedding.py tests/unit/test_checkpoint_provenance.py \
  tests/unit/test_comparability_guard.py
```

Result: **56 passed, 0 failed** (14 + 13 + 7 + 15 + 7).

```
PYTHONPATH=src "$PY" -m pytest -q --tb=short -p no:cacheprovider \
  tests/unit/test_trainer_provenance.py tests/unit/test_models.py \
  tests/unit/test_vit.py tests/unit/test_trainer.py tests/unit/test_trainer_resume.py \
  tests/unit/test_key_embedding_training.py tests/unit/test_input_specs.py
```

Result: **100 passed, 0 failed** (includes 50 P5 input-spec tests and 3 trainer
provenance tests).

The two checkpoint tests that read the original tree ran, not skipped: the
artefact and its sidecar exist on this machine.

---

## 3. Full test suite

```
PYTHONPATH=src "$PY" -m pytest -q --tb=no -p no:cacheprovider \
  --junit-xml=<junit>
```

Counts read from the JUnit XML:

| Metric | Value |
|---|---|
| Tests | **636** |
| Failures | **12** |
| Errors | 0 |
| Skipped | 0 |
| Time | 51.880 s |

P5 baseline was 577 tests with the same 12 failures, so P6 adds 59 tests and no
failure. The 12 failures are the known `medmnist` environment failures (decision
D3):

| Module | Failing tests | Reason |
|---|---|---|
| `test_api_medical.py` | 5 | `medmnist` absent |
| `test_medical_smoke.py` | 4 | `medmnist` absent |
| `test_medmix_dataset.py` | 1 | `medmnist` absent |
| `test_medmnist_dataset.py` | 1 | `medmnist` absent |
| `test_encryption_scheme_block.py` | 1 (API path) | `medmnist` absent |

These are not P6-owned and were not touched.

### Per-group counts from the same JUnit XML

| Group | Tests | Failures |
|---|---|---|
| P6 new and ported modules | 59 | 0 |
| Models, ViT, trainer, resume, key-embedding training | 47 | 0 |
| P2/P3 core (facade, v1 compat, cv3, closure, precomputed) | 256 | 0 |
| Core encryption (v1, v2, block) | 71 | 0 |
| P5 input specs | 50 | 0 |

No encryption interface regressed.

---

## 4. Provenance sidecars

```
PYTHONPATH=src python -m cryptovit.evaluation.provenance \
  --experiments-root ../CryptoVIT/experiments --output-root provenance
```

Output: `wrote 13 sidecars under provenance` (27,084 bytes, one per `.pt`).

```
... --verify
```

Output: `verified 13 sidecars, 0 failed` (exit 0). Verification means: the sidecar
hash equals the file hash, and the record rebuilds a model that loads the state
dict with `strict=True`.

### `.pt` hashes before and after

```
cd ../CryptoVIT
sha256sum $(find experiments -name '*.pt' | sort) > before.sha256   # before P6
... P6 wrote sidecars elsewhere ...
sha256sum -c before.sha256        -> 13 of 13 OK
sha256sum ... > after.sha256; diff before.sha256 after.sha256  -> no difference
```

| Checkpoint | SHA-256 (first 16) |
|---|---|
| `cryptovit_cifar10_fixedkey_20261114/…acc0.3062.pt` | `0f7e8b7ff8e5ab07` |
| `cryptovit_multikey_smoke_20261114/…acc0.1200.pt` | `cbf5c64171df14af` |
| `cryptovit_smoke_20261114/…acc0.1200.pt` | `e6d5a370d1031a72` |
| `review_baseline_20261022_211230/…acc0.2880.pt` | `d7c1d81666016fb0` |
| `review_baseline_20261022_211230/…acc0.3060.pt` | `5ff28c9a914475dd` |
| `review_baseline_20261022_211230/…acc0.3110.pt` | `e722babfa4e901d3` |
| `review_baseline_20261022_211230/periodic_epoch0001.pt` | `6c6db642fa0a5ed7` |
| `review_baseline_20261022_211230/periodic_epoch0002.pt` | `e3a97c60a77c6e6e` |
| `review_baseline_20261022_211230/periodic_epoch0003.pt` | `ca9165cfc839924f` |
| `review_baseline_20261022_211230/periodic_epoch0004.pt` | `1c4f228d959df81e` |
| `review_baseline_20261022_211230/periodic_epoch0005.pt` | `f9e55b7c70c36b30` |
| `standard_vit_cifar10_full_20261024/…acc0.6274.pt` | `88ca52040be12388` |
| `standard_vit_cifar10_improvement_20261024/…acc0.6990.pt` | `5aa44dd64eda36a9` |

All 13 are unchanged.

---

## 5. Live model checks (real artifacts)

```
PYTHONPATH=src "$PY" <live-check script>
```

Actual output:

```
fixedkey family: cryptovit_legacy
fixedkey params: 3042634 tokens: 37
fixedkey spec: cifar10_96 scheme: v1
fixedkey missing/unexpected: {'missing_keys': [], 'unexpected_keys': []}
fixedkey logits: (2, 10) finite: True
key swap max abs logit delta: 0.04107436537742615
fixedkey cuda logits: (2, 10) finite: True
vit family: vit_standard params: 525994 tokens: 37 scheme: None
vit logits: (1, 10) finite: True
derma224 build-only: 2856583 197
key_mlp params: 978656 of 3042634
sidecars: 13
```

Interpretation:

- the fixed-key checkpoint loads with no missing or unexpected key, at 96 px,
  37 tokens, family `cryptovit_legacy`, spec `cifar10_96`, cipher `v1`;
- it runs on CPU and on CUDA with a 256-wide key and returns finite `(2, 10)`;
- the Standard ViT checkpoint loads with no missing key and runs on CPU;
- the 224 px DermaMNIST model is rebuilt from the recorded architecture and
  reports 2,856,583 parameters and 197 tokens. **No 224 px checkpoint exists**, so
  nothing was loaded for it;
- the key MLP is 978,656 parameters, 32.2% of the fixed-key model.

The key-swap delta is one random input, not a result. P6 makes no claim about
key-conditioning quality.

---

## 6. Regression and preservation checks

| Check | Before P6 | After P6 | Verdict |
|---|---|---|---|
| Original HEAD | `b5f6392` | same | unchanged |
| Original branch | `feature/cryptovit-review-demo` | same | unchanged |
| Original status | 23 modified, 35 untracked | same | unchanged |
| Original `git diff` SHA-256 | `58388788930e372c…` | same | unchanged |
| Original `git diff --cached` | empty | empty | unchanged |
| Snapshot rows | 35/35 hashes match | same | unchanged |
| Snapshot files / bytes | 37 / 546,971 | same | unchanged |
| S2 pilot manifest | `b01f10e115171254…` | same (read only) | unchanged |
| Unified branch | `feature/cryptovit-unified` | same | unchanged |
| Unified HEAD | `eea10c4` | same | unchanged |
| Staged files | 0 | 0 | unchanged |
| `.pt` files | 13 hashes recorded | 13/13 OK | unchanged |
| Cipher, metric and KEEP model files | - | untouched | unchanged |
| `data/`, `experiments/` in the unified tree | absent | absent | unchanged |

The snapshot check hashes every `backup_path` in
`PHASE3_PRESERVATION_MANIFEST.csv`: 35 rows, 35 matches, 0 mismatches, 0 missing,
37 files in total (two extra manifest and README files), 546,971 bytes.

---

## 7. Gate G-E

| Condition | Result |
|---|---|
| Both checkpoints load with provenance | **PARTLY MET**: the two existing CIFAR-10 checkpoints load strictly with a sidecar; the 224 px DermaMNIST checkpoint does not exist in either clone |
| `.pt` hashes unchanged | **MET**: 13/13, before and after |

The gate is not declared fully met. The missing artifact is an owner decision, not
an implementation failure.

---

## 8. Commands that were not run, and why

- No training, optimizer step or epoch: prohibited by P6.
- No dataset generation, download or `medmnist` install: prohibited; decision D3.
- No P7 API work, no P8 CI work, no P9 documentation, no dashboard change.
- No commit, push, merge, rebase, reset, clean or branch switch.

---

## 9. Verdict

| Criterion | Result |
|---|---|
| Standard ViT forward pass | MET (CPU and CUDA when available) |
| CryptoViT forward pass | MET (CPU and CUDA when available) |
| Correct-key, wrong-key, unseen-key inputs | MET as an interface property; no quality claim |
| Batch size greater than one | MET (2, 4 and 8) |
| Supported geometries | MET: 32 px test geometry, 96 px trained, 224 px rebuilt |
| Finite logits, correct class width | MET: 10 and 7 classes |
| Parameter counts and config consistency | MET: 525,994; 3,042,634; 2,856,583 |
| No encryption regression | MET: 327 crypto tests, 0 failures |
| P6-owned test failures | 5/13 and 1/7 before, 0 after |
| Full suite | 636 tests, 12 known failures, 0 errors, 0 skipped |
| Original worktree, snapshot, `.pt` files | unchanged |

P6 stops at the review gate. P7 and training need explicit owner approval.
