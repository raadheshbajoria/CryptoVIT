# P6-B — RECOVERY VALIDATION RESULTS

Date: 2026-12-29. Worktree `CryptoVIT-unified`, branch
`feature/cryptovit-unified`, HEAD `eea10c4`. No commit, no training, no dataset
generation, no checkpoint write.

All commands ran from `CryptoVIT-unified` with the existing
`CryptoVIT/.venv` Python 3.11.9 and `PYTHONPATH=src`.

---

## 1. Independent audit harness

```
CryptoVIT-p6b-recovery> python audit_p6b.py
{"checks": 122, "failed": []}
```

- 122 checks, 0 failed.
- Sections: A roots 23, B determinism 13, C domain separation 8, D rejection 41,
  E model contract 14, F manifest binding 10, G image/key correspondence 7,
  H exposure/fallback 6.
- Full detail: `CryptoVIT-p6b-recovery/audit_p6b_output.json`.
- The harness re-implements the derivation independently and checks the real
  `smoke_v1` artifact, the real ciphers and the real dataset class.

---

## 2. Focused P6-B and key-contract tests

```
python -m pytest -q tests/unit/test_key_conditioning.py \
  tests/unit/test_cryptovit_key_contract.py \
  tests/unit/test_inference_key_contract.py \
  tests/unit/test_precomputed_encrypted.py \
  tests/unit/test_trainer_key_embedding.py \
  tests/unit/test_model_contract.py
```

Result: **93 passed, 0 failed** (2 sklearn warnings, unrelated).

---

## 3. Regression set: ciphers, models, trainer, provenance

Files: `test_crypto_facade.py`, `test_crypto_v1_compat.py`,
`test_crypto_v3_facade.py`, `test_chaos_v3_generator.py`,
`test_chaos_v3_key_schedule.py`, `test_chaos_v3_transform.py`,
`test_encryption.py`, `test_key_conditioning.py`,
`test_cryptovit_key_contract.py`, `test_inference_key_contract.py`,
`test_precomputed_encrypted.py`, `test_trainer_key_embedding.py`,
`test_model_contract.py`, `test_checkpoint_provenance.py`.

Result: **337 passed, 0 failed** in 47.10 s (exit code 0).
Raw output: `CryptoVIT-p6b-recovery/focused_unified.txt`.

This covers the P2/P3 cipher modules and facade, the model key contract, the
trainer key device path and the checkpoint provenance records.

---

## 4. Full suite

```
python -m pytest -q -p no:cacheprovider
```

Result: **680 tests, 668 passed, 12 failed, 0 errors, 0 skipped** (exit code 1).
Raw output: `CryptoVIT-p6b-recovery/full_suite_unified.txt`.

The 12 failures are the known environment failures, unchanged in cause from the
pre-P6-B baseline:

| Count | Cause |
|---|---|
| 11 | `ModuleNotFoundError: No module named 'medmnist'` |
| 1 | `test_api_medical.py::test_compare_includes_only_loaded_variants`: `KeyError: 'plaintext'`, a cascade of the missing medical data in the `/compare` route |

No new failure and no skipped test. No failure comes from a key-conditioning
file.

`medmnist` was not installed, because the mission forbids dependency and dataset
changes in this stage.

---

## 5. Preservation check

```
CryptoVIT-p6b-recovery> sha256sum -c HASHES.sha256
```

- 29 rows; 29 copies matched their sources (10 original-worktree files, 19
  unified-worktree files).

Both worktrees were re-inspected after all runs:

| Worktree | HEAD | Staged | Tracked modified | Untracked |
|---|---|---|---|---|
| `CryptoVIT` | `b5f6392` | 0 | 24 | 41 |
| `CryptoVIT-unified` | `eea10c4` | 0 | 10 | 64 before this stage (the stage added 3 reports) |

The 10 unified modifications and the 24 original-worktree modifications are the
pre-existing P2-P6 work. This stage changed no source file.

---

## 6. What this validation does not show

- No optimizer step, epoch or training run. Key flow through the trainer is
  covered by the existing trainer tests only.
- No CUDA run; no CUDA device is available here.
- No accuracy or security claim. A correct key giving better accuracy is not
  shown and is not claimed.
- No independent QA agent. The verification is an independently written harness
  plus the existing suite, not a separate reviewer.
- The 224 px DermaMNIST checkpoint does not exist, so 224 px conditioning is not
  validated on a real artifact.
