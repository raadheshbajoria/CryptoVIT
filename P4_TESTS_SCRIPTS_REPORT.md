# P4 — TESTS AND SCRIPTS INTEGRATION: IMPLEMENTATION REPORT (FINALIZED)

Status: **4 of 7 test rows met; row 7 is 6 of 7 tests; 5 of 6 scripts met, the sixth is
on HOLD.** Gate G-C is not fully met, because rows 5, 6 and one row-7 test need code
that P7 and P6 own.
Worktree: `CryptoVIT-unified`, branch `feature/cryptovit-unified`, HEAD `eea10c4`.
Date: 2026-12-13. No commit, no merge, no branch switch, no push.

Numbers: `P4_VALIDATION_RESULTS.md`. Port details: `P4_DEPENDENCY_CLOSURE_REPORT.md`.

---

## 1. P4 scope

`UNIFIED_INTEGRATION_PLAN.md` section 2, "P4 - Port the demo-only tests and scripts":
7 test rows and 6 scripts. Acceptance: every ported test passes under the unified tree,
no assertion is relaxed, and a test that used the demo API targets the unified route.

---

## 2. Test rows

| # | Roadmap target | Status | Tests | Result |
|---|---|---|---|---|
| 1 | `test_cv3_generator.py` | **MET** (P3 name `test_chaos_v3_generator.py`) | 45 | 0 fail |
| 2 | `test_cv3_key_schedule.py` | **MET** (P3 name `test_chaos_v3_key_schedule.py`) | 62 | 0 fail |
| 3 | `test_cv3_transform.py` | **MET** (P3 name `test_chaos_v3_transform.py`) | 30 | 0 fail |
| 4 | `test_precomputed_encrypted.py` | **MET** | 15 | 0 fail |
| 5 | `test_api_ciphertext.py` | DEFERRED to P7 | 15 | 8 fail + 7 error |
| 6 | `test_cryptovit_key_contract.py` | DEFERRED to P6 | 13 | 5 fail |
| 7 | `test_trainer_key_embedding.py` | PARTLY MET, 1 test DEFERRED | 7 | 1 fail |
| — | `test_dependency_closure.py` | new, supports rows 4 and 7 | 43 | 0 fail |

Rows 1 to 3 differ from the demo files only in import lines. The roadmap name is
`test_cv3_*`; P3 used `test_chaos_v3_*`. Content is the demo content, so the P3 names
stay (deviation D1). Renaming is cosmetic and can happen in P9.

### Row 4 — MET

`tests/unit/test_precomputed_encrypted.py`, 15 tests. One import line changed, to take
`EncryptionStreams` and `key_fingerprint` from `crypto.streams`. All assertions and
constants are the demo ones.

### Row 5 — DEFERRED to P7

`tests/unit/test_api_ciphertext.py`: 15 tests, 8 fail and 7 error. Every failure is an
`AttributeError` on a demo `api.main` name that the unified app does not have:
`_cfg`, `_device`, `_baseline_model`, `_cryptovit_model`, `_cryptovit_ckpt_path`,
`_cryptovit_meta`, `_load_cryptovit_model`, `_find_cryptovit_checkpoint`. The demo
`/predict` ciphertext flow, its key-policy checks and its `/health` fields are not in
the unified app.

Owner: P7 (API merge). Blocker: `api/main.py` is the P7 ADAPT file.

### Row 6 — DEFERRED to P6

`tests/unit/test_cryptovit_keyed.py` -> `test_cryptovit_key_contract.py`: 13 tests,
8 pass, 5 fail.

| Failing test | Exception |
|---|---|
| `test_missing_key_is_an_explicit_error` | `DID NOT RAISE ValueError` |
| `test_wrong_key_width_is_rejected` | `RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x8 and 16x256)` |
| `test_batch_mismatch_is_rejected` | `RuntimeError: shape '[2, 17, 32]' is invalid for input of size 1632` |
| `test_non_finite_key_embedding_is_rejected` | `DID NOT RAISE ValueError` |
| `test_standard_patch_embedding_ablation_still_requires_key` | `TypeError: CryptoViT.__init__() got an unexpected keyword argument 'patch_embedding_cls'` |

Owner: P6 (model key contract). The assertions are right; the code is not there yet.

### Row 7 — 6 of 7 tests pass

`tests/unit/test_trainer_key_embedding.py` (demo name `test_trainer_keyed.py`). The
module is not in the tree, because one test still fails. Measured by a temporary copy
with one import change (`batch_compat`), then deleted:

- pass: `test_unpack_batch_contract`, `test_unpack_batch_rejects_other_lengths`,
  `test_trainer_keeps_plaintext_contract`,
  `test_trainer_does_not_silently_drop_keys_for_strict_models`,
  `test_evaluator_passes_key_embeddings`, `test_evaluator_plain_batches_have_no_key`;
- fail: `test_trainer_passes_key_embeddings`, `ValueError: too many values to unpack
  (expected 2)`. `Trainer._train_epoch` and `Trainer._validate` iterate
  `for images, labels in loader`.

Owner: P6 (`training/trainer.py` is the P6 ADAPT file). Blocker: three-element batch
support in the two trainer loops. This mission forbids broad training changes, and a
mock would only hide the gap.

The two evaluator tests pass through `evaluation/batch_compat.py`, not through a
changed `metrics.py`. Their assertions are unchanged.

---

## 3. Scripts

| # | Script | Status | Evidence |
|---|---|---|---|
| 8 | `generate_encrypted_cifar.py` | **MET** | `--help` exit 0, imports clean |
| 9 | `train_cryptovit.py` | **MET** | `--help` exit 0, imports clean |
| 10 | `evaluate_ciphertext_diagnostic.py` | **MET** | `--help` exit 0 |
| 11 | `check_decrypt_then_classify.py` | **MET** | `--help` exit 0 |
| 12 | `train_controlled_improvement.py` | **MET** | `--help` exit 0, imports clean |
| 13 | `dashboard/sample_data.py` | DEFERRED, HOLD | `dashboard/*` is HOLD |

Import changes, all that were made:

```python
# generate_encrypted_cifar.py, check_decrypt_then_classify.py, train_cryptovit.py
from cryptovit.crypto.streams import EncryptionStreams, key_fingerprint
```

`scripts/train_review_baseline.py` is now present as a **P4 supporting dependency**,
authorized by the owner because scripts 9 and 12 import `plot_training_history`,
`plot_confusion_matrix` and `create_subset_dataloaders` from it. It is byte-identical
to the demo file (414 lines, `2618cc83…`). This authorization is narrow: it does not
widen P4 and it does not authorize training.

No script ran beyond `--help`. `generate_encrypted_cifar.py` writes an encrypted
dataset when run for real; the S2 rules forbid that here. The two training scripts were
not executed at all, so no training step, dataset read or checkpoint write happened.

---

## 4. Deviations from the plan, with reasons

| ID | Deviation | Reason |
|---|---|---|
| D1 | Rows 1-3 use P3 names `test_chaos_v3_*` instead of `test_cv3_*` | P3 delivered them first; content unchanged |
| D2 | `EncryptionStreams`, `key_fingerprint` live in `crypto/streams.py` | `encryption/encrypt.py` is KEEP and holds `v2`, block and scheme code |
| D3 | Batch support lives in `evaluation/batch_compat.py`; `metrics.py` stays KEEP | Strict KEEP reading, as directed. The adapter calls the unchanged evaluator |
| D4 | Row 7 module is not ported while its trainer test fails | The mission forbids forcing deferred tests |
| D5 | `dashboard/sample_data.py` is not ported | `dashboard/*` is HOLD |
| D6 | `train_review_baseline.py` is ported as a P4 supporting dependency | Two approved P4 scripts import it; owner authorized it |

D3 and D6 supersede the previous report's "KEEP exception" (old D3) and "scripts 9 and
12 unowned" (old D6).

---

## 5. Acceptance assessment

| Criterion | Result |
|---|---|
| Original Phase 3 tests and assertions preserved | MET for rows 1-4: 152 tests, no assertion edited |
| Imports target the unified package | MET; imports only, 5 lines across 4 test and script files |
| `v1`, `v2` and block tests intact | MET; same tests, same results (251 regression tests pass) |
| `cv_chaos_v3` tests use the facade where appropriate | MET (P3 `test_crypto_v3_facade.py`, 18 tests) |
| Scripts use unified interfaces | MET for scripts 8 to 12 |
| No threshold, golden vector or reference value weakened | MET; no assertion or constant edited |
| No duplicate tests added | MET; the 43 closure tests cover new code only |
| KEEP and HOLD files preserved | MET; no tracked file modified, `metrics.py` equals HEAD |
| **Every ported test passes (gate G-C)** | **NOT MET**: row 4 passes; rows 5, 6 and one row-7 test wait for their owners |
| Reproducible and documented | MET; commands and counts in `P4_VALIDATION_RESULTS.md` |

Gate G-C cannot pass until P6 supplies the model and trainer contract and P7 supplies
the API. That is the roadmap's own order, not a test defect.

## 6. Remaining dependencies

| Item | Owner | Blocker |
|---|---|---|
| Row 5, `test_api_ciphertext.py` | P7 | demo API surface in `api/main.py` |
| Row 6, `test_cryptovit_key_contract.py` | P6 | `CryptoViT` key contract, `patch_embedding_cls` |
| Row 7, `test_trainer_passes_key_embeddings` | P6 | trainer loop unpacks exactly two elements |
| Script 13, `dashboard/sample_data.py` | owner decision | `dashboard/*` is HOLD |
| 12 suite failures | decision D3 | `medmnist` not installed |
| S2 independent audit | owner | PENDING |

P4 stops at the review gate. P5 starts only with explicit owner approval.
