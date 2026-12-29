# P4 — TEST COVERAGE AND VALIDATION REPORT (FINALIZED)

Status: **P4 validated for the authorized scope.** 527 tests, 12 known `medmnist`
failures, 0 errors, 0 skipped. No tracked file is modified; `evaluation/metrics.py` is
back to its KEEP content. Gate G-C is not fully met: rows 5, 6 and one row-7 test wait
for P7 and P6.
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

# full suite (gate command); counts read from the JUnit XML
PYTHONPATH="$(pwd)/src" "$PY" -m pytest -q --tb=no -p no:cacheprovider \
  --junit-xml="$TMPD/full.xml"

# the P4 rows that are in the tree
PYTHONPATH="$(pwd)/src" "$PY" -m pytest -q --tb=short -p no:cacheprovider \
  tests/unit/test_dependency_closure.py tests/unit/test_precomputed_encrypted.py

# P2 and P3 regression modules
PYTHONPATH="$(pwd)/src" "$PY" -m pytest -q --tb=no -p no:cacheprovider \
  --junit-xml="$TMPD/reg.xml" tests/unit/test_crypto_facade.py \
  tests/unit/test_crypto_v1_compat.py tests/unit/test_crypto_v3_facade.py \
  tests/unit/test_chaos_v3_generator.py tests/unit/test_chaos_v3_key_schedule.py \
  tests/unit/test_chaos_v3_transform.py tests/unit/test_encryption.py \
  tests/unit/test_encryption_scheme_v2.py

# deferred rows: copied in, run, deleted
cp ../CryptoVIT/tests/unit/test_api_cryptovit.py tests/unit/_r5.py      # import line edited
cp ../CryptoVIT/tests/unit/test_cryptovit_keyed.py tests/unit/_r6.py
cp ../CryptoVIT/tests/unit/test_trainer_keyed.py tests/unit/_r7.py      # import line edited
rm -f tests/unit/_r5.py tests/unit/_r6.py tests/unit/_r7.py

# script smoke tests: one per script, help only
for s in train_review_baseline train_cryptovit train_controlled_improvement \
         generate_encrypted_cifar evaluate_ciphertext_diagnostic check_decrypt_then_classify; do
  PYTHONPATH="$(pwd)/src" "$PY" scripts/$s.py --help; echo "exit=$?"
done
```

The two-element parity check used a short Python script: one deterministic 3-class
model, one fixed 16-sample loader, `metrics.evaluate_model` against
`batch_compat.evaluate_model_batched`.

---

## 2. Full suite

| Point | Tests | Failures | Errors | Skipped | Time |
|---|---|---|---|---|---|
| Start of P4 | 469 | 12 | 0 | 0 | 39.0 s |
| After the first closure round | 527 | 12 | 0 | 0 | 40.0 s |
| **After this finalization** | **527** | **12** | **0** | **0** | 51.2 s |

The test count is unchanged from the first closure round: this round moved 43 existing
tests to a new module and added no test. The 11-second difference is machine load, not
new work.

**No new failure, no skipped test.** The 12 failures are the same names and the same
causes as Stage 0, P2 and P3.

### The 12 failures (VERIFIED, unchanged)

11 with `ModuleNotFoundError: No module named 'medmnist'`:

1. `test_api_medical::test_health_reports_the_medical_task`
2. `test_api_medical::test_predictions_use_skin_lesion_class_names`
3. `test_api_medical::test_trained_checkpoint_is_loaded_and_used`
4. `test_api_medical::test_several_configs_can_be_combined`
5. `test_encryption_scheme_block::test_api_encrypts_and_decrypts_with_the_block_scheme`
6. `test_medical_smoke::test_medical_variant_end_to_end[A]`
7. `test_medical_smoke::test_medical_variant_end_to_end[B]`
8. `test_medical_smoke::test_medical_variant_end_to_end[C]`
9. `test_medical_smoke::test_medical_variant_end_to_end[D]`
10. `test_medmix_dataset::test_class_names_are_prefixed_with_domain`
11. `test_medmnist_dataset::test_class_names_come_from_official_metadata`

1 cascade of the same cause:

12. `test_api_medical::test_compare_includes_only_loaded_variants` —
    `KeyError: 'plaintext'` (the variant never loads, so the result has no `plaintext`
    entry).

`medmnist` is still not installed and I did not install it. The suite does not pass.

---

## 3. P4 rows

| Module | Tests | Failed | Notes |
|---|---|---|---|
| `test_chaos_v3_generator.py` | 45 | 0 | P3, row 1 |
| `test_chaos_v3_key_schedule.py` | 62 | 0 | P3, row 2 |
| `test_chaos_v3_transform.py` | 30 | 0 | P3, row 3 |
| `test_precomputed_encrypted.py` | 15 | 0 | row 4 |
| `test_dependency_closure.py` | 43 | 0 | closure tests, batch path through `batch_compat` |
| `test_api_ciphertext.py` (temporary) | 15 | 15 (8 fail, 7 error) | row 5, P7 |
| `test_cryptovit_key_contract.py` (temporary) | 13 | 5 | row 6, P6 |
| `test_trainer_key_embedding.py` (temporary) | 7 | 1 | row 7, P6 trainer |

The in-tree focused run is 58 tests, 0 fail, exit 0.

Row 7's temporary copy had one import changed, to take `unpack_batch` and the batched
evaluator from `batch_compat`. The one failure stays
`test_trainer_passes_key_embeddings`, `ValueError: too many values to unpack (expected
2)`.

---

## 4. P2 and P3 regression

| Suite | Tests | Failed |
|---|---|---|
| `test_crypto_facade.py` (P2) | 37 | 0 |
| `test_crypto_v1_compat.py` (P2, `v1` golden hashes) | 6 | 0 |
| `test_crypto_v3_facade.py` (P3) | 18 | 0 |
| `test_chaos_v3_{generator,key_schedule,transform}.py` (P3) | 137 | 0 |
| `test_encryption.py` (`v1` units) | 31 | 0 |
| `test_encryption_scheme_v2.py` | 22 | 0 |
| **Total** | **251** | **0** |

P2 and P3 behaviour is unchanged. This round changed no cipher file.

---

## 5. Batch adapter: contract and parity

New module `src/cryptovit/evaluation/batch_compat.py`, 107 lines, SHA-256
`4aacf0fef22940b9…`.

| Test | Result |
|---|---|
| `unpack_batch` two elements gives `(images, labels, None)` | pass |
| `unpack_batch` three elements gives `(images, labels, keys)` | pass |
| `unpack_batch` rejects 1- and 4-element batches with `2- or 3-element batch` | pass |
| three-element batch forwards a `(4, 8)` key to `forward` | pass, 2 batches |
| two-element batch passes no key | pass |
| fixed `key_embedding=` fallback still reaches `forward` | pass |
| result dict keys and values against `metrics.evaluate_model`, two-element loader | identical; no differing value outside timing and throughput |
| accuracy / balanced accuracy / macro AUC | 0.1875 / 0.17777777777777778 / 0.28484848484848485 on both paths |
| confusion matrix | identical |

---

## 6. `evaluation/metrics.py` KEEP verification

| Check | Result |
|---|---|
| `git diff -- src/cryptovit/evaluation/metrics.py` | empty |
| file SHA-256 | `69741cdc8699aec63d2026d45b5630c37cec2bc32a71f5e4842814e6c5331a18` |
| `HEAD:src/cryptovit/evaluation/metrics.py` SHA-256 | `69741cdc8699aec63d2026d45b5630c37cec2bc32a71f5e4842814e6c5331a18` |
| tracked files modified in the whole worktree | 0 |
| `cryptovit/evaluation/__init__.py` | unchanged |

---

## 7. Script smoke tests

| Script | `--help` exit | Training started | Dataset touched |
|---|---|---|---|
| `train_review_baseline.py` (supporting dependency) | 0 | no | no |
| `train_cryptovit.py` | 0 | no | no |
| `train_controlled_improvement.py` | 0 | no | no |
| `generate_encrypted_cifar.py` | 0 | no | no |
| `evaluate_ciphertext_diagnostic.py` | 0 | no | no |
| `check_decrypt_then_classify.py` | 0 | no | no |

Only the argument parser ran. No script reached its training or data path: no
checkpoint was created, no download started and no encrypted dataset was written.

---

## 8. File hashes of this stage

| File | Lines | SHA-256 (first 16) |
|---|---|---|
| `src/cryptovit/evaluation/metrics.py` (restored HEAD) | 198 | `69741cdc8699aec6` |
| `src/cryptovit/evaluation/batch_compat.py` (new) | 107 | `4aacf0fef22940b9` |
| `tests/unit/test_dependency_closure.py` (updated) | 242 | `c1fc1af90a94fe95` |
| `tests/unit/test_precomputed_encrypted.py` | 186 | `7a1e3bdbe3dc5579` |
| `scripts/train_review_baseline.py` (new) | 414 | `2618cc83752d13f8` |
| `scripts/train_cryptovit.py` (new) | 431 | `1c9359da43a8a163` |
| `scripts/train_controlled_improvement.py` (new) | 180 | `76179d00af126ed0` |

---

## 9. Safety checks

| Check | Before | After | Verdict |
|---|---|---|---|
| Original HEAD | `b5f63921ca421e7fb5856db1d97857d3b933e305` | same | unchanged |
| Original `git status` | 23 modified, 35 untracked | same | unchanged |
| Original `git diff` SHA-256 | `58388788930e372c…` | same | unchanged |
| Original `git diff --cached` | empty (`e3b0c442…`) | empty | unchanged |
| Snapshot | 35 manifest rows, 0 mismatches, 37 files, 546,971 bytes | same | unchanged |
| Unified | 1 modified (metrics), 32 untracked | **0 modified**, 36 untracked | KEEP restored; new untracked files only |
| Staged files | 0 | 0 | unchanged |
| Cipher files (`encryption/*`, `crypto/chaos_v3/*`, `crypto/facade.py`) | untouched | untouched | unchanged |
| `data/`, `experiments/` | not present in this worktree | not present | untouched |

The 4 extra untracked entries against the previous round are
`src/cryptovit/evaluation/batch_compat.py` and the three new scripts.

---

## 10. Verdict

| Gate | Condition | Result |
|---|---|---|
| G-C | all ported tests pass, none skipped | **NOT MET.** Rows 1-4 pass; row 7 is 6 of 7; rows 5 and 6 wait for P7 and P6 |
| No regression | same 12 failures as Stage 0 | MET: 527 tests, same 12 names, 0 errors, 0 skipped |
| No weakened test | — | MET: no assertion, threshold or golden value edited |
| KEEP preserved | no KEEP file changed | MET: `metrics.py` equals HEAD byte for byte |
| Batch adapter | two- and three-element contracts | MET: 43 closure tests pass, parity with the KEEP evaluator |
| No training | — | MET: six scripts reached `--help` only |

Remaining blockers, with owners: P7 for the ciphertext API (row 5); P6 for the model
key contract (row 6) and the trainer loop (row 7); owner decision for
`dashboard/sample_data.py` (HOLD); `medmnist` (decision D3); S2 audit PENDING.

P4 stops at the review gate. P5 needs explicit owner approval.
