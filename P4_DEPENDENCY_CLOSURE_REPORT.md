# P4 — MINIMAL DEPENDENCY CLOSURE REPORT (FINALIZED)

Status: **closure complete, KEEP preserved, supporting dependency authorized.**
Worktree: `CryptoVIT-unified`, branch `feature/cryptovit-unified`, HEAD `eea10c4`.
Date: 2026-12-13. No commit, no merge, no branch switch, no push.

This version supersedes the 2026-12-13 report that recorded a KEEP exception and two
open owner decisions. Both decisions are now applied.

Evidence labels: VERIFIED (I ran it), IMPLEMENTED (I wrote it), DEFERRED (owner named),
PENDING (not measured).

---

## 1. State at the start of this finalization (VERIFIED)

| Item | Value |
|---|---|
| Unified HEAD | `eea10c49d92e600fd63f37377cb1068f6dd9da11` |
| Unified branch | `feature/cryptovit-unified` |
| Tracked files modified | 1 (`src/cryptovit/evaluation/metrics.py`, +24 / -4) |
| Staged files | 0 |
| Untracked entries | 32 |
| Original HEAD | `b5f63921ca421e7fb5856db1d97857d3b933e305`, 23 modified, 35 untracked |
| Original `git diff` SHA-256 | `58388788930e372cd0efc86ae6c31854db67e0244a81a9987b9c5150f2cb5a5b` |
| Snapshot | 35/35 hashes match, 37 files, 546,971 bytes |

I measured each value; they match the previous report. The earlier counts were not
reused.

---

## 2. Decision 1 — the KEEP file is restored

`src/cryptovit/evaluation/metrics.py` is a KEEP file. Its P4 change is reverted.

- Restore method: `git checkout HEAD -- src/cryptovit/evaluation/metrics.py`. Only this
  one file was restored. No reset, no branch change, no other file touched.
- Result: `git diff` for the file is empty, and the file SHA-256 is
  `69741cdc8699aec63d2026d45b5630c37cec2bc32a71f5e4842814e6c5331a18`, which equals
  the SHA-256 of `HEAD:src/cryptovit/evaluation/metrics.py`. The file is byte-for-byte
  the original evaluator.
- No tracked file in the worktree is modified now.

### Where the batch support went

New file `src/cryptovit/evaluation/batch_compat.py`, 107 lines, SHA-256
`4aacf0fef22940b92f362923594465d83665ccfa83671acb4f2f721883d4902c` (IMPLEMENTED).

| Name | Purpose |
|---|---|
| `unpack_batch(batch)` | Phase 3 contract: two elements gives `(images, labels, None)`, three elements gives `(images, labels, keys)`, any other length raises `ValueError("Expected a 2- or 3-element batch, ...")`. |
| `evaluate_model_batched(...)` | Same signature as `evaluate_model`. It routes each batch key (moved to the device) to the model, then calls the unchanged `cryptovit.evaluation.metrics.evaluate_model` for all metric calculation. |

Design limits, as instructed:

- No evaluator is duplicated. The module holds a 10-line batch unpacker and a small
  `nn.Module` router that forwards the pending key, or the caller's fixed key, to the
  original model. All metrics come from the KEEP evaluator.
- `cryptovit/evaluation/__init__.py` is unchanged. The module is imported by its path,
  as the P4 tests do.
- Two-element batches and the fixed `key_embedding=` fallback behave as before.

Parity check (VERIFIED): one deterministic 3-class model, one fixed two-element loader
of 16 samples, run once through `metrics.evaluate_model` and once through
`batch_compat.evaluate_model_batched`:

| Check | Result |
|---|---|
| result keys identical | yes |
| differing values, timing and throughput excluded | none |
| accuracy | 0.1875 / 0.1875 |
| balanced accuracy | 0.17777777777777778 / same |
| macro AUC | 0.28484848484848485 / same |
| confusion matrix | identical |

### Effect on the P4 tests

`tests/unit/test_dependency_closure.py` (242 lines, SHA-256
`c1fc1af90a94fe95fe458fc430773a648217d79e92afd15770c5598f1f93757d`) now imports
`unpack_batch` and `evaluate_model_batched` from `batch_compat`, and calls the batched
evaluator. Every assertion and constant is unchanged: 58 tests in this module and
`test_precomputed_encrypted.py` pass, 0 fail.

P4 test row 7 keeps its position. Its two evaluator tests pass through the adapter; its
trainer test still fails, so the module stays out of the tree until P6 changes the
trainer loop. I did not force it in with temporary code.

---

## 3. Decision 2 — `train_review_baseline.py` is a P4 supporting dependency

Owner authorization: this file is a narrowly scoped P4 supporting dependency, because
P4 scripts 9 and 12 import it. It is **not** authorization to widen P4 or any later
stage.

- Source: `CryptoVIT/scripts/train_review_baseline.py`, 414 lines, SHA-256
  `2618cc83752d13f87c6e2c3db5b5607fae6e294d01638c64458a9854f33ff3b4`.
- Port: `CryptoVIT-unified/scripts/train_review_baseline.py`, same 414 lines and the
  same SHA-256. The copy is byte-identical; no import line needed a change.
- Unchanged: model choice (`vit_tiny`, embed 96, depth 4, heads 3, patch 16, 96 px),
  split construction (45,000 / 5,000 stratified, seed 42), optimizer and schedule,
  checkpoint policy, plotting helpers, metrics and metadata fields.
- Not executed: no training, no checkpoint, no dataset download. Only `--help` ran.
- Why it loads cleanly: every dependency it imports already exists in the unified tree
  (`build_train_transform`, `build_eval_transform`, `get_class_names`,
  `_load_raw_dataset`, `evaluate_model`, `build_model`, `Trainer`, `get_device`,
  `load_config`, `setup_logging`, `set_seed`).

---

## 4. Scripts 9 and 12 completed

| # | Script | Port | Change | SHA-256 (first 16) | `--help` |
|---|---|---|---|---|---|
| 9 | `train_cryptovit.py` | 431 lines | one import line: `key_fingerprint` now from `cryptovit.crypto.streams` | `1c9359da43a8a163` | exit 0 |
| 12 | `train_controlled_improvement.py` | 180 lines | byte-identical, none | `76179d00af126ed0` | exit 0 |

Training methodology, parameters, splits, thresholds and metadata are unchanged. No
script ran beyond `--help`: no dataset read, no checkpoint write, no training step.

---

## 5. Item A and item B (delivered in the previous round, verified again)

| File | Status | Lines | SHA-256 (first 16) |
|---|---|---|---|
| `src/cryptovit/datasets/precomputed_encrypted.py` | ported byte-identical | 238 | `16a5fa0358a8efb6` |
| `src/cryptovit/crypto/streams.py` | compatibility module | 125 | `7698851a46da9b68` |
| `tests/unit/test_precomputed_encrypted.py` | P4 row 4 | 186 | `7a1e3bdbe3dc5579` |

`EncryptionStreams` and `key_fingerprint` stay in `crypto/streams.py`, so
`encryption/encrypt.py` and `encryption/__init__.py` keep their KEEP state. Byte
equivalence with `encrypt` was measured in the previous round at 9 of 9 cases. I did
not repeat that cross-tree run, because no cipher file and no compatibility file changed in
this round; the full suite result is identical.

---

## 6. Row status after the finalization

| Row | Item | Status | Owner if not met |
|---|---|---|---|
| 1-3 | `test_cv3_{generator,key_schedule,transform}` | MET in P3 as `test_chaos_v3_*`, 137 tests | — |
| 4 | `test_precomputed_encrypted.py` | MET, 15 tests | — |
| 5 | `test_api_ciphertext.py` | DEFERRED, 15 tests, 8 fail + 7 error, all `AttributeError` on demo API names | P7 (`api/main.py`) |
| 6 | `test_cryptovit_key_contract.py` | DEFERRED, 13 tests, 5 fail (key contract, `patch_embedding_cls`) | P6 (`models/cryptovit.py`) |
| 7 | `test_trainer_key_embedding.py` | PARTLY MET, 6 of 7 pass through `batch_compat`; trainer test fails with `ValueError: too many values to unpack (expected 2)` | P6 (`training/trainer.py` batch loop) |
| 8 | `generate_encrypted_cifar.py` | MET, `--help` exit 0 | — |
| 9 | `train_cryptovit.py` | MET, `--help` exit 0 | — |
| 10 | `evaluate_ciphertext_diagnostic.py` | MET, `--help` exit 0 | — |
| 11 | `check_decrypt_then_classify.py` | MET, `--help` exit 0 | — |
| 12 | `train_controlled_improvement.py` | MET, `--help` exit 0 | — |
| 13 | `dashboard/sample_data.py` | DEFERRED, `dashboard/*` is HOLD | owner decision (dashboard redesign) |

Rows 5, 6 and the trainer test of row 7 need code that P6 and P7 own. They are not
test defects and they are not mocked.

---

## 7. Boundaries kept

- No cipher algorithm, constant, key schedule or ciphertext format changed.
- No S2 file read or written; no encrypted dataset generated; no training started.
- No `medmnist` install, no dependency or environment change.
- No KEEP or HOLD file modified. `metrics.py` is back to HEAD.
- Original worktree and snapshot unchanged (validation report, section 7).
- No commit, push, merge, rebase, reset, clean, branch switch or `git add .`.

## 8. Files of this stage

`src/cryptovit/evaluation/batch_compat.py` (new), restored
`src/cryptovit/evaluation/metrics.py`, updated `tests/unit/test_dependency_closure.py`,
new `scripts/train_review_baseline.py`, `scripts/train_cryptovit.py`,
`scripts/train_controlled_improvement.py`, and the three P4 documents plus the P4
record in `UNIFIED_INTEGRATION_PLAN.md`.
