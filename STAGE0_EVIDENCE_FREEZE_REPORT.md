# STAGE 0 — EVIDENCE FREEZE AND ARTIFACT PRESERVATION REPORT

**Stage:** 0 only. No port, merge, refactor, training, dataset generation, API or frontend change. Nothing committed or pushed.
**Date:** 2026-12-12.
**Unified worktree:** `C:\Users\User\OneDrive\Desktop\Capstone Project\CryptoVIT-unified`, branch `feature/cryptovit-unified`.
**Original worktree:** `C:\Users\User\OneDrive\Desktop\Capstone Project\CryptoVIT`, branch `feature/cryptovit-review-demo`.
**Machine:** Windows, Python 3.11.9, NumPy 2.4.6, PyTorch 2.5.1+cu121, CUDA 12.1, NVIDIA RTX 2050 (4 GiB).

Companion files, in the unified worktree:

- `STAGE0_ARTIFACT_INVENTORY.csv` — 162 rows: path, worktree, Git state, artifact type, stage, size in bytes, SHA-256, notes.
- `STAGE0_S0_S1_S2_EVIDENCE_MATRIX.md` — the 12-row evidence matrix and its qualifications.
- The four updated planning documents, each with a new section "Stage 0 — Evidence Freeze".

The inventory covers 2,037,967,571 bytes (about 1.90 GiB) of artifacts.

---

## 1. Method

1. Read Git state in both worktrees with read-only commands (`rev-parse`, `status`, `worktree list`, `ls-files`, `diff --name-only`).
2. Listed every untracked file with `git ls-files --others --exclude-standard`; this includes the Phase 3 work, because that work was never committed.
3. Enumerated Git-ignored artifacts separately (`data/encrypted`, `experiments/`), because `git status` hides them.
4. Computed size and SHA-256 for every file in the inventory.
5. Re-ran the two test suites, read-only, with JUnit XML output.
6. Re-ran a read-only check on the S2 pilot dataset: per-target file hashes, decryption round-trip, re-encryption, label equality and the key-assignment rule.
7. Read the Phase 3 design, decision and audit documents and the implementation modules.
8. Wrote the three new Stage 0 files and appended one section to each of the four planning documents.

No file in the original worktree was created, modified, moved, deleted or regenerated.

---

## 2. Git branch and worktree verification

| Item | Measured value |
|---|---|
| Original worktree path | `C:\Users\User\OneDrive\Desktop\Capstone Project\CryptoVIT` |
| Original worktree branch | `feature/cryptovit-review-demo` (unchanged) |
| Original HEAD | `b5f63921ca421e7fb5856db1d97857d3b933e305` — "fix: address CryptoViT review findings and strengthen tests" |
| Original staged files | 0 |
| Original modified tracked files | 23 |
| Original deleted tracked files | 0 |
| Original untracked files | 87 files, shown by `git status` as 34 entries (it collapses directories) |
| `git status --porcelain` lines | 57 = 23 modified + 34 untracked entries |
| Unified worktree path | `C:\Users\User\OneDrive\Desktop\Capstone Project\CryptoVIT-unified` |
| Unified branch | `feature/cryptovit-unified` |
| Unified HEAD | `eea10c49d92e600fd63f37377cb1068f6dd9da11` — "Add MedMix: one encrypted-image model for nine MedMNIST image types" |
| `origin/ananjan` | `eea10c49d92e600fd63f37377cb1068f6dd9da11` (equal to the unified HEAD) |
| `origin/feature/cryptovit-review-demo` | `b5f63921ca421e7fb5856db1d97857d3b933e305` (equal to the original HEAD) |
| Merge base | `8000df8755926557159a7a520197b6e8d4d44959` |
| Unified worktree changes | 7 untracked documentation files, 0 modified, 0 staged |
| Unified commits since `eea10c4` | 0 |

Checks against the brief:

- The unified branch is based on the verified `ananjan` commit `eea10c4`. Confirmed: local branch, worktree HEAD and `origin/ananjan` are the same object.
- The original worktree is still on `feature/cryptovit-review-demo`. Confirmed.
- No reset, clean, checkout, stash, commit or push was run in either worktree.
- The original worktree state is the same at the end of Stage 0 as at the start: 23 modified tracked files, 0 staged, 87 untracked files. The file hashes in the inventory are the record of that state.

Commands used (exact):

```bash
git -C "<original>" rev-parse --abbrev-ref HEAD
git -C "<original>" rev-parse HEAD
git -C "<original>" status --porcelain=v1
git -C "<original>" diff --name-only
git -C "<original>" diff --cached --name-only
git -C "<original>" ls-files --others --exclude-standard
git -C "<original>" worktree list --porcelain
git -C "<unified>" rev-parse HEAD
git -C "<unified>" status --porcelain=v1
git merge-base HEAD origin/feature/cryptovit-review-demo
```

---

## 3. Phase 3 source-file inventory

All Phase 3 files are **untracked in the original working tree**. They have no Git history. The unified worktree does not contain them.

### 3.1 Implementation (source code)

| Path | Bytes | SHA-256 (first 16) |
|---|---:|---|
| `src/cryptovit/encryption/hyperchaotic.py` (S0 generator) | 19,316 | `3ab481cdae195110` |
| `src/cryptovit/encryption/key_schedule.py` (S1 key schedule) | 16,320 | `fed7fe6a5c228809` |
| `src/cryptovit/encryption/transform_v3.py` (S1 transform) | 16,665 | `c43fd61bcd046e43` |
| `scripts/verify_generator.py` (S0 gates H1–H6) | 22,714 | `9546f5e30fc5ca16` |
| `scripts/phase3_verify_encryption.py` (read-only probe) | 9,604 | `fcbc1c3ea72d0f77` |
| `scripts/generate_encrypted_v3.py` (S2 generator) | 43,364 | `62d6734675e51709` |

### 3.2 Tests

| Path | Bytes | SHA-256 (first 16) | Tests |
|---|---:|---|---:|
| `tests/unit/test_hyperchaotic.py` | 18,796 | `d1b294021290f315` | 45 |
| `tests/unit/test_key_schedule.py` | 20,030 | `099fb846e428e9ee` | 62 |
| `tests/unit/test_transform_v3.py` | 16,395 | `6248bfe66a0f7aa5` | 30 |

All 137 of these tests pass in the original working tree at Stage 0.

### 3.3 Configuration and evidence

| Path | Bytes | SHA-256 (first 16) | Type |
|---|---:|---|---|
| `configs/phase3_kca.yaml` | 2,652 | `c49dbba0e2706121` | configuration (S2) |
| `experiments/cryptovit_phase3_20261115/generator_verification.json` | 12,782 | `bcdc379d3591f575` | S0 gate evidence |
| `experiments/cryptovit_phase3_20261115/encryption_probe_results.json` | 6,239 | `3078d85315d8d35a` | probe evidence |
| `experiments/cryptovit_phase3_20261115/STATE_RECORD.md` | 5,685 | `509cc3e9f530fdc0` | provenance |
| `experiments/cryptovit_phase3_20261115/IMPLEMENTATION_SPEC.md` | 15,395 | `fc7bbc8874789518` | S1 design |
| `experiments/cryptovit_phase3_20261115/ENCRYPTION_DECISION.md` | 17,566 | `e9673f5caf003105` | S0/S1 decision |
| `experiments/cryptovit_phase3_20261115/FINAL_DESIGN_AUDIT.md` | 58,490 | `cfb8abad4fb49791` | design audit |
| `experiments/cryptovit_phase3_20261115/PHASE3_FINAL_IMPLEMENTATION_PLAN.md` | 95,445 | `81c911280b4b8f54` | plan, revision 3 |
| `experiments/cryptovit_phase3_20261115/S2_PILOT_REPORT.md` | 8,621 | `d8c369a18de7dd40` | Builder report |
| `CRYPTO_VIT_PHASE3_ARCHITECTURE_PROPOSAL.md` | 66,277 | `75cb99015f89cafb` | architecture proposal |
| `CRYPTO_VIT_POST_IMPLEMENTATION_AUDIT.md` | 81,173 | `90aa7c1fef3e899c` | v1 audit (demo legacy) |

### 3.4 Dataset evidence (Git-ignored)

| Path | Bytes | SHA-256 (first 16) |
|---|---:|---|
| `data/encrypted/phase3_pilot_v3/manifest.json` | 13,003 | `b01f10e115171254` |
| `data/encrypted/phase3_pilot_v3/pilot_generation.json` | 265 | `47457f4ecd9a75c1` |
| `data/encrypted/phase3_pilot_v3/pilot_validation.json` | 2,594 | `46a37f7038bb36cb` |

The six ciphertext targets hold 7,200 images: `train/cv-p3-ktr-00` 2,398, `train/cv-p3-ktr-01` 2,402, and 600 in each of the four validation and held-out targets. Total ciphertext bytes 199,065,600. Full per-file hashes are in the CSV.

---

## 4. Important dataset and checkpoint hashes

### 4.1 Encrypted datasets (Git-ignored, original worktree only)

| Dataset | Size | Manifest SHA-256 | Notes |
|---|---:|---|---|
| `data/encrypted/cryptovit_cifar10_v1` | 1.6 GB | `083d6bd5696fa028` | 45,000 / 5,000 / 10,000; `v1` pipeline; fixed key, fingerprint `6b52c6404c3be9c1` |
| `data/encrypted/smoke_v1` | 16 MB | `f0ca2baf9dedd2e3` | smoke run |
| `data/encrypted/multikey_smoke_v1` | 27 MB | `f1cff3c0dbf551d5` | 3 training keys, 2 held out, 200 samples per split |
| `data/encrypted/phase3_pilot_v3` | 191 MB | `b01f10e115171254` | 7,200 `cv_chaos_v3` ciphertexts, 6 keys |

**Integrity result:** all six `images.npy` files of `cryptovit_cifar10_v1` reproduce their manifest SHA-256 exactly. The three `source_indices.npy` files do **not** match their manifest value as files, but their array bytes (`.tobytes()`) do match. So the manifest stores the content hash for that array and the file hash for the others. This is an inconsistency in how the manifest records hashes, not data corruption. It is recorded in the CSV notes.

### 4.2 Checkpoints (Git-ignored, original worktree only)

| Checkpoint | Bytes | SHA-256 |
|---|---:|---|
| `cryptovit_cifar10_fixedkey_20261114/checkpoints/checkpoint_epoch0006_acc0.3062.pt` | 36,600,244 | `0f7e8b7ff8e5ab07…` |
| `cryptovit_multikey_smoke_20261114/checkpoints/checkpoint_epoch0001_acc0.1200.pt` | 36,600,244 | `cbf5c64171df14af…` |
| `cryptovit_smoke_20261114/checkpoints/checkpoint_epoch0001_acc0.1200.pt` | 36,600,244 | `e6d5a370d1031a72…` |
| `standard_vit_cifar10_improvement_20261024/checkpoints/checkpoint_epoch0054_acc0.6990.pt` | 6,384,302 | `5aa44dd64eda36a9…` |
| `standard_vit_cifar10_full_20261024/checkpoints/checkpoint_epoch0029_acc0.6274.pt` | 6,384,302 | `88ca52040be12388…` |
| `review_baseline_20261022_211230/checkpoints/` (8 files) | 6,384,010 each | in the CSV |

The three smoke checkpoints are not the deliverable models: two share the same stored weights (`multikey_smoke` and `smoke` differ, but both are 200-sample pipeline runs).

### 4.3 Provenance of the two real runs

| Field | Fixed-key CryptoViT | Plaintext ViT baseline |
|---|---|---|
| Run directory | `experiments/cryptovit_cifar10_fixedkey_20261114` | `experiments/standard_vit_cifar10_improvement_20261024` |
| Model | `cryptovit`, 3,042,634 parameters | `vit_tiny`, 525,994 parameters |
| Geometry | 96 px, patch 16, dim 96, depth 4, heads 3 | same |
| Dataset | CIFAR-10 encrypted (`v1`), 45,000 / 5,000 / 10,000 | CIFAR-10 plaintext, same split |
| Encryption | `hyperchaotic_4d`, `pixel_permutation → dna_xor_diffusion → chained_byte_xor` | none |
| Key configuration | one fixed key, fingerprint `6b52c6404c3be9c1`, record holds no raw key; "not a key-generalisation claim" | not applicable |
| Epochs / best | 21 completed, best epoch 6 | 60 completed, best epoch 54 |
| Test accuracy | 32.79% | 69.11% |
| Manifest link | `data_manifest_sha256` = `083d6bd5…` matches the encrypted dataset manifest | `split_sources` hashes match the same `split_indices.npz` |
| Provenance flag | working tree only; the config in `configs/base.yaml` points at this checkpoint | working tree only |

Both `run_metadata.json` files record seed 42, Python 3.11.9, torch 2.5.1+cu121 and RTX 2050. Both record `image_size: 96` while the saved `config.yaml` files in some experiment folders say 224; the metadata is authoritative for those runs.

---

## 5. S0 / S1 / S2 evidence status

Full detail is in `STAGE0_S0_S1_S2_EVIDENCE_MATRIX.md`. Summary:

| Stage | Verified | Partial | Pending |
|---|---|---|---|
| S0 | Chaos-system validation; boundedness; per-key and pooled statistical gates; cross-key correlation; 45 tests | — | Third-party sign-off |
| S1 | Key schedule; encrypt/decrypt correctness; determinism; sensitivity checks; 92 tests | Statistical table for `cv_chaos_v3` ciphertext; independent code audit | — |
| S2 | Dataset generation; manifest and file hashes; re-encryption determinism; decryption round-trip; key assignment and split integrity | — | **Independent S2 audit: PENDING** |

Stage 0 re-checks on the S2 pilot (read-only, no writes):

- 6 of 6 target `images.npy` file hashes match the manifest; counts and shapes match.
- 12 of 12 sampled ciphertexts decrypt exactly to the CIFAR-10 plaintext resize.
- 12 of 12 sampled ciphertexts re-encrypt byte-identically.
- 12 of 12 sampled stored labels equal the CIFAR-10 source labels.
- 4,800 of 4,800 training rows satisfy the recorded HMAC key-assignment rule; 0 mismatches.

Conclusion: the S2 dataset is internally consistent and reproducible from the recorded rule. That is dataset integrity, not approval. The independent S2 audit does not exist.

---

## 6. Missing S2 independent audit

There is no S2 auditor report anywhere in the repository. The Phase 3 directory holds only `S2_PILOT_REPORT.md`, written by the Builder, which ends "S2 PILOT COMPLETE — READY FOR INDEPENDENT AUDIT". No file records a reviewer, a verdict, conditions or sign-off for S2.

Therefore:

- S2 is **not approved**.
- `PHASE3_FINAL_IMPLEMENTATION_PLAN.md` gate P1–P5 results are Builder-reported evidence. Stage 0 re-checked part of them independently and they hold, which raises confidence but does not replace an audit.
- Any document that needs S2 approval must keep it as "pending".

---

## 7. Test dependency findings

### 7.1 Measured results at Stage 0

| Tree | Command | Result |
|---|---|---|
| Unified (ananjan code) | `PYTHONPATH="<unified>/src" "<venv>/python.exe" -m pytest -q --tb=no -p no:cacheprovider --junit-xml=...` | 271 collected, **259 passed, 12 failed, 0 skipped, 0 errors**, exit 1, 31.73 s |
| Original (demo code + uncommitted work) | same, in the original worktree | **307 passed**, exit 0, 139.50 s |

Per-module counts for the original tree: `test_key_schedule` 62, `test_hyperchaotic` 45, `test_transform_v3` 30, `test_api_endpoints` 18, `test_api_cryptovit` 15, `test_encrypted_dataset` 15, `test_cryptovit_keyed` 13, `test_encryption` 34, `test_dashboard_state` 11, and the rest as listed in the JUnit XML.

### 7.2 The 12 failures are not all the same

| # | Test | Message |
|---|---|---|
| 1 | `test_api_medical::test_health_reports_the_medical_task` | `ModuleNotFoundError: No module named 'medmnist'` |
| 2 | `test_api_medical::test_predictions_use_skin_lesion_class_names` | same |
| 3 | `test_api_medical::test_compare_includes_only_loaded_variants` | **`KeyError: 'plaintext'`** |
| 4 | `test_api_medical::test_trained_checkpoint_is_loaded_and_used` | `ModuleNotFoundError` |
| 5 | `test_api_medical::test_several_configs_can_be_combined` | `ModuleNotFoundError` |
| 6 | `test_encryption_scheme_block::test_api_encrypts_and_decrypts_with_the_block_scheme` | `ModuleNotFoundError` |
| 7–10 | `test_medical_smoke::test_medical_variant_end_to_end[A|B|C|D]` | `ModuleNotFoundError` |
| 11 | `test_medmix_dataset::test_class_names_are_prefixed_with_domain` | `ModuleNotFoundError` |
| 12 | `test_medmnist_dataset::test_class_names_come_from_official_metadata` | `ModuleNotFoundError` |

Diagnosis of failure 3: the test posts to `/compare` and asserts `data["plaintext"]["variant"] == "A"`. The service returns `{"plaintext": None, "encrypted": {...}}` (`src/cryptovit/inference/pipeline.py`, `compare`), and variant A is only added when its model loads. With `medmnist` missing, the dermamnist configuration cannot build its class list, variant A is not loaded, `plaintext` stays `None`, and the route raises, so the response body is `{"detail": ...}` and the test fails with `KeyError: 'plaintext'`.

So failure 3 is a **cascade of the same missing dependency**, not a second defect. It is still important: the test hides the real error behind a key lookup, so the failure message is misleading.

### 7.3 Is the dependency declared?

- ananjan/unified `pyproject.toml`: **yes**, `medmnist>=3.0` is line 20 of the dependency list.
- original/demo `pyproject.toml`: **no** `medmnist` entry, because the demo branch has no MedMNIST code.
- No `requirements.txt` exists in either tree. `setup.cfg` holds only metadata.

The dependency is declared where the code that needs it lives. The virtual environment simply does not have it installed.

### 7.4 Are other failures hidden?

- 0 tests were skipped, so nothing was silently skipped by a guard.
- The 12 failures are the only ones; the other 259 passed.
- Hidden risk: tests that touch MedMNIST code paths but catch exceptions could pass for the wrong reason. Only two modules (`test_api_medical`, `test_medical_smoke`, `test_medmix_dataset`, `test_medmnist_dataset`, `test_encryption_scheme_block`) exercise that code; all their failures are listed above. This is a static assessment, not a proven one, because a passing run with `medmnist` installed has not been done (out of scope for Stage 0).

### 7.5 Exact commands to reproduce

```bash
# Original tree (307 passed)
cd "C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT"
PYTHONPATH="$(pwd)/src" "C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT/.venv/Scripts/python.exe" \
  -m pytest -q --tb=no -p no:cacheprovider

# Unified tree (259 passed, 12 failed; exit 1)
cd "C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT-unified"
PYTHONPATH="$(pwd)/src" "C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT/.venv/Scripts/python.exe" \
  -m pytest -q --tb=no -p no:cacheprovider
```

The `PYTHONPATH` prefix is required: the venv has an editable install that points at the **original** tree, so without it the unified tests import the wrong `cryptovit` package.

Environment for both: Python 3.11.9, torch 2.5.1+cu121, numpy 2.4.6, fastapi 0.159.1, streamlit 1.66.1, scikit-learn 1.9.1, pillow 12.3.0, pytest from the venv. `medmnist` is **not** installed.

---

## 8. Artifact preservation risks

| # | Risk | Effect | Current mitigation |
|---|---|---|---|
| R1 | All Phase 3 code and tests are untracked | One `git clean -fd` or a lost folder destroys S0/S1/S2 with no history | This inventory records path, size and SHA-256 for every file; no copy has been made yet |
| R2 | The S2 ciphertexts exist only as Git-ignored files in one working tree | Regeneration needs a new S2 run and the exact float64 platform behaviour; the manifest itself says regeneration is not guaranteed bit-identical across platforms | Hashes recorded; the dataset is not regenerated and must not be |
| R3 | `data/encrypted/*` is 1.8 GB inside a OneDrive folder | Sync conflicts or "free up space" placeholders can silently change or remove files | Listed and hashed; verify hashes before use |
| R4 | The demo-side uncommitted edits (23 files) exist only in the working tree | Losing them loses the API, dashboard, encryption and model behaviour that the demo depends on | Hashed in the CSV; still not committed and not copied |
| R5 | `experiments/` is Git-ignored and 171 MB | Checkpoints and logs are not in Git; a clone elsewhere is smaller but not reproducible | Hashed; `run_metadata.json` carries the provenance needed to rebuild each result |
| R6 | Config files disagree with what the runs used (`image_size: 224` in several `config.yaml`, 96 in `run_metadata.json`) | A naive re-run would train a different model | `run_metadata.json` is treated as authoritative; recorded here |
| R7 | No independent S2 audit | A reviewer could accept S2 as approved on the strength of the Builder report | Stage 0 marks it PENDING everywhere |
| R8 | The unified worktree has no `data/` and no `experiments/` | Tests and scripts that read those paths will fail or need configuration | Not solved in this stage; it is a precondition for later steps |

---

## 9. Inaccessible or unverifiable files

| Item | Status |
|---|---|
| ananjan DermaMNIST / MedMix checkpoints and `experiments/` results | **Absent from this repository.** ananjan `.gitignore` ignores `experiments/` and `data/`, the branch tracks no `.pt` file, and the unified worktree therefore has neither. The numbers in `docs/RESULTS.md`, `docs/SECURITY.md` and `docs/ATTACKS.md` cannot be re-verified from this clone. |
| `data/raw/medmnist` | Absent. Only `data/raw/cifar-10-batches-py` (178 MB) and its tarball (163 MB) exist, in the original tree. |
| `medmnist` package | Not installed. 12 tests cannot run. |
| `experiments/review_baseline_20261022_211230/` | Present and hashed, but its own report is not in the inventory; only checkpoints exist. |
| Nonce lists, `P_c` and DNA-table digests of S2 | Recorded in the manifest; not recomputed at Stage 0. Recomputing them needs the S1 stream code and is a read-only check that can be added later. |
| Git history of Phase 3 | Does not exist; nothing was committed. |
| Runtime of the S0 gates (504.57 s) | Not re-run at Stage 0; the gates are read from `generator_verification.json`. Re-running is read-only but takes about 8.5 minutes and was not needed to freeze evidence. |

---

## 10. What was not done

- No file was ported into the unified worktree. The Phase 3 files remain only in the original working tree.
- No merge, rebase, cherry-pick, commit, push, stash, reset or clean.
- No encryption or model source was edited.
- No dataset was generated, regenerated, moved or deleted.
- No checkpoint was loaded, modified or moved.
- No dependency was installed and no dependency file was changed.
- No API, dashboard or frontend change.
- No training.

The unified worktree contains only documentation: the four planning files, the three Stage 0 files.

---

## 11. Exact recommended next integration step

**Step P2 — add the additive cipher facade `src/cryptovit/crypto/` with no renames and no default change.**

Before it starts, two owner decisions are needed:

1. **D3 — install `medmnist`?** Installing `medmnist>=3.0` would unblock all 12 ananjan tests and give the first honest 271-test baseline. It changes the environment, not the repository. If the answer is no, the 12 tests stay documented as blocked and the unified test baseline stays 259/271.
2. **Read-only data paths.** The unified worktree has no `data/` or `experiments/`. Two options: (a) add a read-only path setting so the unified code points at the original tree (no copy, no duplication of 2 GB); (b) copy the 191 MB `phase3_pilot_v3` only. Recommendation: (a) for datasets and checkpoints, and copy nothing until a step actually needs it.

Then P2, in order, all additive:

1. Create `src/cryptovit/crypto/` with `CipherAdapter`, `NonceCipherAdapter` and `InputSpec` as specified in `UNIFIED_ARCHITECTURE.md` sections 3.1–3.3.
2. Wrap the existing `encryption/encrypt.py`, `block` and `v2` entry points. Do not rename or move any existing module; 271 unified tests and every saved experiment refer to the current paths.
3. Add the golden-vector test that pins `v1` ciphertext to the hashes already measured in Stage 0 (`811d30749b75c3e6` at 28×28×3, `8c15c326dcab87c3` at 96×96×3, key `testkey`, rng seed 0). The facade must reproduce them byte for byte.
4. Do not touch `cv_chaos_v3` yet. Its port (P3) is a separate step with import-path-only edits and golden-vector proof.

Acceptance for P2: the 259 currently passing unified tests still pass, the facade adds its own tests, and the `v1` golden hashes are unchanged.

---

## 12. Deviations and limitations of this Stage 0 record

1. No copies were made. The brief asked for preservation; the brief also said not to port files. This record preserves by hashing in place and warns that the files are untracked. If the owner wants a copy, a read-only archive under `docs/archive/phase3/` is the next action and needs approval.
2. The S0 gates were not re-run (about 8.5 minutes). They are recorded from `generator_verification.json`, produced on this machine with the recorded environment.
3. The nonce-list, `P_c` and DNA-table digests were not recomputed.
4. The `KeyError: 'plaintext'` failure was diagnosed by reading the code and the failing assertion, not by installing `medmnist` and re-running.
5. The ananjan experimental artifacts cannot be verified at all from this clone, because they are not in Git and not on disk here.
6. The report quotes the Builder's S2 measurements (11.615 s, 619.9 ciphertexts/s). Those were not re-timed at Stage 0.
