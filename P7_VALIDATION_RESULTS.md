# P7 — VALIDATION RESULTS

Date: 2026-12-29. Worktree `CryptoVIT-unified`, branch
`feature/cryptovit-unified`. All commands were run in the isolated worktree
virtual environment (`.venv`, Python 3.11.9, torch 2.7.0+cpu, torchvision
0.22.0+cpu, fastapi 0.141.1, httpx, omegaconf, medmnist 3.0.2, streamlit
1.69.0, Pillow 11.3.0, pytest 9.1.1). The original worktree was not modified.

Labels: VERIFIED (ran here). All results below are from this worktree.

---

## 1. Full test suite

Command:

```bash
cd "C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT-unified"
.venv/Scripts/python.exe -m pytest -q --tb=short -p no:cacheprovider \
  --junit-xml=<temp>/full.xml
```

Counts read from the JUnit XML:

| Metric | Value |
|---|---|
| Tests | **704** |
| Failures | **0** |
| Errors | **0** |
| Skipped | **0** |
| Time | 49.3 s (final rerun after the workflow test extension; earlier full run 52.9 s) |
| Exit code | 0 |

Comparison: the P6-B baseline in the shared main worktree was 680 tests with
12 `medmnist` environment failures. The isolated P7 environment installs the
declared `medmnist` dependency, so those 12 pass. P7 adds 24 focused tests
(704 - 680 = 24). No test is skipped or weakened.

Remaining failures: **none**.

## 2. P2–P6 regression set

Command:

```bash
.venv/Scripts/python.exe -m pytest -q --tb=short -p no:cacheprovider \
  --junit-xml=<temp>/reg.xml \
  tests/unit/test_crypto_facade.py tests/unit/test_crypto_v1_compat.py \
  tests/unit/test_crypto_v3_facade.py tests/unit/test_chaos_v3_generator.py \
  tests/unit/test_chaos_v3_key_schedule.py tests/unit/test_chaos_v3_transform.py \
  tests/unit/test_encryption.py tests/unit/test_encryption_scheme_v2.py \
  tests/unit/test_precomputed_encrypted.py tests/unit/test_dependency_closure.py \
  tests/unit/test_input_specs.py tests/unit/test_checkpoint_provenance.py \
  tests/unit/test_comparability_guard.py tests/unit/test_key_conditioning.py \
  tests/unit/test_cryptovit_key_contract.py tests/unit/test_inference_key_contract.py \
  tests/unit/test_trainer_key_embedding.py tests/unit/test_trainer_provenance.py \
  tests/unit/test_models.py tests/unit/test_config.py
```

| Metric | Value |
|---|---|
| Tests | **471** |
| Failures | **0** |
| Errors | **0** |
| Skipped | **0** |
| Time | 32.9 s |

P2 facade equivalence, P3 chaos-v3 gates, P4 dataset/script closure, P5 input
specs, P6 provenance/registry and P6-B key-conditioning contracts all pass.

## 3. P7 focused API tests

Run after formatting:

```
tests/unit/test_api.py
tests/unit/test_api_medical.py
tests/unit/test_api_privacy_modes.py
tests/unit/test_api_schemas.py
tests/unit/test_secret_leak.py
tests/unit/test_api_workflow.py
tests/unit/test_encryption_scheme_block.py
tests/unit/test_inference_key_contract.py
```

55 tests, 0 failed. The full-suite run includes these and all other modules.

## 4. Independent live-server QA

The running API was started with uvicorn on `127.0.0.1` against a temporary
experiments directory containing saved state dicts for variants `A` and `D`
(built from `configs/cifar10_96.yaml`; no training). An independent QA script
used only HTTP responses (`httpx`) and the server log files.

Two runs:

| Run | Mode | Checks | Failed |
|---|---|---|---|
| 1 | `ciphertext_only` (default) | 52 | 0 |
| 2 | `server_encrypts` (explicit) | 52 | 0 |

The checks covered:

- `/health`, `/model_info`, `/schemes`, `/experiments`, `/results` (404),
  `/metrics` (404 before `/encrypt`, 200 after);
- `/encrypt` JSON superset and `raw=true` PNG equality; 16-hex fingerprint,
  no raw key or full hash;
- right-key `/decrypt` exact equality and wrong-key `/decrypt` scrambled image
  with `X-CryptoViT-Integrity: not-authenticated`;
- `/predict_ciphertext` on trained `D`, finite logits, `key_binding.role =
  correct`, `ciphertext_authenticated = false`;
- explicit mismatch rejected 400 without `allow_key_mismatch`, then `wrong`
  and `unseen` roles with `allow_key_mismatch=true` and training fingerprints;
- missing and blank keys 400; missing model variant `B` 503; wrong ciphertext
  size 400; malformed image 400; BMP 415; unknown scheme 400; `block5` on 32 px
  400; `cv_chaos_v3` wrong geometry 400; `cv_chaos_v3` 96x96 encrypt/decrypt
  exact round trip with `split_id`/`index`;
- `/predict_plaintext` on trained `A`, `/predict` alias default ciphertext path,
  `/predict` with `encrypt_first=true` rejected 400 in `ciphertext_only` and
  accepted with `correct` binding in `server_encrypts`;
- `/compare` schema and scheme mismatch 400;
- server process stdout/stderr scanned for the test keys and full SHA-256
  digest: 0 matches.

Temporary QA files and the temporary experiment directory were deleted after
the runs.

## 5. Lint and format checks on changed files

```bash
.venv/Scripts/python.exe -m ruff check api/main.py src/cryptovit/inference/pipeline.py \
  tests/unit/test_api.py tests/unit/test_api_medical.py \
  tests/unit/test_encryption_scheme_block.py tests/unit/test_api_privacy_modes.py \
  tests/unit/test_api_schemas.py tests/unit/test_secret_leak.py \
  tests/unit/test_api_workflow.py
.venv/Scripts/python.exe -m ruff format --check <changed files>
```

Result: `All checks passed!`, format check clean. Full repository ruff/CI
belongs to P8 and was not started.

## 6. Preservation checks

- Original worktree `../CryptoVIT`: branch `feature/cryptovit-review-demo`,
  its 23 modified files and 35 untracked entries were inspected only; none
  were edited by P7.
- Cipher source files, models, datasets, trainer, dashboard and evaluation
  modules were not changed by P7.
- No model training, checkpoint regeneration or dataset generation was run.
  Checkpoints used in tests are temporary state dicts saved from freshly
  constructed models, removed with pytest/temp directories.
- `.venv/` in the unified worktree is gitignored and is not committed.

## 7. Acceptance criteria mapping

| # | Criterion | Status | Evidence |
|---|---|---|---|
| 1 | Every P7-owned API capability in the plan | VERIFIED | Sections 1-5; privacy mode, `/predict_ciphertext`, `/encrypt` JSON+raw, `/predict` alias, unified `/health` `/model_info` `/results` `/metrics` |
| 2 | Preserve standard ViT, CryptoViT, strict key conditioning, facade compatibility, provenance | VERIFIED | P2-P6 regression 471/471; `test_inference_key_contract.py`; `test_checkpoint_provenance.py`; `/experiments` |
| 3 | Validate images, geometry, model availability, scheme, key requirements, malformed requests | VERIFIED | `test_api_schemas.py`; live QA checks; 400/413/415/422/503 cases |
| 4 | Correct/wrong/unseen semantics without false authentication claim | VERIFIED | `test_api_schemas.py`; live QA; `ciphertext_authenticated` always false; `X-CryptoViT-Integrity: not-authenticated` |
| 5 | Consistent schemas, useful errors, reproducible prediction metadata | VERIFIED | Common prediction schema; variant/dataset/input_spec/checkpoint/key_binding/logits; generic 500 test |
| 6 | Test endpoints as developer and user, success/invalid/missing model/key/backend failure | VERIFIED | 24 new tests across four modules; backend failure tests; live HTTP QA |
| 7 | Real encryption/decryption and classification with small fixtures, no large data generation or training | VERIFIED | `test_api_workflow.py` uses `demo_images/1_safe_melanoma_test846.png` and temporary state dicts |
| 8 | Resolve environment/test dependency issues with declared dependencies in isolated environment | VERIFIED | Worktree `.venv`; `medmnist` and `torchvision` installed from declared deps; streamlit upgraded; no global install, no dataset download |
| 9 | Independent QA exercise running API and inspect implementation, fix defects and repeat | VERIFIED (harness) | Two live-server runs, 52 checks each, 0 failed; defect fixed (server-encrypt variant B); subagent tool unavailable and reported in the implementation report |
| 10 | Run P2-P6 regressions and full suite, report remaining failures honestly | VERIFIED | Regression 471/0 fail; full 704/0 fail/0 error/0 skipped; no remaining failures |
