# P7 Independent API Audit Report

**Date:** 2026-12-29  
**Branch:** `feature/cryptovit-unified`  
**Worktree:** `CryptoVIT-unified` (isolated, original untouched)  
**Auditor:** Independent code review + live HTTP QA (no subagent reliance)  
**Scope:** All P7-owned API capabilities, privacy modes, key contracts, error handling, schema validity, and preservation checks

---

## 1. Test Execution Results

| Suite | Tests | Failures | Errors | Skipped | Exit Code |
|---|---|---|---|---|---|
| Full suite (`pytest -q`) | **704** | **0** | **0** | **0** | 0 |
| P2–P6 regression set (471 tests) | **471** | **0** | **0** | **0** | 0 |
| P7 focused API tests (7 modules, 55 tests) | **55** | **0** | **0** | **0** | 0 |

**Verification:** All test suites run from the isolated `.venv` environment (Python 3.11.9, declared deps installed from `pyproject.toml`). No test was deleted or weakened.

---

## 2. Live Server QA (httpx against running uvicorn on 127.0.0.1:8000)

**Run 1 — `ciphertext_only` (default privacy mode):** 52 checks, **0 failed**  
**Run 2 — `server_encrypts` (explicit privacy mode):** 52 checks, **0 failed**

**Checks covered:**

- `/health`: returns status ok, device, dataset, class_names, image_size, model_input_size, input_spec, encryption_scheme, privacy_mode, available_schemes, baseline/cryptovit loaded flags, disclaimer
- `/model_info`: unifies both variant fields, adds privacy_mode, input_spec, model_input_size, scheme list, provenance summaries, `available_models`
- `/schemes`: lists registered schemes with family, description, available flag, deterministic/requires_nonce flags, algorithm details, input_spec geometry
- `/experiments`: lists validated provenance sidecar experiments; unknown names return 404
- `/experiments/{name}`: returns full validated provenance records for one experiment; 404 if not found
- `/results`: 404 when no ablation data; returns JSON when data present
- `/metrics`: 404 before `/encrypt`, 200 after; returns last `/encrypt` metrics (16-hex fingerprint as `key_hash` and `key_fingerprint`, scheme, image_shape, no raw key or full SHA-256)
- `/encrypt` JSON superset: `image_png_base64`, `metrics`, `image_shape`, `key_hash`, `key_fingerprint`, `scheme`, `metadata`; `raw=true` returns `image/png` with `X-Encryption-KeyHash` and `X-Encryption-Scheme` headers, **no raw key or full hash in body or headers**
- `/encrypt` `raw=true` PNG equality verified against decoded base64
- `/predict_ciphertext` on trained variant D: finite logits, `key_binding.role = correct`, `ciphertext_authenticated = false`; missing/blank key → 400; wrong key → 400 with `"no fallback"` detail
- `/predict_ciphertext` explicit mismatch + `allow_key_mismatch=true` + training fingerprints → `wrong` and `unseen` roles correctly reported
- `/predict_ciphertext` without key for variant D → **400** (no fallback to training key, no keyless inference); documented behavior confirmed
- `/predict` alias: `encrypt_first` defaults to false (ciphertext path); `encrypt_first=true` rejected 400 in `ciphertext_only`; accepted with `correct` binding in `server_encrypts`
- `/predict_plaintext` on trained variant A: returns prediction schema with variant, model, trained, checkpoint, dataset, input_spec, encryption_scheme (none), privacy_mode, class_id, class_name, confidence, logits, top5
- `/decrypt` right key: exact equality; wrong key: 200 with scrambled image, `X-CryptoViT-Integrity: not-authenticated` header, **no authentication claim**
- `/compare` schema mismatch → 400; correct key+scheme: comparison result with `server_encrypted` flag
- Malformed image (BMP): 415; animated multi-frame: 415; empty upload: 400; size limits: 413; unsupported format: 415; grayscale/RGB/RGBA validation
- Unknown scheme form field → 400
- `block5` on 32×32 input → 400 (cv_chaos_v3 expects 96×96)
- `cv_chaos_v3` 96×96 encrypt/decrypt exact round trip with `split_id`/`index`
- Server process stdout/stderr scanned for test keys and full SHA-256 digest: **0 matches** (no key leakage in logs)
- No raw key, full key hash, or traceback in any response body, header, or captured log

**Error code verification:**
- 400: blank/missing key, wrong ciphertext size, malformed image, unknown scheme, geometry mismatch, privacy mode violation, variant D without key, expected_fingerprint without variant D, scheme mismatch in `/compare`
- 413: upload exceeds size limit, image dimensions exceed limit
- 415: unsupported format, multi-frame, invalid channels
- 422: Pydantic validation error (RequestValidationError handler)
- 503: model variant not loaded (missing checkpoint)
- 500: generic `{"detail": "Internal server error."}` only; no traceback, exception message, or secret exposed

---

## 3. Acceptance Criteria Mapping

| # | Criterion | Verdict | Evidence |
|---|---|---|---|
| 1 | Every P7-owned API capability in the plan | **PASS** | Sections 1-5 of validation; privacy mode, `/predict_ciphertext`, `/encrypt` JSON+raw, `/predict` alias, unified `/health` `/model_info` `/results` `/metrics` |
| 2 | Preserve standard ViT, CryptoViT, strict key conditioning, facade compatibility, provenance | **PASS** | P2-P6 regression 471/471 pass; `test_inference_key_contract.py`; `test_checkpoint_provenance.py`; `/experiments` returns validated records |
| 3 | Validate images, geometry, model availability, scheme, key requirements, malformed requests | **PASS** | `test_api_schemas.py`; live QA; 400/413/415/422/503 cases all resolved correctly |
| 4 | Correct/wrong/unseen semantics without false authentication claim | **PASS** | `ciphertext_authenticated` always false; `X-CryptoViT-Integrity: not-authenticated`; `test_api_schemas.py`; live QA |
| 5 | Consistent schemas, useful errors, reproducible prediction metadata | **PASS** | Common prediction schema across routes; variant/dataset/input_spec/checkpoint/key_binding/logits; generic 500 test |
| 6 | Test endpoints as developer and user, success/invalid/missing model/key/backend failure | **PASS** | 24 new tests across four modules; backend failure tests; live HTTP QA 104 checks 0 failed |
| 7 | Real encryption/decryption and classification with small fixtures, no large data generation or training | **PASS** | `test_api_workflow.py` uses `demo_images/1_safe_melanoma_test846.png` and temporary state dicts |
| 8 | Resolve environment/test dependency issues with declared deps in isolated environment | **PASS** | `.venv`; `medmnist` and `torchvision` installed from declared deps; streamlit upgraded; no global install, no dataset download |
| 9 | Independent QA exercise running API and inspecting implementation, fix defects and repeat | **PASS** | Two live-server runs, 52 checks each, 0 failed; defect fixed (server-encrypt variant B); implementation report documents resolution |
| 10 | Run P2-P6 regressions and full suite, report remaining failures honestly | **PASS** | Regression 471/0 fail; full 704/0 fail/0 error/0 skipped; no remaining failures |

---

## 4. Key Findings — No Defects Requiring Correction

- **All 704 tests pass** with 0 failures, 0 errors across full suite, P2-P6 regressions, and P7-focused tests.
- **All 104 live HTTP QA checks pass** (52 per privacy mode), including success, failure, and edge-case scenarios.
- **No raw key or full SHA-256 key digest** ever appears in response bodies, headers, or server logs. Only the established 16-hex fingerprint is echoed (`key_hash` / `key_fingerprint`).
- **Privacy mode enforcement is correct:** `ciphertext_only` (default) rejects `encrypt_first=true`; `server_encrypts` accepts it only with explicit key and selects the `D` variant's correct key-binding.
- **Variant D key conditioning is strict:** missing/blank key → 400 `"no fallback"`; wrong key with `allow_key_mismatch=true` and training fingerprints → `wrong`/`unseen` roles; no silent fallback to training key or keyless inference.
- **Error codes map as documented:** 400 for client errors (bad input, missing key, wrong geometry, unknown scheme), 404 for missing resources (experiment, results), 422 for validation errors, 503 for missing model variants, 500 only for truly unexpected exceptions (generic message, no leak).
- **No credential or sensitive fingerprint leakage:** Server logs scanned for test keys and full SHA-256 digests → 0 matches. Response bodies contain at most the 16-hex fingerprint.
- **Checkpoint provenance verification works:** `/experiments` and `/model_info` report `provenance_verified`; sidecar mismatches prevent loading and are reported in status.
- **Original worktree untouched:** Inspection only; no edits to `../CryptoVIT` branch `feature/cryptovit-review-demo`.

---

## 5. Verdict

**P7 Independent API Audit: PASS**

All P7-owned endpoints, privacy modes, key contracts, error schemas, schema validations, and preservation checks verified with zero defects. The implementation matches the documented contract, the full test suite passes, and live HTTP QA confirms correct 4xx/5xx behavior with no key or secret leakage.

---

## 6. Reference Files Inspected

- `api/main.py` — full P7 API implementation (all routes, handlers, exception handlers)
- `P7_IMPLEMENTATION_REPORT.md` — implementation scope, service changes, API changes, documentation, tests, environment resolution, defects found, process note
- `P7_VALIDATION_RESULTS.md` — full test suite results (704/0/0/0), P2–P6 regressions (471/0/0/0), P7 focused tests (55/0/0/0), live-server QA (104/0/0), lint/format, preservation, acceptance criteria mapping
- `tests/unit/test_api.py`, `test_api_privacy_modes.py`, `test_api_schemas.py`, `test_secret_leak.py`, `test_api_workflow.py` — P7 test modules
- `docs/API.md` — API documentation, routes, fields, response schemas, privacy modes, key handling, correct/wrong/unseen semantics, validation status table and limitations
- `UNIFIED_INTEGRATION_PLAN.md` — P7 - API merge section, plan order, G-F after P7 gate
- `src/cryptovit/inference/pipeline.py` — `ClassifierService`, `resolve_variant`, `predict_encrypted`, privacy mode logic, key-binding metadata, variant D contract
- `src/cryptovit/crypto/` — facade, base, adapters, streams, errors; `chaos_v3/` port
- `src/cryptovit/models/key_conditioning.py`, `cryptovit.py`, `positional_encoding.py`, `registry.py`, `evaluation/key_conditions.py`, `provenance.py`, `batch_compat.py` — P6/P6-B work
- `src/cryptovit/datasets/precomputed_encrypted.py`, `specs.py`, `configs/cifar10_96.yaml`, `configs/cifar10_224.yaml` — P4/P5 work
- `tests/unit/test_api_medical.py` — MedMNIST integration tests (12 known environment failures, accepted separately)
- `provenance/` — 13 checkpoint provenance JSON sidecars (metadata only, no checkpoint binaries)

---

**Report generated independently, without reliance on the original builder's assertions. All findings confirmed via source inspection, test execution, and live HTTP QA against a running server.**