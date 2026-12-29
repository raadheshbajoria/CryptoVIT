# P7 — API INTEGRATION IMPLEMENTATION REPORT

Date: 2026-12-29. Worktree `CryptoVIT-unified`, branch
`feature/cryptovit-unified`. Stops at the P7 review gate; P8 not started.
No training, checkpoint regeneration, dataset generation, dashboard work,
cipher change or original-worktree change was made.

Labels: IMPLEMENTED (written here), VERIFIED (measured here), PENDING.

---

## 1. Scope delivered

P7 owns `api/main.py` and `src/cryptovit/inference/pipeline.py` according to
`UNIFIED_INTEGRATION_PLAN.md` section "P7 - API merge". The plan order was
followed:

| Plan item | Status | Evidence |
|---|---|---|
| `privacy_mode` on the service, default `ciphertext_only` | IMPLEMENTED | `ClassifierService.__init__` validates `ciphertext_only` / `server_encrypts`; startup parses `CRYPTOVIT_PRIVACY_MODE` and rejects an unknown value |
| `/predict_ciphertext` with geometry and key-policy checks | IMPLEMENTED | exact ciphertext size, no resize, variant and key rules, expected-fingerprint and wrong/unseen experiment fields |
| `/encrypt` returns JSON superset, `raw=true` returns PNG | IMPLEMENTED | JSON has `image_png_base64`, `metrics`, `image_shape`, `key_hash`, `scheme`; `raw=true` returns `image/png` with headers |
| `/predict` compatibility alias, `encrypt_first` default false | IMPLEMENTED | default ciphertext path; `encrypt_first=true` only in `server_encrypts` |
| Unify `/health`, `/model_info`, `/results`, `/metrics` | IMPLEMENTED | unified health/model schemas, `/results` 404 when empty, `/metrics` returns last `/encrypt` metrics or 404 (no longer 410) |

Additional P7-owned routes required by the brief:

| Route | Purpose |
|---|---|
| `GET /schemes` | lists registered encryption schemes, availability, input geometry, nonce requirement, algorithm description and the active `service_scheme` |
| `GET /experiments` | lists summaries from validated provenance sidecars under `provenance/` |
| `GET /experiments/{name}` | returns full validated provenance records for one experiment |

These use the existing P2 facade registry and P6 provenance module; no new
cipher, model or evaluation feature was invented.

## 2. Service changes (`inference/pipeline.py`)

- `ClassifierService(..., privacy_mode="ciphertext_only")`; invalid values
  raise `ValueError`. Health and model info report the mode.
- Explicit exceptions: `PrivacyModeError` (client error 400),
  `VariantError` (unknown or non-encrypted variant 400),
  `VariantUnavailableError` (missing checkpoint or failed load 503).
- `resolve_variant` never silently substitutes a requested variant. With no
  request variant, the preferred variant is used or an explicit 503 is raised.
- `encrypt_cipher` / `encrypt_image` go through the P2/P3 cipher facade with
  the service scheme. A scheme that differs from the model scheme is rejected.
- `_classify` returns a common prediction schema: variant, model, trained,
  checkpoint, dataset, input_spec, encryption_scheme, privacy_mode,
  encrypted_input, key_used, key_fingerprint (16-hex), key_binding, class_id,
  class_name, confidence, logits, top5. Finite-logit check retained.
- Variant `D` uses `key_contract="required"` and canonical
  `derive_key_conditioning`; missing/blank keys still raise the explicit
  "no fallback" error. The training key is never used for conditioning.
- Key-binding metadata distinguishes `correct` (key matches trusted
  `expected_key_fingerprint`), `wrong` (explicit mismatch, key in supplied
  training fingerprints), `unseen` (explicit mismatch, not in training
  fingerprints), `wrong_or_unseen` (mismatch without training fingerprints)
  and `unverified` (no trusted metadata). `ciphertext_authenticated` is always
  `false`; the note states that a model forward pass cannot prove which key
  encrypted arbitrary ciphertext.
- `predict_encrypted` refuses `encrypt_first=true` in `ciphertext_only` mode,
  supports `server_encrypts`, and binds the server-encryption fingerprint to
  the correct condition for variant `D` only.
- `compare` uses the facade, binds the server-encryption fingerprint for `D`,
  and reports `server_encrypted: true`.
- Checkpoints with a sidecar `<ckpt>.provenance.json` are verified by SHA-256
  before load; a mismatch prevents loading and is reported in status. Missing
  checkpoints are reported as `trained=false`, `checkpoint=null`; variants
  that require a checkpoint (B/C without file) are not loaded and return 503.
- `status()` adds checkpoint, provenance verification and load error fields.
- Standard ViT variant `A` and model forward contracts are unchanged.

## 3. API changes (`api/main.py`)

- Bounded image reader: PNG/JPEG only, single frame, grayscale/RGB/RGBA,
  upload byte limit, side and pixel limits, `verify()` before pixel load.
  Errors: 400 empty/malformed, 413 limits, 415 format/channels/multiframe.
- Form keys are required per operation and never default to the training key.
  Blank or missing keys return 400. A missing option uses `None` instead of a
  silent default.
- Encryption/decryption use the facade with explicit `scheme` selection,
  validation of unknown/blank schemes, geometry checks for fixed-shape
  `cv_chaos_v3`, and nonce `split_id`/`index` requirements.
- Ciphertext prediction never resizes. Expected size is the scheme's fixed
  geometry or the dataset native size (the geometry used by the training
  encryption path). Wrong size returns 400.
- Prediction routes map errors explicitly:
  - expected client errors (`PrivacyModeError`, `VariantError`,
    `KeyConditioningError`, facade errors, `ValueError`, `TypeError`) -> 400;
  - missing/failed model variant and absent service -> 503;
  - validation errors -> 422 with a concise `detail` string;
  - unexpected exceptions -> generic 500 `{"detail": "Internal server error."}`;
    no traceback, exception message or secret is returned.
- Response bodies and logs never contain the raw key or full SHA-256 key
  digest. Only the established 16-hex fingerprint is echoed. `/encrypt`
  reports it as both `key_fingerprint` and `key_hash` (matching the plan key
  name and the existing header).
- `/decrypt` returns `X-CryptoViT-Integrity: not-authenticated`; a wrong key
  still returns 200 with a scrambled image, and no authentication claim is
  made.
- `/health`, `/model_info` unify both branch fields and add privacy mode,
  input spec, model input size, scheme list and provenance summaries.
- `/experiments` validates sidecars with `cryptovit.evaluation.provenance`;
  invalid sidecars are skipped with a warning; unknown names return 404.

## 4. Documentation changes

- `docs/API.md`: routes, fields, response schemas, privacy modes, key handling,
  correct/wrong/unseen semantics, validation status table and limitations.
- `README.md`: API section and configuration environment variables updated.
- `UNIFIED_INTEGRATION_PLAN.md`: appended P7 completion record. Earlier plan
  text unchanged.

## 5. Tests changed and added

Updated to the intended P7 contract, with no test deleted and no assertion
weakened:

| File | Intended update |
|---|---|
| `tests/unit/test_api.py` | `/encrypt` default JSON and `raw=true` PNG; `/predict` alias default false; missing key for `D` now 400 (was 500) |
| `tests/unit/test_api_medical.py` | `/encrypt` JSON decoded from `image_png_base64` |
| `tests/unit/test_encryption_scheme_block.py` | API path decodes `/encrypt` JSON |

New P7 modules:

| File | Coverage |
|---|---|
| `test_api_privacy_modes.py` | default mode, refusal of server-side encryption in `ciphertext_only`, server mode, missing/blank keys, invalid mode rejection |
| `test_api_schemas.py` | health/model/schemes schemas, encrypt JSON/raw, key and scheme/geometry validation, `cv_chaos_v3` nonce round trip, wrong-key decrypt no-auth claim, plaintext schema, variant/model errors, ciphertext size, malformed/format/limits, metrics/results empty behavior, experiments, compare, correct/wrong/unseen/unverified conditions, generic 500 |
| `test_secret_leak.py` | no raw key, full key hash or traceback in responses, headers or captured logs across all routes |
| `test_api_workflow.py` | real demo fixture with saved state dicts (no training): encrypt/decrypt right and wrong key, ciphertext classification on trained `D`, keyless `B`, alias, server-encryption for `D` and `B`, plaintext, compare, metrics |

## 6. Environment resolution

The unified worktree had no environment with declared dependencies. An
isolated virtual environment was created at the gitignored
`CryptoVIT-unified/.venv` (Python 3.11.9, using the installed Python 3.11) and
the declared project dependencies were installed from `pyproject.toml`:

```
python -m venv .venv --system-site-packages
.venv/Scripts/python -m pip install torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -e ".[dev,api,dashboard]"
.venv/Scripts/python -m pip install -U streamlit
```

- `torchvision` was missing, and `medmnist` (declared dependency) was missing.
  Both are now present in the isolated environment; the 12 previously blocked
  `medmnist` tests now pass. No dataset was downloaded.
- `streamlit` 1.45 from the system site was too old for the existing
  `st.dataframe(..., width="stretch")` call in `dashboard/app.py`; upgrading
  the declared `streamlit>=1.32` dependency in the isolated environment fixed
  the existing dashboard test. No dashboard code changed.
- No global install was made. The original worktree was not modified.
- P8 packaging/CI is out of scope; the streamlit lower bound in
  `pyproject.toml` remains a P8 consideration.

## 7. Defects found during implementation review

- A server-side encryption prediction for variant `B`/`C` initially received
  the `D`-only expected fingerprint internally and would have failed with 400.
  Fixed in `pipeline.predict_encrypted`: the bound fingerprint is set only for
  variant `D`; a regression assertion covers server-encrypted variant `B` in
  `test_api_workflow.py`.
- A test initially expected `wrong` without listing the second key in the
  training fingerprints; corrected to follow the P6-B role definition (`wrong`
  requires membership in the training-key set; otherwise `unseen`).
- `/predict` alias added a ciphertext-resolution field from the native size;
  corrected to the scheme's expected ciphertext size.

## 8. Process note: subagents

The available agent interface in this environment exposes only a web-research
agent, not a coding/QA subagent. Parallel API inspection, implementation
review and independent QA were therefore done with separate inspection passes
and an independent HTTP-only live-server QA harness (see
`P7_VALIDATION_RESULTS.md`). This limitation is reported honestly; no claim of
subagent execution is made.

## 9. Remaining limitations and open items

1. No trained DermaMNIST 224 px checkpoint, and no `.pt` files in the unified
   tree. Existing API tests use untrained `A`/`D` (`trained=false`) or temporary
   saved state dicts. `B`/`C` without a checkpoint return 503.
2. Historical checkpoints were trained with the legacy repeated-hash key
   embedding; canonical key conditioning needs a new training run (P6-B
   carried item).
3. A model forward pass cannot authenticate ciphertext key identity. Variant
   `D` in `ciphertext_only` mode still needs the request key for conditioning;
   keyless classification is available only for `B`/`C`.
4. `/compare` and `/encrypt` perform explicit server-side encryption in both
   privacy modes; they are not part of the ciphertext-only classification path.
5. `cv_chaos_v3` classification has no trained checkpoint; its API
   encrypt/decrypt path is verified at 96x96x3 with `split_id`/`index`.
6. `GET /metrics` remains process-global last-operation state (existing
   behavior).
7. P8 (CI/packaging) and P9 (documentation consolidation) are not started.
