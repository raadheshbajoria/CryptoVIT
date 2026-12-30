# Checkpoint Compatibility Validation

Date: 2026-12-30
Worktree: `../CryptoVIT-unified` (`feature/cryptovit-unified`)
Environment: `.venv/Scripts/python.exe`, Python 3.11.9, torch CPU, CPU device.

## 1. Test and lint commands

### Focused compatibility tests (run first and after fixes)

```bash
cd "../CryptoVIT-unified"
.venv/Scripts/python.exe -m pytest -q --tb=short -p no:cacheprovider \
  tests/unit/test_checkpoint_compatibility.py \
  tests/unit/test_api_workflow.py \
  tests/unit/test_checkpoint_provenance.py \
  tests/unit/test_trainer_provenance.py \
  tests/unit/test_inference_key_contract.py \
  tests/unit/test_model_contract.py
```

Final result: **51 passed**, exit 0.

### Lint and formatting

```bash
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m ruff format --check .
```

Observed: `All checks passed!`, `166 files already formatted`, exit 0.

### P2–P9 regression set

```bash
.venv/Scripts/python.exe -m pytest -p no:cacheprovider -q --tb=short \
  tests/unit/test_crypto_facade.py tests/unit/test_crypto_v1_compat.py \
  tests/unit/test_crypto_v3_facade.py tests/unit/test_chaos_v3_generator.py \
  tests/unit/test_chaos_v3_key_schedule.py tests/unit/test_chaos_v3_transform.py \
  tests/unit/test_encryption.py tests/unit/test_encryption_scheme_v2.py \
  tests/unit/test_precomputed_encrypted.py tests/unit/test_dependency_closure.py \
  tests/unit/test_input_specs.py tests/unit/test_checkpoint_provenance.py \
  tests/unit/test_comparability_guard.py tests/unit/test_key_conditioning.py \
  tests/unit/test_cryptovit_key_contract.py tests/unit/test_inference_key_contract.py \
  tests/unit/test_trainer_key_embedding.py tests/unit/test_trainer_provenance.py \
  tests/unit/test_models.py tests/unit/test_config.py \
  tests/unit/test_checkpoint_compatibility.py \
  tests/unit/test_api.py tests/unit/test_api_medical.py \
  tests/unit/test_api_privacy_modes.py tests/unit/test_api_schemas.py \
  tests/unit/test_api_workflow.py
```

Observed from JUnit: **523 tests, 0 failures, 0 errors, 0 skipped**, 46.23 s,
exit 0.

### Full suite

```bash
.venv/Scripts/python.exe -m pytest -p no:cacheprovider -q --tb=short
```

Observed from JUnit: **718 tests, 0 failures, 0 errors, 0 skipped**, 58.73 s,
exit 0.

### Committed historical sidecars (read-only)

```bash
PYTHONPATH=src .venv/Scripts/python.exe - <<'PY'
from pathlib import Path
from cryptovit.evaluation.provenance import read_provenance
from cryptovit.models.registry import load_checkpoint_with_provenance
root = Path("provenance")
base = Path("../CryptoVIT/experiments")
ok = 0
for sidecar in sorted(root.glob("**/*.pt.provenance.json")):
    rel = sidecar.relative_to(root)
    ckpt = base / rel.parts[0] / "checkpoints" / rel.name[:-len(".provenance.json")]
    load_checkpoint_with_provenance(ckpt, read_provenance(sidecar), strict=True)
    ok += 1
print(f"validated {ok} committed sidecars")
PY
```

Observed: `validated 13 committed sidecars`.

## 2. Inference service and API fixture checks

`tests/unit/test_checkpoint_compatibility.py` builds small 96 px fixtures in
`tmp_path`, saves synthetic checkpoints, and sends real HTTP multipart requests
through FastAPI `TestClient` with the actual `api.main.app` lifespan and the
real `ClassifierService`.

Verified through requests:

- Valid canonical D checkpoint + canonical sidecar: `/health` reports D loaded
  and `provenance_verified=true`; `POST /predict_ciphertext` with key returns
  `200`, `variant=D`, `provenance_verified=true`,
  `key_conditioning_method=canonical`, `ciphertext_authenticated=false`.
- Legacy checkpoint + legacy sidecar under `variant_D/checkpoints`:
  `/health` reports D not loaded with a family incompatibility load error;
  `POST /predict_ciphertext` with `variant=D` returns `503` (not loaded).
- Explicit legacy path under `variant_D_LEGACY/checkpoints`:
  `POST /predict_ciphertext` with `variant=D_LEGACY` returns `200`,
  `variant=D_LEGACY`, `provenance_verified=true`,
  `key_conditioning_method=legacy_repeated_digest`, and a warning that it is
  not canonical variant D. A default-variant request never selects the legacy
  model.
- Standard ViT A checkpoint without sidecar: `POST /predict_plaintext`
  returns `200`, `variant=A`, `trained=true`,
  `key_conditioning_method=none`.
- Rejected fixtures through the service: missing sidecar, malformed JSON,
  missing canonical conditioning declaration, contradictory family, wrong
  conditioning method, wrong cipher scheme (`block2` vs service `v1`), and
  smoke-flagged run. Each leaves canonical D unloaded and logs a load error.
- Real historical fixed-key checkpoint
  `cryptovit_cifar10_fixedkey_20261114/checkpoint_epoch0006_acc0.3062.pt`
  (read-only copy in temp) loads only on `D_LEGACY`, predicts with the legacy
  repeated-digest embedding, and never becomes canonical D.

## 3. Test coverage mapping

| Requirement | Evidence |
|---|---|
| Legacy checkpoint never accepted as canonical D | `test_legacy_checkpoint_is_rejected_under_canonical_variant_d`, API legacy-under-D test |
| Canonical checkpoints declare/validate conditioning and provenance | `test_valid_canonical_variant_d_loads_and_predicts`, `test_registry_guards_match_the_service_rule`, API canonical test |
| Standard ViT unaffected | `test_standard_vit_without_or_with_legacy_style_sidecar_still_loads`, `test_api_standard_vit_remains_unaffected` |
| Missing/ambiguous/incompatible provenance fails closed | `test_missing_sidecar_fails_closed_for_variant_d`, `test_malformed_and_ambiguous_provenance_fails_closed`, `test_scheme_mismatch_rejects_canonical_d`, `test_smoke_run_rejects_canonical_d` |
| Historical legacy compatibility path | `test_explicit_legacy_path_loads_historical_sidecar_without_relabeling`, `test_real_historical_legacy_checkpoint_only_loads_on_explicit_path`, API explicit legacy test |
| No silent metadata conversion | legacy fixture assertions confirm sidecar record is not rewritten; no checkpoint or sidecar file is written by tests outside `tmp_path` |
| No authentication claim | response assertions require `ciphertext_authenticated=false`; legacy warning and docs state provenance is not authentication |

## 4. Original worktree and restrictions

- Original worktree `../CryptoVIT` HEAD stayed at
  `b5f63921ca421e7fb5856db1d97857d3b933e305`; status entry count stayed 73.
- No checkpoint was trained, fine-tuned, modified or converted.
- No dataset or encryption algorithm was changed.
- No frontend work was started.

## 5. Unavailable checks

- No canonical CryptoViT variant D real checkpoint exists; canonical D was
  exercised with synthetic fixtures only.
- Medical historical checkpoints are absent, so DermaMNIST/MedMix compatibility
  could not be tested.
- No coding/QA subagent was available in this environment; independent checks
  used separate scripts, direct inspection and JUnit result parsing.
