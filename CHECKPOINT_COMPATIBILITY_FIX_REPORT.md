# Checkpoint Compatibility Fix Report

Date: 2026-12-30
Branch: `feature/cryptovit-unified`
Base HEAD: `8686fd016055b76b8ea42e1b973da330fec88d20`

This change enforces compatibility between a checkpoint's recorded
architecture, key-conditioning method, encryption scheme and the requested
model variant. No checkpoint, dataset, encryption algorithm or original
worktree was changed. No training or fine-tuning was run.

## 1. Problem summary

`ClassifierService.load` built variant D as canonical
`CryptoViT(key_contract="required")`, read a sidecar only to check the file
SHA-256 and attached provenance without checking model family, key-conditioning
method or cipher scheme. A legacy `cryptovit_legacy` checkpoint has the same
state-dict shapes and could therefore strict-load under variant D, report
`provenance_verified: true`, and run with a different (canonical) key
embedding than it was trained with. Missing sidecars also did not block D
checkpoint loading.

## 2. Changes made

Implementation commit:
`153d3537922062c902d6d1247882c6271052a981`

Archived audit documents commit:
`86d25ea429216bfc929643bece0f5931c23d53b2`

The commit that adds this report and
`CHECKPOINT_COMPATIBILITY_VALIDATION.md` is the report commit on the same
branch.

### Explicit conditioning declarations

- `src/cryptovit/models/registry.py`
  - Added `KEY_CONDITIONING_METHODS` and
    `conditioning_record_for_family()`:
    - `vit_standard` -> `none`
    - `cryptovit_legacy` -> `legacy_repeated_digest`
    - `cryptovit_research` -> `canonical` with
      `representation_version = cryptovit-key-conditioning-v1`
  - Added `validate_conditioning_provenance()` to check:
    - declared model family agrees with architecture family and expected
      requested family;
    - `key_contract` agrees with the family (`required` for research,
      `optional` for legacy, absent for Standard ViT);
    - canonical research records explicitly declare
      `model.key_conditioning`; missing or contradictory declarations fail;
    - a present legacy/standard declaration must agree with its family;
    - key-conditioned families require a valid recorded cipher scheme and an
      optional expected scheme must match exactly.
  - `assert_model_matches_provenance()` now also refuses a recorded family that
    differs from the rebuilt model family.
  - `load_checkpoint_with_provenance()` accepts optional `expected_family`,
    `expected_scheme` and `require_conditioning_declaration` checks.

- `src/cryptovit/evaluation/provenance.py`
  - New records from `build_model_provenance()` and
    `provenance_from_run_metadata()` include an explicit
    `model.key_conditioning` declaration derived from the model family.
  - Historical legacy metadata keeps its `optional` legacy contract. A
    `cryptovit_research` metadata record must declare `key_contract`; it is not
    defaulted to legacy.
  - `validate_run_provenance()` validates consistency without rewriting any
    stored field. Existing committed historical sidecars without a
    `key_conditioning` block remain readable, unmodified records.

### Inference service and API

- `src/cryptovit/inference/pipeline.py`
  - Variant D (`cryptovit_research`) now requires a provenance sidecar. It
    must validate against expected family `cryptovit_research`, expected
    service cipher scheme, explicit canonical conditioning declaration and
    `run.smoke == false`. It is checked against the built model before strict
    state-dict loading. Missing, malformed, ambiguous or incompatible
    provenance leaves D unloaded with a recorded load error.
  - Standard ViT variants A/B/C keep their existing loading behavior,
    including sidecar-less checkpoints with `provenance_verified: false`. If a
    sidecar is present, it must still describe `vit_standard`.
  - Added explicit legacy compatibility path `D_LEGACY` (aliases
    `LEGACY_D`, `D-LEGACY`), stored under
    `ablation/variant_D_LEGACY/checkpoints`. It requires a
    `cryptovit_legacy` sidecar, loads `CryptoViT(key_contract="optional")` and
    conditions with `legacy_key_to_embedding`. It is never selected by default,
    is not used by `/compare`, and its responses warn that it is not canonical
    variant D.
  - Response schema adds `key_conditioning_method`: `canonical` for D, `none`
    for A/B/C, `legacy_repeated_digest` only for `D_LEGACY`.
  - Provenance checks are integrity/consistency checks; responses keep
    `ciphertext_authenticated: false` and make no authentication claim.

- `api/main.py`
  - Key-required and expected-fingerprint checks recognize explicit
    `D_LEGACY` as key-conditioned while keeping D fail-closed.
  - `docs/API.md` documents the fail-closed D provenance rule, conditioning
    field and explicit `D_LEGACY` path.

### Documentation archive

The four reviewed historical documents were moved under `docs/archive/audits/`
with SHA-256 values recorded in `docs/archive/audits/README.md`:

- `CHECKPOINT_COMPATIBILITY_AUDIT.md`
- `HISTORICAL_ARTIFACT_INVENTORY.md`
- `HISTORICAL_RESULTS_REPRODUCIBILITY.md`
- `RESEARCH_TRAINING_RECOMMENDATION.md`

## 3. Compatibility behavior

| Requested variant | Checkpoint recorded as | Result |
|---|---|---|
| D | `cryptovit_research`, canonical declaration, matching scheme, `smoke=false` | Loads; strict model/provenance validation; `provenance_verified=true` |
| D | `cryptovit_legacy` (even with identical shapes) | Rejected; D stays unloaded |
| D | no sidecar / malformed JSON / missing declaration / contradictory family / wrong scheme / smoke | Rejected; fails closed |
| D | Standard ViT checkpoint | Rejected (existing shape/family checks) |
| D_LEGACY | `cryptovit_legacy`, valid legacy sidecar (declaration may be omitted), matching scheme | Loads only on explicit legacy path; legacy embedding; warning returned |
| D_LEGACY | canonical research checkpoint | Rejected |
| A/B/C | Standard ViT checkpoint with or without sidecar | Unchanged; valid Standard ViT loading works |
| A/B/C | sidecar declaring non-`vit_standard` family | Rejected when sidecar is present |

No record or checkpoint is rewritten. Existing legacy sidecars without
`model.key_conditioning` are accepted only by the explicit legacy path (or
registry inspection) and are not converted to canonical records.

## 4. Tests added and updated

- Added `tests/unit/test_checkpoint_compatibility.py` with small 96 px
  fixtures and FastAPI `TestClient` requests covering:
  - legacy checkpoint rejected under canonical D;
  - valid canonical D load and prediction;
  - Standard ViT load with and without sidecar;
  - missing sidecar, malformed JSON, missing declaration, contradictory
    family, wrong conditioning method, scheme mismatch and smoke-run rejection;
  - explicit legacy path loading a historical-style sidecar without rewriting
    its record;
  - canonical checkpoint rejected on the explicit legacy path;
  - registry-level guard equivalence;
  - API success for canonical D, rejection of legacy-under-D with `503`,
    success for explicit `D_LEGACY`, and unaffected Standard ViT API request;
  - artefact-gated read-only check of the real historical fixed-key checkpoint
    through the explicit legacy path.
- Updated `tests/unit/test_api_workflow.py` to give its synthetic D fixture a
  valid canonical sidecar instead of relying on sidecar-less D loading.

## 5. Verification summary

- `ruff check .`: pass.
- `ruff format --check .`: 166 files formatted.
- P2–P9 regression set (20 P7/P6 modules plus new compatibility tests and API
  suites): 523 tests, 0 failures, 0 errors, 0 skipped.
- Full suite: 718 tests, 0 failures, 0 errors, 0 skipped.
- All 13 committed historical provenance sidecars still read and strict-load
  through the registry read-only (13/13 validated).
- Original worktree remained at `b5f6392` with the pre-existing 73 status
  entries unchanged.

Detailed commands and results are in `CHECKPOINT_COMPATIBILITY_VALIDATION.md`.

## 6. Review and subagents

No coding-review or QA subagent tool is available in this environment (only a
web-research agent is exposed). Provenance design review, implementation
review and independent QA were done through direct code inspection, separate
verification scripts and the focused/full test runs; no subagent review is
claimed.

## 7. Remaining limitations

- No canonical variant D checkpoint exists in this tree; canonical D loading is
  verified with synthetic fixtures and the real legacy checkpoint is verified
  only on the explicit `D_LEGACY` path.
- DermaMNIST/MedMix historical checkpoints remain absent; their compatibility
  cannot be tested until recovered.
- Provenance verification proves recorded consistency and checkpoint file
  integrity only; it is not cryptographic authentication of a checkpoint or
  ciphertext.
- No training, conversion, dataset change, encryption change or frontend work
  was performed.
