# CryptoViT Unified Branch

This worktree combines two research studies on one codebase:

1. **CIFAR-10 cipher study (demo branch)** - chaos-based image encryption
   schemes (`v1`, `v2`, `block<N>`, `cv_chaos_v3`) and encrypted-image
   classifiers (variants `A`, `B`, `C`, `D`) at 96x96 input.
2. **MedMNIST medical study (onanjan branch)** - DermaMNIST and MedMix
   classification, privacy-mode API and dashboard workflow.

The integration was done in stages P2-P9. The research modules, historical
checkpoints and historical result documents are preserved; no cipher maths,
training run, dataset or checkpoint was regenerated during integration.

> Research prototype. Not a medical device and not for clinical use. None of the
> encryption schemes is a replacement for a standard cipher such as AES.

## Architecture

| Area | Module | Role |
|---|---|---|
| Cipher facade | `src/cryptovit/crypto/` | Names and validates every scheme; adapts all schemes behind one interface without changing cipher maths |
| Chaos v3 | `src/cryptovit/crypto/chaos_v3/` | Ported generator, key schedule and transform; 96x96x3 geometry with explicit nonce (`split_id`, `index`) |
| Datasets and specs | `src/cryptovit/datasets/` | Dataset loaders, input-spec registry and precomputed encrypted manifest checks |
| Models | `src/cryptovit/models/` | Standard ViT, CryptoPatchEmbedding, CryptoViT and canonical key conditioning; model registry and families |
| Provenance | `src/cryptovit/evaluation/provenance.py`, `provenance/` | Checkpoint sidecars, SHA-256 verification, comparability guard and experiment index |
| Inference | `src/cryptovit/inference/pipeline.py` | Loads variants, privacy modes, key binding, warnings for untrained or unverified models |
| API | `api/main.py` | FastAPI backend exposing availability, encryption, decryption, classification, comparison, results and provenance |

## Backend workflows

Start the API from the unified worktree with the declared environment:

```bash
CRYPTOVIT_CONFIG=cifar10_96 \
CRYPTOVIT_EXPERIMENTS=experiments \
CRYPTOVIT_DEVICE=cpu \
CRYPTOVIT_PRIVACY_MODE=ciphertext_only \
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Supported workflows and routes:

| Workflow | Route(s) | Notes |
|---|---|---|
| Check system and model availability | `GET /health`, `GET /model_info`, `GET /schemes` | Reports loaded, trained, checkpoint, load error and provenance verification per variant; lists supported schemes |
| Encrypt an uploaded image | `POST /encrypt` | Supports `v1`, `v2`, `block<N>` and `cv_chaos_v3` (the last requires 96x96x3 and `split_id`/`index`) |
| Decrypt and verify recovery | `POST /decrypt` | Exact recovery with the right key/scheme; wrong key returns a different image and never claims authentication |
| Classify plaintext | `POST /predict_plaintext` | Variant `A` (Standard ViT); upload resized to the dataset native size |
| Classify ciphertext | `POST /predict_ciphertext`, `POST /predict` | Variant `D` (CryptoViT) needs an actual key for conditioning; `B`/`C` are keyless. Explicit variants are never substituted |
| Key-condition experiments | `POST /predict_ciphertext` fields | `expected_key_fingerprint`, `allow_key_mismatch`, `training_key_fingerprints`, roles `correct`/`wrong`/`unseen`/`unverified`; `ciphertext_authenticated` is always `false` |
| Inspect metadata and provenance | `GET /experiments`, `GET /experiments/{name}`, `GET /model_info` | Reads validated sidecars under `provenance/`; prediction responses include checkpoint, `provenance_verified` and `warnings` |
| Compare saved results | `GET /results` | Returns only existing validated `result_<variant>.json` rows under the configured experiments directory; `404` when none exist |
| Live variant comparison | `POST /compare` | Per-request live predictions from loaded models with warnings for untrained/unverified models; not a saved benchmark table |

Privacy modes:

- `ciphertext_only` (default): the server does not encrypt for `/predict`; it
  refuses `encrypt_first=true`. Variant `D` still needs the request key for
  key conditioning.
- `server_encrypts`: `/predict` with `encrypt_first=true` encrypts the upload on
  the server before classification.

The API never returns or logs a raw key or a full SHA-256 key digest. It returns
at most the 16-hex key fingerprint.

## Checkpoint availability and limitations

- The unified worktree does not contain a trained canonical CryptoViT variant
  `D` checkpoint. The historical CryptoViT checkpoint uses the legacy
  repeated-hash conditioning and is not valid for the canonical conditioning
  contract; a new training run is outside P9.
- Variants `A` and `D` are still loaded as untrained models when no checkpoint
  is found, so existing API tests keep their documented behaviour. Responses
  report `trained=false`, `provenance_verified=false` and a warning; they do
  not claim a validated result.
- Variants `B` and `C` without a checkpoint are reported as not loaded and
  return `503`.
- `GET /results` returns `404` until actual saved results exist. `/compare`
  marks every untrained or unverified model with warnings.
- No model is trained, no dataset is regenerated and no historical checkpoint
  is modified during P9.

## Evidence and traceability

- Checkpoint provenance sidecars and SHA-256 hashes live under `provenance/`.
  For example, `provenance/standard_vit_cifar10_improvement_20261024/checkpoints/`
  contains the recorded Standard ViT metrics and checkpoint hash used for the
  real plaintext smoke check.
- Historical artifact hashes are recorded in `STAGE0_ARTIFACT_INVENTORY.csv` and
  the stage-0 evidence reports.
- The medical study result tables remain in `docs/RESULTS.md`, `docs/SECURITY.md`
  and `docs/ATTACKS.md`; those numbers are not rewritten by the unified branch.
- Demo audit documents are preserved read-only under `docs/archive/audits/`.
- Integration stage evidence is in `P2_...` through `P9_...` reports and
  `UNIFIED_INTEGRATION_PLAN.md`.

## Development and CI

```bash
ruff check .
ruff format --check .
pytest
```

CI runs lint and the full test suite on Ubuntu and Windows with Python 3.10
and 3.12 (`.github/workflows/ci.yml`). Tests use small fixtures and do not
download datasets; artifact-gated tests skip with an explicit reason when the
read-only historical checkpoint is absent.
