# CryptoViT Unified API (P7)

FastAPI backend for the unified CryptoViT branch. It exposes model readiness,
available encryption schemes, experiment provenance, image encryption and
decryption, plaintext and encrypted-image classification, variant comparison
and saved results. It is a research prototype and not a medical device.

Interactive schema: `GET /docs` (Swagger UI).

## Run

```bash
# from the unified worktree
CRYPTOVIT_CONFIG=cifar10_96 \
CRYPTOVIT_EXPERIMENTS=experiments \
CRYPTOVIT_DEVICE=cpu \
CRYPTOVIT_PRIVACY_MODE=ciphertext_only \
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Environment variables:

| Variable | Meaning |
|---|---|
| `CRYPTOVIT_CONFIG` | Comma-separated config names, e.g. `dermamnist,block2` |
| `CRYPTOVIT_EXPERIMENTS` | Experiments root; checkpoints are read from `<root>/ablation/variant_<X>/checkpoints` |
| `CRYPTOVIT_DEVICE` | `cpu`, `cuda` or an empty value for the config default |
| `CRYPTOVIT_VARIANT` | Preferred encrypted-image variant, default `D` |
| `CRYPTOVIT_PRIVACY_MODE` | `ciphertext_only` (default) or `server_encrypts` |
| `CRYPTOVIT_MAX_UPLOAD_BYTES` | Upload byte limit (default 10 MiB) |
| `CRYPTOVIT_MAX_IMAGE_PIXELS` | Decoded pixel limit (default 1,048,576) |
| `CRYPTOVIT_MAX_IMAGE_SIDE` | Maximum width or height (default 2048) |

An unknown `CRYPTOVIT_PRIVACY_MODE` fails startup; it is never replaced by the
default.

## Privacy modes

| Mode | `/predict` default (`encrypt_first=false`) | `/predict` with `encrypt_first=true` | `/predict_ciphertext` |
|---|---|---|---|
| `ciphertext_only` | Ciphertext input, allowed | `400` server-side encryption disabled | Ciphertext input, allowed |
| `server_encrypts` | Ciphertext input, allowed | Upload encrypted on the server, then classified | Ciphertext input, allowed |

The standalone `/encrypt` and `/compare` routes are explicit server-side
operations and stay available in both modes. They report `server_encrypted`
(in `/compare`) or return the encrypted image plus metadata (in `/encrypt`).

In `ciphertext_only` mode, variant `D` still needs the request key for key
conditioning. The key is not used to encrypt the input. Variants `B` and `C`
run without a key. The training key is never used as a fallback in any mode.

## Key handling

- Required keys are form fields. A missing, empty or whitespace-only key
  returns `400`.
- The raw key and the full SHA-256 digest of a key are never logged or returned.
- Responses carry at most the established 16-hex fingerprint
  (`key_fingerprint`; `/encrypt` also uses it in `key_hash` and the
  `X-Encryption-KeyHash` header).
- The API never substitutes a key, model variant or encryption scheme.

## Routes

All `POST` routes take `multipart/form-data`.

### Information

| Route | Response |
|---|---|
| `GET /health` | Service status, device, dataset, class names, native `image_size`, `model_input_size`, `input_spec`, `encryption_scheme`, `privacy_mode`, `available_schemes`, loaded/trained flags and per-variant readiness, disclaimer |
| `GET /model_info` | Per-variant label, encrypted flag, `loaded`, `trained`, `checkpoint`, parameters, family, geometry, tokens, key contract, checkpoint provenance summary; legacy aliases `baseline_vit` and `cryptovit` |
| `GET /schemes` | Registered encryption schemes with availability, geometry, deterministic flag, nonce requirement, algorithm description and `service_scheme` |
| `GET /experiments` | Summaries from the committed provenance sidecars under `provenance/` |
| `GET /experiments/{name}` | Full validated provenance records for one experiment, or `404` |
| `GET /results` | Saved `result_<variant>.json` rows from `<experiments>/ablation`, or `404` when empty |
| `GET /metrics` | Metrics from the most recent `/encrypt` request, or `404` when empty |

### Encryption and decryption

#### `POST /encrypt`

| Field | Required | Meaning |
|---|---|---|
| `file` | yes | PNG or JPEG image |
| `key` | yes | Non-empty encryption key |
| `scheme` | no | Explicit scheme; default is the service scheme (`v1` unless configured) |
| `split_id`, `index` | for `cv_chaos_v3` | Per-image nonce identifiers; rejected for other schemes |
| `raw=true` (query) | no | Return `image/png` bytes instead of JSON |

`cv_chaos_v3` requires exactly `96x96x3` and is never resized. Other schemes
resize the upload to the dataset native size before encryption, as the demo
did; block schemes still reject a size not divisible by the block size.

JSON response (default):

```json
{
  "image_png_base64": "...",
  "metrics": {"entropy": {}, "histogram": {}, "image_shape": [28, 28, 3]},
  "image_shape": [28, 28, 3],
  "key_hash": "0123456789abcdef",
  "key_fingerprint": "0123456789abcdef",
  "scheme": "v1",
  "metadata": {
    "facade_version": "p3",
    "scheme": "v1",
    "scheme_family": "permute_diffuse",
    "shape": [28, 28, 3],
    "dtype": "uint8",
    "transient_steps": 1000,
    "deterministic": true,
    "requires_nonce": false,
    "key_fingerprint": "0123456789abcdef",
    "split_id": null,
    "index": null
  }
}
```

`raw=true` returns the encrypted PNG with `X-Encryption-KeyHash` and
`X-Encryption-Scheme` headers.

#### `POST /decrypt`

Fields: `file`, `key`, optional `scheme`, and `split_id`/`index` for
`cv_chaos_v3`. Returns `image/png` bytes. A wrong key or wrong scheme produces a
different image and still returns `200`; the stream cipher has no
authentication tag, so the response carries
`X-CryptoViT-Integrity: not-authenticated`. The API never claims that a
decryption succeeded cryptographically.

### Classification

#### Prediction response schema

All classification routes return the same top-level keys:

```json
{
  "variant": "D",
  "model": "CryptoViT: patch embedding + key-aware positions (encrypted image)",
  "trained": true,
  "provenance_verified": true,
  "key_conditioning_method": "canonical",
  "warnings": [],
  "checkpoint": "experiments/.../checkpoint_epoch0001_acc0.5000.pt",
  "dataset": "cifar10",
  "input_spec": "cifar10_96",
  "encryption_scheme": "v1",
  "privacy_mode": "ciphertext_only",
  "encrypted_input": true,
  "key_used": true,
  "key_fingerprint": "0123456789abcdef",
  "key_binding": {
    "role": "correct",
    "supplied_key_fingerprint": "0123456789abcdef",
    "expected_ciphertext_fingerprint": "0123456789abcdef",
    "trusted_metadata_supplied": true,
    "ciphertext_authenticated": false,
    "note": "A model forward pass cannot prove which key encrypted an arbitrary ciphertext. Key identity comes only from trusted metadata supplied by the caller or the server-side encryption operation."
  },
  "class_id": 3,
  "class_name": "cat",
  "confidence": 0.42,
  "logits": [0.1, 0.2],
  "top5": [{"class": "cat", "prob": 0.42}],
  "input_resolution": "96x96",
  "ciphertext_resolution": "32x32"
}
```

- `trained=false`, `checkpoint=null` means no checkpoint was found and an
  untrained model is serving the demo path. The API says so; it does not
  report such a model as trained.
- `provenance_verified` is `true` only when a sidecar provenance record was
  found next to the checkpoint, its recorded SHA-256 matches the checkpoint,
  and the record passed the model-family, key-conditioning and cipher-scheme
  compatibility checks. Provenance verification is integrity metadata; it is
  not cryptographic authentication of the checkpoint or ciphertext.
- Variant `D` fails closed: a checkpoint without a compatible sidecar declaring
  `cryptovit_research` + canonical key conditioning (`key_conditioning.method
  = canonical`) and the service cipher scheme is not loaded. Legacy
  `cryptovit_legacy` checkpoints are never accepted as canonical `D`.
- `key_conditioning_method` is `canonical` for variant `D`, `none` for
  `A`/`B`/`C`, and `legacy_repeated_digest` only for the explicit legacy
  compatibility path `D_LEGACY`.
- `warnings` lists explicit notices when a model is untrained, its checkpoint
  provenance is not verified, or the explicit legacy path is used. It is empty
  for a verified canonical checkpoint.
- `key_binding` is `null` for variants that do not use a key.
- `ciphertext_authenticated` is always `false`. The model cannot prove which
  key encrypted an arbitrary ciphertext.

#### `POST /predict_plaintext`

Field: `file`. Classifies with variant `A` (Standard ViT). The upload is
resized to the dataset native size and then to the model input size. Returns
`503` if variant `A` is not loaded.

#### `POST /predict_ciphertext`

| Field | Required | Meaning |
|---|---|---|
| `file` | yes | Ciphertext at the expected geometry (native size for `v1`/`v2`/`block<N>`, `96x96` for `cv_chaos_v3`) |
| `variant` | no | `B`, `C`, `D`, or the explicit legacy compatibility path `D_LEGACY`; default is the preferred variant (`D`). Never silently substituted when explicitly requested |
| `key` | for `D` | Actual key for key conditioning |
| `expected_key_fingerprint` | no | Trusted 16-hex ciphertext key fingerprint; only valid for `D` |
| `allow_key_mismatch` | no | `true` runs an explicit wrong/unseen-key experiment instead of returning `400` |
| `training_key_fingerprints` | no | Comma-separated 16-hex training fingerprints used to label `wrong` or `unseen` |

Ciphertext is never resized. A wrong size returns `400`. A missing/blank key for
variant `D` returns `400` with an explicit "no fallback" message. A requested
variant without a checkpoint returns `503`.

Correct, wrong and unseen-key conditions:

| Input | `key_binding.role` |
|---|---|
| Key matches `expected_key_fingerprint` | `correct` |
| Key differs, `allow_key_mismatch=false` | `400` |
| Key differs, `allow_key_mismatch=true`, key is in `training_key_fingerprints` | `wrong` |
| Key differs, `allow_key_mismatch=true`, key is not in `training_key_fingerprints` | `unseen` (or `wrong_or_unseen` when no training fingerprints were supplied) |
| No `expected_key_fingerprint` | `unverified` |

#### `POST /predict`

Compatibility alias for the same behavior. `encrypt_first` defaults to `false`
(ciphertext input). With `encrypt_first=true` the request is rejected with
`400` unless the service runs in `server_encrypts` mode. Additional fields:
`encrypt_first`, `split_id`, `index` (for `cv_chaos_v3` server encryption).

#### `POST /compare`

Fields: `file`, `key`, optional `scheme` (must equal the service scheme),
optional `split_id`/`index` for `cv_chaos_v3`. Encrypts the upload on the server
with the service scheme and classifies it with every loaded encrypted variant,
plus the plaintext baseline `A` when loaded. Response contains `plaintext`,
`encrypted`, `warnings`, `encryption_scheme`, `privacy_mode`,
`server_encrypted: true` and the 16-hex `key_fingerprint`. Each variant entry
uses the prediction schema above. `/compare` is per-request live inference;
saved benchmark results come only from `/results` and are absent (`404`) until
validated `result_<variant>.json` files exist.

## Validation and errors

| Status | Cause |
|---|---|
| `400` | Blank/missing key, unknown or blank scheme, scheme/geometries mismatch, wrong ciphertext size, malformed image, mismatch key condition, unsupported configuration |
| `404` | Unknown experiment, empty `/results`, empty `/metrics` |
| `413` | Upload byte or pixel/side limit exceeded |
| `415` | Format other than PNG/JPEG, animated image, unsupported channel mode |
| `422` | Malformed request parameters or missing required form fields |
| `503` | Service not initialised, plaintext model missing, requested model variant has no checkpoint or failed to load |
| `500` | Unexpected internal failure; generic `{"detail": "Internal server error."}`, no traceback or internal detail |

Error responses use `{"detail": "<message>"}`. Server logs contain no raw key
and no full key hash.

## Limitations

- A model forward pass cannot prove which key encrypted arbitrary ciphertext.
  Variant `D` uses the supplied key for conditioning; identity comes only from
  trusted metadata (`expected_key_fingerprint`) or from server-side encryption.
- In `ciphertext_only` mode, key-conditioned variant `D` still receives the
  key for conditioning. Keyless ciphertext classification is available only for
  variants `B` and `C`.
- Historical CryptoViT checkpoints were trained with the legacy repeated-hash
  embedding. They load only through the explicit `D_LEGACY` compatibility path
  (directory `ablation/variant_D_LEGACY/checkpoints` with a
  `cryptovit_legacy` sidecar); they are never canonical variant `D`, are not
  used by `/compare` or the default preference, and their results are not
  comparable to canonical runs. Canonical conditioning needs a new training
  run; no training is part of this change.
- A model without a checkpoint is reported as `trained=false`. The demo service
  still loads untrained variant `A` and `D` for the existing API tests; it does
  not claim they are trained.
- `cv_chaos_v3` supports encryption/decryption through the API with explicit
  `split_id`, `index` and `96x96x3` geometry. No trained classification
  checkpoint for it exists in this tree.
- `GET /metrics` returns the last `/encrypt` metrics for the process, not a
  per-client value.
- All schemes are research transforms. No confidentiality claim is made for
  any scheme; `block<N>` has no diffusion stage.
