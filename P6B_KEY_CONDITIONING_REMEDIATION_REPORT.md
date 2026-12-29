# P6-B — KEY-CONDITIONING REMEDIATION REPORT

Date: 2026-12-18. Worktree `CryptoVIT-unified`, branch `feature/cryptovit-unified`,
HEAD `eea10c4`. No training, no encryption change, no checkpoint change, no commit.

This report records the P6-B correction of the P6 audit findings F1-F4. Labels:
VERIFIED (ran or measured here), IMPLEMENTED (written here), HISTORICAL, PENDING.

---

## 1. Audit findings and status

| Finding | Severity | Status | Evidence |
|---|---|---|---|
| F1 no binding between key embedding and actual encryption key | MAJOR | RESOLVED for the strict research path | `CryptoViT(key_contract="required")` accepts only `KeyConditioning` from `derive_key_conditioning`; raw tensors raise. Dataset and inference bind the conditioning to the trusted ciphertext key fingerprint. See sections 3, 4 and 8. |
| F2 inference silently falls back to the training key | MAJOR | RESOLVED | `inference/pipeline.py` no longer contains `key or self.train_key`. Variant D is built with `key_contract="required"`. A missing or blank request key raises `ValueError`. |
| F3 embedding is not derived from the cipher key schedule | MAJOR | RESOLVED | `key_schedule_root` reuses the established schedule root per scheme; the embedding is a domain-separated expansion of that root. See section 2. |
| F4 empty or whitespace-only key accepted | MINOR | RESOLVED | `derive_key_embedding`, `derive_key_conditioning`, `key_to_embedding` and the legacy helper reject empty and whitespace-only `str`/`bytes` keys. |

Related P6 minor findings:

- F5 (digest repeated eight times): IMPROVED. The 256 values now come from
  eight domain-separated SHA-256 counter blocks, not from one repeated digest.
- F6 (224 px parameter count typo in the old P6 report): unchanged historical
  text; not part of P6-B.
- F7 (stale `use_patch_permutation` metadata): unchanged; no historical
  provenance claim was rewritten.
- F8 (model output does not record the key used): PARTLY ADDRESSED. The input is
  now a bound `KeyConditioning` carrying the scheme and fingerprint, and the
  evaluation interface classifies correct/wrong/unseen conditions from actual
  keys. The model output tensor still does not carry key metadata.
- F9 (no 224 px DermaMNIST checkpoint): unchanged, PENDING for the owner.

---

## 2. Canonical key representation

New module: `src/cryptovit/models/key_conditioning.py` (IMPLEMENTED, VERIFIED).

### 2.1 Scheme roots reused from the existing cipher code

The cipher modules were inspected, not changed. Each scheme has a different
established key schedule:

| Scheme | Established schedule | Canonical root used here |
|---|---|---|
| `v1`, `v2` | `KeyGenerator`: `SHA-256(key + b"perm")` and `SHA-256(key + b"diff")` | `SHA-256(key + b"perm")` (perm schedule seed) |
| `block<N>` | `derive_block_streams`: `SHA-256(key + b"block")` | `SHA-256(key + b"block")` |
| `cv_chaos_v3` | `key_schedule.derive_root`: `SHA-256(b"CryptoViT/v3/root" \|\| key)` | the existing `derive_root` function, called directly |

`v1` and `v2` use the same `KeyGenerator` seeds; the scheme name is bound into
the model derivation, so the two schemes still produce different model inputs.
For `v1`/`v2` the `diff` seed is not an extra input; the key is deterministic
and the root is collision resistant, so the perm seed identifies the key.
This choice is recorded so it is not mistaken for a new cipher rule.

### 2.2 Domain-separated model embedding

```
block_i = SHA-256(
    b"CryptoViT/model/key-conditioning/v1" || 0x00 ||
    scheme_utf8 || 0x00 || canonical_root || uint32be(i)
)
embedding[0, j] = byte_j / 127.5 - 1.0     # float32, range [-1, 1]
```

- Output shape: `(1, embed_dim)`; default and checkpoints use 256.
- Pure `hashlib` and deterministic float arithmetic. Same key, scheme and
  dimension give the same bits across processes and machines (VERIFIED by a
  test that recomputes the formula independently).
- Different valid keys give different embeddings in the tested cases.
- `str` and its UTF-8 `bytes` are the same key (VERIFIED).
- Empty, whitespace-only and non-`str`/bytes keys are rejected before hashing.
- The raw key is never stored in the conditioning object, logged, written to
  any checkpoint metadata or returned by the report/CLI.
- The legacy `SHA-256(key)` repeated digest remains only in the explicitly
  named `KeyAwarePositionalEncoding.legacy_key_to_embedding` helper.

### 2.3 `KeyConditioning` object

`derive_key_conditioning(key, scheme, embed_dim, expected_fingerprint=None)`
returns a frozen `KeyConditioning`:

- `embedding`: float32 tensor, shape `(rows, embed_dim)`;
- `scheme`: validated cipher scheme (`v1`, `v2`, `block<N>`, `cv_chaos_v3`);
- `key_fingerprint`: established 16-hex fingerprint from
  `cryptovit.crypto.facade.key_fingerprint` (first 16 hex of SHA-256);
- `embed_dim`;
- `representation_version = "cryptovit-key-conditioning-v1"`.

For a batch, `merge_conditionings` / `collate_key_conditioned_batch` stack rows
and keep one fingerprint per row (or one shared fingerprint when all rows share
a key). The batch keeps the image order.

`verify_key_conditioning(conditioning, key=..., expected_fingerprint=...,
scheme=..., embed_dim=..., device=...)` checks the structure, and when a key is
given recomputes the fingerprint and embedding and requires exact equality.
`derive_key_conditioning(..., expected_fingerprint=...)` rejects a key that does
not match a trusted ciphertext identity before any model call.

---

## 3. Strict and legacy contracts

`CryptoViT` keeps `KEY_CONTRACTS = ("optional", "required")`:

| Contract | Missing key | Raw tensor key | `KeyConditioning` | Who uses it |
|---|---|---|---|---|
| `required` (P6-B research path) | `ValueError` | `ValueError`: unsupported representation | validated and used | `cryptovit_research`, inference variant D, training script, P6-B tests |
| `optional` (explicit legacy path) | positional table only | accepted with all shape/dtype/finite/device checks | validated and used | historical `cryptovit` checkpoints and legacy tests |

Model selection is unambiguous:

- `registry.MODEL_FAMILIES["cryptovit_legacy"]` -> model name `cryptovit`,
  `key_contract="optional"`.
- `registry.MODEL_FAMILIES["cryptovit_research"]` -> model name
  `cryptovit_research`, `key_contract="required"`.
- `build_cryptovit` refuses `cryptovit_research` with any contract other than
  `required`.
- `build_from_architecture` refuses a required-family record whose recorded
  `key_contract` is not `required`.
- Standard ViT is untouched: `VisionTransformer.forward(self, x)` has no key
  argument and no key-conditioning parameters.

---

## 4. Key-to-image correspondence and training data flow

### 4.1 End-to-end flow

```
actual encryption key
  -> scheme root (established cipher schedule)
  -> domain-separated 256-value embedding
  -> KeyConditioning (embedding + scheme + 16-hex fingerprint)
  -> CryptoViT.forward(x, key_embedding=KeyConditioning)
  -> KeyAwarePositionalEncoding -> key_mlp -> additive positional offset
  -> transformer blocks -> head
```

### 4.2 Dataset and trainer

- `PrecomputedEncryptedCIFAR` now names its scheme from `encryption.scheme` or
  from the exact recorded `v1` pipeline. An unknown manifest is an error.
- The key ring is built with `key_conditioning_ring`. Each supplied key must
  match the `key_id -> fingerprint` recorded in the manifest. A wrong key is
  rejected at dataset load, not accepted as an arbitrary vector.
- Each item returns `(image_tensor, label, KeyConditioning)` for the exact
  `key_ids.npy` entry of that image. The index order is unchanged.
- Held-out splits (`test_unseen_key<k>`) take the fingerprint from
  `held_out_test_sets` in the manifest, not from training `key_ids`.
- `collate_key_conditioned_batch` stacks per-sample embeddings in sample order.
  A batch can contain multiple keys; no row is reused or shared across rows.
- `Trainer` moves a `KeyConditioning` to the device without changing its
  identity. A strict model raises if the batch has no key and no fixed key; the
  trainer does not catch it.
- `evaluation/batch_compat.py` moves per-batch `KeyConditioning` objects and
  keeps the unchanged `evaluation/metrics.py` calculation.
- `scripts/train_cryptovit.py` now uses `cryptovit_research` (`required`), the
  canonical derivation, the key collate function and `evaluate_model_batched`.
  It was not run; P6-B forbids training.

### 4.3 Inference

- `build_variant_model("D", cfg)` builds `CryptoViT(..., key_contract="required")`.
- `ClassifierService._classify` for variant D:
  - rejects `None`, empty and whitespace-only keys with an explicit error;
  - derives `KeyConditioning` from the request key and `self.scheme`;
  - when `expected_key_fingerprint` is supplied (new optional argument), rejects
    a key that does not match it;
  - never uses `self.train_key` for model conditioning. `train_key` remains only
    for encrypted-image normalisation statistics.
- `_classify` for variants A/B/C still runs without a key, as before.
- `predict_encrypted` keeps the existing signature and adds optional
  `expected_key_fingerprint`. A keyless request for variant D raises before
  inference.

### 4.4 Evaluation conditions

New module `src/cryptovit/evaluation/key_conditions.py` (IMPLEMENTED, VERIFIED):

`make_key_condition(key, ciphertext_key_fingerprint, training_key_fingerprints,
scheme, embed_dim)` accepts only actual `str`/`bytes` key material and returns:

- `role="correct"` when the actual key fingerprint equals the trusted
  ciphertext fingerprint;
- `role="wrong"` when it is a different key in the training-key set;
- `role="unseen"` when it is not in the training-key set and is not the
  ciphertext key.

It rejects a `KeyConditioning`, a tensor, an embedding or `None` as input. An
arbitrary embedding therefore cannot be labelled a verified correct key.
`verify_key_condition` re-derives from the key when given and checks role
consistency.

---

## 5. Trusted key identity from ciphertext

Established metadata inspected:

- `crypto.facade.CipherText.metadata["key_fingerprint"]`: 16-hex SHA-256 of the
  key bytes (VERIFIED in facade code).
- Core `encryption.encrypt` metadata: full `key_hash` (SHA-256 hex).
- Precomputed dataset manifest: `key_policy.key_ids[*].fingerprint` and
  `held_out_test_sets[*].fingerprint`, plus per-sample `key_ids.npy`.
- `crypto.streams.key_fingerprint`: same 16-hex convention.

Binding limit, stated plainly: a model forward pass cannot prove which key
encrypted an arbitrary ciphertext. The binding comes from trusted metadata:
the dataset manifest or facade metadata is compared with the caller's actual
key before `KeyConditioning` is created. A raw ciphertext array has no embedded
key identity. For server-side encryption the key is known; for client-side
ciphertext the caller or external system must provide the expected fingerprint.
The current API `/predict_ciphertext` has no key/fingerprint field and now fails
explicitly for key-conditioned variant D without a key. No API was changed in
P6-B.

Also stated: a Python caller could construct or alter a `KeyConditioning`
dataclass directly. Structure is validated, and `verify_key_conditioning(key=...)`
detects any mismatch against the actual key; the strict model itself does not
hold the key and cannot independently re-run that check. Callers must derive the
object from the actual key at the trust boundary.

---

## 6. Architecture and historical artifacts

- No cipher algorithm, ciphertext format, patch geometry, positional embedding
  shape, class head or transformer block changed.
- Standard ViT (`models/vit.py`) is unchanged.
- No `.pt` file was opened for writing, regenerated or deleted.
- The 13 provenance sidecars still verify: 13 checked, 0 failed.
- No historical experiment, run metadata, manifest or dataset was modified.
- No dependency was installed or downloaded.

### Checkpoint compatibility

| Item | Result |
|---|---|
| State-dict shape | UNCHANGED. All 13 existing checkpoints load `strict=True` as before (VERIFIED by sidecar verification). |
| Legacy `cryptovit` checkpoint (optional contract) | Loads with 3,042,634 parameters, 37 tokens, no missing/unexpected keys; forward works with legacy raw tensors or with `KeyConditioning` (VERIFIED). |
| Same weights under `required` contract | Rebuilt with `key_contract="required"` and loaded `strict=True` with no shape change; forward with `KeyConditioning` returns finite `(2, 10)` logits (VERIFIED). |
| Key-conditioning behaviour of historical weights | NOT equivalent under the new canonical embedding. Historical weights were trained on the old repeated `SHA-256(key)` embedding. New canonical derivation changes the numerical input. Loadable state dict does not mean the old key-conditioning result reproduces. Use the explicitly legacy optional interface and `legacy_key_to_embedding` only for historical reproduction; a new training run is required for the canonical representation. |
| Standard ViT checkpoints | Unaffected. |

No accuracy change is claimed. No training was run.

---

## 7. Remaining limitations

1. The model cannot independently identify the key from arbitrary ciphertext; it
   relies on trusted ciphertext metadata fingerprints (section 5).
2. A forged `KeyConditioning` can be created in Python; use
   `derive_key_conditioning`/`verify_key_conditioning(key=...)` at the boundary.
3. `v1`/`v2` have two schedule seeds; this design uses the perm seed as the
   canonical root and binds the scheme name into the model domain.
4. Historical CryptoViT checkpoints are state-dict compatible but were trained
   with the legacy embedding; canonical conditioning needs a new training run.
5. The 224 px DermaMNIST checkpoint is still absent (F9, PENDING).
6. The model output tensor still does not record which key was used (F8 part).
7. The 12 `medmnist` environment failures remain red (decision D3).
8. P7 API work is not started. Only one P7 test expectation was updated because
   F2 intentionally removes the fallback it asserted; no API code changed.

P6-B stops here. P7 starts only with explicit owner approval.
