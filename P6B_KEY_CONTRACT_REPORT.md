# P6-B — KEY CONTRACT REPORT

Date: 2026-12-18. Worktree `CryptoVIT-unified`, HEAD `eea10c4`.
Evidence labels: VERIFIED, IMPLEMENTED, HISTORICAL, DEFERRED, PENDING.

---

## 1. Interface

### Derivation

```python
from cryptovit.models.key_conditioning import (
    derive_key_conditioning, derive_key_embedding,
    key_schedule_root, verify_key_conditioning,
)

conditioning = derive_key_conditioning(
    key,                      # str | bytes, non-empty, non-whitespace
    scheme="v1",              # v1, v2, block<N>, cv_chaos_v3
    embed_dim=256,
    expected_fingerprint=None # trusted ciphertext 16-hex fingerprint
)
model(images, key_embedding=conditioning)   # key_contract="required"
```

### Accepted key inputs for derivation

| Input | Result |
|---|---|
| non-empty `str` | accepted; UTF-8 bytes |
| non-empty `bytes` / `bytearray` | accepted |
| `""`, `"   "`, `b""`, `b" \t\n"` | `ValueError: key must not be empty or whitespace-only` |
| `None` | `ValueError: key must not be None` |
| other type | `TypeError: key must be str or bytes` |
| unknown scheme | `KeyConditioningError` |
| `embed_dim <= 0`, `bool`, non-int | `ValueError` / `TypeError` |
| `expected_fingerprint` not 16 lowercase hex | `KeyConditioningError` |
| key fingerprint mismatch | `KeyConditioningError` |

### `KeyConditioning`

| Field | Meaning |
|---|---|
| `embedding` | float32 `(rows, embed_dim)` |
| `scheme` | validated scheme identifier |
| `key_fingerprint` | 16-hex established fingerprint; str or tuple per row |
| `embed_dim` | positive int |
| `representation_version` | `"cryptovit-key-conditioning-v1"` |

`validate_conditioning` rejects wrong type, wrong version, unknown scheme,
non-tensor or non-2D embedding, wrong width, zero rows, wrong dtype, non-finite
values and malformed fingerprints.

### `CryptoViT.forward(x, key_embedding=None)`

| `key_contract` | `key_embedding=None` | raw `torch.Tensor` | `KeyConditioning` |
|---|---|---|---|
| `required` (research) | `ValueError: requires a key_embedding` | `ValueError: requires ... KeyConditioning` | accepted after structure/dtype/device/batch checks |
| `optional` (legacy) | positional table only | accepted after shape/dtype/finite/device checks | accepted after the same checks |

`get_features` uses the same validation path. Wrong image geometry still raises
`ValueError` with "Do not resize silently".

---

## 2. Model families

| Family | Model name | Class | Key conditioning | Contract |
|---|---|---|---|---|
| `vit_standard` | `vit_tiny`, `vit_small`, `vit_base` | `VisionTransformer` | none; no key argument | not applicable |
| `cryptovit_legacy` | `cryptovit` | `CryptoViT` | positional offset | `optional` |
| `cryptovit_research` | `cryptovit_research` | `CryptoViT` | positional offset | `required` |

- `build_cryptovit` refuses `cryptovit_research` with any contract other than
  `required`.
- `build_from_architecture` refuses a required family with a non-required
  recorded contract.
- `family_for_model_name` never guesses; unknown names raise.
- Standard ViT has no key argument; a keyword call raises `TypeError` (tested).

---

## 3. Training and inference data flow

```
key string/bytes + scheme
  -> key_schedule_root (v1/v2 perm seed, block seed, or cv_chaos_v3 derive_root)
  -> domain-separated 256-value embedding
  -> KeyConditioning(scheme, fingerprint, embedding)
  -> CryptoViT.forward
```

### Dataset

- `PrecomputedEncryptedCIFAR` reads `encryption.scheme`; if absent it accepts
  only the exact recorded `v1` pipeline. Otherwise it raises.
- It verifies every supplied `key_id` against the manifest fingerprint using
  `derive_key_conditioning(..., expected_fingerprint=...)`.
- A dataset item is `(image, label, KeyConditioning)` for that sample's
  `key_ids.npy` entry.
- A held-out split uses its own `held_out_test_sets` fingerprint.
- DataLoader collate: `collate_key_conditioned_batch`.
- A batch with two keys pairs row 0 with image 0 and row 1 with image 1; tested.

### Trainer and evaluator

- `Trainer` moves `KeyConditioning` to the device and passes the batch key; a
  fixed key is used only when a batch has no key.
- A strict model raises on a missing key; the trainer does not catch it.
- The key MLP receives gradients and its weights change in a one-epoch test;
  tested.
- `evaluate_model_batched` routes per-batch and fixed `KeyConditioning`; the
  metric code in `evaluation/metrics.py` is unchanged.

### Inference

- Variant D uses `key_contract="required"`.
- No `key or self.train_key` path exists (VERIFIED by source search).
- Missing, empty or whitespace key for variant D raises:
  "Variant D requires an actual encryption key; no fallback ...".
- `expected_key_fingerprint` is optional; when given, a mismatching key fails.
- `train_key` is used only for encrypted-image normalisation statistics.
- Variants A/B/C are unchanged and still work without a key.

---

## 4. Correct, wrong and unseen evaluation conditions

`cryptovit.evaluation.key_conditions.make_key_condition`:

| Key supplied | Relative to trusted ciphertext fingerprint and training set | Role |
|---|---|---|
| actual ciphertext key | equals ciphertext fingerprint | `correct` |
| different training key | not equal ciphertext, in training set | `wrong` |
| key not in training set | not equal ciphertext, not in training set | `unseen` |

- Only actual `str`/`bytes` keys are accepted. Tensors, embeddings,
  `KeyConditioning` objects and `None` are rejected with `TypeError`.
- `verify_key_condition` re-derives with the key when given and checks that the
  role agrees with the fingerprints.
- An unseen key is excluded from `training_key_fingerprints` by construction;
  the test checks membership is false.

---

## 5. Legacy isolation

| Legacy item | Where | Status |
|---|---|---|
| `key_contract="optional"` | `CryptoViT` constructor, `cryptovit` model name | explicit legacy path; raw tensors and keyless forward allowed |
| `legacy_key_to_embedding` | `KeyAwarePositionalEncoding` | old repeated SHA-256 helper; rejects blank keys; not used by research path |
| raw tensor with `required` | `CryptoViT` | rejected with explicit unsupported-representation error |

The research path (`cryptovit_research`, variant D, training script, P6-B
tests) uses `required`. Historical checkpoints keep loading through the legacy
`optional` contract recorded in their provenance.

---

## 6. Checkpoint compatibility

| Check | Result |
|---|---|
| State-dict keys and shapes | unchanged; no constructor parameter was added to `CryptoViT` in P6-B |
| 13 historical sidecars | `--verify`: 13 checked, 0 failed |
| Fixed-key checkpoint, legacy contract | strict load, 3,042,634 params, 37 tokens, no missing/unexpected keys; forward works |
| Fixed-key weights under required contract | strict load succeeds; forward with `KeyConditioning` gives finite `(2, 10)` logits |
| Historical conditioning reproduction | requires explicit legacy embedding; canonical embedding changes conditioning input, so new research training is required for canonical results |

No accuracy or security claim follows from these checks.

---

## 7. Limits

- The model cannot prove which key encrypted an arbitrary ciphertext; trusted
  metadata fingerprints are required.
- A forged Python `KeyConditioning` is not prevented by the constructor; use
  `verify_key_conditioning(key=...)` at the trust boundary.
- `v1`/`v2` canonical root uses the established perm seed; the diff seed is
  derived from the same key.
- DermaMNIST 224 px checkpoint remains absent (PENDING).
- 12 known `medmnist` failures remain.
- P6-B made no API code change and started no P7 work.
