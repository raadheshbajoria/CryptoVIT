# P6 — Independent Audit Report

Date: 2026-12-13.
Scope: audit only. No implementation change, no training, no commit, no push.
Worktree: `CryptoVIT-unified`.

Verdict: CONDITIONAL PASS.

---

## 1. Repository and Git state

| Item | Value |
|---|---|
| Unified worktree | `C:\Users\User\OneDrive\Desktop\Capstone Project\CryptoVIT-unified` |
| Unified branch | `feature/cryptovit-unified` |
| Unified HEAD | `eea10c49d92e600fd63f37377cb1068f6dd9da11` |
| Unified staged changes | 0 |
| Unified tracked modifications | 6 |
| Unified untracked entries | 62 |
| Original worktree | `C:\Users\User\OneDrive\Desktop\Capstone Project\CryptoVIT` |
| Original branch | `feature/cryptovit-review-demo` |
| Original HEAD | `b5f63921ca421e7fb5856db1d97857d3b933e305` |
| Original modified / untracked / staged | 23 / 35 / 0 |
| Original diff SHA-256 | `58388788930e372cd0efc86ae6c31854db67e0244a81a9987b9c5150f2cb5a5b` |

The unified tracked modifications are:
`configs/dermamnist.yaml`, `configs/medmix.yaml`, `src/cryptovit/datasets/__init__.py`,
`src/cryptovit/models/__init__.py`, `src/cryptovit/models/cryptovit.py`,
`src/cryptovit/training/trainer.py`.

The original worktree is unchanged: same HEAD, same diff SHA-256.

The preservation snapshot was re-hashed. Result: 35 rows, 0 mismatches, 0 missing.

---

## 2. Files inspected

P6 implementation:
- `src/cryptovit/models/cryptovit.py`
- `src/cryptovit/models/registry.py`
- `src/cryptovit/models/positional_encoding.py`
- `src/cryptovit/models/patch_embedding.py`
- `src/cryptovit/models/vit.py`
- `src/cryptovit/models/__init__.py`
- `src/cryptovit/training/trainer.py`
- `src/cryptovit/evaluation/provenance.py`
- `src/cryptovit/evaluation/batch_compat.py`
- `src/cryptovit/datasets/specs.py`
- `src/cryptovit/datasets/precomputed_encrypted.py`
- `src/cryptovit/inference/pipeline.py`
- `src/cryptovit/crypto/facade.py`
- `src/cryptovit/crypto/chaos_v3/key_schedule.py`

Tests:
- `tests/unit/test_model_contract.py`
- `tests/unit/test_cryptovit_key_contract.py`
- `tests/unit/test_trainer_key_embedding.py`
- `tests/unit/test_checkpoint_provenance.py`
- `tests/unit/test_comparability_guard.py`
- `tests/unit/test_trainer_provenance.py`
- `tests/unit/test_models.py`
- `tests/unit/test_vit.py`
- `tests/unit/test_input_specs.py`
- `tests/unit/test_precomputed_encrypted.py`
- `tests/unit/test_crypto_facade.py`
- `tests/unit/test_crypto_v1_compat.py`
- `tests/unit/test_encryption.py`

Reports:
- `P6_MODEL_CONTRACT_REPORT.md`
- `P6_MODEL_INTEGRATION_REPORT.md`
- `P6_VALIDATION_RESULTS.md`
- `P5_IMPLEMENTATION_REPORT.md`
- `P5_VALIDATION_RESULTS.md`
- `P5_PROVENANCE_REPORT.md`
- `UNIFIED_INTEGRATION_PLAN.md` (P6 section)
- `UNIFIED_ARCHITECTURE.md` (P6 implementation record)

Sidecars: 13 JSON files under `provenance/`.

---

## 3. Independent architecture verification

### 3.1 CryptoViT forward stages

`src/cryptovit/models/cryptovit.py:197` (`forward`) and `src/cryptovit/models/cryptovit.py:224` (`get_features`) do:

- validate images: rank 4 and size must equal the model size; a wrong size raises `ValueError` with "Do not resize silently" (`src/cryptovit/models/cryptovit.py:187`).
- validate the key embedding (`src/cryptovit/models/cryptovit.py:130`).
- patch embedding: `src/cryptovit/models/patch_embedding.py:38` (`CryptoPatchEmbedding`) has two 3x3 convolutions, each with BatchNorm2d and GELU, then a 16x16 convolution with stride 16.
- cls token is prepended.
- key-aware positional encoding: `src/cryptovit/models/positional_encoding.py:44`.
- four transformer blocks.
- LayerNorm and a linear classification head.

Measured facts (my own runs):

| Model | Image | Patch | Patches | Positions | Embed dim | Heads | Params |
|---|---|---|---|---|---|---|---|
| CryptoViT 96 | 96 | 16 | 36 | 37 | 96 | 3 | 3,042,634 |
| CryptoViT 224, 10 classes | 224 | 16 | 196 | 197 | 192 | 3 | 15,680,842 |
| CryptoViT 224, 7 classes | 224 | 16 | 196 | 197 | 192 | 3 | 15,680,263 |
| Standard ViT 96 | 96 | 16 | 36 | 37 | 96 | 3 | 525,994 |
| Standard ViT 224, 7 classes | 224 | 16 | 196 | 197 | 192 | 3 | 2,856,583 |

The CryptoViT key MLP holds 978,656 parameters (32.2% of the 96 px model).

Tensor shapes I measured:

- patch embedding output: `(B, 36, 96)` at 96 px.
- key MLP output before reshape: `(1, 37*96 = 3552)`.
- offset after the 0.1 scale: maximum absolute value about 0.0122.
- logits: `(B, num_classes)`, all finite.

Two transformer blocks use layer size 96, three heads, head dimension 32. The MLP ratio is 4, so the MLP hidden size is 384.

### 3.2 Standard ViT

`src/cryptovit/models/vit.py:156` (`VisionTransformer`). The forward takes only `(self, x)` (`src/cryptovit/models/vit.py:239`). The class has no key argument. The test `test_standard_vit_has_no_key_argument` in `tests/unit/test_model_contract.py` asserts that a call with `key_embedding=` raises TypeError.

I also checked that `src/cryptovit/models/vit.py` is not modified in the unified working tree. The file is not in the list of 6 tracked modifications. So the Standard ViT is unchanged.

### 3.3 Geometry and class compatibility

- 96 px: 37 positions, spec `cifar10_96`.
- 224 px: 197 positions, spec `cifar10_224` or `medmnist_224` or `medmix_224`.
- Class count comes from the head: 10 for CIFAR-10 models, 7 for the 224 px medical model.
- The 224 px geometry works in the code: a 224 px CryptoViT forward produced finite `(1, 10)` logits. A 224 px model with 7 classes rebuilds 2,856,583 parameters and 197 tokens.
- There is no 224 px checkpoint in either clone. The DermaMNIST 224 model is only rebuilt from the recorded architecture. So 224 px training is not validated by a real artifact.

### 3.4 Batch and device behaviour

- A batch of 4 with one shared key equals 4 single-image calls with that key: `allclose` passed.
- Per-sample keys (4 different keys) also equal the single-image calls: `allclose` passed.
- Both key MLP layers receive gradients (measured gradient sums: 41.66 and 47.62).
- The key MLP parameters all have `requires_grad=True`.
- CPU forward with batch 2 and a key gave finite logits. CUDA was not available on this machine, so no CUDA measurement was made here.

---

## 4. Key-to-embedding data flow

Question A1: Where does the 256-dimensional key embedding originate?

`src/cryptovit/models/positional_encoding.py:94` (`KeyAwarePositionalEncoding.key_to_embedding`). It takes a key string or bytes, computes `sha256(key)`, takes the digest bytes, maps each byte `b` to `b / 127.5 - 1.0`, and repeats the 32-byte digest to reach 256 values. The result is a `(1, 256)` float32 tensor.

The embedding enters the model only through the `key_embedding` argument of `CryptoViT.forward` and `get_features`.

Question A2: Is it derived from the actual encryption key?

At the experiment level yes. The fixed-key run documented the key `CryptoViT-2026-fixedkey-experiment-A`. Its fingerprint is `6b52c6404c3be9c1`, which matches the recorded fingerprint. The dataset key embedding equals `key_to_embedding(KEY)`. So the documented key reproduces the embedding.

Question A3: Is it a cryptographic hash, a learned table, an arbitrary tensor, or another mechanism?

It is a SHA-256 hash of the key string. It is not a learned table. Any caller can pass any tensor of the right width and shape. It is not bound to the ciphertext.

Question A4: Does the same key always give the same embedding?

Yes. I checked 2000 distinct keys: all 2000 embeddings were distinct. The same key gives the same embedding. The function is pure and uses no randomness.

Question A5: Do distinct keys give distinct embeddings?

In my test, 2000 of 2000 distinct. SHA-256 collisions are assumed impossible. However, the embedding is the 32-byte digest repeated 8 times. So the embedding has only 32 independent values. The repetition is a structural limit.

Question A6: Can the embedding be reproduced across processes and machines?

Yes. The function is pure Python and deterministic. It uses no random seed, no device, no library randomness.

Question A7: Is it compatible with the actual encryption key schedule?

No, in the strict sense. The cipher key schedule in `src/cryptovit/crypto/chaos_v3/key_schedule.py:105` derives the root key as `SHA-256(b"CryptoViT/v3/root" || key)`. The encryption key generator in `src/cryptovit/encryption/key_generator.py` uses `SHA-256(key + b"perm")` and `SHA-256(key + b"diff")`. The model embedding uses plain `SHA-256(key)`. The two derivations share the key but use different domain separation. They are not the same mapping. They only meet at the key fingerprint level.

Question A8: Can a key embedding be supplied that does not correspond to the key used to encrypt?

Yes. `CryptoViT._validate_key_embedding` checks rank, width, batch size, finiteness, dtype and device. It does not check that the tensor is the image of the actual key. I passed a random `(n, 256)` tensor with the correct shape. The model accepted it.

Data flow summary:

key string
-> key_to_embedding(key) -> (1, 256) tensor
-> CryptoViT.forward(x, key_embedding)
-> _validate_key_embedding
-> KeyAwarePositionalEncoding.forward -> key_mlp(key_embedding) -> (B, 37, 96), scaled by 0.1
-> added to x + pos_embed
-> blocks -> norm -> head

---

## 5. Correct, wrong and unseen keys

The tests use three embeddings built from three key strings: "training-key", "different-key", "never-trained-key". That is an interface property. It does not prove that the model uses the key usefully.

I ran a real evaluation on 1000 real ciphertext test samples from `data/encrypted/cryptovit_cifar10_v1`. The fixed-key checkpoint was loaded with its sidecar.

Results:

| Key used | Accuracy on 1000 samples |
|---|---|
| correct key (from the documented protocol key) | 0.3320 |
| wrong key ("CryptoViT-2026-fixedkey-experiment-B") | 0.3390 |
| random tensor of the right shape | 0.3340 |
| no key | 0.3360 |

On the first 200 samples, the wrong key changed argmax for 24 of 200 samples. The mean absolute logit difference was 0.112. So the key does change the logits. But it does not improve accuracy over the no-key baseline.

Conclusion: the key is connected to the output, but the measured effect is not enough to support a key-generalisation claim. This matches the historical negative result already recorded in the P6 reports.

Unseen keys: the multikey sidecar records two held-out test sets with key fingerprints. Their unseen-key evaluation numbers are not recorded in the sidecars.

---

## 6. Key-contract and fallback audit

Question 1: What happens when the key is absent?

For the default `key_contract="optional"`, `CryptoViT.forward` runs without the key and uses the learned positional table only. See `src/cryptovit/models/cryptovit.py:130` (the `None` path returns None for optional).

For `key_contract="required"`, a missing key raises ValueError. See `src/cryptovit/models/cryptovit.py:130`.

Question 2: What happens when the key is malformed?

The model rejects: not a tensor (TypeError), rank other than 1 or 2 (ValueError), wrong width (ValueError), wrong batch size (ValueError), NaN or Inf (ValueError), wrong dtype (ValueError), wrong device (ValueError).

Question 3: What happens when a key embedding is missing?

Same as question 1. Optional runs keyless.

Question 4: What happens when the key has the wrong shape?

Rejected with ValueError as listed above.

Question 5: What happens when a batch contains inconsistent keys?

A key with one row is broadcast to the batch. A key with one row per image is required for per-sample keys. A row count that is neither 1 nor the batch size is rejected.

Question 6: Can the model silently run without conditioning?

Yes, for the default optional contract. That is intentional for the legacy checkpoint. The required contract removes the silent path. The trainer also passes no key when neither a batch key nor a fixed key exists, so a keyless batch on an optional model silently runs unconditioned.

Question 7: Does the training pipeline enforce the intended contract?

The trainer accepts 2- or 3-element batches (`src/cryptovit/evaluation/batch_compat.py:30`). A 3-element batch carries the key for that batch. A 2-element batch gives no key. A per-batch key wins over the trainer's fixed key. The trainer does not catch model errors, so a required model fails loudly.

Question 8: Does evaluation identify whether a result was produced with actual key conditioning?

No. The model output does not record the key, the key embedding, or the key fingerprint. The model cannot say "this output was produced with key K". Only the provenance sidecars record key fingerprints.

A silent fallback also exists in the inference pipeline: `src/cryptovit/inference/pipeline.py:258` uses `key or self.train_key`. So a call with no key silently uses the training key for variant D. That is a fallback defect.

---

## 7. Standard ViT compatibility

- `models/vit.py` is unchanged.
- `VisionTransformer.forward` takes only `(self, x)`.
- The Standard ViT has no key argument.
- The registry registers `vit_standard` with `key_conditioned=False`.
- Existing model names (`vit_tiny`, `vit_small`, `vit_base`, `cryptovit`) are mapped without guessing.
- `cryptovit` with the default config uses `build_cryptovit`, which reads `patch_embedding_cls` and `key_contract`.
- Model selection does not silently pick the wrong architecture: unknown names raise.

---

## 8. Checkpoint provenance

13 sidecars exist under `provenance/<run>/checkpoints/`.

I checked each sidecar: the checkpoint file exists, the sidecar hash equals the file hash, the rebuilt model has the recorded parameter count, the input spec matches the model geometry and token count, and the strict state-dict load has 0 missing keys and 0 unexpected keys.

| Sidecar | Family | Params | Tokens | Scheme | Keys |
|---|---|---|---|---|---|
| fixedkey best | cryptovit_legacy | 3,042,634 | 37 | v1 (inferred) | 1 |
| multikey best | cryptovit_legacy | 3,042,634 | 37 | v1 (inferred) | 3 |
| smoke best | cryptovit_legacy | 3,042,634 | 37 | v1 (inferred) | 1 |
| review_baseline epoch0003 | vit_standard | 525,994 | 37 | null | 0 |
| review_baseline epoch0004 | vit_standard | 525,994 | 37 | null | 0 |
| review_baseline epoch0005 | vit_standard | 525,994 | 37 | null | 0 |
| review_baseline periodic1 | vit_standard | 525,994 | 37 | null | 0 |
| review_baseline periodic2 | vit_standard | 525,994 | 37 | null | 0 |
| review_baseline periodic3 | vit_standard | 525,994 | 37 | null | 0 |
| review_baseline periodic4 | vit_standard | 525,994 | 37 | null | 0 |
| review_baseline periodic5 | vit_standard | 525,994 | 37 | null | 0 |
| standard_vit full | vit_standard | 525,994 | 37 | null | 0 |
| standard_vit improvement | vit_standard | 525,994 | 37 | null | 0 |

Classification notes:

- The v1 scheme for the cryptovit runs is INFERRED. The evidence is the recorded pipeline `pixel_permutation, dna_xor_diffusion, chained_byte_xor`, which matches the code stages: `permute_image` in `src/cryptovit/encryption/encrypt.py` and `_chain_xor` in `src/cryptovit/encryption/diffusion.py`. The sidecar records the evidence string "derived: recorded pipeline equals the v1 stages".
- The run metadata also records `config.encryption.use_patch_permutation: true`. The v1 code path has no patch permutation stage. That is an inconsistency in the metadata. Minor.
- The DermaMNIST 224 model (2,856,583 params, 197 tokens) has no sidecar, because its checkpoint does not exist. It was rebuilt from the recorded architecture in a test. Its provenance is INFERRED from metadata only.
- The fixed-key sidecar records only the key fingerprint. The exact key is documented in the protocol. I confirmed the documented key gives the recorded fingerprint and that the dataset key embedding matches `key_to_embedding(KEY)`.
- The metrics are copied from the original metadata. I did not re-measure accuracy.

All 13 sidecars pass: hash match, parameter match, geometry match, strict load with no missing or unexpected keys.

---

## 9. Test results

Command pattern: `PYTHONPATH=src <venv python> -m pytest -q --tb=no -p no:cacheprovider`.

Focused set (all P6 files plus model, ViT, input-spec, precomputed files):
- Files: `test_model_contract.py`, `test_cryptovit_key_contract.py`, `test_trainer_key_embedding.py`, `test_checkpoint_provenance.py`, `test_comparability_guard.py`, `test_trainer_provenance.py`, `test_models.py`, `test_vit.py`, `test_input_specs.py`, `test_precomputed_encrypted.py`.
- Result: 156 passed, 0 failed.

P6-owned test counts:
- `test_model_contract.py`: 14
- `test_cryptovit_key_contract.py`: 13
- `test_trainer_key_embedding.py`: 7
- `test_checkpoint_provenance.py`: 15
- `test_comparability_guard.py`: 7
- `test_trainer_provenance.py`: 3
- Total: 59

P5 input spec tests: 50, all pass.

Full suite:
- Result: 636 tests, 12 failures, 0 errors, 0 skipped.
- The 12 failures are the known environment failures: 11 `ModuleNotFoundError: No module named 'medmnist'`, plus `test_api_medical.py::test_compare_includes_only_loaded_variants` (`KeyError: 'plaintext'`, a cascade of the missing medmnist data in the `/compare` route).
- No optimizer step, epoch, dataset generation, download or dependency installation was run.

---

## 10. Defects, risks and unresolved questions

| ID | Severity | Finding | Evidence |
|---|---|---|---|
| F1 | MAJOR | No binding between a supplied key embedding and the actual encryption key. An arbitrary tensor of the right shape is accepted and used. | `src/cryptovit/models/cryptovit.py:130` checks shape only. Random tensor accuracy 0.3340 vs correct 0.3320 and no-key 0.3360. |
| F2 | MAJOR | The inference pipeline silently falls back to the training key when no key is given. | `src/cryptovit/inference/pipeline.py:258` uses `key or self.train_key`. |
| F3 | MAJOR | The key embedding is not derived from the cipher key schedule. The embedding uses plain SHA-256(key). The schedule uses domain-separated hashes. | `src/cryptovit/models/positional_encoding.py:94` vs `src/cryptovit/crypto/chaos_v3/key_schedule.py:105`. |
| F4 | MINOR | `key_to_embedding` accepts an empty or whitespace-only key. The cipher key contract rejects such keys. | `src/cryptovit/models/positional_encoding.py:94`. |
| F5 | MINOR | The embedding repeats the 32-byte digest 8 times. Only 32 independent values exist. | Measured: element 0 equals element 32. |
| F6 | MINOR | The P6 report states 15,680,263 parameters for the 224 px CryptoViT. With 10 classes the true count is 15,680,842. The 15,680,263 figure is the 7-class count. | `P6_MODEL_INTEGRATION_REPORT.md`, `src/cryptovit/models/cryptovit.py:32`. |
| F7 | MINOR | Run metadata records `use_patch_permutation: true`, but the v1 code path has no patch permutation. | `experiments/cryptovit_cifar10_fixedkey_20261114/run_metadata.json`. |
| F8 | INFORMATIONAL | The model output does not record which key was used. Evaluation cannot tell whether a result used actual key conditioning. | `src/cryptovit/models/cryptovit.py:197`. |
| F9 | INFORMATIONAL | No 224 px checkpoint exists in either clone. The 224 px models are configuration and rebuild only. | `provenance/` has 13 sidecars, none for 224 px. |

Unresolved questions:

- The correct-key evaluation shows no accuracy benefit over the no-key baseline.
- The unseen-key behaviour of the fixed-key checkpoint is not measured.
- CUDA behaviour was not measured because no CUDA device is available here.

---

## 11. Verdict

CONDITIONAL PASS.

Conditions to resolve before P7:

1. F1 and F2: the code must bind a supplied key embedding to the actual encryption key, and the inference pipeline must not silently use the training key when no key is given.
2. F4: `key_to_embedding` should reject an empty or whitespace-only key, like the cipher key contract does.

The architecture, parameter counts, checkpoint loads, sidecar hashes, input specs and test results are verified. The 12 test failures are environment failures (missing medmnist), not P6 defects.
