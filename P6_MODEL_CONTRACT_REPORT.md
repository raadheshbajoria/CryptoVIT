# P6 — MODEL AND KEY-CONDITIONING CONTRACT

Date: 2026-12-13. Worktree `CryptoVIT-unified`, HEAD `eea10c4`.
Every statement below is either VERIFIED by a test or command in
`P6_VALIDATION_RESULTS.md`, HISTORICAL (recorded earlier), or marked PENDING.

This report describes the interface and its measured properties. It makes no
accuracy claim.

---

## 1. The interface

### `CryptoViT.forward(x, key_embedding=None) -> Tensor`

| Argument | Accepted | Rejected with `ValueError` |
|---|---|---|
| `x` | `(B, 3, H, W)` with `H = W = model.image_size` | other rank, other size |
| `key_embedding` | `None` (only when `key_contract="optional"`), `(D,)`, `(1, D)` or `(B, D)` | other rank, other width, other batch, NaN or Inf, wrong dtype, wrong device |

`D = key_embed_dim`, which is 16 to 256 in the tests and 256 for both CIFAR-10
checkpoints.

`get_features` applies the same checks and returns `(B, embed_dim)`.

### Construction

```python
CryptoViT(
    image_size=96,
    patch_size=16,
    in_channels=3,
    num_classes=10,
    embed_dim=96,
    depth=4,
    num_heads=3,
    mlp_ratio=4.0,
    dropout=0.1,
    attn_dropout=0.0,
    drop_path_rate=0.1,
    pool="cls",
    hidden_dim=64,
    key_embed_dim=256,
    patch_embedding_cls=None,  # None = CryptoPatchEmbedding; StandardPatchEmbedding for the ablation
    key_contract="optional",  # or "required"
)
```

`build_cryptovit(cfg)` reads `model.patch_embedding_cls` (`crypto`, `standard` or a
class) and `model.key_contract`. Both default to the previous behaviour.

---

## 2. The two contracts, and why both exist

The two source branches disagree. The ananjan branch falls back to the positional
table when the key is missing; the demo branch raises. The integration plan's
risk R-04 says to keep both behaviours, test both, and name the family in
provenance. The mission says a missing key must fail clearly.

P6 resolves this with an explicit argument instead of a silent default:

| Contract | Missing key | Existing users |
|---|---|---|
| `optional` | positional table only | legacy checkpoint, `test_models`, `test_key_embedding_training`, all training scripts |
| `required` | `ValueError: … requires a key_embedding` | demo contract, `test_cryptovit_key_contract.py` |

Both contracts reject a key that is present but malformed. The difference is only
the meaning of `None`. This is P6-D2 in the integration report.

The ported demo test constructs its models with `key_contract="required"`. That is
the only change to the file; all 13 assertions are those of
`test_cryptovit_keyed.py` on the demo branch.

---

## 3. Where the key enters, and where it cannot be lost

The only consumer is `KeyAwarePositionalEncoding.forward`:

```
offset = key_mlp(key_embedding)            # (B, 37*96)
offset = offset.view(B, 37, 96) * 0.1
x = dropout(x + pos_embed + offset)
```

Consequences, each with a test:

| Property | Test |
|---|---|
| The key reaches the computation | `test_key_conditioning_parameters_receive_gradients` (both MLP layers get a non-zero gradient) |
| The key changes features | `test_different_keys_change_the_representation` |
| The key changes logits, not only features | `test_a_key_changes_the_forward_pass_not_only_the_features` |
| The same key is deterministic in eval mode | `test_same_key_is_deterministic` |
| One key broadcasts over the batch | `test_key_embedding_is_broadcast_across_batch` |
| Per-sample keys stay per-sample | `test_per_sample_keys_are_not_mixed_between_rows` |
| No cross-sample leakage | `test_no_information_leaks_between_samples_in_a_batch` |
| The key is not detached | the gradient test; nothing calls `.detach()` on the key |

The Standard ViT has no key argument at all. `VisionTransformer.forward` takes
`(self, x)` and a keyword call raises `TypeError`
(`test_standard_vit_has_no_key_argument`), so the baseline cannot accidentally
become key-conditioned.

### Correct, wrong and unseen keys

All three are ordinary embeddings of the same width, built by
`key_to_embedding(key_string)`:

- correct key: the embedding used in training;
- wrong key: the embedding of a different string;
- unseen key: the embedding of a string never used in training.

The interface treats them identically; the difference is experimental, not
structural. A test proves a correct, a wrong and an unseen embedding all produce
finite `(B, 10)` logits and that they differ from each other. That is an interface
property. It is **not** evidence that the model uses the key usefully.

### Measured diagnostic (VERIFIED, narrow)

On the fixed-key checkpoint, with one random `(2, 3, 96, 96)` input and two
different 256-wide key embeddings, the maximum absolute logit difference was
0.041. This is one input, not a result. The roadmap's historical audit reports a
mean absolute logit shift of 0.16 under a swapped key on encrypted data, with the
key branch at 32% of parameters and effectively one-dimensional output. P6 did not
re-measure that audit and does not contradict it.

The key MLP holds 978,656 parameters of 3,042,634 (32.2%), measured on the rebuilt
model. That is a parameter count, not a quality statement.

---

## 4. Trainer and evaluator batch contract

A batch may have two or three elements:

| Batch | Key passed to `forward` |
|---|---|
| `(images, labels)` | `None`, unless the Trainer has a fixed `key_embedding` |
| `(images, labels, key_embeddings)` | each batch's own key, moved to the device |
| any other length | `ValueError: Expected a 2- or 3-element batch` |

Precedence: a per-batch key wins over the fixed key. A strict model is never given
a silent `None`: it raises its own error, and the trainer does not catch it.

The evaluator path stays in `evaluation/batch_compat.py`, because
`evaluation/metrics.py` is a KEEP file. The ported tests import from the adapter,
as P4 decided.

---

## 5. Geometry, positions and classes

| Spec | Model size | Patch | Tokens | Checked |
|---|---|---|---|---|
| `cifar10_96` | 96 | 16 | 37 | rebuild, real checkpoint, forward |
| `cifar10_224` | 224 | 16 | 197 | rebuild, forward |
| `medmnist_224` | 224 | 16 | 197 | rebuild of the 2,856,583-parameter model |

`num_patches = (image_size // patch_size) ** 2` and `tokens = num_patches + 1`.
`CryptoViT` now refuses a wrong input size with `… Do not resize silently.` The
output width is `model.head.out_features`, and the tests assert 10 and 7 classes.

A 28 px input with patch 16 is still impossible. Nothing in P6 changes that; the
224 px path is the registered one.

---

## 6. Determinism and devices

In `eval()` mode with the same weights, input and key, two forward passes are
bit-identical on CPU (`test_same_key_is_deterministic`). Dropout is inactive in
eval mode. No CUDA determinism claim is made: the CUDA check runs one forward pass
and asserts shape and finiteness only.

CPU is tested for every case. CUDA is tested on this machine (RTX 2050,
`torch 2.5.1+cu121`) for the tiny model, and the real fixed-key checkpoint also ran
a CUDA forward of shape `(2, 10)` with finite logits.

---

## 7. P6-owned test failures before and after

| File | Before P6 | After P6 |
|---|---|---|
| `test_cryptovit_key_contract.py` | absent from the tree; the P4 temporary copy failed **5 of 13** | present, **13 of 13 pass** |
| `test_trainer_key_embedding.py` | absent; the P4 temporary copy failed **1 of 7** (`test_trainer_passes_key_embeddings`, `ValueError: too many values to unpack (expected 2)`) | present, **7 of 7 pass** |

The "before" counts are the P4 measurements in `P4_VALIDATION_RESULTS.md`; the
files were not in the tree at the start of P6, so there was nothing to re-run.

Cause of the five model failures:

| Failure | Cause | Fix |
|---|---|---|
| missing key did not raise | no contract; `None` reached the positional encoding | explicit `required` contract |
| width, batch and non-finite keys | no validation | validation with named messages |
| `patch_embedding_cls` | constructor had no such argument | constructor argument, JSON-safe selector |

Cause of the trainer failure: the loop unpacked exactly two elements. It now uses
`unpack_batch`, which accepts two or three and rejects anything else.

No assertion was relaxed or deleted. No test was skipped to pass a gate.

---

## 8. Limits

- No key-conditioning quality result. The model can consume a key; whether that
  helps is a training and evaluation question (P6 forbids training).
- The optional contract still allows a keyless forward pass for the legacy
  checkpoint. That is a compatibility requirement, not a recommendation.
- The `kca_film` family (adaLN-Zero FiLM) is not implemented and not registered.
- No authentication, integrity or confidentiality claim follows from this model.
