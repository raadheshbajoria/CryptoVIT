# CryptoViT — Post-Implementation Audit

**Audit date:** 2026-11-14
**Branch:** `feature/cryptovit-review-demo`
**HEAD:** `b5f6392` — "fix: address CryptoViT review findings and strengthen tests"
**Mode:** read-only audit. No source, configuration, dataset, checkpoint, API or dashboard behavior was changed. No training run was started and the encrypted dataset was not regenerated.

---

## 1. Executive summary

The mechanics of the project work. The encrypted dataset is internally consistent, the transform is exactly invertible, the checkpoint reloads strictly, and the reported 32.79% encrypted-test accuracy reproduces at 32.81% without retraining. The API never falls back to the Standard ViT, and the dashboard classifies ciphertext rather than decrypted images.

Two central research premises do **not** survive independent checking.

1. **The key-conditioning mechanism is not operative in the trained checkpoint.** Correct key, a mismatched key, a zero embedding, a Gaussian random embedding and a uniform random embedding all produce 33.45–33.70% accuracy on the same 2,000 test images. For the mismatched key, 84.15% of predictions are unchanged; mean |Δlogit| is 0.16 against a mean logit standard deviation of about 1.0. The key MLP owns 978,656 parameters (32% of the model), yet across 50 distinct keys its output is effectively one-dimensional: the first principal component explains 99.68% of the variance, and two arbitrary keys produce almost exactly opposite offsets (cosine −0.9957). The key offset is 8.6× larger than the learned positional table, so the branch did not merely fail to help — it became the positional bias and was normalized away by the first LayerNorm. This is a design failure, not a tuning failure.

2. **The "4D hyperchaotic" generator is not demonstrably chaotic, and is very likely quasi-periodic.** The repository contains no Lyapunov-exponent computation. The module's own `sensitivity_test()` returns **0.0** at its default settings. A direct perturbation of 1e-3 decays to 2.84e-4 after 1,000 steps. A Benettin estimate gives a largest exponent of ≈0. Every pair of distinct keys produces the same x-trajectory at correlation 1.000000 under some integer lag — keys select a phase on one common orbit rather than generating independent streams. The cipher is still reversible and deterministic, but the words "hyperchaotic", "chaos-assisted" and "crypto" are not supported by the code's behavior.

Consequently, the project has a valid **encrypted-domain classification** result on one fixed key, and a valid **negative** result about key conditioning. It has no valid key-conditioned, multi-key, unseen-key, privacy or cryptographic-security result. The current checkpoint must not be used to justify multi-key training until the key-injection design is replaced and a controlled two-key test demonstrates a measurable key effect.

The full readiness table is in §18. In short: dataset integrity = Pass; research pipeline = Conditional; encryption implementation = Fail (as specified); key-conditioning validity = Fail; training/evaluation = Conditional; API = Conditional; dashboard = Conditional; reproducibility = Conditional; research-claim validity = Conditional (narrow claims only).

---

## 2. Repository and environment state

Recorded before any probe:

```
branch: feature/cryptovit-review-demo
HEAD:   b5f63921ca421e7fb5856db1d97857d3b933e305
        2026-10-23, "fix: address CryptoViT review findings and strengthen tests"
```

`git status` showed 23 modified tracked files and 11 untracked groups (new experiment directories, new scripts, new tests, `dashboard/sample_data.py`). They were left untouched. The audit added only this report.

Representative modified files: `api/main.py`, `dashboard/app.py`, `dashboard/state_helpers.py`, `configs/base.yaml`, `src/cryptovit/encryption/{encrypt,diffusion,dna,permutation}.py`, `src/cryptovit/models/{cryptovit,positional_encoding}.py`, `src/cryptovit/training/trainer.py`, `tests/unit/test_{encryption,api_endpoints,dashboard_state}.py`, `scripts/{run_ablation,train_review_baseline}.py`.

Untracked additions include `scripts/{generate_encrypted_cifar,train_cryptovit,evaluate_ciphertext_diagnostic,check_decrypt_then_classify}.py`, `src/cryptovit/datasets/precomputed_encrypted.py`, nine new test modules, and the fixed-key, smoke and multi-key-smoke experiment directories.

Environment:

| Item | Value |
|---|---|
| OS / shell | Windows, Git Bash |
| Python | 3.11.9 |
| PyTorch | 2.5.1+cu121 |
| CUDA | 12.1, available |
| GPU | NVIDIA RTX 2050, 4096 MiB, 0 MiB used, 0% utilization at audit time |
| API / dashboard / training processes | none running; no listeners on 8000/8501 |
| Test command | `.venv/Scripts/python.exe -m pytest -q` |
| Test result | **170 passed, exit 0, 84.61 s**, no warnings printed |

Two pre-existing audit documents (`BASELINE_TRAINING_AUDIT.md`, `CRYPTOVIT_EXISTING_IMPLEMENTATION_AUDIT.md`) were read for context but not treated as evidence. Every claim below was checked against code, artifacts or a fresh read-only probe.

---

## 3. Verified architecture and data flow

The implemented pipeline, reconstructed from source rather than names:

| Stage | Implementation | Shapes / dtypes | Differentiable? | Deterministic? | Runs in training/inference? |
|---|---|---|---|---|---|
| Plaintext source | `torchvision.datasets.CIFAR10(transform=None)` in `scripts/generate_encrypted_cifar.py` | PIL RGB 32×32 | n/a | n/a | dataset generation only |
| Resize | `resized_plaintext()`: `image.convert("RGB").resize((96,96), Image.BILINEAR)` | uint8 96×96×3 | no | yes | dataset generation, dashboard |
| Key derivation | `KeyGenerator.__init__`, `HyperchaosSystem._derive_init` (`src/cryptovit/encryption/{key_generator,chaotic_map}.py`) | SHA-256 → 4 float64 initial states | no | yes | dataset generation, API encrypt |
| Chaotic stream | `HyperchaosSystem.generate` → RK4, h=0.01, 1,000 transient steps | 1-D float64 | no | yes | generation |
| Pixel permutation | `permute_image` / `inverse_permute_image` (`permutation.py`) | `(H*W,)` int64 perm; image H×W×C uint8 | no | yes | generation, API encrypt/decrypt |
| DNA encode / XOR | `dna.encode`, `dna.dna_xor`, `dna.decode` (`dna.py`) | pixels → `(...,4)` bases; per-pixel rule 0–7 | no | yes | generation, API encrypt/decrypt |
| Diffusion | `diffuse` → DNA XOR + `_chain_xor` (`diffusion.py`) | uint8 same shape | no | yes | generation, API |
| Ciphertext storage | `scripts/generate_encrypted_cifar.encrypt_split` via `np.lib.format.open_memmap` | uint8 `(N,96,96,3)` | no | yes | dataset generation |
| Dataset load | `PrecomputedEncryptedCIFAR.__getitem__` (`precomputed_encrypted.py`) | uint8 HWC → float32 CHW /255 → CIFAR mean/std; `(3,96,96)` | no (input) | yes | training/validation/test |
| Key embedding | `KeyAwarePositionalEncoding.key_to_embedding(key, 256)` | `(1,256)` float32 in [-1,1] | no (constant wrt model) | yes | all keyed paths |
| Patch embedding | `CryptoPatchEmbedding.forward` (`patch_embedding.py`) | `(B,3,96,96)` → conv 3→64 twice → Conv2d(64,96,16,16) → `(B,36,96)` | yes | yes | training/inference |
| CLS | `CryptoViT.forward` | `(B,37,96)` | yes | yes | training/inference |
| Key-aware PE | `KeyAwarePositionalEncoding.forward` | `x + pos_embed + 0.1·key_mlp(emb).view(B,37,96)` | yes | yes | training/inference |
| Encoder | 4 × `TransformerBlock`, pre-LN, 3 heads, MLP 384, drop-path | `(B,37,96)` | yes | dropout/stochastic depth are not deterministic in training | training/inference |
| Pool + head | CLS → `nn.Linear(96,10)` | `(B,10)` | yes | yes | training/inference |
| Prediction | argmax + softmax, `evaluation/metrics.py`, `api/main.py` | 10 logits | no | yes | inference |

Data-flow checks:

- Encryption happens **once**, offline; the training loop consumes stored ciphertext. No decryption is present in the model path or trainer.
- The loader returns `(image, label, key_embedding)` when `with_key=True`; each item carries its own embedding, so shuffling and multi-worker loading cannot desynchronise image and key (`precomputed_encrypted.py:200-206`).
- The trainer unpacks 2- or 3-tuples and forwards `key_embedding` when present (`trainer.py::unpack_batch`, `_forward`).
- `CryptoViT.forward` rejects `key_embedding=None` (`positional_encoding.py::validate_key_embedding`), so there is no silent fallback to ordinary PE. Verified by execution: `model(x)` raises `ValueError`.
- The transform is non-differentiable and is never trained end-to-end. CryptoViT is trained on a fixed ciphertext dataset, not by back-propagating through encryption. This matches the implemented design but means the "joint" optimization implied by some descriptions is not present.

Parameter composition of the audited checkpoint (3,042,634 total):

| Component | Parameters | Share |
|---|---:|---:|
| `CryptoPatchEmbedding` (conv front + projection) | 1,611,808 | 53.0% |
| Key MLP (`256→256→3552`) | 978,656 | 32.2% |
| Learned positional table | 3,552 | 0.1% |
| Transformer trunk, CLS, head | 448,618 | 14.7% |

The key branch is one third of the model; the two convolution blocks plus 16×16 projection dominate capacity. This matters for the baseline comparison in §12.

## 4. Encryption audit

### 4.1 What was tested

Read-only probes exercised the public `encrypt` / `decrypt`, `EncryptionStreams`, `KeyGenerator`, `HyperchaosSystem`, `permute_image`, `dna.encode/decode` and `_chain_xor` on CPU. No files were written and the dataset was not regenerated.

### 4.2 Correctness results

| Check | Result | Status |
|---|---|---|
| RGB 96×96 round trip | exact (`np.array_equal`) | Verified |
| grayscale 32×32, non-square 5×7×3, 1×1 RGB, 1×2 grayscale | all exact round trips | Verified |
| Wrong-key decryption | 99.67% of pixels differ from plaintext | Verified |
| Same key, same image, repeated calls | byte-identical ciphertext | Verified |
| Different keys, same image | 99.69% of ciphertext bytes differ | Verified |
| `EncryptionStreams.encrypt` vs `encrypt()` | identical | Verified, but see 4.3 |
| Vectorised `_chain_xor` vs the original HEAD Python loop | identical on 10,000 random bytes | Verified |
| Shape mismatch against cached streams | rejected with `ValueError` | Verified |
| Invalid dtype / malformed key | rejected (`TypeError` / `ValueError`) | Verified |
| DNA encode→decode and diffuse→inverse_diffuse | exact on all probed shapes | Verified |

Permutation is genuinely reversible (`inverse_permute_image` builds the inverse index array and was checked on all shapes above). The chained XOR and its inverse are algebraically correct and the vectorised prefix-XOR is exactly equivalent to the sequential definition.

### 4.3 The “byte-identical to the original” claim is a tautology

`encrypt()` now constructs `EncryptionStreams` and delegates to it (`src/cryptovit/encryption/encrypt.py:164-168`). The manifest records `matches_public_encrypt: true`, and `scripts/generate_encrypted_cifar.verify_split` compares `encrypt()` with `EncryptionStreams.encrypt` — but both execute the same code path. That comparison cannot detect a regression introduced by the refactor.

The only independent check available is the committed HEAD implementation. `git diff HEAD` shows the old `encrypt()` used the same `KeyGenerator` call order and the same Python chained-XOR loop. I compared the new vectorised `_chain_xor` against that loop directly: identical. I also confirmed the new `EncryptionStreams` recomputes `perm`, `keystream` and `rules` from a fresh `KeyGenerator`, in the same order as HEAD, so outputs match. The optimized path is therefore byte-identical **in fact**, but the repository’s tests do not prove it independently. A stored golden ciphertext (one image, one key, expected SHA-256) would be the correct regression guard.

### 4.4 Cache invalidation and stream isolation

There is no process-wide cache. Each `EncryptionStreams` instance owns immutable arrays derived from `(key, shape)` and is not shared. Probes confirmed:

- same key + same shape → identical streams;
- different keys → different permutation, keystream and rule sequence;
- shape mismatch → explicit error, never a silent reuse;
- `encrypt()` and a separately constructed `EncryptionStreams` agree.

Two design properties are nonetheless important:

1. **The keystream is shape-independent.** `KeyGenerator.diffusion_keystream(n)` and `pixel_permutation(n)` draw the first `n` values of one sequence. A 32×32 ciphertext and a 96×96 ciphertext under the same key share the first 1,024 permutation/keystream values exactly (verified). This is not a stale-cache bug, but it is prefix reuse.
2. **Grayscale and RGB share the same streams for the same H×W.** `EncryptionStreams("k1", (96,96))` and `(96,96,3)` have identical `perm` and `keystream` (verified). The channel dimension is never mixed into the key material.

### 4.5 Information leakage and the deterministic-transform design

The transform is deterministic for a given key and shape, with no nonce, IV or per-image salt. Probes confirmed the practical consequences:

- **All pixels of all images under one key use the same permutation and keystream.** Identical plaintext images produce identical ciphertext; equality of ciphertext implies equality of the corresponding permuted plaintext pixels.
- **All three RGB channels use the same permutation, keystream and per-pixel DNA rules.** `diffusion.py:76` selects `ks = keystream[:n]` for every channel; `rule_seq[:n]` is reused; `permute_image` applies one permutation to every channel.
- **Channel equality leaks directly.** An RGB image whose three channels are identical encrypts to a ciphertext whose three channels are identical (verified). This is a structural leak: a channel-difference image is not flattened by the cipher.
- **No authentication.** There is no MAC/tag, so ciphertext tampering is undetectable and decrypts to garbage without warning. The API returns decrypted bytes with no integrity check.

These are standard consequences of a deterministic, nonce-free image transform. They are acceptable for a research dataset whose purpose is reproducible classification; they are not acceptable evidence of confidentiality, and they must not be described as “encryption” in a security sense without qualification.

### 4.6 Is the system hyperchaotic? No evidence; contrary evidence

This was checked numerically, not by reading the class name.

| Probe | Result |
|---|---|
| Repository Lyapunov analysis | none present |
| `HyperchaosSystem.sensitivity_test(1000, 1e-10)` (module’s own diagnostic) | **0.0** differing bytes, for two different keys |
| Direct perturbation of settled state by 1e-3, 1,000 RK4 steps | L2 distance decays 1e-3 → **2.84e-4** |
| Same, 1e-5 / 1e-7 / 1e-9 | decays to 2.84e-6 / 2.84e-8 / 2.84e-10 |
| Benettin largest-Lyapunov estimate, 20,000 steps, h=0.01 and h=0.001 | **≈0.000000** |
| Autocorrelation of x, best lag in [20,200] | lag 90 → 0.9988; 180 → 0.9971; 270 → 0.9948 |
| Cross-correlation between distinct keys’ x-sequences | **1.000000** at some integer lag for every one of 28 key pairs tested |
| Settled states for different keys | different phases, but same per-dimension means/stds (e.g. x mean ≈0, std ≈8.97 for all) |

The behavior is consistent with a stable/quasi-periodic attractor (a torus), not a hyperchaotic system. Perturbations decay rather than grow; there is no positive Lyapunov exponent; and every key lands on the same orbit at a different phase. “Hyperchaotic” requires at least two positive Lyapunov exponents; neither the repository nor this audit has produced one.

A caveat on precision: a numerical Benettin estimate near zero cannot by itself distinguish a limit cycle from a very weakly chaotic attractor. The cross-key alignment at correlation 1.000000 and the module’s own zero-sensitivity diagnostic are the stronger evidence, and they point the same way. The honest status is **hyperchaotic behavior unverified and contradicted by available evidence**, not “proved periodic”.

### 4.7 Are there recognized cryptographic properties?

No. There is no key schedule beyond SHA-256 seeding, no nonce, no authentication, no formal security reduction, no differential/linear cryptanalysis, and the keystream generator is not chaotic in the demonstrated regime. The `security_metrics` module computes descriptive statistics (entropy, histogram chi-square, adjacent correlation, plaintext-vs-ciphertext NPCR/UACI). These are not cryptanalytic tests and do not establish security. In particular, `compute_all_security_metrics` is called by `api/main.py` without a `key`/`encrypt_fn`, so its `key_sensitivity` path is never executed; the reported “NPCR” is plaintext-vs-ciphertext difference, not the key-sensitivity NPCR used in cipher evaluation. Do not present any of these numbers as security evidence.

## 5. Key-conditioning audit (highest priority)

### 5.1 Traced key path

Raw key → `key_fingerprint` (SHA-256[:16]) for manifest checks → `KeyAwarePositionalEncoding.key_to_embedding(key, 256)` → per-sample `key_id` in `key_ids.npy` → `PrecomputedEncryptedCIFAR._ring[key_id]` → 3-tuple item → DataLoader → `Trainer.unpack_batch` → `CryptoViT.forward(x, key_embedding)` → `validate_key_embedding` → `key_mlp` → `offset.view(B,37,96) * 0.1` added to tokens → encoder → CLS → head.

Every link exists and was exercised. In particular:

- The embedding is derived from the exact key that produced the ciphertext: the dataset generator writes `key_ids[position] = position % len(keys)` and encrypts with `streams[key_id]`; the loader validates that all used ids exist in `keys_by_id` and raises otherwise (`precomputed_encrypted.py`).
- DataLoader shuffling cannot break the pairing: the embedding travels inside the sample tuple. Multi-worker loading merely pickles that tuple. There is no global “current key” state.
- The same function is used in training, evaluation, diagnostics and the API.
- `None` is an explicit error. There is no fallback to plain PE.

So the plumbing is correct. The problem is the mechanism.

### 5.2 Measured effect of changing the key

Checkpoint `checkpoint_epoch0006_acc0.3062.pt`, strict load, 2,000 official test ciphertexts (all produced with the training key), fp32, batch 256. Only the key embedding was varied.

| Condition | Accuracy | Agreement with correct key | Mean abs Δlogit | Max abs Δlogit | Mean TV distance |
|---|---:|---:|---:|---:|---:|
| Correct key | 0.3345 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| Mismatched key | 0.3345 | 0.8415 | 0.1624 | 2.2354 | 0.0801 |
| Zero embedding | 0.3365 | 0.9125 | 0.0979 | 0.7880 | 0.0486 |
| Gaussian random | 0.3360 | 0.8785 | 0.1234 | 1.0853 | 0.0612 |
| Uniform random [-1,1] | 0.3370 | 0.9040 | 0.1026 | 0.8305 | 0.0509 |

Mean logit standard deviation across samples is ≈1.0, so the largest *average* logit shift from any key change is 16% of the natural spread. Ten independent Gaussian embeddings changed 16.9% of samples at least once and agreed with the correct key on 90.1% of predictions. Accuracy does not move outside noise in any condition; the small per-class recall differences are unsystematic.

A zero embedding — the strongest possible statement that “no key information is available” — leaves accuracy at 33.65%, i.e. statistically indistinguishable from the correct key. This is the definitive observation: the model does not require the key to make its prediction.

### 5.3 Why: the key branch collapsed to one dimension

Measured on the trained checkpoint:

- `key_mlp` output for the correct key has L2 norm **17.98**; the learned positional table has L2 norm **2.08**. The “small residual” is 8.6× the thing it was meant to perturb. The branch is the positional encoding, not a modulation of it.
- Across 50 distinct keys (including the multi-key protocol keys and 44 arbitrary keys), the centered key-MLP outputs have singular values `[26.45, 0.857, 0.434, 0.349, …]`. The first component explains **99.684%** of variance; first two explain 99.789%.
- Cosine similarity between the correct-key and mismatched-key offsets is **−0.9957**: different keys map to near-antipodal points on essentially one line.
- `key_to_embedding("abc", 256)` has only **30 distinct values** in 256 dimensions, because the 32-byte SHA-256 digest is concatenated eight times. The input representation has at most 32 independent coordinates and a strong 8-fold block repetition.
- `key_mlp` is 978,656 parameters (32.2% of the model), but its gradient norm over a training batch is 0.053 against a total parameter gradient norm of 1.548 (≈3.4%). `dLoss/dkey_embedding` has norm 9.4e-4.

With one training key, every sample presents the same embedding. The key offset is therefore a *constant* across the entire dataset. A constant added to every token is exactly a learned positional bias, and the first `LayerNorm` removes much of its effect. There is no training signal that could teach the branch to discriminate keys, because no second key is ever seen. The branch receives gradients (verified) but they are identical in direction for every sample, so it converges to a constant rather than a key detector.

### 5.4 Architecture verdict

Structurally, the key enters only as an additive, content-independent per-token bias. It does not gate features, does not interact multiplicatively with patch content, is not concatenated to tokens, and is not used in attention. Even with multiple keys, this mechanism can at best learn a per-key positional bias — a key-ID shortcut — not a key-conditioned representation of the image. The current checkpoint is key-agnostic in practice; the mechanism is weak by design. Both statements matter.

The tests do not catch this. `tests/unit/test_cryptovit_keyed.py::test_different_keys_change_the_representation` builds a **randomly initialized** tiny model and asserts only `not torch.allclose(f1, f2)`. Any nonzero offset satisfies that, including a rank-one collapse. `test_key_conditioning_parameters_receive_gradients` asserts only that gradients are nonzero. No test measures effect size on a trained model, prediction agreement, or accuracy under a correct-vs-wrong key. A test suite can therefore be fully green while the research mechanism is inoperative — which is exactly what happened.

### 5.5 Notes on the requested diagnostic conditions

- Correct, mismatched, zero, random and repeated-identical embeddings were all evaluated above. “Repeated identical key embeddings across a batch” is the default state of the fixed-key dataset, so it is already the correct-key row.
- “Shuffled key embeddings across samples” is **not meaningful on a single-key dataset**: all samples have the same embedding, so any permutation is the identity. A proper shuffle test requires the multi-key dataset, which does not exist yet (only a 200-sample smoke set). The per-sample random-pool probe in §5.2 is the closest safe substitute.
- No retraining was performed.

## 6. Dataset and split-integrity audit

### 6.1 Verified facts

The fixed-key dataset `data/encrypted/cryptovit_cifar10_v1/` was checked directly:

| Check | Result |
|---|---|
| Split lengths | train 45,000 / val 5,000 / test 10,000, matching labels and key_ids |
| Train ∩ validation source indices | **0** |
| Train/val split vs `standard_vit_cifar10_improvement_20261024/split_indices.npz` | exactly equal (`array_equal`) |
| Test source indices | `arange(10000)`, the official CIFAR-10 test set |
| Test labels vs CIFAR-10 `test_batch` targets | exactly aligned |
| Train class balance | 4,500 per class |
| key_ids | all 0 in all three splits (fixed-key design) |
| Image array SHA-256 vs manifest | train/val/test all match |
| Checkpoint SHA-256 vs `run_metadata.json` | matches `0f7e8b7ff8e5ab07…`, 36,600,244 bytes |
| Manifest sample decrypt→resize checks | 5 per split, all `roundtrip_exact: true`; `matches_public_encrypt: true` |

One caution about a naive check: comparing train `source_indices` (0–49,998, indices into the 50k CIFAR **train** set) with test `source_indices` (0–9,999, indices into the separate **test** set) yields thousands of equal integers. That is not leakage; the namespaces are different datasets. The meaningful overlap check is train ∩ validation, which is empty. The generator also asserts this at build time (`generate_encrypted_cifar.py`), and the saved split hails from the audited baseline run.

### 6.2 Encryption correctness in the dataset

The dataset was generated with `EncryptionStreams`, which is the same transform as `encrypt()`. The manifest verification replays decryption for sampled positions and compares to the resized plaintext; all sampled checks pass. Because generation is deterministic, re-running the documented command with the same keys and split should reproduce the recorded image SHA-256 values. This was not re-run during the audit (dataset regeneration is out of scope), but the stored hashes are consistent with the manifest.

### 6.3 Multi-key assignment and held-out keys

`generate_encrypted_cifar.encrypt_split` assigns `key_id = position % len(keys)` (`scripts/generate_encrypted_cifar.py:191`). This is stable, reproducible and independent of the label for the shuffled training split. For the test split the source order is CIFAR’s class-blocked order, but the period is independent of the class label; with K=3 the only imperfection is a one-sample key-count imbalance at 1,000-image class boundaries (negligible, and K=2/5/10 divide 1,000 exactly).

The smoke dataset `data/encrypted/multikey_smoke_v1/` confirms the implementation: train/val/test each have 200 samples with key counts 67/67/66, and `test_unseen_key0` / `test_unseen_key1` each have 200 samples with a single key id 0 and distinct fingerprints. Held-out keys are rejected if also supplied as training keys (`scripts/generate_encrypted_cifar.py` argument validation).

Limits of this verification:

- **The planned full multi-key dataset does not exist.** `data/encrypted/cryptovit_cifar10_multikey_v1/` is absent; only the 200-sample smoke set exists. There are therefore no held-out-key **results**, and the claim “held-out keys are truly absent from training” is verified only by generator construction and the smoke manifest, not by a trained/evaluated multi-key run.
- The multi-key smoke run reached 10.5% on 200 samples over two epochs. That is chance and is correctly labelled “not a result” in the protocol. It says nothing about key generalization.

### 6.4 Protocol ambiguities

- The manifest says every key is “used_in_splits: [train, val, test]”. For a multi-key dataset this is true but the per-key distribution is only implicit in `key_ids.npy`. A per-split, per-key count table in the manifest would make the claim auditable without loading arrays.
- The held-out directories are encrypted with only the held-out key, while the main `test/` is encrypted with rotating training keys. This is the right design for a held-out-key test, but it means “same test images, different key” is asserted rather than enforced by a shared source-index hash check across directories. The generator does reuse `test_idx`, so the implementation is correct; a manifest-level cross-check would make it verifiable at a glance.

## 7. Training and evaluation audit

### 7.1 Configuration and mechanics

| Item | Recorded | Code path | Verdict |
|---|---|---|---|
| Input / patch / embed / depth / heads | 96, 16, 96, 4, 3 | `train_cryptovit.build_cryptovit_model` | matches |
| Parameters | 3,042,634 | `build_model` | independently reproduced |
| Optimizer | AdamW, lr 3e-4, wd 0.05, betas (0.9,0.999) | `Trainer.__init__` | matches |
| Schedule | 1-epoch warmup + cosine to 1e-6 | `_cosine_schedule_with_warmup` | correct; not completed because of early stop |
| Batch / accumulation | 64 / 1 | config + loader | matches |
| Label smoothing / clip / AMP | 0.1 / 1.0 / on CUDA | trainer | correct |
| Selection | highest val accuracy, earliest tie | strict `>` in `fit` | earliest tie retained |
| Early stopping | patience 15 on val | `fit` | fired at epoch 21 |
| Best-K | 1 | checkpoint manager | one checkpoint present |
| Seed | 42 | `set_seed` | partial determinism; see §8 |

`_val_epoch` is decorated `@torch.no_grad()` and calls `model.eval()`; `evaluate_model` also uses `torch.no_grad()`. Validation uses the same `PrecomputedEncryptedCIFAR` class and normalization as training, with `shuffle=False`. There is no augmentation on ciphertext. Test is evaluated once for the reported result (`test_evaluations: 1`). Metrics are sklearn accuracy / macro P/R/F1 / confusion matrix and were spot-checked against `test_metrics.json`; they are arithmetically correct.

Latent issues (not triggered in this run):

- With `accumulation_steps > 1`, the scheduler is stepped once per optimizer step but `total_steps` is computed as `epochs × len(loader)` (batch steps). The cosine schedule would then be stretched; the final partial accumulation group is never stepped. With the recorded `accumulation_steps: 1` this is inert.
- `GradScaler("cuda", enabled=self.use_amp)` is created even on CPU; with `enabled=False` it is harmless.
- No `torch.use_deterministic_algorithms(True)`; exact retraining is not guaranteed (see §8).

### 7.2 Is the train/validation gap genuine?

The recorded history (matches `history.json` and the report): epoch 1 14.76%/19.00%, epoch 6 38.49%/**30.62%** (selected), epoch 10 59.24%/28.88%, epoch 15 80.63%/26.98%, epoch 21 91.76%/27.10%.

I checked the usual causes of a spurious gap:

- **Validation preprocessing**: same dataset class, same resize-free ciphertext, same mean/std, no augmentation. No mismatch.
- **Label/key misalignment**: labels aligned with source indices; all key_ids are 0 and the embedding is the same in train and val. No mismatch.
- **`train()` vs `eval()`**: `_val_epoch` sets eval; `evaluate_model` sets eval. Verified in code and by the reproduced test accuracy.
- **BatchNorm**: `CryptoPatchEmbedding.conv_front` contains two `BatchNorm2d` layers. They use batch statistics in training and running statistics in eval. This can contribute to a gap, but it is not the primary cause here: the validation loss rises monotonically from epoch 1 while training loss falls, and the gap persists after epoch 6 in a model with heavy capacity.
- **Dropout / drop-path**: active only in training; they should *lower* train accuracy, not inflate it, so they cannot explain the direction of the gap.
- **Checkpoint selection**: selected epoch 6 has val 30.62%; checkpoint filename and metadata agree; test 32.79% is consistent with val.
- **Data leakage**: train∩val is empty; test is the official split and is not used for selection.

The gap is therefore **genuine overfitting/memorization**, amplified by a deterministic ciphertext dataset where each image has a fixed pixel pattern and 45k examples are enough for a 3M-parameter model to memorize. The report’s diagnosis is directionally correct. What remains unproven is *why* the model fails to learn transferable ciphertext features: no ciphertext-appropriate regularization/augmentation experiment was run, and the key branch’s collapse is a plausible independent contributor. The audit does not claim the gap is “merely hyperparameters”; it claims the implementation does not contain the preprocessing/label/mode bug that would make it spurious.

### 7.3 Diagnostic fairness

- **Mismatched key**: evaluating ciphertext produced under key A with the embedding of key B is a legitimate *sensitivity* probe. It is **not** a key-conditioning test. The proper test is ciphertext produced under key B with embedding B (a held-out-key split). The report says this, but the comparison table’s row 5 (“CryptoViT, mismatched key”) can still be read as a key-conditioning result; label it “key-sensitivity probe” explicitly.
- **Standard ViT on ciphertext (9.81%)**: the Standard ViT was trained on plaintext and applied to ciphertext without retraining. This is an out-of-distribution diagnostic, not a control for “a ViT trained on ciphertext”. It shows that ciphertext is not trivially readable by a plaintext model; it does not isolate the value of CryptoViT’s architecture.
- **Standard ViT plaintext (69.11%)**: trained for 60 epochs with 525,994 parameters; CryptoViT has 3,042,634 parameters and trained 21 epochs. The comparison is not capacity- or budget-matched. The claim “the gap is the honest measure of how much the cipher costs” conflates cipher cost with architecture and training-budget differences.
- **Decrypt→Standard ViT (70.50%)**: 200 samples, PIL bilinear resize, whereas the baseline’s 69.11% uses torchvision `Resize` (antialiased). The 200-sample subset has a standard error of roughly ±3.2 points, so 70.5% vs 69.11% is not a meaningful difference. It is a valid *reversibility* check (200/200 predictions identical), not a baseline result.

## 8. Checkpoint and reproducibility audit

| Check | Result |
|---|---|
| Selected checkpoint | `checkpoint_epoch0006_acc0.3062.pt`, epoch 6, val_acc 0.3062 |
| Architecture metadata | 96/16/96/4/3, hidden 64, key_embed 256, CryptoPatchEmbedding + KeyAwarePE |
| Strict load | `load_state_dict(..., strict=True)` → all keys matched |
| SHA-256 | matches `run_metadata.json` (`0f7e8b7ff8e5ab07…`) |
| Size | 36,600,244 bytes (36.6 MB) |
| Full test re-evaluation (fp32, per-sample embeddings) | **0.3281** vs recorded **0.3279** (Δ 0.0002) |
| Stale-checkpoint risk | only one checkpoint in the directory |
| History / report / JSON agreement | epoch and accuracy values agree |

So the reported 32.79% **is independently reproducible without retraining**, and the reload path is sound.

Reproducibility gaps:

- The checkpoint contains only `epoch`, `model_state_dict`, `optimizer_state_dict`, `val_acc`, `train_acc`. It does **not** contain the model config, dataset manifest hash, key fingerprint, split hashes or code version. Loading it correctly depends on a sibling `run_metadata.json`; a checkpoint copied without that file is unidentifiable. The API already requires the sibling metadata, so this is a provenance weakness rather than an inference bug.
- `set_seed` sets Python/NumPy/PyTorch seeds and cuDNN deterministic/benchmark flags (`src/cryptovit/utils/seed.py`), but it does **not** call `torch.use_deterministic_algorithms(True)`, does not set `CUBLAS_WORKSPACE_CONFIG`, and AMP is enabled. Exact bit-for-bit retraining is therefore not guaranteed; near-reproduction is plausible but unverified. Inference reproduction is exact enough (0.3279→0.3281) because the checkpoint is fixed.
- The documented training command refuses a non-empty output directory, which is good for preventing accidental overwrite, but the report’s “reproduction” section implies re-running into the same path works. In practice one must use a new directory or remove the old one; the command as written would raise `FileExistsError` against the existing experiment directory. This is a documentation/UX issue.
- Dataset regeneration is deterministic in principle (fixed split, fixed keys, fixed transform), and the manifest hashes are recorded. It was not re-run, so byte-for-byte regeneration is **not verified** in this audit; the stored arrays match the recorded hashes.

## 9. API audit

Verified by reading `api/main.py` and by the test suite; the live server was **not** started, so endpoint behavior is code-verified rather than runtime-exercised.

| Requirement | Finding |
|---|---|
| Deterministic checkpoint discovery | `_find_cryptovit_checkpoint` reads `CRYPTOVIT_CHECKPOINT` or `cryptovit.checkpoint`; no directory scan; relative paths resolve against the project root |
| Only configured experiment loaded | yes; no fallback to Standard ViT; no random-init model served |
| Path traversal | no user-controlled path; config/env only |
| Strict loading | `weights_only=True`, `strict=True` |
| Architecture validation | `CRYPTOVIT_EXPECTED_ARCH` exact match on 8 fields |
| Metadata validation | rejects smoke runs, `test_evaluations != 1`, wrong class mapping, `num_samples != 10000`, missing accuracy, unsupported key policy |
| Key fingerprints | `_check_key_policy` compares SHA-256[:16] against manifest key ids; rejects keys outside policy with 400 |
| `/predict` input | ciphertext + key; no decryption; requires exactly 96×96; normalization identical to dataset loader |
| Invalid/blank/missing key | 400 for blank; 422 for missing form field; 400 for outside-policy |
| Input validation | upload byte limit, pixel limit, side limit, PNG/JPEG only, single frame, mode L/RGB/RGBA, `verify()` |
| Error leakage | generic client messages; server logs exception type; `/health` and `/model_info` expose relative checkpoint paths (low) |
| Model reloads / leaks | global model loaded at startup; no per-request reload |
| Confidence / top-k | softmax, descending `topk`, class names in CIFAR order; finite-logit check |

Concrete issues:

1. **Silent disablement on load failure.** `_load_cryptovit_model` catches **all** exceptions, logs only the type, and returns `(None, None, None)` (`api/main.py:190-231`). `/predict` then returns 503 “pending validation”. If a real checkpoint exists but its metadata fails validation, the operator sees the same message as “no checkpoint configured”. This is safe (no fallback, no wrong model) but operationally misleading.
2. **No checkpoint-content binding.** The API validates architecture metadata but never compares the checkpoint file’s SHA-256 with `run_metadata.json`. A same-architecture checkpoint swapped into the path would load silently. The recorded hash exists and should be checked.
3. **Key policy is a fingerprint allowlist, not a ciphertext check.** For a fixed-key model this correctly prevents using an untrained key. It cannot verify that the uploaded ciphertext actually came from that key; a ciphertext encrypted under a different key with the allowed key supplied will be classified anyway. The UI should state that the key is an *input*, not an integrity check.
4. **`/encrypt` is unbounded by the model contract.** It accepts up to 1,048,576 pixels and runs the Python RK4 generator for the full sequence plus security metrics. A 1024×1024 upload is ~1M chaotic steps plus metrics on the event loop; this is a cheap local DoS and can block other requests. For a demo bound it far below that, or offload/limit.
5. **API tests use a stub model.** `tests/unit/test_api_cryptovit.py` monkeypatches `_cryptovit_model` with `StubCryptoViT`; the success-path test verifies wiring, not the real forward pass. `test_api_endpoints.py` does load the real baseline checkpoint for plaintext, but the encrypted path is not end-to-end tested against the real CryptoViT checkpoint.
6. **No authentication.** The server binds localhost in the documented command and the dashboard says so. If it is ever exposed, `/encrypt`, `/decrypt` and `/predict` are open. This is acceptable for a local capstone demo only if stated.

## 10. Dashboard audit

Verified by reading `dashboard/app.py` and `dashboard/state_helpers.py`; the Streamlit server was not started, so this is code-verified, not click-tested.

| Requirement | Finding |
|---|---|
| Plaintext → 96×96 → encrypt → display → predict | code follows this; `cv_plain96 = cv_orig.resize((96,96), Image.BILINEAR)`; `/encrypt` returns PNG bytes; `/predict` receives those exact bytes |
| Ciphertext passed to CryptoViT | yes (`files={"file": ("cipher.png", st.session_state["cv_enc_bytes"], ...)}`) |
| Never classifies decrypted plaintext | yes; decryption is a separate button and separate API call |
| Key used for encryption matches prediction | same `cv_key` widget is sent to both calls; for the fixed-key model the API rejects a non-policy key |
| Key material handling | password-type input; not logged by the dashboard; held in `session_state` and sent to localhost |
| Stale results when image changes | cleared via `check_and_update_cryptovit_source_image` → `reset_cryptovit_derived_state` |
| Stale results when key changes | **not cleared**. `cv_key` is a plain text input at `app.py:692`; state is reset only on image change or on the next Encrypt/Predict click |
| Error states | API offline, HTTP errors, unreadable uploads, ground-truth mismatch all handled |
| Experimental vs cryptographic security | Tab 5 disclosure and sidebar privacy notice state that no cryptographic security is claimed |
| Accuracy matches checkpoint | read from `/health`, which reads the validated `run_metadata.json` |
| Unseen keys | caption says the fixed-key checkpoint only defines predictions for its training key; Tab 1 says multi-key results do not exist |
| Fixed-key vs multi-key | correctly separated in text; no multi-key result is shown |

Issues:

1. **Stale ciphertext/prediction after a key change (High).** Changing the key leaves the previous ciphertext, prediction, decryption image and metrics on screen. With the current single-key policy, pressing Predict with a different key returns a 400, so the stale prediction is not *silently* recomputed under the new key. But the old prediction remains visible next to a new key, and the old decryption remains visible (it will not match the new key). In a future multi-key model, the API would accept the new key and silently classify ciphertext from the old key — a correctness bug. Clear `cv_enc_*`, `cv_pred`, `cv_dec_img` and `cv_metrics` whenever `cv_key` changes.
2. **“Privacy-Preserving” framing.** The page title and hero copy promise privacy preservation, while the classifier is explicitly given the key and no privacy property is measured. The Tab 5 disclosure is good, but the headline contradicts it. Also “hyperchaotic” is presented as fact; §4.6 shows it is unsupported.
3. **“Validated checkpoint served”** (Tab 5) reads as validation of key conditioning. The checkpoint passed metadata and held-out-accuracy checks; it did not pass a key-conditioning check. Reword.
4. **The UI shows 32.79% prominently** with a correct “single fixed key” caveat, but does not show the key-agnostic diagnostic (mismatch ≈ same accuracy). For an honest review, show that warning next to the number.

## 11. Test-suite audit

### 11.1 Execution

Command: `.venv/Scripts/python.exe -m pytest -q`

Result: **170 passed, 0 failed, 0 skipped, exit status 0, 84.61 s**, no warnings printed. `pytest.ini` sets `testpaths = tests`, `addopts = -v --tb=short`; the `-q` flag reduced verbosity. Five tests in `tests/integration/test_phase1_pipeline.py` ran and passed (the module docstring says they should skip unless `--run-integration`; the marker is not wired to a skip hook, so they run by default — a documentation inconsistency, not a failure).

Coverage by file (2,249 test lines): encryption 300, encryption dataset 185, API endpoints 372, API CryptoViT 220, keyed model 166, trainer 122, dashboard state 196, dashboard samples 24, ViT 241, metrics/security 82, config 54, seed 52, dataset 161, integration 74.

### 11.2 What genuinely verifies behavior

- `tests/unit/test_encryption.py` is the strongest module: reversible round trips, wrong-key divergence, permutation inverse, DNA encode/decode, diffusion inverse, invalid shapes/dtypes, cache equivalence. These would catch a broken transform.
- `tests/unit/test_encrypted_dataset.py` checks manifest loading, lengths, source indices, key requirements, normalization and the per-sample key pairing.
- `tests/unit/test_trainer_keyed.py` checks that 3-tuples are unpacked and forwarded; it uses a stub model, so it verifies the trainer contract, not the real architecture.
- `tests/unit/test_api_endpoints.py` loads the real baseline checkpoint when present and exercises upload limits, malformed images, blank keys and the pending-CryptoViT path. `test_api_cryptovit.py` verifies metadata gating, key policy, ciphertext size and response shape.
- `tests/unit/test_dashboard_state.py` verifies image-change invalidation and key-blankness; it does **not** test key-change invalidation (because that behavior does not exist).

### 11.3 What does not verify the research mechanism

- **Key-conditioning tests are structurally weak.** `test_different_keys_change_the_representation` uses a randomly initialized tiny model and only asserts outputs are not allclose. A rank-one collapse passes. `test_key_conditioning_parameters_receive_gradients` only asserts nonzero gradients. There is no test of prediction agreement, logit effect size, per-key accuracy, or a trained checkpoint. The suite can be 170/170 green while key conditioning is inoperative — and it is.
- **API success tests use a stub model** (`StubCryptoViT`), so they do not exercise the real forward pass, key MLP, normalization or checkpoint. The real checkpoint is only used in the plaintext baseline tests.
- **No multi-key end-to-end test.** Nothing trains or evaluates on more than one key; `test_unpack_batch`-style checks cannot catch key/ciphertext misalignment under a real multi-key loader.
- **No chaos test.** `sensitivity_test()` returning 0.0 is untested; a test asserting a nontrivial divergence would have exposed the issue.
- **No test for dashboard key-change staleness**, no test that ciphertext (not plaintext) is sent, no browser-level test of the workflow.
- **No golden ciphertext.** All encryption equality tests compare two calls in the current code, so a refactor that changes both sides identically would pass.
- **Missing edge cases**: non-ASCII/bytes keys at the API boundary, empty bytes key, malformed PNG/JPEG, concurrent requests, multi-worker DataLoader with keys, held-out-key split loading, NaN/Inf image tensors.

Test count is not evidence of correctness. The suite is good on encryption mechanics and API gating, and weak exactly where the research claim lives.

## 12. Research methodology and claim audit

### 12.1 What the current results establish

| Result | What it supports | Status |
|---|---|---|
| Standard ViT plaintext 69.11% | A plaintext CIFAR-10 baseline exists and is reproducible from its checkpoint | Reliable as a baseline, with capacity/budget caveat |
| CryptoViT ciphertext, correct key 32.79% | On one fixed key, this checkpoint classifies the official encrypted test set at 3.28× chance | Reliable, single seed, no CI |
| CryptoViT ciphertext, mismatched key 33.46% | The checkpoint is largely key-agnostic; changing the key does not reduce accuracy | Reliable as a negative sensitivity finding |
| Standard ViT plaintext-trained on ciphertext 9.81% | Ciphertext is out-of-distribution for a plaintext model | Reliable as a diagnostic only |
| Decrypt→Standard ViT 70.50%, 200 samples, 200/200 identical predictions | The transform is exactly reversible and preprocessing is consistent | Reliable as a sanity check, not a baseline |
| Multi-key smoke 10.5% | Pipeline executes; chance-level as expected | Not a result (and correctly labelled so) |

### 12.2 What the results do not establish

Each of these is a separate claim and must not be conflated with the above:

- **Encrypted-domain classification** (supported at 32.79% for one key) ≠ **key-conditioned classification** (not supported; §5).
- **Key-conditioned classification** ≠ **multi-key classification** (no multi-key model exists).
- **Multi-key classification** ≠ **generalization to unseen keys** (no held-out-key result exists; the only held-out data is a 200-sample smoke set).
- **Any accuracy result** ≠ **cryptographic security** (no security property is demonstrated; the generator is not chaotic in the tested regime; deterministic keystream reuse; no authentication).
- **Encrypted-domain accuracy** ≠ **privacy preservation** (the server receives plaintext for encryption, the classifier receives the key, and no threat model or leakage metric is defined).
- **A single fixed-key result** ≠ **statistical significance** (one seed, one key, 10,000 test images; the binomial standard error on 32.79% is ≈0.47 points, but seed/model variance is not measured).

The experiment report is unusually candid about most of this (§7 “What this run does and does not show”), which is a strength. The overreach is in naming and framing (“CryptoViT”, “privacy-preserving”, “hyperchaotic”), and in the comparison table implying a controlled cipher-cost measurement.

### 12.3 Comparison validity

The table on the report cover mixes models with very different capacity and training budgets:

| Model | Params | Epochs | Training time | Input |
|---|---:|---:|---:|---|
| Standard ViT baseline | 525,994 | 60 | 5,454 s | plaintext |
| CryptoViT | 3,042,634 | 21 (early stop) | 2,632 s | ciphertext |

The CryptoViT model is 5.8× larger, mostly because of a 1.6M-parameter convolutional patch embedder and a 978k-parameter key MLP. The 36-point accuracy gap cannot be attributed to the cipher alone. A fair control would train the **same architecture and budget** (a) on plaintext and (b) on ciphertext with the key branch removed, and compare. That experiment does not exist.

### 12.4 Claims that can be presented now

- “The implemented transform is exactly invertible: decrypt→classify reproduces the plaintext prediction path (200/200).”
- “A CryptoViT checkpoint trained on ciphertext from one fixed research key reaches 32.79% on the official CIFAR-10 test split, 3.3× chance, single seed.”
- “The same checkpoint is largely key-agnostic: a mismatched key changes 16.5% of predictions but leaves accuracy unchanged; zero and random key embeddings behave similarly.”
- “A plaintext-trained ViT scores at chance on ciphertext (9.81%), so the ciphertext result is not explained by a plaintext model trivially reading the cipher.”
- “No multi-key, unseen-key, privacy or cryptographic-security claim is supported.”

### 12.5 Claims that must remain future work

- Key-conditioned classification, key generalization, multi-key robustness, held-out-key accuracy.
- Any security/confidentiality/privacy property, including “hyperchaotic” and “cryptographically secure”.
- “The cipher costs X% accuracy” until a capacity/budget-matched control exists.
- Statistical significance or seed robustness.

## 13. Performance and resource audit

Observations from recorded artifacts and the read-only probes; no training or benchmark was started.

| Item | Value | Source / note |
|---|---|---|
| Training time | 2,631.95 s for 21 epochs (~125 s/epoch) | `test_metrics.json`, `training.log` |
| Training throughput | 45,000 samples / 125 s ≈ 360 img/s | derived |
| Inference throughput | 390.0 img/s | recorded eval |
| Batch-1 latency | 8.16 ms | recorded, 20 warmups + 100 trials, key included |
| Peak eval VRAM | 688.6 MB | recorded; training VRAM not logged |
| GPU | RTX 2050, 4 GB | environment |
| Checkpoint | 36.6 MB | measured |
| Dataset | 1.6 GB (1.24 GB train + 138 MB val + 276 MB test) | measured |
| Dataset generation | 60,000 images in ~287 s (~209 img/s, 4.8 ms/image) | generation log + report |
| Encryption cost | dominated by Python RK4 integration; ~4.8 ms/image at 96×96 | derived |

Assessment:

- The numbers are internally consistent: 21 × 125 s ≈ 2,625 s; 45,000/125 ≈ 360 img/s; 10,000 test images at 390 img/s ≈ 26 s, matching the log’s 16:54:28→16:54:54 evaluation window.
- The model is small and the RTX 2050 is weak; 125 s/epoch for 703 steps (5.6 steps/s) is plausible but suggests the pipeline may be CPU/DataLoader-bound rather than GPU-bound. No profiler was run; **GPU utilization and data-loader bottleneck are not verified**.
- Training peak VRAM is not logged, so only evaluation peak (689 MB) is known. The 4 GB card has ample headroom for this model at batch 64, but the claim is unverified for training.
- CPU/GPU consistency: the fp32 GPU re-evaluation reproduced 32.81%; CPU inference was not benchmarked. Encryption is CPU-only.
- The encryption generator is Python-loop based; it is the dominant cost of dataset generation and is also exposed synchronously in `/encrypt`. That is a scaling and availability concern, not a training concern.

## 14. Critical findings

### C-01 — Key conditioning is inoperative in the trained checkpoint

- **Severity:** Critical. **Status:** Verified on the existing checkpoint (no retraining).
- **Evidence:** Correct key 33.45%, mismatched 33.45%, zero 33.65%, Gaussian random 33.60%, uniform random 33.70% on 2,000 official test ciphertexts. Mismatched-key agreement 84.15%; mean |Δlogit| 0.1624 against logit σ ≈ 1.0. Key offset L2 17.98 vs `pos_embed` 2.08; `cos(offset_correct, offset_wrong) = −0.9957`; first principal component of key-MLP outputs over 50 keys explains 99.684% of variance; `key_to_embedding` has 30 unique values in 256 dims; key-MLP gradient share ≈3.4%. Code: `src/cryptovit/models/positional_encoding.py:217-243`, `key_to_embedding` at 246-269; `src/cryptovit/models/cryptovit.py:184-232`.
- **Why it matters:** The research objective is key-conditioned encrypted-domain classification. A model that produces the same accuracy with zero or random key input is not key-conditioned. The current 32.79% is an encrypted-domain result, not a key-aware one. Any multi-key experiment run on this mechanism risks measuring a key-ID shortcut, not key conditioning.
- **Recommended action:** Replace additive positional injection with a content-interacting key mechanism (FiLM/scale-shift per token, key-conditioned attention bias, or concatenating the key embedding into every patch token), and add a controlled two-key test in which ciphertext under key A + embedding A must beat ciphertext A + embedding B by a pre-registered margin. Do not launch multi-key training before that test passes.
- **Blocks further experiments:** **Yes.**

### C-02 — “Hyperchaotic” is unsupported and contradicted by the generator’s behavior

- **Severity:** Critical (to the stated method and any security framing). **Status:** Verified numerically; no repository Lyapunov analysis exists to contradict this.
- **Evidence:** `HyperchaosSystem.sensitivity_test(1000, 1e-10)` returns **0.0**. A 1e-3 perturbation decays to 2.84e-4 after 1,000 RK4 steps. Benettin largest-Lyapunov estimate ≈0.000000 at h=0.01 and h=0.001. Autocorrelation peaks at lag 90 (0.9988), 180 (0.9971). Every pair among 8 keys has cross-correlation **1.000000** at some lag. Code: `src/cryptovit/encryption/chaotic_map.py:182-205` (`generate`), `254-310` (`sensitivity_test`); the module docstring claims “two positive Lyapunov exponents”.
- **Why it matters:** Keys are not independent pseudorandom streams; they are phases of one common orbit. The effective diversity is far below 256 bits, and the name “hyperchaotic” is not evidence. This invalidates the chaos-based security narrative and any claim that the cipher provides strong key separation.
- **Recommended action:** Either (a) replace the generator with one whose positive Lyapunov spectrum is measured and documented (and add a test that fails when `sensitivity_test` is ~0), or (b) drop “hyperchaotic” and “chaos-assisted” from code, reports and UI, and describe the transform as a deterministic keyed permutation/diffusion. Re-derive/verify the cipher’s key separation before any new dataset is generated.
- **Blocks further experiments:** **Yes**, for any experiment whose premise is chaos or cryptographic key separation. Classification experiments can proceed with honest naming.

### C-03 — Deterministic keystream reuse and shared RGB streams make security claims untenable

- **Severity:** Critical if any confidentiality/security claim is made; otherwise High for design hygiene. **Status:** Verified experimentally.
- **Evidence:** Same key + same shape ⇒ identical permutation and keystream for every image; identical plaintext ⇒ identical ciphertext. All three RGB channels share the same permutation, keystream and rule sequence (`diffusion.py:76`, `permute_image`); an RGB image with identical channels encrypts to identical ciphertext channels. The keystream is a single sequence, so a smaller-shape ciphertext shares its prefix with a larger one. No nonce, IV, salt or MAC exists.
- **Why it matters:** Equality leakage, channel-structure leakage and cross-shape prefix reuse are structural. The transform is reproducible, which is good for a dataset, but it is not semantically secure and cannot support a “privacy-preserving” claim.
- **Recommended action:** If security is a goal, add a per-image nonce/IV to the key derivation and independent per-channel streams, and authenticate ciphertext. If security is not a goal, explicitly scope the transform as a deterministic research obfuscation and remove security language. Do not claim confidentiality in the capstone.
- **Blocks further experiments:** No for classification; **Yes** for security/privacy claims.

## 15. High-priority findings

### H-01 — The headline comparison is not capacity- or budget-matched

- **Severity:** High. **Status:** Verified from metadata.
- **Evidence:** Baseline ViT 525,994 params, 60 epochs, 5,454 s. CryptoViT 3,042,634 params, 21 epochs, 2,632 s. CryptoViT’s `CryptoPatchEmbedding` alone is 1.61M params; key MLP is 0.98M. Report compares 69.11% vs 32.79% as a cipher cost.
- **Why it matters:** The gap conflates encryption with 5.8× capacity and a different training budget; it cannot support “the cipher costs ~36 points”.
- **Recommended action:** Train a capacity- and epoch-matched Standard ViT on plaintext and a key-free ViT on ciphertext, same split, same augmentation, same schedule. Report the four-way comparison. Alternatively, report parameter count and budget next to every row and explicitly disclaim the comparison.
- **Blocks further experiments:** No, but it blocks the “cost of encryption” claim.

### H-02 — No trained Standard ViT-on-ciphertext control

- **Severity:** High. **Status:** Verified.
- **Evidence:** `scripts/evaluate_ciphertext_diagnostic.py` applies the plaintext-trained baseline to ciphertext (9.81%). No model was trained on ciphertext without the key branch/CryptoPatchEmbedding.
- **Why it matters:** 9.81% only shows that a plaintext model is out of distribution. It does not show that CryptoViT’s architecture is necessary, or that the ciphertext is unlearnable by a standard ViT.
- **Recommended action:** Add a Standard ViT trained from scratch on the same ciphertext (no key) with matched budget. This is the correct ablation for “does the CryptoViT design help?”.
- **Blocks further experiments:** No, but it blocks architectural claims.

### H-03 — The key representation is rank-limited and the key MLP is oversized and collapsed

- **Severity:** High. **Status:** Verified on the checkpoint.
- **Evidence:** `key_to_embedding(key, 256)` repeats the 32-byte digest eight times; `key_to_embedding("abc", 256)` has 30 unique values. Key MLP = 978,656 params (32.2% of model) with rank-1 output (99.684% variance in PC1).
- **Why it matters:** Even with multi-key training, the input has at most 32 independent coordinates and the learned mapping has collapsed to one direction; the branch has little capacity to represent key-specific behavior in a useful way.
- **Recommended action:** Use a proper learned key embedding (an embedding table indexed by key id, or a projection of the full 256-bit digest without 8× repetition), reduce the key MLP, and normalize its output so it is comparable to `pos_embed`. Validate rank/effective dimensionality before and after training.
- **Blocks further experiments:** **Yes**, together with C-01.

### H-04 — Dashboard keeps stale ciphertext/prediction when the key changes

- **Severity:** High (currently mitigated by the fixed-key API policy; becomes a silent correctness bug in multi-key). **Status:** Verified by code inspection, not runtime.
- **Evidence:** `cv_key = st.text_input(...)` at `dashboard/app.py:692`; derived state is cleared on image change and on Encrypt/Predict button presses (`app.py:746-748`, `803`), not on key change. `cv_dec_img` and `cv_pred` survive a key edit.
- **Why it matters:** A user can change the key and still see a prediction/decryption produced with the old key. For the fixed-key model Predict will 400, but the stale result stays visible; with multiple accepted keys it would silently mislabel.
- **Recommended action:** Store the key (or its fingerprint) alongside derived state and invalidate when it changes; clear ciphertext, metrics, prediction and decryption together. Add a dashboard-state test.
- **Blocks further experiments:** No, but it must be fixed before a multi-key demo.

### H-05 — API silently disables a real-but-invalid checkpoint and does not bind metadata to file content

- **Severity:** High. **Status:** Verified by code inspection; tests cover gating but use stubs.
- **Evidence:** `_load_cryptovit_model` catches all exceptions and returns `None` (`api/main.py:190-231`); `/predict` then says “pending validation”. No SHA-256 check against `run_metadata.json`. `test_api_cryptovit.py` injects `StubCryptoViT`.
- **Why it matters:** Operational failures look like “not configured”, and a swapped same-architecture checkpoint would load silently. The user cannot distinguish “not validated” from “validation failed”.
- **Recommended action:** Record a distinct startup error/readiness state with the validation reason (without leaking sensitive paths), verify the checkpoint SHA against metadata, and add one integration test that loads the real fixed-key checkpoint through the API and classifies a real ciphertext.
- **Blocks further experiments:** No, but required before serving a demo.

### H-06 — The test suite cannot detect key-conditioning failure

- **Severity:** High. **Status:** Verified by reading tests and running the suite.
- **Evidence:** `test_different_keys_change_the_representation` uses random init and only `not allclose`; `test_key_conditioning_parameters_receive_gradients` only checks nonzero gradients. No test uses the trained checkpoint, prediction agreement or accuracy under key change. 170/170 pass while C-01 holds.
- **Why it matters:** The suite gives false confidence precisely on the central research mechanism.
- **Recommended action:** Add a regression test that loads a small trained fixture, asserts a minimum accuracy drop or prediction-disagreement threshold for a mismatched key, and fails if correct/zero/random are statistically indistinguishable. Add a chaos-sensitivity test (or delete the chaos claim).
- **Blocks further experiments:** No, but needed before trusting future results.

### H-07 — Checkpoints lack research provenance

- **Severity:** High. **Status:** Verified.
- **Evidence:** Checkpoint keys are `epoch`, `model_state_dict`, `optimizer_state_dict`, `val_acc`, `train_acc`; no config, dataset manifest hash, key fingerprint, split hash or code commit. Reproducibility depends on an adjacent `run_metadata.json`.
- **Why it matters:** A checkpoint copied out of its experiment directory is unidentifiable; re-evaluation could silently use the wrong dataset/key.
- **Recommended action:** Embed a provenance dict in every checkpoint (`model_config`, `data_manifest_sha256`, `key_fingerprints`, `split_indices_sha256`, `git_commit`, `seed`, `image_size`) and have the API validate it. This is a small, high-value change.
- **Blocks further experiments:** No, but required for a credible multi-key artifact trail.

### H-08 — No multi-key or held-out-key result exists

- **Severity:** High (for the research program). **Status:** Verified.
- **Evidence:** `data/encrypted/cryptovit_cifar10_multikey_v1/` does not exist; only `multikey_smoke_v1` (200 samples) exists. `experiments/cryptovit_cifar10_multikey_20261114/` contains only the protocol. The smoke run reached 10.5% (chance) and is correctly labelled “not a result”.
- **Why it matters:** The only experiment that could support a key-generalization claim has not been run. The fixed-key result cannot substitute.
- **Recommended action:** Generate the full multi-key dataset with the documented keys, run the pre-registered protocol, and report per-seen-key and per-held-out-key accuracy separately. Do this **after** C-01/H-03 are fixed so the result is interpretable.
- **Blocks further experiments:** It is the next experiment, not a blocker to fixing the mechanism.

### H-09 — Overfitting is genuine but not fully diagnosed

- **Severity:** High (research quality). **Status:** Verified gap; cause partially verified.
- **Evidence:** Train 91.76% vs val 27.10% at epoch 21; val loss rises monotonically after epoch 6. Checks ruled out preprocessing mismatch, label/key mismatch, train/eval mode and split leakage. BatchNorm in the conv front end and the deterministic ciphertext dataset remain plausible contributors.
- **Why it matters:** A 3M-parameter model memorizing 45k ciphertexts makes the 32.79% a weak estimate of what the architecture can learn. The report attributes it to overfitting, which is plausible, but no regularization/augmentation ablation was run.
- **Recommended action:** Run controlled regularization experiments (dropout/drop-path, weight decay, smaller embed/conv width, early stopping on loss), and a ciphertext-appropriate augmentation or mixup study. Diagnose BatchNorm by comparing train/eval running statistics. Report train/val curves for each.
- **Blocks further experiments:** No, but it limits the value of further single-run tuning.

### H-10 — Single seed, no confidence intervals, and post-hoc test diagnostics

- **Severity:** High (claims). **Status:** Verified.
- **Evidence:** One seed, one key, one run. `test_evaluations: 1` in metadata, but `evaluate_ciphertext_diagnostic.py` re-evaluates the same test set several times after selection for analysis; that is acceptable post-hoc analysis but must not be presented as independent confirmation.
- **Why it matters:** 32.79% has a binomial SE ≈0.47 points, but seed variance is unknown. Differences of 0.67 points (correct vs mismatched) are meaningless without repeated seeds.
- **Recommended action:** Run at least 3 seeds for the final configuration, report mean ± SD, and keep the test set untouched until the final model is frozen. Label all post-hoc diagnostics as exploratory.
- **Blocks further experiments:** No, but required for capstone claims.

## 16. Medium- and low-priority findings

| ID | Finding | Severity | Status | Evidence / action |
|---|---|---|---|---|
| M-01 | API `/encrypt` allows up to 1M pixels and runs the Python RK4 generator plus metrics synchronously | Medium | Verified | `MAX_IMAGE_PIXELS = 1,048,576`; bound below the model contract or offload; protects availability |
| M-02 | `compute_all_security_metrics` is called without `key`/`encrypt_fn`, so `key_sensitivity` never runs; “NPCR” is plaintext-vs-ciphertext | Medium | Verified | `api/main.py` encrypt handler; rename fields or pass the key and a controlled differential; do not call it a security test |
| M-03 | Two parallel encrypted-dataset implementations (`encrypted_dataset.py` online/precomputed vs `precomputed_encrypted.py`) | Medium | Verified | Different contracts (2-tuple vs 3-tuple) and different on-disk layouts; legacy path can drift; delete or clearly deprecate |
| M-04 | Architecture/checkpoint reconstruction duplicated in API, train script, diagnostic script and decrypt script | Medium | Verified | Four places parse `run_metadata.json` and set model fields; one schema change breaks all; centralize a `load_experiment_model()` |
| M-05 | Dashboard is a 949-line monolith owning UI, API calls, validation, state and copy | Medium | Verified | Split into tab modules and a service layer; the CryptoViT tab alone is ~250 lines |
| M-06 | The fixed-key report’s “changes predictions for only ~16%” is accurate, but the prose “key branch receives gradients” reads as evidence of use | Medium | Verified | Gradient existence ≠ effect; state the measured effect size and the zero/random controls |
| M-07 | `decrypt_then_classify` uses 200 samples and PIL resize vs baseline torchvision resize | Medium | Verified | ±3.2-point SE; preprocessing differs; run full test with matched transform or label it a sanity check (it is already labelled as such) |
| M-08 | `configs/base.yaml` says `dataset.image_size: 224` while the experiment uses 96; `encryption.enabled: false` is unused | Low | Verified | Scripts override to 96; the flag is decorative; align config or document the override |
| M-09 | `key_fingerprint` is 64 bits; metadata do not include a full key hash | Low | Verified | Collision risk is negligible for a demo but not a cryptographic binding; use full SHA-256 in provenance |
| M-10 | `EncryptionStreams` validates key non-emptiness but `encrypt()` does not document key-type rejection; `None` fails with a raw `TypeError` | Low | Verified | Add an explicit key-type check with a clear message |
| M-11 | `sensitivity_test` is a public diagnostic returning 0.0 and is never asserted | Low | Verified | Either fix the generator or remove the method; as written it advertises a property the system lacks |
| M-12 | Pytest integration marker is not wired to a skip hook; integration tests run by default despite the docstring | Low | Verified | Add `--run-integration` gating or update the docstring |
| M-13 | API tests use `StubCryptoViT` for the encrypted success path | Medium | Verified | Add a real-checkpoint API integration test (also H-05) |
| M-14 | `/health` and `/model_info` expose relative checkpoint paths | Low | Verified | Local demo only; consider omitting paths from public responses |
| M-15 | No authentication on any endpoint | Low (local) / High if exposed | Verified | Document localhost-only; do not bind 0.0.0.0 |
| M-16 | Encrypted images are normalized with CIFAR-10 plaintext mean/std | Low | Verified | Arbitrary but consistent across train/eval; document that the statistics are not fitted to ciphertext |
| M-17 | `train_cryptovit.build_cryptovit_model(feature_dim=...)` accepts an unused argument | Low | Verified | Remove dead parameter |
| M-18 | Report’s reproduction command cannot be re-run into the existing experiment directory (`FileExistsError`) | Low | Verified | Document a new output directory or a `--force` path with explicit confirmation |
| M-19 | `_DNA_XOR` is 2-bit XOR, while the docstring describes a “cyclic group Z4” and cites literature tables | Low | Verified | Clarify the algebra; it is invertible, so this is documentation accuracy only |
| M-20 | No `torch.use_deterministic_algorithms(True)`; AMP and cuDNN may prevent exact retraining reproduction | Low/Medium | Verified | Set deterministic flags and document the performance cost, or state “near-reproducible, not bit-exact” |

## 17. Recommended remediation plan

Ordered by dependency and value. Nothing here was implemented during the audit.

### Phase A — Before any multi-key training (blocking)

1. **Redesign key injection (C-01, H-03).** Replace the additive positional offset with a mechanism that interacts with each token’s content: per-token FiLM (scale/shift), a key-conditioned attention bias, or concatenating a projected key vector to every patch token before the first block. Reduce the key branch from 978k parameters; replace the repeated 32-byte embedding with a proper key embedding (embedding table or a single 256-bit projection, no 8× repetition); normalize the offset relative to `pos_embed`.
2. **Build a controlled two-key gate.** Using two keys and the same images, verify that ciphertext under key A + embedding A beats ciphertext A + embedding B and zero/random embeddings by a pre-registered margin in accuracy *and* prediction disagreement, on validation only. No multi-key run until this passes.
3. **Fix the generator or the naming (C-02).** Either implement a verified chaotic/hyperchaotic stream (with computed Lyapunov exponents and a sensitivity regression test) or remove “hyperchaotic”/“chaos-assisted” and describe the transform honestly. Re-generate only if the transform changes, with explicit authorization.
4. **Make provenance explicit (H-07).** Embed model config, dataset manifest hash, key fingerprints, split hashes, seed and git commit in each checkpoint; verify the SHA in the API.
5. **Fix dashboard key invalidation (H-04)** and add its state test.

### Phase B — Before the multi-key result is interpreted

6. **Generate the full multi-key dataset** with the three documented training keys and two held-out keys; record per-split/per-key counts and cross-split source-index hashes in the manifest. Run the pre-registered training and report seen-key and held-out-key results separately (H-08).
7. **Add the missing controls (H-01, H-02):** a Standard ViT trained on the same ciphertext with the same budget and no key; and a capacity/epoch-matched plaintext ViT. Report the four-way comparison with parameter counts.
8. **Strengthen tests (H-06):** a trained-fixture key-effect test, a chaos-sensitivity test, a real-checkpoint API test, a multi-key loader alignment test, and a dashboard key-change test.
9. **Diagnose overfitting (H-09):** regularization/augmentation ablations, BatchNorm train/eval comparison, and train/val curves per configuration.

### Phase C — Before the capstone presentation

10. **Multi-seed evaluation (H-10):** at least three seeds, mean ± SD, test set frozen until the final model.
11. **Full-test decrypt→classify** with matched preprocessing; report it as a sanity check, not a baseline.
12. **Claim hygiene:** remove “privacy-preserving”, “hyperchaotic”, “secure” and “validated key-aware” from UI/report unless the corresponding evidence exists; attach the key-agnostic diagnostic to the headline number.
13. **Operational hardening:** bound `/encrypt`, decide on authentication if not localhost-only, and add a distinct “checkpoint failed validation” readiness state.
14. **Cleanup (quality):** one encrypted-dataset implementation, one experiment-model loader, split the dashboard into modules, remove dead parameters/legacy code.

---

## 18. Final readiness assessment

| Dimension | Rating | Basis |
|---|---|---|
| Research pipeline correctness | **Conditional** | End-to-end data flow, loader, trainer, strict reload and full-test reproduction all work. The research mechanism (key conditioning) does not. |
| Encryption implementation correctness | **Fail** | Permutation/DNA/diffusion are invertible and deterministic, edge cases pass, and the vectorized chain matches HEAD. But the specified generator is not chaotic, keys are phase-shifted copies of one orbit, and streams are reused without nonce. As an implementation of the stated “hyperchaotic” design it fails. |
| Key-conditioning validity | **Fail** | Correct, mismatched, zero and random embeddings are statistically indistinguishable (33.45–33.70%). Key branch is rank-1 and offset-dominated. |
| Dataset integrity | **Pass** | Lengths, labels, splits, key ids, manifest hashes, checkpoint hash and 5-sample round trips per split all verified; no train/val overlap; test is the official split. Multi-key dataset itself is not yet generated. |
| Training/evaluation validity | **Conditional** | Training mechanics, selection, no-grad validation and metrics are correct; the gap is genuine overfitting. Comparison controls are missing and the baseline is not capacity/budget-matched. |
| API correctness | **Conditional** | Strict architecture/metadata validation, no fallback, correct ciphertext-only path and key policy. Silent disablement, no SHA binding, stub-only encrypted success test, and the served checkpoint is key-agnostic. |
| Dashboard correctness | **Conditional** | Correct ciphertext workflow and honest multi-key caveats; stale state on key change, overreaching “privacy-preserving”/“hyperchaotic” copy. |
| Reproducibility | **Conditional** | 32.81% reproduces from the checkpoint; hashes match; artifacts are mutually consistent. Exact retraining is not guaranteed, the checkpoint lacks provenance, and the documented command refuses the existing directory. |
| Research-claim validity | **Conditional** | The narrow encrypted-domain (32.79%) and key-agnostic findings are valid and well-caveated. Key-conditioned, multi-key, unseen-key, privacy and security claims are not supported. |

### Bottom line

The implementation is **not ready for the next research phase as a key-conditioned CryptoViT**. It is ready to be described as a working encrypted-domain classification demo on one fixed key, with a documented negative result on key conditioning and on the “hyperchaotic” premise. Fix C-01/C-02/H-03 and establish the two-key gate before spending compute on multi-key training. The dataset, checkpoint reload and API gating are solid enough to build on.

---

## Appendix A — Four-dimension review

Scores are for the implementation as audited, judged against the documented CryptoViT objective and protocol. They are deliberately harsh; the audit exists to find gaps, not to certify.

### SPEC — 6/10

The requested pipeline exists end to end: encryption, dataset generation, keyed training, evaluation, API and dashboard. Edge cases and reproducibility are handled better than typical capstone code. What is missing is the research outcome: key-conditioned classification is not achieved, the “hyperchaotic” premise is not met, and the comparison lacks the controls that would let the result support a cipher-cost or architecture claim. The addition of a large key MLP and a 1.6M-parameter patch embedder also expanded scope beyond the smallest design that could test the hypothesis.

Highest-value gaps:
1. Key-conditioned classification is absent (correct vs zero/random indistinguishable).
2. “Hyperchaotic” is unsupported; the generator is quasi-periodic at best.
3. No capacity/budget-matched ciphertext control, so the comparison does not isolate the cipher.

### DESIGN — 5/10

The model and encryption modules are reasonably separated, and the dataset carries its own key embedding (good ownership). But the application layer is a grown monolith, and experiment reconstruction is duplicated.

Highest-value gaps:
1. `dashboard/app.py` (949 lines) owns UI, API calls, validation, state and copy; one change touches everything.
2. Model/checkpoint reconstruction is repeated in `api/main.py`, `scripts/train_cryptovit.py`, `scripts/evaluate_ciphertext_diagnostic.py` and `scripts/check_decrypt_then_classify.py`; one schema change breaks four places.
3. Two encrypted-dataset implementations with different contracts (`datasets/encrypted_dataset.py`, `datasets/precomputed_encrypted.py`) create two owners for the same idea.

### CORRECTNESS — 5/10

Exercised: encryption round trips (five shapes), wrong-key behavior, determinism, stream isolation, checkpoint strict reload, full-test reproduction, six key conditions, gradient connectivity, dataset hashes and split alignment, and the 170-test suite. Broken: key conditioning is inoperative, and the generator contradicts its own sensitivity diagnostic. Not exercised at runtime: the live API and the Streamlit dashboard (code-verified only), so their grade cannot exceed 6 by the audit’s own rule.

Highest-value gaps:
1. Key changes do not change accuracy; zero/random keys are equivalent to the correct key.
2. `sensitivity_test()` returns 0.0; keys are phase-shifted copies of one orbit.
3. Dashboard key-change staleness and API silent-disablement are real behavioral gaps.

### QUALITY — 4/10

There is good, concise code in the encryption package and the dataset loader. There is also a lot of machinery that the smallest version of this behavior would not need.

Highest-value gaps:
1. 978k-parameter key MLP whose measured effect is rank-one; 1.6M-parameter conv patch embedder; both could be far smaller for the same experiment.
2. 949-line dashboard and 2,249 lines of tests with weak key assertions; substantial duplication in checkpoint/model reconstruction and security-metric plumbing.
3. Legacy/dead paths (`encrypted_dataset.py` online mode, unused PE variants, unused `feature_dim`, decorative `encryption.enabled`) add maintenance surface. A 30–40% reduction is plausible without losing behavior.

### Single most valuable next pass

**Replace the key-injection mechanism with a content-interacting one and prove it with a controlled two-key test before any multi-key training.** Everything the project wants to claim depends on the key actually changing decisions; the current branch is a rank-one positional bias that the model can ignore. Fixing that first prevents a costly multi-key run that would only measure a key-ID shortcut.

---

*End of audit. No source, configuration, dataset, checkpoint, API or dashboard file was modified; no training was started; no remediation was performed.*

