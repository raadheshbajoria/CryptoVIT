# P6-B — KEY-DERIVATION AUDIT

Date: 2026-12-29. Audit of the P6-B implementation in `CryptoVIT-unified`
at HEAD `eea10c4`. No code was changed. No training, dataset or checkpoint
write.

Harness: `CryptoVIT-p6b-recovery/audit_p6b.py`, written for this audit. It
re-implements the documented derivation from scratch and compares it with the
production code. Raw output: `CryptoVIT-p6b-recovery/audit_p6b_output.json`.

Result: **122 checks, 0 failed.**

| Section | Checks | Scope |
|---|---|---|
| A | 23 | cipher-schedule root compatibility and round trips |
| B | 13 | determinism, independent re-implementation, cross-process |
| C | 8 | domain separation and width behaviour |
| D | 41 | empty, whitespace and malformed input rejection |
| E | 14 | model key contract and no silent fallback |
| F | 10 | manifest fingerprint binding on the real `smoke_v1` artifact |
| G | 7 | image/key correspondence under batching and shuffling |
| H | 6 | raw-key exposure and source-level fallback scan |

---

## 1. Canonical root per scheme (VERIFIED)

Production code: `key_schedule_root(key, scheme)` in
`src/cryptovit/models/key_conditioning.py`.

| Scheme | Production root | Established cipher code it must match | Result |
|---|---|---|---|
| `v1` | `SHA-256(key + b"perm")` | `encryption/key_generator.py:19` builds `KeyGenerator._perm_sys` from this seed | match |
| `v2` | same as `v1` | same `KeyGenerator` | match |
| `block<N>` | `SHA-256(key + b"block")` | `encryption/block_scheme.py:47` `seed = SHA-256(key + b"block")` | match |
| `cv_chaos_v3` | `crypto.chaos_v3.key_schedule.derive_root(key)` | `SHA-256(b"CryptoViT/v3/root" + key)` | match: the production function is called, not copied |

Functional checks, not only hash comparison:

- `KeyGenerator(key).pixel_permutation(128)` equals
  `HyperchaosSystem(SHA-256(key + b"perm"), transient_steps=1000).generate_indices(128)`
  for 3 keys, including a non-ASCII key. This proves the root is the seed the
  cipher actually uses.
- `derive_block_streams(...).block_perm` equals the stream built from
  `SHA-256(key + b"block")` for the same key.
- Encryption round trips are exact for `v1`, `v2`, `block2`, `block4` and
  `cv_chaos_v3` (96x96 for `cv_chaos_v3`).

### Interpretation of the `v1`/`v2` choice

`v1`/`v2` have two schedule seeds (`perm`, `diff`). P6-B uses the `perm` seed as
the canonical key identity and binds the scheme name into the model domain. The
`diff` seed is derived from the same key, so no key information is lost. This is
a design choice, not a new cipher rule, and it is documented in the P6-B
report. Consequence: `key_schedule_root(k, "v1") == key_schedule_root(k, "v2")`,
while the model inputs still differ (section 3).

---

## 2. Determinism (VERIFIED)

- The production embedding equals an independently written re-implementation of
  the documented formula for 2 keys x 3 schemes, bit for bit.
- Two calls in one process are equal.
- Two separate Python processes with `PYTHONHASHSEED=0` and `PYTHONHASHSEED=12345`
  produce the same 24-entry digest table. No dependence on hash randomisation,
  device, locale or library randomness.
- Output is `float32`, shape `(1, 256)`, all values in `[-1, 1]`.
- `str` and its UTF-8 `bytes` give the same embedding.

The implementation uses `hashlib.sha256` and fixed float arithmetic only, so the
result is reproducible across processes and machines.

---

## 3. Domain separation (VERIFIED)

```
block_i = SHA-256(b"CryptoViT/model/key-conditioning/v1" || 0x00 ||
                  scheme_utf8 || 0x00 || canonical_root || uint32be(i))
```

- Domain prefix, scheme and a 4-byte counter are all length-separated by `0x00`
  bytes or fixed-width fields, so `(scheme, root, counter)` cannot collide by
  concatenation.
- `v1`, `v2`, `block2`, `block4`, `cv_chaos_v3` give pairwise different
  embeddings for the same key. `v1` and `v2` differ only because the scheme name
  is bound; their roots are equal by design.
- `embed_dim=512` keeps the first 256 values equal to `embed_dim=256` (stable
  prefix), so a width change does not silently change existing inputs.
- No digest block repeats: values 0-31 differ from 32-63, so the old F5
  "32 independent values" limit no longer applies. The 256 values are 256
  independent hash bytes.

---

## 4. Empty and malformed keys (VERIFIED)

41 rejection checks. Every case below raises; no case is accepted:

| Input | Schemes | Exception |
|---|---|---|
| `None` | all | `ValueError` |
| `""`, `" "`, `"   "`, `"\t\n"` | all | `ValueError: key must not be empty or whitespace-only` |
| `b""`, `b"  "` | all | `ValueError` |
| `123`, `1.5`, `["k"]`, `{"k": 1}` | all | `TypeError` |
| `"  "` through `key_to_embedding` | n/a | `ValueError` |
| `"  "` through `legacy_key_to_embedding` | n/a | `ValueError` |
| unknown scheme `"rot13"` | n/a | `KeyConditioningError` |
| `block0` | n/a | `ValueError` from `parse_block_scheme` ("Block size must be >= 1") |
| `embed_dim=0`, `embed_dim=True` | n/a | `ValueError` |
| fingerprint not 16 lowercase hex | n/a | `KeyConditioningError` |
| wrong `expected_fingerprint` | n/a | `KeyConditioningError` |

Note: `block0` is rejected, but with the cipher's plain `ValueError` instead of
`KeyConditioningError`. The behaviour is explicit; only the exception class
differs. Recorded, not changed.

---

## 5. No silent training-key fallback (VERIFIED)

Source scan of `inference/pipeline.py`, `training/trainer.py`,
`models/key_conditioning.py`, `datasets/precomputed_encrypted.py`:

- No `key or self.train_key` and no `or self.train_key` expression exists. The
  only matches for the phrase are error messages that say "no fallback ...".
- `train_key` is used in exactly one place for model purposes: the encrypted
  image normalisation cache key (`hashlib.sha256(self.train_key.encode())`). It
  is not a conditioning input.
- Variant D is built with `key_contract="required"`.
- `ClassifierService._classify("D", ...)` rejects `None`, `""` and `"   "`
  before any forward pass.
- `ClassifierService.predict_encrypted(..., encrypt_first=False)` rejects a
  keyless variant-D request before inference.
- `Trainer._forward` uses the batch key, else the fixed key, else calls the model
  without a key. A required model then raises; the trainer does not catch it.
  The keyless call is the documented legacy `optional` path only.

Model-level results:

- `required` + `None` -> `ValueError`.
- `required` + raw `torch.Tensor` -> `ValueError` (unsupported representation).
- `required` + wrong width, wrong row count -> `ValueError`.
- `optional` + `None`, raw tensor or `KeyConditioning` -> accepted, as the
  explicit legacy interface.

---

## 6. Model does not hold the key (VERIFIED, with a stated limit)

- `KeyConditioning` has no key field; `repr()` of a conditioning derived from a
  secret string does not contain that string.
- The fingerprint is a 16-hex prefix of SHA-256, not the key.
- A hand-built `KeyConditioning` with a random embedding and an arbitrary
  fingerprint passes structural validation and is used by the model. This is a
  known limit: the model has no key and cannot re-derive it.
- `verify_key_conditioning(condition, key=...)` detects that forgery: it
  recomputes the fingerprint and the embedding and requires exact equality. A
  tampered embedding fails.
- `evaluation/key_conditions.py` accepts key material only, never a tensor or an
  embedding, so a diagnostic cannot label an arbitrary vector a "correct key".

Correct use, as documented: derive at the trust boundary, then verify with the
key when the key is available.

---

## 7. Trusted key identity from metadata (VERIFIED)

Real artifact: `data/encrypted/smoke_v1` in the original worktree, read only.

- Manifest `key_policy.key_ids[0].fingerprint` = `6b52c6404c3be9c1`.
- `key_fingerprint("CryptoViT-2026-fixedkey-experiment-A")` gives that exact
  value. The documented key reproduces the recorded identity.
- `PrecomputedEncryptedCIFAR` with that key returns a `KeyConditioning` whose
  fingerprint equals the manifest fingerprint and passes
  `verify_key_conditioning(key=...)`.
- The stored ciphertext decrypts exactly under that key and re-encrypts to the
  same bytes. A different key gives a different plaintext, so the ciphertext is
  genuinely tied to the key.
- A wrong key at dataset load raises `KeyConditioningError`; a missing key ring
  raises `ValueError`; a blank key raises.
- A copied manifest with the fingerprint removed raises `ValueError`. There is
  no "trust the key because none was recorded" path.

Claim boundary (correctly stated in the P6-B reports): a fingerprint links a key
to **trusted metadata**. A raw ciphertext array contains no key identity, so the
model cannot prove which key produced an arbitrary ciphertext. Neither this
audit nor the reports claim that fingerprints authenticate ciphertext.

---

## 8. Image/key correspondence (VERIFIED)

Real-cipher test built in a temporary directory (no dataset regeneration in the
repository): 9 images, 3 keys, `v1`, real `encrypt()`/`decrypt()`, real
`PrecomputedEncryptedCIFAR`, real collate.

- For all 9 samples: the stored ciphertext equals `encrypt(plain, sample_key)`,
  decrypts back to the plain image, does **not** decrypt to that image under a
  neighbouring key, and the sample's `KeyConditioning` fingerprint equals the
  fingerprint of the sample's own key.
- A shuffled `Subset` order (seeded permutation, batch size 4) keeps every row's
  embedding and fingerprint with its own image and label. The first sample is
  not index 0, so the order really changed.
- A truly shuffled `DataLoader` (`shuffle=True`) returns a valid
  `KeyConditioning` batch with no error.
- A batch of 9 images with per-sample keys equals 9 single-image calls
  (`allclose`, atol 1e-6). So batching does not mix keys.
- The batch records 3 distinct fingerprints.
- A batch that mixes `v1` and `v2` conditionings raises `KeyConditioningError`.

Training path: the existing trainer tests (part of the 337 focused tests) cover
moving a `KeyConditioning` to the device, per-batch keys and the fixed-key
fallback for legacy batches. This stage ran no optimizer step, as instructed.

Inference path: the focused inference tests and the 14 section-E audit checks
confirm that variant D conditions on the request key and that a missing key
raises before inference.

---

## 9. Findings from the audit

| ID | Severity | Finding | Action |
|---|---|---|---|
| R-1 | INFO | `block0` is rejected by the cipher parser with plain `ValueError`, not `KeyConditioningError` | recorded; behaviour is explicit |
| R-2 | INFO | a hand-built `KeyConditioning` passes structural checks | documented limit; use `verify_key_conditioning(key=...)`; no change |
| R-3 | INFO | `scripts/evaluate_ciphertext_diagnostic.py` passes a raw tensor and therefore works only with the legacy contract | recorded for the owner; it fails loudly, no silent fallback |
| R-4 | INFO | `v1`/`v2` share the perm root and differ only by bound scheme name | documented design choice |
| R-5 | INFO | historical weights were trained on the old embedding | needs a new run for canonical conditioning; stated |

No defect that changes a ciphertext, a key contract, a checkpoint or a training
result was found in the P6-B code.

---

## 10. Conclusion

The unified P6-B key derivation satisfies the audit points:

- v1, v2, block<N> and cv_chaos_v3 reuse the established cipher schedule roots
  and are functionally checked against the cipher's own seed construction.
- Deterministic across processes; domain-separated by scheme, domain prefix and
  counter.
- Empty, whitespace, `None`, wrong type, unknown scheme and malformed
  fingerprints are rejected explicitly.
- No raw-key logging and no key stored in the conditioning object.
- No silent training-key fallback in the inference or trainer path.
- Training, evaluation and inference share one derivation function.
- Manifest fingerprints bind the supplied key to trusted metadata, and the
  claim is not widened beyond that.
- Image/key correspondence holds under batching and shuffling.
