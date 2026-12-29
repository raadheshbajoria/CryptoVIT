# P2 CIPHER IMPLEMENTATION INVENTORY

Date: 2026-12-12
Inspected: the actual source in both worktrees, not earlier audit summaries.
Unified worktree: `feature/cryptovit-unified` at `eea10c49d92e600fd63f37377cb1068f6dd9da11`
Original worktree: `feature/cryptovit-review-demo` at `b5f63921ca421e7fb5856db1d97857d3b933e305`

Labels: VERIFIED = directly checked. IMPLEMENTED = present in source.
TESTED = covered by executed tests. PROPOSED = planned, not implemented.
UNVERIFIED = insufficient evidence. PENDING = needs a separate audit or decision.

---

## 1. Implementations found

| ID | Family | Source (unified) | Runs in unified | Deterministic | Nonce | Input geometry |
|---|---|---|---|---|---|---|
| `v1` | pixel permutation + DNA/byte diffusion | `src/cryptovit/encryption/encrypt.py` | yes, IMPLEMENTED | yes, per (key, shape) | none | `HxW` or `HxWx3` uint8, non-empty |
| `v2` | per-channel permutation + per-channel diffusion | same file, with `KeyGenerator.channel_*` | yes, IMPLEMENTED | yes, per (key, shape) | none | same as `v1` |
| `block<B>` | channel permutation, block shuffle, intra-block pixel shuffle, conditional inversion | `src/cryptovit/encryption/block_scheme.py` | yes, IMPLEMENTED | yes, per (key, shape, B) | none | `HxW` or `HxWx3` uint8, `H % B == 0` and `W % B == 0` |
| `cv_chaos_v3` | 96 px patch transform over a 15-orbit hyperchaos keystream | original worktree only: `hyperchaotic.py`, `key_schedule.py`, `transform_v3.py` | **no**, PROPOSED (P3) | yes, per (key, split, index) | derived, 16 bytes | `96x96x3` uint8 only |

Shared primitives used by `v1`, `v2`, `block<B>`: `permutation.py`, `diffusion.py`,
`dna.py`, `chaotic_map.py`, `key_generator.py`. All KEEP, unmodified in P2.

---

## 2. `v1` - original demo cipher

Location: `src/cryptovit/encryption/encrypt.py` (unified), lines of `encrypt` /
`decrypt` / `_key_streams`.

Entry points:

```python
encrypt(image: np.ndarray, key: str | bytes, transient_steps: int = 1000,
        scheme: str = "v1") -> tuple[np.ndarray, dict]
decrypt(encrypted: np.ndarray, key: str | bytes, meta: dict | None = None,
        transient_steps: int = 1000, scheme: str | None = None) -> np.ndarray
verify_roundtrip(image, key, transient_steps=1000, scheme="v1") -> bool
```

- Required inputs: uint8 `HxW` or `HxWx3`, non-empty. Wrong dtype raises
  `TypeError`; unknown scheme raises `ValueError`.
- Key: non-empty `str` or `bytes`. Derivation `SHA-256(key + b"perm")` and
  `SHA-256(key + b"diff")` seeds two independent 4D hyperchaotic systems.
- Pipeline, in order: pixel permutation (`argsort` of the x orbit) -> DNA XOR
  with a per-pixel rule -> chained byte XOR. Decryption reverses both stages.
- Output: same shape, dtype `uint8`; metadata `{shape, key_hash, scheme}` where
  `key_hash` is the full SHA-256 of the key bytes.
- Determinism: same key and shape always give the same ciphertext. There is no
  nonce. This is a reported property, not a security guarantee.
- Test coverage: 31 tests in `tests/unit/test_encryption.py` (primitives plus
  encrypt/decrypt), and 6 pinned cross-branch tests in
  `tests/unit/test_crypto_v1_compat.py`.
- Limitations: no nonce, no authentication, no semantic-security claim. The
  keystream is fixed per (key, shape), so identical plaintext blocks encrypt
  identically under one key.

VERIFIED: cross-branch byte identity. See section 9.

---

## 3. `v2` - per-channel variant

Location: `src/cryptovit/encryption/encrypt.py`; the two extra generators are
`KeyGenerator.channel_permutations(n, channels)` and
`KeyGenerator.channel_keystreams(n, channels)` in
`src/cryptovit/encryption/key_generator.py`.

- Same signature, key contract, output and metadata as `v1`.
- Difference: one independent permutation and one independent keystream per
  channel; the DNA rule sequence is shared.
- `v2` exists only in the unified tree. The demo tree has no `v2`.
- Test coverage: 22 tests in `tests/unit/test_encryption_scheme_v2.py`.
- Provenance of the `v2` design intent: UNVERIFIED. The source is the only
  evidence; no upstream design note was found in this clone.

---

## 4. `block<B>` - block permutation scheme

Location: `src/cryptovit/encryption/block_scheme.py`.

```python
parse_block_scheme(scheme: str) -> int | None          # "block2" -> 2
derive_block_streams(key: bytes, height, width, channels, block,
                     transient_steps=1000) -> BlockStreams   # lru_cache(8)
block_encrypt(image, key: bytes, block: int, transient_steps=1000) -> np.ndarray
block_decrypt(encrypted, key: bytes, block: int, transient_steps=1000) -> np.ndarray
```

- Key: bytes. Seed `SHA-256(key + b"block")`, one hyperchaotic system.
- Streams: block permutation, intra-block pixel permutation, channel
  permutation, and one conditional-inversion bit per block.
- Encryption order: channel permutation -> blockify -> conditional `255 - x`
  inversion -> intra-block pixel shuffle -> block shuffle. Decryption runs the
  exact reverse.
- Geometry: both spatial sides must be divisible by `B`; `27x27` with `block2`
  raises `ValueError` before any maths.
- Output: same shape, dtype `uint8`; metadata as `v1` minus the DNA fields.
- Determinism: yes, per (key, shape, B).
- Test coverage: 18 tests in `tests/unit/test_block_scheme.py`, 12 in
  `tests/unit/test_encryption_scheme_block.py` (1 of those 12 fails only
  because `medmnist` is absent; see section 12).
- Limitations: no diffusion stage, so pixel values are only permuted and
  optionally inverted. Demo research reported plaintext recovery for `block2`
  from a single known pair. Treat it as a baseline, not a cipher.

---

## 5. `cv_chaos_v3` - Phase 3 transform (not ported in P2)

Present in the original worktree only. Preserved byte-for-byte in
`C:\Users\User\OneDrive\Desktop\Capstone Project\CryptoVIT-phase3-preservation`.

`src/cryptovit/encryption/hyperchaotic.py` (S0): parameters `a=10, b=8/3,
c=28, d=-1`, `h=0.005`, transient 2000. Exposes `map_ic(root_key, role,
channel)`, `integrate_states`, `integrate_x`, `byte_stream`,
`sample_to_byte`, `uint32_stream`, `lyapunov_spectrum`,
`scan_boundedness`, `key_orbits`, and `GeneratorDivergenceError` (fails
closed).

`src/cryptovit/encryption/key_schedule.py` (S1): `derive_root(key)` =
`SHA-256(b"CryptoViT/v3/root" || key)`; `derive_nonce(root_key, split_id,
index)` = `HMAC-SHA256(K0, b"CryptoViT/v3/nonce" || byte(split) ||
uint64be(index))[:16]`; `derive_streams`, `fisher_yates`,
`build_dna_table`, `key_material`, `derive_patch_permutation`.

`src/cryptovit/encryption/transform_v3.py` (S1):

```python
encrypt_image(image, key, split_id: int, index: int, stream_key=None) -> np.ndarray
decrypt_image(cipher, key, split_id: int, index: int, stream_key=None) -> np.ndarray
```

Geometry frozen at 96x96x3, 16x16 patches, 6x6 grid, 36 patches. Order:
patchify -> per-patch key permutation -> DNA substitution -> row pass ->
column pass -> per-image patch shuffle.

- Test coverage: 45 + 62 + 30 = 137 tests in the original worktree
  (`test_hyperchaotic.py`, `test_key_schedule.py`, `test_transform_v3.py`).
- Status in the unified tree: PROPOSED. The facade registers the identifier
  and refuses to run it.

---

## 6. Shared primitives - what the facade relies on

| Module | Exposes | Notes |
|---|---|---|
| `chaotic_map.py` | `HyperchaosSystem(key, params=None, h=0.01, transient_steps=1000)`, `.generate`, `.generate_bytes`, `.generate_indices`, `.generate_uniform`, `.generate_permutation`, `.reset`, `.sensitivity_test` | RK4, init mapped to `[-15, 15]`. `generate_uniform` and `generate_permutation` exist only in the unified tree. |
| `key_generator.py` | `KeyGenerator(key, transient_steps=1000)` | Two systems, `perm` and `diff` derivations. |
| `dna.py` | `encode`, `decode`, `dna_xor`, `dna_add`, `dna_sub` | 8 encoding rules, identical tables in both trees. |
| `permutation.py` | `permute_image`, `inverse_permute_image`, `permute_blocks`, `inverse_permute_blocks` | Unified version also accepts a `(channels, n)` permutation matrix for `v2`. |
| `diffusion.py` | `diffuse`, `inverse_diffuse` | DNA XOR then chained XOR, implemented as a prefix XOR. |

Input-validation difference between the trees: the demo modules reject a
non-uint8 array with `TypeError`; some unified modules cast instead
(`dna.encode`) or drop a check (`permutation` no longer rejects a zero-size
image). For uint8 input the outputs are identical, which section 9 verifies.

---

## 7. Nonce handling

| Scheme | Nonce | Repetition property |
|---|---|---|
| `v1`, `v2`, `block<B>` | none | One plaintext and one key give one ciphertext, always |
| `cv_chaos_v3` | derived from `(K0, split_id, index)`, 16 bytes | Same image under two indices gives two ciphertexts; the nonce is deterministic, not fresh randomness |

No scheme provides authentication, tamper detection or semantic security.

---

## 8. Entry points and metadata actually returned

| Call | Returns | Metadata keys |
|---|---|---|
| `encrypt(img, key)` | `(ndarray uint8, dict)` | `shape`, `key_hash`, `scheme` |
| `block_encrypt` (direct) | `ndarray` | none |
| `transform_v3.encrypt_image` | `ndarray` | none; the nonce must be re-supplied |
| facade `encrypt_image` | `CipherText` | `facade_version`, `scheme`, `scheme_family`, `shape`, `dtype`, `transient_steps`, `deterministic`, `requires_nonce`, `key_fingerprint`, `algorithm` |

The facade metadata deliberately omits `key_hash`: it carries the 16-hex
fingerprint instead, and never the key.

---

## 9. Cross-branch `v1` compatibility (VERIFIED)

The golden values were produced by the original worktree's own `encrypt` at
`transient_steps=50`, then pinned in `tests/unit/test_crypto_v1_compat.py`:

| Case | Plaintext SHA-256 | Ciphertext SHA-256 | Result |
|---|---|---|---|
| 28x28x3, key `p2-golden-key-a` | `33bb432d...b60db` | `fc2be06d...3d35b` | identical in unified `v1` |
| 96x96x3, key `p2-golden-key-b` | `821f651b...5da84` | `0844827f...523ae5` | identical in unified `v1` |
| 32x32 grayscale, key bytes `p2-golden-key-c` | `ffbad8f9...be47` | `982eaf4d...6582` | identical in unified `v1` |

Shapes, dtype and decryption output also match. The unified `v1` reached
through the facade and through `encrypt(..., scheme="v1")` produce the same
bytes as each other and as the original.

---

## 10. Key-contract difference in `CryptoViT` (documented, not changed)

- Original `src/cryptovit/models/cryptovit.py::forward` calls
  `self.pos_encoding.validate_key_embedding(key_embedding, B)`, so
  `key_embedding=None` raises `ValueError`. `positional_encoding.py` in that
  tree defines `validate_key_embedding`.
- Unified `src/cryptovit/models/cryptovit.py::forward` passes
  `key_embedding` straight to the positional encoding and does not validate it.
  Unified `positional_encoding.py` has no `validate_key_embedding`, so a
  missing key does not raise there.

P2 does not change either model. The difference is recorded so that P6 can
choose one contract explicitly instead of inheriting the weaker one by
accident.

---

## 11. What the facade registers

| Identifier | Available | Adapter |
|---|---|---|
| `v1` | yes | `CoreSchemeAdapter("v1")` |
| `v2` | yes | `CoreSchemeAdapter("v2")` |
| `block2`, `block4`, `block8` | yes, pre-registered | `BlockSchemeAdapter` |
| `block<B>` for any other `B >= 1` | yes, resolved on first use | `BlockSchemeAdapter` |
| `cv_chaos_v3` | no | none; raises `SchemeUnavailableError` |

`NonceCipherAdapter` exists as an abstract interface only. No subclass exists,
so no nonce scheme can run in P2.

---

## 12. Dependency and environment facts

- `medmnist>=3.0` is declared in the unified `pyproject.toml`; it is not
  installed and P2 did not install it.
- 12 tests fail for that reason: 11 direct `ModuleNotFoundError` and 1 cascade
  (`test_api_medical::test_compare_includes_only_loaded_variants`).
- Python 3.11.9, numpy 2.4.6, torch 2.5.1+cu121. Tests run with
  `PYTHONPATH=<worktree>/src` because the editable install points at the main
  tree.

---

## 13. Limitations of this inventory

- `v2` and `block<B>` design intent is UNVERIFIED beyond the source code.
- `cv_chaos_v3` behaviour in the unified tree is UNVERIFIED because it is not
  ported. Its behaviour in the original tree was tested there; no independent
  S1 code audit exists.
- No statement here says any scheme is secure. Statistical and classification
  metrics are separate evidence and are not part of P2.
