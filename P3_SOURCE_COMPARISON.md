# P3 source comparison — original Phase 3 S0/S1 → unified tree

Date: 2026-12-12. Stage: P3. Branch: `feature/cryptovit-unified` at
`eea10c49d92e600fd63f37377cb1068f6dd9da11` (unchanged, nothing committed).

Authoritative source: `CryptoVIT-phase3-preservation` (the P1 snapshot), not the
original working tree. Before any copy, all 35 manifest rows were checked in both
directions: 35/35 backup files matched `backup_sha256`, and 35/35 files in the
original worktree matched `source_sha256`. The snapshot and the original
worktree therefore agreed byte for byte at the start of P3.

Method: `cp` from the snapshot, then one scripted pass that changed only the
lines listed below. Every file was then compared to its original with `diff -u`.
Label: **VERIFIED** — the diff output below was produced and read in this
session.

## 1. File mapping

| Original (snapshot) | New (unified) | Lines | Changed lines |
|---|---|---|---|
| `src/cryptovit/encryption/hyperchaotic.py` | `src/cryptovit/crypto/chaos_v3/generator.py` | 532 | 1 removed / 1 added |
| `src/cryptovit/encryption/key_schedule.py` | `src/cryptovit/crypto/chaos_v3/key_schedule.py` | 400 | 2 removed / 2 added |
| `src/cryptovit/encryption/transform_v3.py` | `src/cryptovit/crypto/chaos_v3/transform.py` | 419 | 1 removed / 1 added |
| `src/cryptovit/encryption/dna.py` | `src/cryptovit/crypto/chaos_v3/dna.py` | 235 | **0 / 0 (byte-identical)** |
| `tests/unit/test_hyperchaotic.py` | `tests/unit/test_chaos_v3_generator.py` | 481 | 2 / 2 |
| `tests/unit/test_key_schedule.py` | `tests/unit/test_chaos_v3_key_schedule.py` | 477 | 6 / 6 |
| `tests/unit/test_transform_v3.py` | `tests/unit/test_chaos_v3_transform.py` | 376 | 2 / 2 |
| `scripts/verify_generator.py` | `scripts/verify_generator.py` | 464 | 2 / 2 |
| — | `src/cryptovit/crypto/chaos_v3/__init__.py` | 24 | new file |

`dna.py` had to be copied because `key_schedule.py` imports it. The unified tree
already has `src/cryptovit/encryption/dna.py`, but it is a **different artifact**
(120 lines, its own hash `663f8c3b…`), not the Phase 3 file
(`f1a4af20…`, 235 lines). The port keeps the original bytes and does not depend
on the diverged file. The two copies are independent modules; nothing in
`cryptovit.encryption` was edited.

## 2. Exact changed lines

`hyperchaotic.py` → `generator.py`:

```
-"""cryptovit/encryption/hyperchaotic.py
+"""cryptovit/crypto/chaos_v3/generator.py
```

`key_schedule.py` → `key_schedule.py`:

```
-from cryptovit.encryption import dna as dna_ops
-from cryptovit.encryption import hyperchaotic as hc
+from cryptovit.crypto.chaos_v3 import dna as dna_ops
+from cryptovit.crypto.chaos_v3 import generator as hc
```

`transform_v3.py` → `transform.py`:

```
-from cryptovit.encryption import key_schedule as ks
+from cryptovit.crypto.chaos_v3 import key_schedule as ks
```

`test_hyperchaotic.py` → `test_chaos_v3_generator.py`:

```
-from cryptovit.encryption import hyperchaotic as hc
-from cryptovit.encryption.key_schedule import derive_root
+from cryptovit.crypto.chaos_v3 import generator as hc
+from cryptovit.crypto.chaos_v3.key_schedule import derive_root
```

`test_key_schedule.py` → `test_chaos_v3_key_schedule.py`: the two module imports
at the top, the `dna_ops` import inside `_reference_dna_path`, and the three
`transform_v3` imports inside `test_key_material_is_cached_and_identical_when_rebuilt`,
`test_key_material_shapes_and_read_only_arrays` and
`test_raw_cached_streams_are_read_only`. Six lines, all import statements.

`test_transform_v3.py` → `test_chaos_v3_transform.py`: the two module imports.

`verify_generator.py`: the two module imports.

## 3. No function body and no constant changed

The `diff -u` hunks for the four ported source modules are complete above: there
are no other hunks. In particular, unchanged are:

- the four equations, `A = 10.0`, `B = 8/3`, `C = 28.0`, `D = -1.0`, `H = 0.005`,
  `TRANSIENT = 2000`, `IC_SCALE = 15.0`, `MAX_ABS_STATE = 1e3`;
- RK4 (`_rk4_scalar`, `rk4_step`, `rk4_state_and_tangent`, `_rk4_batch_step`) and
  the Lyapunov/QR routine;
- `sample_to_byte`: `floor((abs(x) % 1.0) * 2**24) & 0xFF`;
- `map_ic` and its `HMAC(K, "orbit" || role || byte(channel))` message;
- `derive_root` (`SHA-256("CryptoViT/v3/root" || key)`), `derive_nonce`,
  `patch_word_source`, `fisher_yates` (descending, rejection-sampled),
  `uint32_source`, `build_dna_table`, `key_material` and its cache;
- the geometry `96 / 16 / 6 / 36 / 256`, `SEED = 0xA5`, the derived S-box,
  `row_pass`/`col_pass` and their inverses, `shuffle`/`unshuffle`
  (`out[j] = in[Q[j]]`), and the encrypt/decrypt step order.

Evidence for "no body changed" is the empty diff beyond section 2, plus the
passing pinned tests in `P3_VALIDATION_RESULTS.md`: the S-box spot checks, the
plan's 2×2 golden vector, the H8f extraction table, the `CV-P3-KAT-00` root-key
constant, the `pack_uint32_le` vector and the hand-computed Fisher-Yates case
were not touched and still pass.

## 4. Deliberate deviations, each reported

1. **File names differ from the mission's proposal.** The mission proposed
   `generator.py`, `key_schedule.py`, `transform.py`; those three names were used.
   The original files were `hyperchaotic.py` and `transform_v3.py`, so the
   mapping in section 1 is required reading for anyone comparing the two trees.
2. **`dna.py` was added to the package** although the mission listed only three
   modules. It is a hard dependency of `key_schedule.py`; copying it keeps the
   port independent of the diverged `cryptovit.encryption.dna`.
3. **`scripts/verify_generator.py` was ported** so gate B can run inside the
   unified tree. It is not part of the importable package.
4. **One stale prose reference remains.** The `verify_generator.py` docstring
   still says the canonical derivation lives in
   `cryptovit.encryption.key_schedule.derive_root`; the import lines above it are
   correct. The line was left unchanged to keep the diff limited to import paths.
5. **`scripts/generate_encrypted_v3.py` and `scripts/phase3_verify_encryption.py`
   were not ported.** They belong to the S2 dataset stage, which P3 must not
   touch. PROPOSED for the S2 mission.
6. **`configs/phase3_kca.yaml` was not ported.** No P3 code reads it; model
   configuration is P6. PROPOSED for P6.

## 5. Files that were written new or edited (not ports)

| File | Status | Change |
|---|---|---|
| `crypto/chaos_v3/__init__.py` | new | package docstring and the original-to-new name map; imports no submodule |
| `crypto/base.py` | edited | `InputSpec.exact_shape` added and validated; docstring line about v3 updated |
| `crypto/adapters.py` | edited | `ChaosV3Adapter` added; `cv_chaos_v3` registered `available=True` with `exact_shape=(96, 96, 3)`; `FACADE_VERSION` → `"p3"`; dead `_V3_UNAVAILABLE` removed |
| `crypto/facade.py` | edited | optional keyword-only `split_id`/`index` on encrypt and decrypt; nonce identifiers recorded in metadata and required for `cv_chaos_v3`; adapter-reported `transient_steps`, `split_id`, `index` absorbed into metadata |
| `tests/unit/test_crypto_facade.py` | edited | four P2 assertions that `cv_chaos_v3` is unavailable replaced by the P3 state; the `SchemeUnavailableError` import removed. No other assertion changed |
| `tests/unit/test_crypto_v3_facade.py` | new | 18 gate-E integration tests |

`src/cryptovit/encryption/` was not touched in P3. Check with
`git status --porcelain src/cryptovit/encryption`, which stays empty.
