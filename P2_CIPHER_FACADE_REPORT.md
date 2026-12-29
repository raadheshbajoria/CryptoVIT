# P2 CIPHER FACADE REPORT

Date: 2026-12-12
Stage: P2 only. P3 and later are not started.
Nothing was committed, pushed, merged, rebased or stashed. No branch was
switched. No dataset, checkpoint, model, API or frontend file was changed.

Labels used: VERIFIED, IMPLEMENTED, TESTED, PROPOSED, UNVERIFIED, PENDING.

---

## 1. Initial Git state (checked before any work)

| Worktree | Branch | HEAD | Staged | Modified tracked | Untracked |
|---|---|---|---|---|---|
| `CryptoVIT` (original) | `feature/cryptovit-review-demo` | `b5f63921ca421e7fb5856db1d97857d3b933e305` | 0 | 23 | 87 |
| `CryptoVIT-unified` | `feature/cryptovit-unified` | `eea10c49d92e600fd63f37377cb1068f6dd9da11` | 0 | 0 | 7 |

This matches the Stage 0 record exactly. No difference to investigate.

---

## 2. Final Git state

| Worktree | Branch | HEAD | Staged | Modified tracked | Untracked |
|---|---|---|---|---|---|
| `CryptoVIT` (original) | `feature/cryptovit-review-demo` | `b5f6392...` unchanged | 0 | 23 | 87 |
| `CryptoVIT-unified` | `feature/cryptovit-unified` | `eea10c4...` unchanged | 0 | 0 | 17 |

The 10 new untracked files in the unified worktree are the five facade modules,
two test files and three reports (including the manifest copy). The seven
Stage 0 documents are unchanged in count.

Original worktree integrity: the 23 tracked modifications and the 87 untracked
paths are the same set as before P2. The three Phase 3 source files keep their
Stage 0 hashes:

| File | SHA-256 (before and after P2) |
|---|---|
| `src/cryptovit/encryption/hyperchaotic.py` | `3ab481cd...831c9a` |
| `src/cryptovit/encryption/key_schedule.py` | `fed7fe6a...a41a6d4` |
| `src/cryptovit/encryption/transform_v3.py` | `c43fd61b...fbbe3fb4` |

---

## 3. Preservation snapshot (VERIFIED)

Location: `C:\Users\User\OneDrive\Desktop\Capstone Project\CryptoVIT-phase3-preservation`
(sibling of both worktrees, inside neither repository)

- Files preserved: **35**
- Total bytes: **535,699**
- Hash verification: **35/35 MATCH** (source hash before copy = source hash
  after copy = backup hash)
- Record: `PHASE3_PRESERVATION_MANIFEST.csv` (8 columns: original path, backup
  path, file type, stage, size, source SHA-256, backup SHA-256, status)
- A byte-identical copy of the manifest is also at
  `CryptoVIT-unified/PHASE3_PRESERVATION_MANIFEST.csv`

Contents: the three Phase 3 modules, the three Phase 3 test files, three
scripts, `configs/phase3_kca.yaml`, the eight experiment reports and evidence
JSON files, the Phase 3 architecture proposal, the three S2 dataset manifests
plus the six per-key `.complete.json` markers, and the seven tracked
`encryption/` files that the v3 transform imports.

Deliberately not copied: `data/` (1.9 GiB of ciphertext arrays) and the `.pt`
checkpoints. They stay in place and are already hashed in
`STAGE0_ARTIFACT_INVENTORY.csv`.

The snapshot is not a commit and is not an audit.

---

## 4. Cipher implementation inventory

Full detail: `P2_CIPHER_IMPLEMENTATION_INVENTORY.md`. Summary of what exists:

- `v1`: pixel permutation plus DNA/byte diffusion. IMPLEMENTED, deterministic,
  no nonce.
- `v2`: per-channel variant. IMPLEMENTED in the unified tree only.
- `block<B>`: block shuffle plus conditional inversion. IMPLEMENTED, needs both
  sides divisible by `B`.
- `cv_chaos_v3`: S0/S1 Phase 3 transform. IMPLEMENTED in the original worktree,
  not ported here. PROPOSED for P3.

---

## 5. Architecture decisions (P2)

1. **Additive only.** `src/cryptovit/crypto/` is new. No existing module was
   edited, renamed, moved or re-exported. `encryption/__init__.py` is untouched.
2. **The facade routes, it does not encrypt.** Every adapter calls
   `cryptovit.encryption.encrypt.encrypt` / `decrypt` with the `scheme` argument
   that already existed. No maths, parameter or ordering is re-implemented.
3. **Explicit selection.** `get_scheme(name)` never substitutes a scheme.
   `decrypt_image` needs a scheme from `CipherText` or from the caller; a bare
   array without a scheme is refused.
4. **Unported schemes fail loudly.** `cv_chaos_v3` is registered with
   `available=False` and raises `SchemeUnavailableError` naming P3. There is no
   silent fallback to `v1`.
5. **Metadata without secrets.** The facade returns `key_fingerprint`
   (SHA-256[:16]), `scheme`, `shape`, `dtype`, `transient_steps`, determinism
   and nonce flags, plus the algorithm description. It drops the core
   `key_hash` (full SHA-256) and never stores the key. `v1`/`v2` need only
   `shape` and `scheme` to decrypt, so no decryption fact is lost.
6. **Errors stay visible.** Facade errors share `CryptoFacadeError`. Errors
   raised by the underlying implementation propagate unwrapped.
7. **Input contract is one object.** `InputSpec` holds dtype, dimensions,
   channel count and block divisibility. The facade validates before routing,
   so a block scheme rejects a 10x10 image with a clear message instead of
   failing deep in NumPy.
8. **`block<B>` is a family, not a fixed list.** `block2`, `block4`, `block8`
   are pre-registered; any other `block<B>` resolves on first use through a
   registered pattern, matching the existing `parse_block_scheme` convention.

---

## 6. Files created and modified

Created in `CryptoVIT-unified`:

| Path | Lines | Purpose |
|---|---|---|
| `src/cryptovit/crypto/__init__.py` | 77 | export surface |
| `src/cryptovit/crypto/errors.py` | 36 | error hierarchy |
| `src/cryptovit/crypto/base.py` | 168 | `InputSpec`, `CipherSpec`, `SchemeInfo`, registry |
| `src/cryptovit/crypto/adapters.py` | 204 | `CipherAdapter`, `NonceCipherAdapter`, `CoreSchemeAdapter`, `BlockSchemeAdapter`, registration |
| `src/cryptovit/crypto/facade.py` | 218 | `CipherText`, `encrypt_image`, `decrypt_image`, `roundtrip_ok` |
| `tests/unit/test_crypto_facade.py` | 37 tests | focused facade tests |
| `tests/unit/test_crypto_v1_compat.py` | 6 tests | pinned cross-branch `v1` golden hashes |
| `P2_CIPHER_IMPLEMENTATION_INVENTORY.md` | - | inventory |
| `P2_CIPHER_FACADE_REPORT.md` | - | this report |
| `PHASE3_PRESERVATION_MANIFEST.csv` | 35 rows | copy of the snapshot manifest |

Modified: `UNIFIED_ARCHITECTURE.md` and `UNIFIED_INTEGRATION_PLAN.md`, one
appended section each. No other file changed. No dependency file changed.

Created outside both worktrees: the preservation directory (section 3).

---

## 7. Compatibility results

### 7.1 `v1` across branches (VERIFIED)

Golden ciphertext hashes were computed by the **original** worktree at
`transient_steps=50` and pinned as constants. The unified tree reproduces all
three exactly:

| Case | Original ciphertext SHA-256 | Unified `v1` |
|---|---|---|
| 28x28x3 | `fc2be06d90a9dadd9953a503d023d4e965ee89a38975b33c5c7fda006e63d35b` | identical |
| 96x96x3 | `0844827fcdc046ed75b7fddbce11ed405dd4ae7dfcb71aeb8a45119695523ae5` | identical |
| 32x32 gray | `982eaf4d4a3262f39b69c6be0d6f2abbcd6f31bd2f5730df9f0a5d91a98a6582` | identical |

Shapes, dtype, metadata `shape` and decryption output also match. No
discrepancy was found, so nothing was "fixed".

### 7.2 Facade equals the core implementation (TESTED)

For `v1`, `v2` and `block2` the facade output is byte-identical to calling
`encrypt(..., scheme=...)` directly. The core signature is checked by test:
`(image, key, transient_steps, scheme)` with `scheme="v1"` default.

### 7.3 Existing behaviour (TESTED)

`encrypt()`, `block_scheme.py`, `diffusion.py`, `dna.py`, `permutation.py`,
`chaotic_map.py` and `key_generator.py` are byte-for-byte unchanged, so the
existing 271-test baseline is preserved. Measured: same 12 failures, same
causes.

---

## 8. Test commands and results

Environment: Windows, Git Bash; Python 3.11.9 at
`CryptoVIT/.venv/Scripts/python.exe`; numpy 2.4.6; torch 2.5.1+cu121;
`PYTHONPATH=<worktree>/src` set for every run because the editable install
points at the main tree.

**Focused P2 tests (real encryption code, no mocks):**

```
cd "C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT-unified"
PYTHONPATH="$(pwd)/src" "$PY" -m pytest -q --tb=short -p no:cacheprovider \
  tests/unit/test_crypto_facade.py tests/unit/test_crypto_v1_compat.py
```

Result: **43 passed, 0 failed**, exit 0. Every test calls the real
implementations. Runtime includes three 96 px and three 28/32 px golden
encryptions at `transient_steps=50`.

Coverage of the required list: registration and discovery, explicit selection,
valid input, invalid input, encrypt/decrypt, metadata propagation, wrong key,
missing key, unsupported dimensions, determinism, compatibility with the
existing implementation, error propagation, and regression protection of the
existing behaviour (signature test plus the unchanged core files).

**Existing crypto tests:**

```
PYTHONPATH="$(pwd)/src" "$PY" -m pytest -q --tb=short -p no:cacheprovider \
  tests/unit/test_encryption.py tests/unit/test_encryption_scheme_v2.py \
  tests/unit/test_encryption_scheme_block.py tests/unit/test_block_scheme.py \
  tests/unit/test_security_metrics.py tests/unit/test_security_sensitivity.py \
  tests/unit/test_attacks.py
```

Result: **113 tests, 112 passed, 1 failed**, exit 1. The failure is
`test_encryption_scheme_block.py::test_api_encrypts_and_decrypts_with_the_block_scheme`,
which fails at `/health` -> `medmnist_class_names` ->
`ModuleNotFoundError: No module named 'medmnist'`. It is one of the Stage 0
dependency failures, not a P2 regression.

**Full suite:**

```
PYTHONPATH="$(pwd)/src" "$PY" -m pytest -q --tb=no -p no:cacheprovider \
  --junit-xml="$TEMP/p2_full.xml"
```

Result from the JUnit XML: **314 tests, 12 failures, 0 errors, 0 skipped,
25.9 s**, exit 1. The 12 failures are exactly the Stage 0 set (11 `medmnist`
imports plus the `/compare` cascade). The count rose from 271 to 314 because
P2 added 43 tests, all passing.

---

## 9. Research evidence status

| Item | Status | Basis |
|---|---|---|
| `v1` in unified, byte-identical to the demo branch | VERIFIED, TESTED | pinned golden hashes |
| `v2` in unified, round trip and core equality | IMPLEMENTED, TESTED | source plus tests |
| `block<B>` in unified, round trip, geometry rejection | IMPLEMENTED, TESTED | source plus tests |
| Facade routing, selection, metadata, errors | IMPLEMENTED, TESTED | 43 tests |
| `cv_chaos_v3` in unified | PROPOSED (P3) | registered, unavailable |
| `cv_chaos_v3` behaviour in the original tree | IMPLEMENTED, TESTED there (137 tests) | Stage 0 record |
| S2 pilot dataset integrity | VERIFIED by Stage 0 spot checks | 6/6 image hashes, 12/12 decrypt, 4,800/4,800 key assignments |
| S2 independent audit | PENDING | no separate audit exists |
| S1 independent code audit | PENDING | design audit only |
| MedMNIST results in this clone | UNVERIFIED | checkpoints and result JSON absent |
| Security of any scheme | no claim | P2 validates compatibility, not secrecy |

P2 does not upgrade any evidence status. It adds compatibility evidence for
`v1`, `v2` and `block<B>` only.

---

## 10. Remaining limitations

- `cv_chaos_v3` cannot run through the facade until P3 ports it. The
  identifier is registered, so callers get a precise error, not a fallback.
- The Phase 3 code still has no Git history in the original worktree. The
  preservation snapshot is now the only second copy. It is not a commit.
- The snapshot excludes the 1.9 GiB of datasets and checkpoints by design.
  `git clean` in the original worktree would still destroy them.
- The original worktree remains dirty (23 modified, 87 untracked). P2 did not
  change that, and it must not be "tidied" before the owner decides.
- 12 tests stay red until `medmnist` is installed (deferred by instruction).
- The facade drops `key_hash` from metadata while the existing API and core
  `encrypt()` still return the full SHA-256 of the key. That inconsistency is
  intentional for P2 and needs a decision at P7 (API merge).
- The unified `CryptoViT` accepts a missing key embedding; the original raises.
  Unchanged, documented, needs a P6 decision.
- No nonce and no authentication in `v1`, `v2`, `block<B>`. Nothing here
  supports a confidentiality claim.
- Runtime of the full suite is a single machine measurement, not a benchmark.

---

## 11. Recommended next stage

**P3 - port `cv_chaos_v3` unchanged**, on owner approval, with these
preconditions:

1. Owner confirms the preservation snapshot is acceptable as the P1 record
   (hash-in-place plus a 35-file snapshot, not a copy into `docs/archive/`).
2. Decide the read-only data path for `data/encrypted/phase3_pilot_v3` so the
   S2 re-check can run from the unified tree.
3. Keep `medmnist` deferred to the dataset stage.
4. Port with import-path edits only, then reproduce the S1 golden vectors and
   the S2 gate values before any new experiment.

Do not start P3, port `cv_chaos_v3`, touch the API or the frontend, or train
anything without that approval.
