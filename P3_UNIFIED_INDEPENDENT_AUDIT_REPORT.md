# P3 Unified — Corrected Independent Audit Report

**Audit date:** 2026-12-13
**Auditor:** independent (Buffy/Freebuff). Every conclusion below comes from reading the code,
tests, JSON evidence and git state in the unified worktree, not from the Builder's reports.
**Mode:** audit-only. No source, test, script, config or data file was created, edited, moved
or deleted, except this report. No commit, push, merge, rebase, reset or clean. No dependency
was installed. No dataset was read, generated or trained on. P4 was not started.

---

## 1. Correct worktree, branch and HEAD

### 1.1 Which worktree was audited

The previous audit report (`CryptoVIT/P3_INDEPENDENT_AUDIT_REPORT.md`) audited
`C:\Users\User\OneDrive\Desktop\Capstone Project\CryptoVIT` on
`feature/cryptovit-review-demo` at `b5f63921ca421e7fb5856db1d97857d3b933e305`. That is **not**
the tree where the P3 port lives. This audit used the actual unified worktree.

`git worktree list` from inside the unified worktree returns exactly two worktrees of one
repository:

```
C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT         b5f6392 [feature/cryptovit-review-demo]
C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT-unified eea10c4 [feature/cryptovit-unified]
```

| Item | Value |
|---|---|
| Audited worktree | `C:\Users\User\OneDrive\Desktop\Capstone Project\CryptoVIT-unified` |
| `git rev-parse --show-toplevel` | `C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT-unified` |
| Branch | `feature/cryptovit-unified` (correct branch) |
| HEAD | `eea10c49d92e600fd63f37377cb1068f6dd9da11` |
| HEAD subject | `Add MedMix: one encrypted-image model for nine MedMNIST image types` |
| HEAD date | 2026-12-09 05:33:21 -0800 |
| Parent commits | `98098fa` → `5eb01dd` |

The branch is still at `eea10c4`, the documented P3 integration base. No commit was made during
or after the port.

### 1.2 Git status

`git status --porcelain` returns **22 entries, all untracked (`??`), 0 tracked modifications,
0 staged changes, 0 deletions**:

```
?? P2_CIPHER_FACADE_REPORT.md          ?? P3_CHAOS_V3_PORT_REPORT.md
?? P2_CIPHER_IMPLEMENTATION_INVENTORY.md ?? P3_GENERATOR_VERIFICATION.json
?? P3_SOURCE_COMPARISON.md             ?? P3_VALIDATION_RESULTS.md
?? PHASE3_PRESERVATION_MANIFEST.csv    ?? STAGE0_ARTIFACT_INVENTORY.csv
?? STAGE0_EVIDENCE_FREEZE_REPORT.md    ?? STAGE0_S0_S1_S2_EVIDENCE_MATRIX.md
?? UNIFIED_ARCHITECTURE.md             ?? UNIFIED_BRANCH_AUDIT.md
?? UNIFIED_INTEGRATION_PLAN.md         ?? UNIFIED_RESEARCH_ROADMAP.md
?? scripts/verify_generator.py         ?? src/cryptovit/crypto/
?? tests/unit/test_chaos_v3_generator.py    ?? tests/unit/test_chaos_v3_key_schedule.py
?? tests/unit/test_chaos_v3_transform.py    ?? tests/unit/test_crypto_facade.py
?? tests/unit/test_crypto_v1_compat.py      ?? tests/unit/test_crypto_v3_facade.py
```

Consequence worth stating plainly: **the whole P2 facade and the whole P3 port are uncommitted
untracked files on this branch.** Any acceptance of P3 that assumes a commit or tag exists would
be wrong. The only stable verifiers are the file hashes in §1.5 and the passing tests.

### 1.3 P3 artefacts present

Present and read: `src/cryptovit/crypto/chaos_v3/{__init__,generator,key_schedule,transform,dna}.py`,
`src/cryptovit/crypto/{__init__,base,facade,adapters,errors}.py`,
`scripts/verify_generator.py`, the three ported test modules plus the three facade test modules,
and the build reports `P3_CHAOS_V3_PORT_REPORT.md`, `P3_SOURCE_COMPARISON.md`,
`P3_VALIDATION_RESULTS.md`, `P3_GENERATOR_VERIFICATION.json`.

The unified tree has **no `experiments/` and no `data/` directory**. The normative plan,
the preservation manifest and the reference verification JSON therefore live only in the
preservation snapshot, which this audit read directly.

### 1.4 Preservation snapshot verification

`CryptoVIT-phase3-preservation` is a plain folder, not a git repository, with
`PHASE3_PRESERVATION_MANIFEST.csv` (35 data rows, columns
`original_path,backup_path,file_type,stage,size_bytes,source_sha256,backup_sha256,verification_status`).

I re-hashed every row now:

```
rows: 35  mismatches: 0
```

Each row satisfies `sha256(file) == source_sha256 == backup_sha256`. The snapshot is intact and
unaltered since it was created.

### 1.5 P3 file hashes in the unified worktree (verifiability anchor)

`sha256`, first 16 hex characters:

| File | sha256[:16] |
|---|---|
| `crypto/chaos_v3/generator.py` | `f05cb56d1077528d` |
| `crypto/chaos_v3/key_schedule.py` | `89ad7ddb8b201dad` |
| `crypto/chaos_v3/transform.py` | `01a157e2961ccfae` |
| `crypto/chaos_v3/dna.py` | `f1a4af2083f793ba` |
| `crypto/chaos_v3/__init__.py` | `2b966badeb1c8ebe` |
| `crypto/base.py` | `b8fcf54f60a6c062` |
| `crypto/facade.py` | `f255b2dfa7972a3c` |
| `crypto/adapters.py` | `a161878cd4cfe158` |
| `crypto/errors.py` | `96037bf0913958e8` |
| `crypto/__init__.py` | `f6bbcc0e51c7b1e9` |
| `scripts/verify_generator.py` | `4acfe0ca4850172e` |
| `tests/unit/test_chaos_v3_generator.py` | `5b39e0a26a8077de` |
| `tests/unit/test_chaos_v3_key_schedule.py` | `4a6b366b1f8c8252` |
| `tests/unit/test_chaos_v3_transform.py` | `cd8a3740e7538ea4` |
| `tests/unit/test_crypto_facade.py` | `3a002c0f964b5fbf` |
| `tests/unit/test_crypto_v1_compat.py` | `cee91f00acadf428` |
| `tests/unit/test_crypto_v3_facade.py` | `b61870c3f6935029` |

`crypto/chaos_v3/dna.py` is `f1a4af2083f793ba…` — the same digest as
`CryptoVIT-phase3-preservation/src/cryptovit/encryption/dna.py`. The port keeps the original
bytes and does not depend on the diverged `cryptovit.encryption.dna`
(`663f8c3b23448003…`), as `P3_SOURCE_COMPARISON.md` §1 states.

### 1.6 The original worktree

| Item | Value |
|---|---|
| Branch | `feature/cryptovit-review-demo` (unchanged) |
| HEAD | `b5f63921ca421e7fb5856db1d97857d3b933e305` (unchanged) |
| HEAD subject | `fix: address CryptoViT review findings and strengthen tests` |
| `git status --porcelain` | 58 entries (57 recorded at the start of the previous audit, plus that audit's `P3_INDEPENDENT_AUDIT_REPORT.md`) |

No file in the original worktree was written by this audit. Its branch, HEAD and file count are
consistent with the previous audit's end state.

---

## 2. The previous audit's three conditional-pass findings, re-checked

The previous verdict was CONDITIONAL PASS on three conditions. I quote each one, then state what
is true in the unified worktree.

### Condition 1 — "minor, doc-only: stale comment at `tests/unit/test_transform_v3.py:278–281`"

Previous wording: the comment claimed *"Section 4.7's 'Encryption indexing' row states Q[p]
instead, which contradicts its own Q-mapping row; see the S1 report"*, which became false after
the plan erratum.

- **Affected file/function:** a comment in the test body of
  `test_one_bit_plaintext_change_stays_in_its_patch`.
- **Technical implication:** a reader could wrongly conclude the erratum was not applied. No
  effect on code or on any test outcome.
- **Status in the unified worktree: does not exist.** The ported test
  `tests/unit/test_chaos_v3_transform.py:277-280` already reads
  *"Plan section 4.6 semantics (out[j] = in[Q[j]]): plaintext patch p is stored at position
  Q^-1[p]. Section 4.7 now consistently uses C[j] = T[Q_i[j]], with plaintext patch p stored at
  Q_i^-1(p)."*
  A grep for `Q[p]`, `contradicts its own` and `S1 report` over the unified test tree returns
  nothing. The preservation original (`…/tests/unit/test_transform_v3.py`) has the corrected
  wording too, so the stale comment was specific to the copy in the `CryptoVIT` worktree.
- **Must be fixed before acceptance?** No. Nothing to fix here.
- **Applies to the unified port?** No.

### Condition 2 — "moderate, usage-gating: C4's bundle check is on `encrypt_image`/`decrypt_image` only"

- **Affected file/function:** `src/cryptovit/crypto/chaos_v3/transform.py` —
  `_resolve_bundle`, `encrypt_image`, `decrypt_image` (validated) versus `encrypt`, `decrypt`
  (not validated: they take a `StreamKey` and have no `key` argument).
- **Technical implication:** a caller that builds a `StreamKey` for key A and then calls the
  low-level `encrypt(patches, bundle, …)` while believing it is encrypting under key B gets no
  error. There is no silent cross-key mixing inside the image-level API.
- **Status in the unified worktree: exists, exactly as described.** Verified by reading the
  source: `encrypt(patches, stream_key, *, split_id=None, index=None, permutation=None)` and
  `decrypt(...)` have no key parameter, so they cannot compare `stream_key.k0` with anything.
  `_resolve_bundle` performs `isinstance(StreamKey)` (TypeError) and
  `stream_key.k0 != ks.derive_root(key)` → ValueError with `"does not match"`.
- **Does it affect encryption correctness today?** No. `ChaosV3Adapter` in
  `crypto/adapters.py` calls only `encrypt_image`/`decrypt_image`, and so does every test and the
  documented entry point in `crypto/chaos_v3/__init__.py`.
- **Must be fixed before acceptance?** No. It is a documented usage rule, not a defect in the
  shipped path. **This is the one condition carried into the verdict.**
- **Smallest safe change if the owner wants it closed:** in `encrypt`/`decrypt`, add an optional
  keyword-only `key` argument and reuse `_resolve_bundle` when it is given. That does not change
  any output; it is an API addition, and it should be a separate authorised change.

### Condition 3 — "minor, traceability: no A-18 row in plan §14.2 for the C1/C7 E4 wording update"

- **Affected artefact:** `experiments/cryptovit_phase3_20261115/PHASE3_FINAL_IMPLEMENTATION_PLAN.md`
  §14.2 (in the preservation snapshot; the unified tree has no `experiments/`).
- **Status in the unified worktree's authoritative reference: does not exist.** The preserved
  plan already contains the row at line 1261:

  > **A-18** | E4 gate wording conflated three different change rates | … bit rate 0.505501 and
  > byte rate 0.996094 reported **separately**; permutation-position rate 0.998698 also reported
  > separately; the original 49.5–50.5% reporting window is retained honestly; the accepted 4σ
  > gate (0.5 ± 0.011411 on the bit rate) is unchanged (§11, E4)

  §11 (line 1077) states the same three-part gate, and the ported test docstring repeats it.
- **Must be fixed before acceptance?** No. The change log is complete for the ported scope.
- **Applies to the unified port?** No.

**Summary of §2:** two of the three previous conditions (1 and 3) are artefacts of auditing the
wrong worktree and do not exist in the unified tree. Condition 2 exists and is non-blocking.

---

## 3. Unified source-equivalence analysis

### 3.1 Direct diff against the preserved original

I diffed each ported file against `CryptoVIT-phase3-preservation` myself (`diff -u`), not against
the Builder's comparison report. Result:

| Preserved original | Unified file | Removed / added lines | What the hunks are |
|---|---|---|---|
| `encryption/hyperchaotic.py` | `crypto/chaos_v3/generator.py` | 1 / 1 | module docstring path line |
| `encryption/key_schedule.py` | `crypto/chaos_v3/key_schedule.py` | 2 / 2 | two import lines |
| `encryption/transform_v3.py` | `crypto/chaos_v3/transform.py` | 1 / 1 | one import line |
| `encryption/dna.py` | `crypto/chaos_v3/dna.py` | 0 / 0 | byte-identical (`f1a4af20…`) |
| `tests/unit/test_hyperchaotic.py` | `tests/unit/test_chaos_v3_generator.py` | 2 / 2 | two import lines |
| `tests/unit/test_key_schedule.py` | `tests/unit/test_chaos_v3_key_schedule.py` | 6 / 6 | six import lines |
| `tests/unit/test_transform_v3.py` | `tests/unit/test_chaos_v3_transform.py` | 2 / 2 | two import lines |
| `scripts/verify_generator.py` | `scripts/verify_generator.py` | 2 / 2 | two import lines |

There is no other hunk. No function body, constant, literal, loop order, branch or ciphertext
layout line differs. This is a rename of module paths, nothing more.

### 3.2 What that means for "same behaviour, not merely similar source"

Because the module source is identical apart from imports, the *only* way behaviour could differ is
through what those imports resolve to. Each target was checked:

- `chaos_v3.dna` → byte-identical to the preserved `dna.py` (§1.5).
- `chaos_v3.generator` / `chaos_v3.key_schedule` → audited below by re-deriving their outputs.
- `key_schedule` imports `dna` and `generator` from the same package, so a mixed old/new
  dependency is impossible.

I also confirm the P3 code does **not** import `cryptovit.encryption` at all
(`grep` over `src/cryptovit/crypto/chaos_v3/` shows only `cryptovit.crypto.chaos_v3.*` imports).
So the diverged legacy `encryption/` modules cannot influence `cv_chaos_v3`.

### 3.3 The legacy `encryption/` tree is not the preserved one — and that is expected

`src/cryptovit/encryption/` on this branch is a different, older revision than the copies in the
preservation snapshot (sha256[:16], preservation vs unified):

| File | preservation | unified |
|---|---|---|
| `chaotic_map.py` | `042416670da12e84` | `4645530e20b525bc` |
| `diffusion.py` | `19197a8af1c521dd` | `b8654ce8c79a7461` |
| `dna.py` | `f1a4af2083f793ba` | `663f8c3b23448003` |
| `encrypt.py` | `79d62b5677dfd0c2` | `39c6217906677e7f` |
| `key_generator.py` | `e937e9373b66c2be` | `5ba63ad5f61ed7c7` |
| `permutation.py` | `d74e11038a7510b1` | `d6abdcc1ec1dd621` |
| `__init__.py` | `1ad6a2b9e90803ef` | `39e61f23e58b1def` |
| `block_scheme.py` | (absent in snapshot) | `3a116b2b8c25b161` |

This is not a P3 defect: the port deliberately carries its own `dna.py` so `cv_chaos_v3` never
depends on the branch's legacy file. It does mean that v1/v2/block compatibility cannot be argued
from source equality. It is instead pinned by golden ciphertext hashes, which pass
(`tests/unit/test_crypto_v1_compat.py`, 6 tests: three shapes, plaintext and ciphertext SHA-256
from the original worktree at `b5f6392`, reproduced exactly through the facade and through
`encrypt.encrypt`).

### 3.4 Plan conformance, re-read independently

Against `PHASE3_FINAL_IMPLEMENTATION_PLAN.md` in the snapshot:

- §3.1 system: `dx = a(y−x)+w`, `dy = cx−y−xz`, `dz = xy−bz`, `dw = −yz+dw`, `a=10, b=8/3, c=28,
  d=−1`; the `w` term is in `dx` (code `generator.derivatives`).
- §3.2: classical RK4, `H=0.005`, float64, `TRANSIENT=2000`, `MAX_ABS_STATE=1e3`, fail-closed;
  tangent propagation uses the same RK4 stages (`rk4_state_and_tangent`), not a first-order step.
- §3.3: `map_ic` message `b"orbit" + role + byte(channel)`, `SHA-256` of the HMAC digest,
  `IC_j = (u64/(2^64−1))*30 − 15`, origin guard.
- §3.6: `sample_to_byte` = `int(floor((abs(x) % 1.0) * 2**24)) & 0xFF`.
- §4.3: `derive_root`, 15 streams of 256 bytes, `RULE_c = S[c]["rule"] % 8`, cache.
- §4.4: `build_dna_table` = `decode(dna_xor(encode(b, RULE), encode(DNAKEY, RULE+4 mod 8)), RULE)`.
- §4.5: row then column pass, `0xA5` per row/column, feedback `prev ^ (prev>>3)`, S-box on the
  input byte; inverses scan forward with ciphertext-side `prev`.
- §4.6: nonce, descending Fisher–Yates with rejection, `out[j] = in[Q[j]]`, unbounded word supply.
- §4.7: 6×6 grid, `p = 6·r_b + c_b`, `u = 16r + q`, channel last, `transpose(0,2,1,3,4)`.
- Erratum: `encrypt` gathers with `P_c` and stores patch `p` at `Q_i⁻¹(p)`
  (`C[Q^-1(p), c, u] = D_c[u](TAB_c[u](X[p, c, P_c[u]]))`), the plan §4.7 row reads
  `C[j] = T[Q_i[j]]`, and the unpatchify transpose is the five-axis form.

All confirmed in the unified source.

---

## 4. Independent numerical and transform verification

I wrote my own checks (outside the test suite, no test helper reused) and ran them against the
unified package with `PYTHONPATH=src` and the project interpreter. **51 checks, 51 pass, 0 fail.**

### 4.1 Generator and key schedule (28 checks)

| Check | Result |
|---|---|
| Constants `(A,B,C,D,H,TRANSIENT)` | `(10.0, 8/3, 28.0, -1.0, 0.005, 2000)` |
| `DIVERGENCE` | `-14.666666666666666` = −44/3 exactly |
| `derivatives(1,2,3,4)` | `(14.0, 23.0, -6.0, -10.0)` — `w` in `dx`, `−yz` in `dw` |
| One RK4 step vs my own RK4 | equal to 1e-15, dtype float64 |
| 15 `map_ic` states of one key | all distinct, all inside `[-15, 15]^4` |
| `map_ic` vs my own HMAC+SHA-256+u64 mapping | equal to 1e-12 |
| Byte rule vs `floor((abs(x)%1)*2**24)&0xFF` on 5 values | equal; `-0.987654321 → 0xE9` |
| `sample_to_byte(nan)` | raises `ValueError` (fail-closed) |
| `derive_root("CV-P3-KAT-00")` | `1a6f6b6188be777c2b27323c25a3edea058743009ed06bc66b9c67df39fbafb2` (independent constant) |
| 5,000 nonces of one key/split | all distinct; split 0 ≠ split 1; 16 bytes |
| Nonce vs my own `HMAC(K0, "CryptoViT/v3/nonce"+split+u64be(i))[:16]` | equal |
| Nonce at `index = 2^64−1` | accepted |
| Nonce rejects `index = −1`, `2^64`, `split = 256`, `bool` | all raise |
| `fisher_yates` vs my own descending implementation over the same word stream | identical 0..255 permutation |
| `derive_patch_permutation` | valid permutation of 36; changes with index and with split |
| DNA table, 3 channels × 256 columns | each column a bijection, each an involution |
| DNA table vs the reference `encode → dna_xor → decode` path, 3 channels | equal |

### 4.2 Transform and facade (23 checks)

| Check | Result |
|---|---|
| S-box `[0,1,2,3,4]` | `0x63, 0x7C, 0x77, 0x7B, 0xF2`; `SINV` exact |
| 2×2 golden vector | `B = [[221,145],[250,87]]`, `D = [[32,80],[121,129]]`; inverse recovers input |
| `patchify` vs my own nested-loop tiling (`p = 6r+c`, `u = 16r+q`) | identical |
| `unpatchify(patchify(x))` | exact |
| 20 random 96×96×3 images | 20/20 exact round trip, 0 mismatching bytes |
| ciphertext differs from plaintext | 20/20 |
| re-encryption with the same `(key, split, index)` | 20/20 byte-identical |
| facade ciphertext vs `transform.encrypt_image` | 20/20 byte-identical |
| metadata `(split_id, index, transient_steps, "key_hash" present)` | `(0, 19, 2000, False)` |
| 6 wrong geometries (64², 96² grey, 4 channels, 224², 100×96, 32²) | all `UnsupportedInputError`, no resize |
| scheme without `split_id`/`index` | `MetadataError` |
| bundle from another key | `ValueError: … does not match …` |
| non-`StreamKey` bundle | `TypeError` |
| frozen streams (`material["streams"]`, `StreamKey.streams`) | assignment raises `ValueError` |
| one-bit plaintext change | reaches exactly one stored patch (index 28 = `Q⁻¹[0]`) |
| `v1`, `v2`, `block2` through the facade | round trip exact, `facade_version == "p3"` |

**E4, my own key pair (`CV-AUDIT-RT` vs last-character flip):**
bit difference rate `0.498209635417` over 30,720 bits, σ `0.002852721654`, 4σ band
`[0.488589, 0.511411]` → inside; byte rate `0.995313` → > 0.99; permutation-position change
`0.998698` → ≥ 0.99. The designated pair `CV-P3-S1-transform` vs flip is measured by the test
itself at bit `0.505501`, byte `0.996094`, perm `0.998698`; its bit rate is ~0.05 percentage
points outside the original 49.5–50.5 % window and inside the 4σ gate, which the test docstring
and plan §11/A-18 state honestly.

**C3 first-swap χ², my own run:** seed key `CV-AUDIT-C3`, n = 36, 20,000 draws from
`patch_word_source` through my own descending loop → χ² = `33.424000`, min bucket 518, max 607,
df = 35, critical 49.802 → pass.

### 4.3 Reference JSON

`P3_GENERATOR_VERIFICATION.json` (unified) reports `all_pass: true` with system
`a=10, b=2.6666666666666665, c=28, d=-1, h=0.005, transient=2000, divergence=-14.666666666666666`,
extraction `floor((abs(x) % 1.0) * 2**24) & 0xFF`, and gates H2, H1, H3, H4a, H4b, H5, H6 all
`pass: true`.

I compared it recursively against
`CryptoVIT-phase3-preservation/experiments/cryptovit_phase3_20261115/generator_verification.json`,
ignoring `elapsed_seconds`, `environment` and `script`:

```
differences outside ignored fields: 0
```

So the ported S0 harness reproduced the recorded numerical reference with no value change.

I did **not** re-run `scripts/verify_generator.py --full` (reported 331.71 s, H1–H6). That is a
stated limitation (§7), not a pass.

---

## 5. Facade integration findings

1. **Registration.** `crypto/adapters.py` registers `cv_chaos_v3` with `family="patch_hyperchaos"`,
   `requires_nonce=True`, `deterministic=True`, `available=True`, and
   `InputSpec(exact_shape=(96,96,3))`. Verified at runtime: `get_scheme("cv_chaos_v3")` resolves,
   `available_schemes()` contains it, and `spec.adapter.transient_steps == 2000`.
2. **Routing is a pass-through.** `ChaosV3Adapter.encrypt/decrypt` call
   `transform.encrypt_image/decrypt_image` and add nothing. It does not forward the facade's
   `transient_steps`; it reports the transform's own 2000 so metadata cannot claim a warm-up the
   algorithm does not use.
3. **Nonce semantics.** `facade.encrypt_image(..., *, split_id, index)` requires both for a
   per-image-nonce scheme and rejects them for `v1`/`v2`/`block<N>` (`MetadataError`).
   `facade.decrypt_image` takes them from the caller or from `CipherText.metadata`, and rejects a
   caller-supplied `scheme` that contradicts the ciphertext. Determinism is preserved: the nonce
   is derived, never stored, and identical `(key, split_id, index)` reproduces byte-identical
   ciphertext (verified, §4.2).
4. **Bounds.** split `0..255`, index `0..2^64−1`, both validated with explicit errors. `bool` is
   rejected as an integer.
5. **No key material in metadata.** Metadata carries `key_fingerprint` (16 hex of SHA-256) only.
   No key, no `key_hash`, no nonce bytes. Verified on a real ciphertext.
6. **Geometry is enforced, not resized.** Six wrong shapes rejected before any transform work.
7. **Legacy schemes unchanged in behaviour.** `v1`, `v2`, `block2` round-trip through the facade;
   the golden-hash compatibility file passes. `roundtrip_ok` deliberately raises `MetadataError`
   for `cv_chaos_v3` (it cannot invent nonce identifiers).
8. **C4 gap.** As in §2, the key/bundle consistency check lives in `_resolve_bundle`, used by
   `encrypt_image`/`decrypt_image` only. No shipped path calls the lower-level functions.

---

## 6. Test collection and the 12 failures

### 6.1 Why the previous audit saw 302 tests and no failures

The two worktrees have different test trees at their current commits:

- `CryptoVIT/tests/unit/` (branch `feature/cryptovit-review-demo`, HEAD `b5f6392`): 17 test
  modules, **302 items**, and no MedMNIST-dependent module at all.
- `CryptoVIT-unified/tests/unit/` (branch `feature/cryptovit-unified`, HEAD `eea10c4`): 37 test
  modules, **469 items**, including `test_api_medical.py`, `test_medical_smoke.py`,
  `test_medmix_dataset.py` and `test_medmnist_dataset.py`, which import `medmnist`.

The previous audit ran the first tree and concluded the 12-failure claim did not reproduce. That
conclusion was about the wrong tree. On the unified tree the claim reproduces exactly.

### 6.2 Exact commands and counts (unified worktree)

```
PYTHONPATH=src ../CryptoVIT/.venv/Scripts/python.exe -m pytest tests/unit/ \
  --tb=no -q -p no:cacheprovider --junit-xml=<tmp>\unified_junit.xml
```

JUnit XML totals: **tests 469, failures 12, errors 0, skipped 0, time 48.353 s**, exit status 1.

(The unified worktree has no `.venv`; its documented runs use the main worktree's interpreter with
`PYTHONPATH=src`. Python 3.11.9, numpy 2.4.6.)

Focused P3/P2 selection (same interpreter):

```
pytest tests/unit/test_chaos_v3_generator.py test_chaos_v3_key_schedule.py \
       test_chaos_v3_transform.py test_crypto_facade.py test_crypto_v1_compat.py \
       test_crypto_v3_facade.py test_encryption.py -q
```

**229 tests, 0 failed, 0 errors, 0 skipped**, exit 0. Per file: `test_chaos_v3_generator` 45,
`test_chaos_v3_key_schedule` 62, `test_chaos_v3_transform` 30, `test_crypto_v3_facade` 18,
`test_crypto_v1_compat` 6, and 68 across `test_crypto_facade.py` + `test_encryption.py`.

So: **no P3 test fails, and no P3 test is skipped.**

### 6.3 The 12 failures, exactly

| # | Test | Reported exception |
|---|---|---|
| 1 | `test_api_medical.py::test_health_reports_the_medical_task` | `ModuleNotFoundError: No module named 'medmnist'` |
| 2 | `test_api_medical.py::test_predictions_use_skin_lesion_class_names` | same |
| 3 | `test_api_medical.py::test_compare_includes_only_loaded_variants` | `KeyError: 'plaintext'` |
| 4 | `test_api_medical.py::test_trained_checkpoint_is_loaded_and_used` | `ModuleNotFoundError` |
| 5 | `test_api_medical.py::test_several_configs_can_be_combined` | `ModuleNotFoundError` |
| 6 | `test_encryption_scheme_block.py::test_api_encrypts_and_decrypts_with_the_block_scheme` | `ModuleNotFoundError` |
| 7–10 | `test_medical_smoke.py::test_medical_variant_end_to_end[A]`, `[B]`, `[C]`, `[D]` | `ModuleNotFoundError` |
| 11 | `test_medmix_dataset.py::test_class_names_are_prefixed_with_domain` | `ModuleNotFoundError` |
| 12 | `test_medmnist_dataset.py::test_class_names_come_from_official_metadata` | `ModuleNotFoundError` |

This matches `P2_CIPHER_FACADE_REPORT.md` line 222–224: *"314 tests, 12 failures … The 12 failures
are exactly the Stage 0 set (11 `medmnist` imports plus the `/compare` cascade)"*.

### 6.4 Are they dependency failures, regressions or collection differences?

Dependency failures, all of them, and none is P3-related:

- 11 fail directly inside `import medmnist`:
  `medmnist_dataset.py:64` (via `medmnist_class_names`), reached from `cifar_dataset.py:243`
  (`get_class_names`), from `inference/pipeline.py:134` (`class_names`), from `api/main.py:109`
  (`/health`).
- The 12th (`test_compare_includes_only_loaded_variants`) is the documented cascade: `/health`
  fails, the variant is never "loaded", so the `/compare` payload has no `plaintext` key and the
  test raises `KeyError: 'plaintext'`. Its traceback does not enter any encryption code.
- Failure 6 is also a cascade, not a cipher failure: the test asserts
  `client.get("/health").json()["encryption_scheme"] == "block2"`, and `/health` raises before the
  assertion. The `block2` scheme itself round-trips (verified here, §4.2; and its own unit tests
  pass).

Control: the same command on the `CryptoVIT` worktree produces **0 failures** because that tree has
no MedMNIST tests. So the "12 failures" are a property of the unified test set plus a missing
package, not of the port.

I did not install `medmnist` (forbidden by the mission). I therefore report these 12 as
**unresolved environment failures, not as resolved, not as P3 defects**.

---

## 7. Remaining defects and limitations

**Defects found: none that affect P3 correctness.** The items below are limitations or
non-blocking conditions.

1. **C4 usage caveat (non-blocking, carried into the verdict).** Key/bundle consistency is checked
   in `encrypt_image`/`decrypt_image` only. Lowest-level `encrypt`/`decrypt` trust the caller.
   Smallest safe change: optional keyword-only `key` on those two functions, validated through
   `_resolve_bundle` when provided. Not applied here.
2. **12 environment failures** block a fully green unified suite until `medmnist` is installed
   (owner decision D3). They are unrelated to encryption.
3. **No whole-ciphertext digest pin for `cv_chaos_v3`.** The pinned evidence is the 2×2 golden
   vector, the key-schedule vectors, the identical reference JSON, the round trips and the golden
   v1 hashes. A ciphertext-level digest against the S2 pilot needs those images, which are not in
   the unified tree and were out of scope.
4. **Slow S0 gates not re-run in this audit.** H1, H3, H4a, H4b, H5, H6 (~331 s in the P3 report)
   are covered by the JSON comparison (§4.3), which found 0 differences. My own numerical work
   covers RK4, IC mapping, extraction, nonce, Fisher–Yates, DNA tables and E4/C3.
5. **Everything is untracked.** No commit, branch or tag protects the port; the hashes in §1.5 are
   the record. `P3_CHAOS_V3_PORT_REPORT.md` states this too.
6. **Stale prose in `scripts/verify_generator.py`.** Its docstring still names
   `cryptovit.encryption.key_schedule.derive_root`; the imports are correct and the known-answer
   test passes. Left unchanged to keep the diff to import paths only (declared in
   `P3_SOURCE_COMPARISON.md` §4.4).
7. **NumPy read-only flags are advisory.** `derive_streams`/`key_material` set
   `writeable=False`; assignment fails (verified), but the array owner can clear the flag. A
   good-faith freeze, not isolation.
8. **No S2, no training, no model wiring.** `cv_chaos_v3` is not reachable from the API,
   dashboard or model code; S2 datasets remain unaudited. Out of scope by instruction.

---

## 8. Three different things, kept separate

- **Encryption correctness (verified).** The transform is a correct invertible permutation of the
  pipeline the plan specifies: exact round trip, correct inverse order, golden vectors reproduced,
  documented conventions implemented, fail-closed at the boundaries.
- **Statistical quality (partly verified, partly not claimed).** E4 key diffusion, C3 permutation
  uniformity and E1/E5 round-trip behaviour pass. No NPCR/UACI/entropy measurement of
  `cv_chaos_v3` ciphertext was run here, and `UNIFIED_ARCHITECTURE.md` still lists that as
  unmeasured.
- **Cryptographic security (not established).** `cv_chaos_v3` is a research transform. It has no
  authentication, no tamper detection, no semantic security, and identical plaintext patches
  encrypt identically under one key. Nothing in this audit supports a confidentiality or
  privacy claim, and none is made.

---

## 9. Verdict

**CONDITIONAL PASS — the unified P3 port is independently verified; one non-blocking condition
remains.**

Basis:

- The ported source is the preserved original with **6 changed program lines in total** (1 docstring
  path + 5 imports) and one byte-identical file. No algorithm, constant, key schedule, ordering or
  ciphertext format changed.
- 51 independent checks pass, covering the system, RK4, IC mapping, extraction, 15 stream roles,
  nonce (including the full uint64 range and its bounds), Fisher–Yates with rejection, the DNA
  table's bijection and involution, the 2×2 golden vector, the patch convention against an
  independent tiling, the diffusion radius, round trip, determinism, bundle validation,
  frozen streams, facade byte-identity, metadata hygiene, geometry rejection and `v1`/`v2`/`block2`
  compatibility.
- The ported reference JSON reproduces the recorded S0 reference with 0 value differences
  (H1–H6 all pass).
- 229 P3/P2 tests pass. The full unified suite is 469 tests with 12 failures, and all 12 are the
  documented `medmnist` environment set (11 import failures + 1 `/compare` cascade), identical to
  the pre-P3 baseline in `P2_CIPHER_FACADE_REPORT.md`. **No P3 test fails.**
- The preservation snapshot verifies 35/35 rows; the original worktree is unchanged.
- Two of the previous audit's three conditions do not exist in this worktree; the third (C4) is a
  documented usage rule that no shipped path violates.

**Condition 1 (non-blocking).** Key/bundle consistency is enforced in `encrypt_image`/
`decrypt_image` only. Any future caller of the lower-level `encrypt`/`decrypt` must not assume the
bundle matches its key. Fixing it is an API addition (`key` keyword on those two functions) and
needs explicit authorisation.

**Blockers: none.** No correctness, integration or reproducibility issue prevents acceptance of
P3 within its stated scope.

---

## 10. Final git state (both worktrees and the snapshot)

**Unified worktree — `CryptoVIT-unified`**

| Item | Value |
|---|---|
| Branch | `feature/cryptovit-unified` |
| HEAD | `eea10c49d92e600fd63f37377cb1068f6dd9da11` (unchanged by this audit) |
| `git status --porcelain` | 22 entries, all `??`; 0 tracked modifications; 0 staged |
| Files changed by this audit | 1 added: `P3_UNIFIED_INDEPENDENT_AUDIT_REPORT.md` |
| Commit / push / merge / rebase / reset / clean | none |

**Original worktree — `CryptoVIT`**

| Item | Value |
|---|---|
| Branch | `feature/cryptovit-review-demo` (unchanged) |
| HEAD | `b5f63921ca421e7fb5856db1d97857d3b933e305` (unchanged) |
| `git status --porcelain` | 58 entries (57 + that audit's report) |
| Files changed by this audit | none |

**Preservation snapshot — `CryptoVIT-phase3-preservation`**

| Item | Value |
|---|---|
| VCS | none (plain folder, not a git repository) |
| Manifest rows | 35 |
| Rows matching `source_sha256 == backup_sha256 == sha256(file)` | **35/35** |
| Files changed by this audit | none |

**Stop condition met.** The corrected audit is complete and recorded here. P4 and every later
phase were not started. No credential, dataset, model or environment setting was touched.

---

*End of report.*
