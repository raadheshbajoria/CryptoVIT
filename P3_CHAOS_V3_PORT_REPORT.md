# P3 report — port of the original Phase 3 hyperchaos implementation

Date: 2026-12-12. Stage: P3 only. Branch `feature/cryptovit-unified` at
`eea10c49d92e600fd63f37377cb1068f6dd9da11`. No commit, no merge, no branch
switch, no push. The original worktree was not written to.

Status: **P3 complete, awaiting owner review.** The port is in the unified tree
and its S0/S1 compatibility evidence is available. P4 has not started.

Evidence labels: VERIFIED (directly checked here), IMPLEMENTED (present in
source), TESTED (covered by a test that ran), PROPOSED (planned, not built),
UNVERIFIED (not enough evidence), PENDING (needs a separate audit or decision).

## What was built

`src/cryptovit/crypto/chaos_v3/` now holds the original Phase 3 code:

| Module | Lines | Origin | Status |
|---|---|---|---|
| `generator.py` | 532 | `encryption/hyperchaotic.py` (S0) | IMPLEMENTED, TESTED |
| `key_schedule.py` | 400 | `encryption/key_schedule.py` (S1) | IMPLEMENTED, TESTED |
| `transform.py` | 419 | `encryption/transform_v3.py` (S1) | IMPLEMENTED, TESTED |
| `dna.py` | 235 | `encryption/dna.py` (dependency) | IMPLEMENTED, byte-identical copy |
| `__init__.py` | 24 | new | IMPLEMENTED (name map and scope note) |

Registration: `cv_chaos_v3` is now `available=True` in the P2 registry, with
`requires_nonce=True` and `exact_shape=(96, 96, 3)`. `ChaosV3Adapter` in
`crypto/adapters.py` forwards to the transform and reports the transform's own
warm-up (2000 steps). Constraint `D4` (`cv_chaos_v3` at 96 px only) is applied,
not decided: the adapter rejects every other shape.

Facade contract change, kept minimal: `encrypt_image` and `decrypt_image` take
optional keyword-only `split_id` and `index`. `CipherText.metadata` records them
so decryption can rebuild the nonce from the key alone. The nonce bytes are
never stored. `v1`, `v2` and `block<B>` are unchanged in behaviour and reject
`split_id`/`index` with a clear error.

## The twelve required answers

1. **Were all 35 preservation hashes verified before porting?** Yes. 35/35
   snapshot files matched `backup_sha256` and 35/35 original-worktree files
   matched `source_sha256`. Both checks ran before the first copy, and were
   repeated after all work. VERIFIED.
2. **Which source files were ported?** Four source modules, three test modules
   and `scripts/verify_generator.py`. The mapping table is in
   `P3_SOURCE_COMPARISON.md` section 1.
3. **Which exact lines changed?** Six source-program lines in total: 1 docstring
   path line and 5 import lines, all quoted in `P3_SOURCE_COMPARISON.md`
   section 2. Ten lines changed in the ported tests and the verifier, all
   imports.
4. **Did any algorithmic function body change?** No. The `diff -u` output has no
   hunk outside those lines. Equations, `a=10`, `b=8/3`, `c=28`, `d=-1`,
   `h=0.005`, transient 2000, RK4, `64-bit` IC mapping, byte extraction,
   HMAC domains, Fisher-Yates, DNA table, S-box, diffusion, shuffle convention
   `out[j] = in[Q[j]]` and the encrypt/decrypt order are unchanged.
5. **Did all S0 numerical gates reproduce?** Yes: 7/7 gates pass, and a
   field-by-field comparison with the recorded reference found 0 differences.
   See `P3_VALIDATION_RESULTS.md` gate B.
6. **Did all S1 golden vectors reproduce?** Yes: the root-key known answer, the
   extraction table, the 2×2 diffusion vector, the S-box values, the uint32
   packing vector and the hand-computed Fisher-Yates case all pass unchanged.
   No whole-ciphertext digest could be recomputed without the S2 images:
   PENDING with the S2 audit.
7. **Did 100/100 round trips pass?** Yes, and more: 128/128 images round-trip
   exactly on the direct path and through the facade, with re-encryption
   byte-identical in 128/128 cases (seed `20261212`).
8. **Does the P2 facade expose the scheme correctly?** Yes. Registered and
   available, byte-identical to direct encryption, exact decryption, nonce
   identifiers required and preserved, wrong geometry rejected without a resize,
   wrong key/index/split rejected, no key material in metadata. 18 tests cover
   this. TESTED.
9. **Did the legacy cipher regression tests pass?** Yes. The full suite is 469
   tests with 0 errors and 0 skips. The only 12 failures are the pre-existing
   `medmnist`-dependent API/medical tests, the same 12 as the Stage 0 baseline.
10. **Did the original worktree remain unchanged?** Yes. Branch
    `feature/cryptovit-review-demo` at `b5f6392`, 23 modified and 34 untracked
    before and after, and all 35 Phase 3 hashes still match. The preservation
    snapshot is also unchanged (35/35).
11. **What limitations remain?** Listed below.
12. **Is P3 ready for independent review?** Yes, subject to the limitations.

## Limitations

- **S2 dataset audit is still PENDING.** The pilot dataset was not read, copied,
  regenerated or trained on. It has Stage 0 spot checks only, and no independent
  audit.
- **No ciphertext-level digest pin for v3.** The available pins are the 2×2
  vector, the key/stream vectors and the round-trip evidence. A digest pin needs
  the S2 images.
- **12 unified tests stay red** until `medmnist` is installed (decision D3).
- **The unified worktree has no `data/` or `experiments/`.** Reference results
  are read from the preservation snapshot; a read-only data path is still an
  open decision.
- **`cv_chaos_v3` remains a research transform.** No confidentiality,
  authentication or semantic-security claim follows from these results, and no
  such claim is made. Encryption quality (E2) and key-conditioned learning
  (C5/C6) are separate, unstarted work.
- **Not ported, by scope:** `scripts/generate_encrypted_v3.py`,
  `scripts/phase3_verify_encryption.py` (S2) and `configs/phase3_kca.yaml` (P6).
  PROPOSED.
- **One stale prose line** in `scripts/verify_generator.py` still names the old
  module path in a docstring; its imports are correct. Left unchanged to keep
  the diff to import paths only.
- **`cv_chaos_v3` is not wired to any model, API or frontend.** P7 and P8 remain
  untouched, as instructed.

## Deliverables

- `src/cryptovit/crypto/chaos_v3/{__init__,generator,key_schedule,transform,dna}.py`
- `crypto/adapters.py` registration + `crypto/base.py`, `crypto/facade.py` support
- `tests/unit/test_chaos_v3_generator.py`, `test_chaos_v3_key_schedule.py`,
  `test_chaos_v3_transform.py`, `test_crypto_v3_facade.py`
- `scripts/verify_generator.py`
- `P3_SOURCE_COMPARISON.md`, `P3_VALIDATION_RESULTS.md`, this report
- `UNIFIED_ARCHITECTURE.md` §9, `UNIFIED_INTEGRATION_PLAN.md` §7,
  `UNIFIED_RESEARCH_ROADMAP.md` P3 note

## Next step

Stop here. P4 (demo scripts and additional tests) needs explicit owner approval.
