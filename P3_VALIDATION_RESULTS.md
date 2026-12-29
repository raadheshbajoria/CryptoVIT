# P3 validation results — `cv_chaos_v3` port

Date: 2026-12-12. Branch: `feature/cryptovit-unified`, HEAD
`eea10c49d92e600fd63f37377cb1068f6dd9da11`. Nothing committed, nothing pushed.

Environment (measured): Python 3.11.9, numpy 2.4.6, torch 2.5.1+cu121,
Windows-10-10.0.26300-SP0. Every command ran with
`PYTHONPATH="$(pwd)/src"` because the venv's editable install points at the
main worktree, not at the unified one.

All six gates were run. No gate was skipped and no threshold was changed.

## Gate A — source preservation: PASS

Method: `cp` from `CryptoVIT-phase3-preservation`, one scripted pass of
import-path edits, then `diff -u` against the preserved original. The complete
diff is printed in `P3_SOURCE_COMPARISON.md`.

| Ported file | Removed / added lines | Where |
|---|---|---|
| `generator.py` | 1 / 1 | module docstring path line |
| `key_schedule.py` | 2 / 2 | two import lines |
| `transform.py` | 1 / 1 | one import line |
| `dna.py` | 0 / 0 | byte-identical, `f1a4af20…` before and after |
| 3 test modules + verifier | 10 / 10 | import lines only |

No function body, no constant, no ordering and no ciphertext format changed.
**VERIFIED** by the diff, and **TESTED** by the pinned tests in gate C.

## Gate B — S0 generator: PASS (7/7 gates, 0 value differences)

Command:

```
PYTHONPATH="$(pwd)/src" .venv/Scripts/python.exe scripts/verify_generator.py --full --json <tmp>/p3_gen_verify.json
```

Result: `H2=PASS, H1=PASS, H3=PASS, H4a=PASS, H4b=PASS, H5=PASS, H6=PASS`
in 331.71 s; `all_pass: true`.

Comparison against the recorded reference
`experiments/cryptovit_phase3_20261115/generator_verification.json` (from the
preservation snapshot): a recursive walk of every numeric and string field
found **0 differences** outside `elapsed_seconds`, `environment` and `script`.

| Gate | Recorded reference | P3 run |
|---|---|---|
| H1 min λ1 / λ2 | 0.34965601840426286 / 0.16267223040709286 | identical |
| H1 spectrum (3 keys) | (0.349656, 0.162672, −0.000144, −15.178844) and 2 more | identical |
| H1 Lorenz-3 control | (0.917597, 0.052566, −14.670737) | identical |
| H2 relative errors | 4.5798e−07, 4.6854e−07, 4.7024e−07 | identical |
| H3 step-relative / IC spread | 0.021316 / 0.038826 | identical |
| H4a 512 ICs × 5e5 steps | 0 escapes, worst \|s\| 194.561173 | identical |
| H4b 10,000 ICs × 5e4 steps | 0 escapes, worst \|s\| 197.713680 | identical |
| H5 Holm rejections / Fisher p / pooled χ² | 1 / 0.108237 / 236.517376 | identical |
| H6 mean / max \|r\| | 0.025868 / 0.091394 | identical |

The recorded run took 504.57 s and the P3 run 331.71 s on the same machine.
That difference is wall-clock only; every reported value is identical. **VERIFIED**.

## Gate C — S1 pinned golden vectors: PASS

These pinned constants and tables are unchanged from Phase 3 and pass:

- `CV-P3-KAT-00` root key `1a6f6b61…fbafb2` (`test_root_key_for_known_answer`,
  `test_derive_root_known_answer`), against an independently written hex constant;
- the H8f extraction table, 10 values covering both signs, plus the independent
  recomputation of the same rule (`test_h8f_golden_vectors*`);
- the plan's 2×2 diffusion golden vector, `B = [[DD,91],[FA,57]]`,
  `D = [[20,50],[79,81]]` (`test_e_d1_miniature_golden_vector`);
- the AES S-box spot values `S[1]=0x7C, S[2]=0x77, S[3]=0x7B, S[4]=0xF2, S[0]=0x63`
  and the 256-entry bijection;
- `pack_uint32_le` → `[0x04030201, 0x800000FF]`;
- the hand-computed Fisher-Yates case `fisher_yates(3, [2, 0]) == [1, 0, 2]` and
  the rejection case at the `m = 3` limit;
- the E4 key-diffusion figures reported by the test (bit rate ≈ 0.5055, byte
  rate ≈ 0.9961, permutation change ≈ 0.9987) still satisfy the approved
  4-sigma band.

**TESTED**. There is no recorded whole-ciphertext digest for this scheme in the
snapshot that could be recomputed without the S2 images, so ciphertext-level
digests stay **PENDING** with the S2 audit (section 9 of the mission).

## Gate D — round-trip on reproducible random images: PASS (128/128)

Script: temporary, seed `20261212`, key `CV-P3-D-roundtrip`, split 0, 128 images
of 96×96×3. This exceeds the required 100.

| Check | Result |
|---|---|
| `decrypt_image(encrypt_image(x)) == x` on the direct transform | 128/128 |
| same through the P2 facade | 128/128 |
| facade ciphertext == direct ciphertext, byte for byte | 128/128 |
| re-encryption of the same image is byte-identical | 128/128 |
| ciphertext differs from plaintext | 128/128 |

Exit status 0, no problems reported. **TESTED**.

## Gate E — facade integration: PASS (18/18)

New file `tests/unit/test_crypto_v3_facade.py`, which calls the real transform.
It covers every item the mission asked for:

- `get_scheme("cv_chaos_v3")` resolves, `available_schemes()` lists it,
  `describe_schemes()` reports `available=True`, `requires_nonce=True`,
  `exact_shape=(96, 96, 3)` and the ported algorithm text;
- facade encryption is byte-identical to `transform.encrypt_image`, and facade
  decryption matches `transform.decrypt_image`;
- a round trip restores the image exactly;
- missing key → `MissingKeyError`; missing `split_id`/`index` →
  `MetadataError`; nonce identifiers on `v1` → `MetadataError`;
- wrong geometry (64×64, 96×96 grey, 4 channels, 224×224, 100×96) →
  `UnsupportedInputError`, never a resize;
- metadata carries `split_id`, `index`, `key_fingerprint`, the transform's own
  `transient_steps = 2000`, and no key and no `key_hash`;
- wrong key, wrong index and wrong split all fail to restore;
- `v1`, `v2` and `block2` still round-trip.

**TESTED**.

## Gate F — regression suite: PASS except the 12 known environment failures

Command: `PYTHONPATH="$(pwd)/src" .venv/Scripts/python.exe -m pytest -q --tb=no
-p no:cacheprovider --junit-xml=…` (counts read from the JUnit XML).

| Suite | Tests | Failed | Errors | Skipped | Time |
|---|---|---|---|---|---|
| P3 selection (3 ported modules + P2 facade + P2 compat) | 180 | 0 | 0 | 0 | — |
| Baseline before P3 (reported in P2) | 314 | 12 | 0 | 0 | 25.9 s |
| **Full suite after P3** | **469** | **12** | **0** | **0** | **39.0 s** |

The 155 new tests are 137 ported Phase 3 tests plus 18 gate-E tests. The 12
failures are exactly the Stage 0 environment set, all caused by the missing
`medmnist` package:

```
test_api_medical.py::test_health_reports_the_medical_task
test_api_medical.py::test_predictions_use_skin_lesion_class_names
test_api_medical.py::test_compare_includes_only_loaded_variants
test_api_medical.py::test_trained_checkpoint_is_loaded_and_used
test_api_medical.py::test_several_configs_can_be_combined
test_encryption_scheme_block.py::test_api_encrypts_and_decrypts_with_the_block_scheme
test_medical_smoke.py::test_medical_variant_end_to_end[A..D]  (4 tests)
test_medmix_dataset.py::test_class_names_are_prefixed_with_domain
test_medmnist_dataset.py::test_class_names_come_from_official_metadata
```

`medmnist` was not installed (mission section 8). No failure was skipped,
relabelled or hidden. **VERIFIED** against the Stage 0 baseline list.

## What was not run, and why

| Not run | Reason | Status |
|---|---|---|
| Any S2 dataset read, copy, regeneration or training | Mission section 9 | PENDING (separate mission) |
| Whole-ciphertext digest comparison to S2 records | The images are not in the unified tree | PENDING (S2 audit) |
| `medmnist` installation and the 12 blocked tests | Mission section 8 | PENDING (D3) |
| Encryption-quality and cryptographic-security evaluation of v3 | P3 scope is the port | PENDING (E2, separate audit) |
| `scripts/generate_encrypted_v3.py`, `phase3_verify_encryption.py`, `configs/phase3_kca.yaml` | S2 / P6 artifacts | PROPOSED |

## Raw evidence kept

`P3_GENERATOR_VERIFICATION.json` in this directory is the raw output of the P3
gate B run (`--full`), byte-for-byte as the script wrote it. It is the file that
was compared field by field against
`experiments/cryptovit_phase3_20261115/generator_verification.json` in the
preservation snapshot, with 0 differences outside `elapsed_seconds`,
`environment` and `script`. Delete it if the reviewer prefers a report-only
record; nothing in the code reads it.
