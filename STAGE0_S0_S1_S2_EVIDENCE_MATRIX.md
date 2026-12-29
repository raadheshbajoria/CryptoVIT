# STAGE 0 — S0 / S1 / S2 EVIDENCE MATRIX

**Stage:** 0 (evidence freeze, no code change)
**Unified branch:** `feature/cryptovit-unified` at `eea10c49d92e600fd63f37377cb1068f6dd9da11`
**Source of the Phase 3 work:** the original working tree on `feature/cryptovit-review-demo`, HEAD `b5f63921ca421e7fb5856db1d97857d3b933e305`, uncommitted.
**Measured:** 2026-12-12, on this machine (Windows, Python 3.11.9, NumPy 2.4.6, PyTorch 2.5.1+cu121, RTX 2050 4 GiB).
**Companion files:** `STAGE0_ARTIFACT_INVENTORY.csv` (path, size, SHA-256 of every artifact), `STAGE0_EVIDENCE_FREEZE_REPORT.md`.

## How to read this matrix

Three kinds of evidence are kept apart. They are not interchangeable:

| Kind | Meaning | Example here |
|---|---|---|
| **Implementation evidence** | The code exists and was read. It says what the algorithm does, not that it is correct. | `src/cryptovit/encryption/transform_v3.py` |
| **Test / gate evidence** | A check exists and passed. It is reproducible on this machine. | `tests/unit/test_transform_v3.py`, `generator_verification.json` |
| **Audit evidence** | A separate reviewer read the design or the code and recorded a verdict. | `FINAL_DESIGN_AUDIT.md` (design only) |

Status values:

- **VERIFIED** — implementation and test/gate evidence inspected. Numeric claims re-checked at Stage 0 where the check is read-only.
- **PARTIAL** — evidence exists for part of the requirement. The missing part is named.
- **PENDING** — no evidence of this type exists in the repository.

A Builder report is not audit evidence. An audit is not a security proof. None of the rows below supports a cryptographic security claim.

## 1. Matrix

| # | Stage | Requirement | Evidence found | Verification status | Missing evidence |
|---|---|---|---|---|---|
| 1 | S0 | Chaos-system validation | `src/cryptovit/encryption/hyperchaotic.py` (19,316 B, untracked); `scripts/verify_generator.py` (22,714 B); `experiments/cryptovit_phase3_20261115/generator_verification.json` (12,782 B; gates H1, H2, H3, H4a, H4b, H5, H6; `all_pass: true`; 504.57 s); `tests/unit/test_hyperchaotic.py` (18,796 B, 45 tests) | **VERIFIED** (implementation + gate + test) | Independent (third-party) sign-off; files are untracked; no CI job runs the gates |
| 2 | S0 | Boundedness and statistical tests | H4a: 512 initial conditions × 500,000 steps, 0 escapes, worst abs value 194.56 (limit 1000). H4b: 10,000 initial conditions × 50,000 steps, 0 escapes, worst 197.71. H5: 10 keys × 100,000 bytes, chi-square df 255, Holm–Bonferroni, Fisher aggregate. H6: 435 key pairs, mean abs r = 0.0259 (limit 0.1) | **VERIFIED** with one recorded exception: key `CV-P3-H5-00` has chi-square 317.73, above the approved 293, and is the single allowed Holm rejection. Aggregate Fisher p = 0.108 > 0.01, so the gate passes by the plan's own rule | No explanation of the `H5-00` excess; no independent statistical review |
| 3 | S1 | Key schedule | `src/cryptovit/encryption/key_schedule.py` (16,320 B, untracked); `tests/unit/test_key_schedule.py` (20,030 B, 62 tests, all pass at Stage 0). Covers `derive_root` known-answer, domain separation, nonce determinism, nonce uniqueness inside and across splits, full uint64 index range, rejection of empty/whitespace/non-string keys, `pack_uint32_le` known vector | **VERIFIED** (implementation + test) | No independent code audit of the key schedule |
| 4 | S1 | Encryption / decryption correctness | `src/cryptovit/encryption/transform_v3.py` (16,665 B, untracked); `tests/unit/test_transform_v3.py` (16,395 B, 30 tests, all pass). S-box definition and inverse, 2×2 miniature golden vector, patch map, 1,000-patch and 2,000-image round trips, known permutation in both directions | **VERIFIED**. Stage 0 re-check on the S2 dataset: 12 of 12 sampled ciphertexts decrypt exactly, and 12 of 12 re-encrypt byte-identically | No independent code audit |
| 5 | S1 | Statistical and sensitivity tests | `test_transform_v3.py`: re-encryption byte-identical, one-bit key change diffuses, nonce changes layout not content, patch shuffle invertible. S0 gates H1/H5/H6 supply the generator-level statistics | **PARTIAL**: the sensitivity and determinism checks exist and pass. Statistical evidence is for the S0 generator, not a published table for `cv_chaos_v3` ciphertext | No NPCR/UACI/entropy table for `cv_chaos_v3` itself; no independent statistical audit |
| 6 | S1 | Independent audit | `experiments/cryptovit_phase3_20261115/FINAL_DESIGN_AUDIT.md` (58,490 B): verdict **APPROVED WITH CONDITIONS** on the design, six conditions C-1 to C-6. `PHASE3_FINAL_IMPLEMENTATION_PLAN.md` rev 3 claims to resolve them. `S2_PILOT_REPORT.md` calls S1 "approved" but names no audit artefact | **PARTIAL**: a substantive design audit exists. No independent audit of the S1 *code* exists | Written S1 code-audit verdict; the plan's claim of resolution is unverified |
| 7 | S2 | Dataset generation | `scripts/generate_encrypted_v3.py` (43,364 B); `configs/phase3_kca.yaml` (2,652 B, SHA-256 `c49dbba0…`); `data/encrypted/phase3_pilot_v3/`; `S2_PILOT_REPORT.md` (8,621 B: 7,200 of 7,200 ciphertexts, 11.615 s, 619.9 ciphertexts/s) | **VERIFIED**. Stage 0 re-measured: 6 target directories, counts 2,398 + 2,402 + 600 × 4 = 7,200, dtype uint8, shape (n, 96, 96, 3) | Independent S2 audit (row 12) |
| 8 | S2 | Manifest and integrity checks | `manifest.json` (13,003 B, SHA-256 `b01f10e11517125452dd29113d892c6ceb0f5cb5e9f15a3985174f1d0db09b52`, matches the report); `pilot_validation.json` (2,594 B); per-target `images_sha256`, `labels_sha256`, `source_indices_sha256`, nonce-list, `P_c` and DNA-table digests | **VERIFIED**. Stage 0 recomputed all six `images.npy` SHA-256 values: 6 of 6 match the manifest. Stored labels match the CIFAR-10 source labels for 12 of 12 sampled rows | Nonce-list, `P_c` and DNA-table digests were not recomputed at Stage 0 |
| 9 | S2 | Re-encryption determinism | Report gate P1: 100 independent re-encryptions, 0 mismatches; `pilot_validation.json` flag `supplementary.deterministic_reencryption: true` | **VERIFIED** (Stage 0: 12 of 12 sampled rows re-encrypt byte-identically) | None identified |
| 10 | S2 | Decryption round-trip | Report gate P2: 100 samples, exact byte equality; `supplementary` round-trip flags | **VERIFIED** (Stage 0: 12 of 12 sampled rows decrypt to the plaintext resize exactly, across all 6 keys and all 3 splits) | None identified |
| 11 | S2 | Key assignment and split integrity | `key_policy.assignment` = HMAC(K0, "assign" plus split_id plus uint64be(source_index)) mod 2, root `CV-P3-KTR-00` (`d22f31e921efc5ca`); key × label chi-square 13.648482, df 9, p 0.135390; six distinct fingerprints; split hashes match `split_indices.npz` | **VERIFIED**. Stage 0 recomputed the assignment rule for all 4,800 train rows: 0 mismatches. Split hashes `d6eeda8f…`, `5d6bff19…`, `9e1c19b3…` confirmed | No independent S2 audit |
| 12 | S2 | Independent audit | No S2 auditor report exists. The only S2 document is the Builder's own `S2_PILOT_REPORT.md`, which ends "S2 PILOT COMPLETE — READY FOR INDEPENDENT AUDIT" | **PENDING** | The whole independent S2 audit |

## 2. What the numbers do and do not show

### 2.1 Verified facts

1. The S0 generator (`a=10, b=8/3, c=28, d=-1`) has two positive Lyapunov exponents in two separate computations: the design audit (9 of 9 runs, λ1 = 0.360 ± 0.013, λ2 = 0.158 ± 0.016) and the in-repo verifier (`generator_verification.json`, λ1 = 0.3497 to 0.3531, λ2 = 0.1627 to 0.1682). The sum matches the analytic divergence −14.6667 in both. The system is bounded and dissipative, and the "hyperchaotic" label rests on measurement, not on a citation.
2. `cv_chaos_v3` encrypts and decrypts exactly, is deterministic for a given `(key, split_id, index)`, and a different nonce changes the patch layout only. These are test and dataset facts, re-checked at Stage 0.
3. The S2 pilot has 7,200 ciphertexts under six keys, stores no raw key, and its key assignment is reproducible from the recorded rule.
4. The `v1` generator shipped in `src/cryptovit/encryption/` is a **different system** (`a=35, b=3, d=28, r=-1`). It was measured as a stable limit cycle (all exponents negative, `encryption_probe_results.json`). No chaos claim applies to `v1` data.

### 2.2 Conclusions that are not supported

1. **No cryptographic security claim.** The design audit states this directly: no nonce policy, no authentication, no reduction. Patch-level ECB behaviour and the preserved patch multiset are known weaknesses of `cv_chaos_v3`.
2. **No unseen-key generalisation claim.** The plan expects near-chance accuracy and calls it a hypothesis to measure, not a result.
3. **No S1 code approval.** The design audit verdict applies to the design. The label "S1, approved" in `S2_PILOT_REPORT.md` has no matching audit document.
4. **No S2 approval.** Row 12 is PENDING. Completion by the Builder is not approval.

### 2.3 Missing evidence, listed once

- Independent S1 code audit.
- Independent S2 audit of the pilot dataset.
- A `cv_chaos_v3` ciphertext statistics table (NPCR, UACI, entropy, correlation) from a separate run.
- An explanation of the `H5-00` chi-square excess (it passes the gate by the allowed-one-rejection rule).
- Any Git history for the Phase 3 work: all 6 source files, 3 test modules and 3 scripts are untracked.
- The 12 blocked ananjan tests (Stage 0 report, section 7). They are neither evidence of failure nor evidence of success.
