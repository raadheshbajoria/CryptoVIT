# UNIFIED RESEARCH ROADMAP

Status: prioritised plan. Nothing here is executed. Every existing number stays a historical
baseline; no experiment is restarted or regenerated.

Rules used throughout:
- One seed is not evidence of a difference. Any claim of a difference needs three seeds and
  an interval.
- Learnability and security are measured and reported separately.
- No metric from one dataset, resolution or protocol is pooled with another.

---

## 1. Evidence base (as recorded in the repository)

### 1.1 CIFAR-10, 96 px, legacy `v1` cipher

| Result | Value | Source |
|---|---|---|
| Standard ViT, plaintext, audit baseline | 31.10% test accuracy | `experiments/review_baseline_20261022_211230/` |
| Standard ViT, plaintext, improved protocol | 69.11% test accuracy | `experiments/standard_vit_cifar10_improvement_20261024/test_metrics.json` |
| CryptoViT, encrypted with one fixed key | 32.79% test accuracy | `experiments/cryptovit_cifar10_fixedkey_20261114/test_metrics.json` |
| Correct key vs mismatched, zero and random key | 33.45-33.70%, no measurable effect | `CRYPTO_VIT_POST_IMPLEMENTATION_AUDIT.md` |
| Mean absolute logit shift under a swapped key | 0.16 against a logit standard deviation of about 1.0 | same audit |
| Key branch share of parameters | 978,656 of 3,042,634 (32%), output effectively one-dimensional (PC1 99.68%) | same audit |

### 1.2 DermaMNIST, 224 px, seed 42, one run per row

From `docs/RESULTS.md` (generated from saved `result_*.json`, held-out 2,005 test images):

| Cipher | Variant | Accuracy | Balanced accuracy | Macro AUC | Melanoma sensitivity |
|---|---|---|---|---|---|
| none | A plaintext | 52.2% | 53.3% | 0.788 | 64.1% |
| `v1` | B plain ViT on ciphertext | 12.9% | 19.4% | 0.573 | 48.0% |
| `v1` | C crypto patch embedding | 31.8% | 23.9% | 0.581 | 45.7% |
| `v1` | D CryptoViT | 9.1% | 23.0% | 0.627 | 25.6% |
| `block2` | B | 46.5% | 53.6% | 0.809 | 65.0% |
| `block2` | C | 49.1% | 53.0% | 0.839 | 61.9% |
| `block2` | D | 56.1% | 54.9% | 0.815 | 71.3% |

Chance level is 14.3% balanced accuracy. The rarest classes have 23-29 test images, so a few
points are within noise. This table is quoted, not re-run.

### 1.3 MedMix, 56 classes, 79,844 test images, seed 42

Accuracy on the full official test sets: A 61.1%, B (`block2`) 57.8%, D (`block2`) 59.3%.
Full row with AUC and training time is in the ananjan `README.md`. Historical baseline only.

### 1.4 Security and attack results

| Measure | `v1` | `block2` | Ideal |
|---|---|---|---|
| Entropy of ciphertext (bits) | 7.74 | 6.49 | 7.77 |
| Plaintext sensitivity NPCR | 20.52% | 0.04% | ~99.6% |
| Plaintext sensitivity UACI | 0.08% | 0.00% | ~33.5% |
| Key sensitivity NPCR | 99.6% | 99.5% | ~99.6% |
| Adjacent-pixel correlation of ciphertext | 0.14 | 0.50 | 0 |
| Known plaintext pairs to recover a block2 image completely | - | 1 | - |

From `docs/SECURITY.md` and `docs/ATTACKS.md`, measured on 100-200 DermaMNIST/MedMix test
images at 28 px. `cv_chaos_v3` has no equivalent table yet.

---

## 2. Claims policy

Allowed today:
- "On DermaMNIST, block-wise scrambling keeps encrypted-domain accuracy within a few points
  of plaintext; per-pixel scrambling does not."
- "The key-conditioning mechanism in the 3,042,634-parameter CryptoViT checkpoint does not
  change predictions measurably; this is a negative result."
- "The 4-D generator at the shipped parameters has no positive Lyapunov exponent and settles
  on a stable limit cycle; keys differ by phase."
- "`block2` gives visual protection only and is fully recovered from one known plaintext."

Not allowed without new evidence:
- any claim of cryptographic security, confidentiality, certification or clinical use;
- "key-aware", "key-generalising" or "unseen-key" for any existing model;
- "comparable to AES", or any comparison that implies the research transform is a cipher;
- "state of the art", or any superiority claim over the plaintext baseline;
- any single-seed difference presented as an effect.

---

## 3. Classification roadmap

Priority order. Each item states the question, the design, the gate and the cost.

### C1 - Establish the error bars on what exists (highest priority)

Question: how large is the noise on the reported rows?
Design: re-run the three key configurations (plaintext A, `block2` B, `block2` D) on
DermaMNIST with seeds 42, 43, 44, identical protocol, identical split, validation-selected
checkpoint. Report mean and standard deviation, and bootstrap intervals on the 2,005 test
images.
Gate: an effect is claimed only if the intervals of two configurations do not overlap.
Cost: 9 runs at 34-68 minutes each, about 7 GPU hours on the RTX 2050.
Deliverable: `docs/RESULTS_SEEDS.md`, which supersedes single-seed rows for any claim.

### C2 - Per-pixel vs block vs `cv_chaos_v3` on one dataset

Question: which transform preserves the most class signal at a fixed, honest protocol?
Design: DermaMNIST, variant B and D only, three ciphers (`v1`, `block2`, `cv_chaos_v3`
adapted to 224 px or evaluated at 96 px in a separate table - decision D4), one seed first,
then three seeds for the winner.
Gate: mixed geometries are not compared; the comparability guard enforces it.
Cost: 6 runs first pass.
Risk: `cv_chaos_v3` is fixed at 96x96. Either build a 224 px variant (new design, new golden
vectors) or run the cipher comparison at 96x96 on CIFAR-10 and keep DermaMNIST for the
block study.

### C3 - Close the plaintext baseline gap

Question: is 53.3% balanced accuracy a data limit or a training limit?
Design: resolution study (28 px native with patch 4, 28 px upsampled to 96, 224 as today),
class-balanced sampling against the current class-weighted loss, and a learning-rate and
augmentation sweep at fixed epoch budget. Hold the split fixed.
Gate: report balanced accuracy and melanoma sensitivity with intervals from C1.
Cost: about 10 runs.
Note: patch 4 at 28 px gives 7x7 = 49 tokens and is a different architecture entry; it was
verified to build, not to train.

### C4 - Standard ViT versus CryptoViT at matched capacity

Question: does the crypto patch embedding add anything once capacity is matched?
Design: the existing finding is that plain ViT and CryptoViT differ by a few points on
`block2`, with no clear winner. Make the comparison capacity-matched by fixing the trunk and
varying only the embedding (73,824 parameters standard vs 1.61 M crypto).
Gate: parameter counts reported next to every accuracy; no claim without a matched control.
Cost: 4 runs.

### C5 - Key conditioning, done properly

Question: can any architecture make the key matter?
Design: follow `CRYPTO_VIT_PHASE3_ARCHITECTURE_PROPOSAL.md` exactly: KC-AViT-F with
adaLN-Zero FiLM at every block, hash-bit key code, paired-key batches, the mismatch-uniform
objective, and the pre-registered gates G1-G6 at 8 / 5 / 0.20 / 3 points.
Ordering constraint from the same document: the generator is a limit cycle, so a two-key
experiment on the legacy generator measures phase, not key diversity. Run Stage A (the
key-to-keystream MLP probe) first; it costs minutes and can stop the programme.
Gate: G1-G3 must pass on validation before any full run. A negative result is a deliverable.
Cost: probe (minutes), gate run (about 2 GPU hours), full run only if the gate passes.

### C6 - Unseen-key generalisation

Question: does a model trained on keys A and B work on key C?
Design: only after C5. Report seen-key and held-out-key accuracy separately, never pooled.
Expected outcome from the existing analysis: at chance, because the key-to-stream map is a
hash followed by a pseudorandom expansion. Reporting that as measured is the result.

---

## 4. Encryption evaluation roadmap

### E1 - One table, all schemes, one dataset and one size

Measure, on the same 100 images at 28 px and again at 96 px: entropy, adjacent-pixel
correlation, histogram distance, NPCR and UACI for key change and for plaintext change,
encryption and decryption time per image, and ciphertext size.
Gate: ideal values printed next to every row; `cv_chaos_v3` included; AES-GCM included as a
reference row only.
Deliverable: a generated `docs/SECURITY_MATRIX.md`, produced by script, never typed.

### E2 - Cryptographic properties of `cv_chaos_v3`

Known gaps from the transform specification: identical plaintext patches encrypt
identically under one key, the patch multiset is preserved, and there is no authentication.
Quantify each:
- count of repeated patches in a real ciphertext batch;
- distinguishability test between ciphertext and a shuffled control;
- effect of one-bit key change and one-pixel plaintext change (NPCR/UACI);
- effect of nonce reuse and nonce skipping.
Gate: each property reported as measured, with the limitation restated in the same section.

### E3 - Attack surface per scheme

- `v1`, `v2`: extend the known-plaintext attack of `evaluation/attacks.py` beyond the block
  scheme; the current result (3.4% pixels) is a lower bound on what a stronger attack finds.
- `block<B>`: keep the existing exact recovery result and add the cost of recovering the key
  from one pair.
- `cv_chaos_v3`: chosen-plaintext and known-plaintext attempts, reported with the number of
  pairs and the fraction of exact pixels. Expect partial recovery from the patch multiset;
  measure how much.
Gate: a result threshold is not required; reporting the measured number is.

### E4 - Key and nonce management assumptions

Write down, explicitly: key length and derivation (`SHA-256` with a domain prefix), nonce
derivation and its limits, what happens on nonce reuse, per-deployment key rotation cost
(a new key needs a new trained model for the legacy schemes), and the absence of
authentication. This is a documentation deliverable, not an experiment.

### E5 - Speed and cost

Time per image for encrypt, decrypt and classify, at 28 px and 96 px, on CPU and on the GPU.
Report the ratio to AES-GCM for encryption only, with the caveat that the research
transform is not a cipher.

### E6 - AES-GCM reference and the unlearnable control

Two separate uses:
1. a reference row in the security matrix;
2. one control experiment: a ViT trained on AES-GCM output stays at chance. This
   demonstrates that the cipher destroys the learnable signal. It is not a competing method
   and must not be described as one.

### E7 - Weak-diffusion remediation study

The central open problem, stated in `docs/REVIEW_GUIDE.md`: stronger diffusion makes the
transform harder to learn from. Test one design that adds diffusion inside a patch while
keeping the patch grid learnable: intra-patch chaining with a stronger mixing step, measured
on both axes (NPCR and balanced accuracy). Pre-register the metric pair before running.

---

## 5. Ablation matrix

All ablations at one dataset, one resolution, three seeds where a claim is made.

| ID | Remove or vary | Question | Cost |
|---|---|---|---|
| A1 | DNA substitution (keep permutation and chaining) | how much of the learnability loss is DNA? | 2 runs |
| A2 | Intra-patch chaining (`row_pass`, `col_pass`) | is chaining needed for the security story, and what does it cost in accuracy? | 2 runs |
| A3 | Patch shuffle (`Q_i`) | does a per-image shuffle break learning that a per-key shuffle would not? | 2 runs |
| A4 | Key conditioning (FiLM gates fixed to zero) | exact nested baseline for KC-AViT-F | 1 run |
| A5 | Fixed key vs multi-key training | does training on several keys help each key? | 3 runs |
| A6 | Unseen-key evaluation | does any model transfer to a key it never saw? | 0 extra runs, evaluation only |
| A7 | Crypto patch embedding vs standard | capacity-matched comparison | 2 runs |
| A8 | Key-aware positional encoding vs plain positional encoding | reproduce the negative result on a second dataset | 2 runs |
| A9 | Encrypted-image normalisation: measured statistics vs plaintext statistics | does the normalisation choice explain any reported gain? | 2 runs |

Sequence: A4 before C5, because the nested baseline must exist first. A1-A3 after C2.
A9 before any claim about encryption cost, because it is a confound.

---

## 6. Order and dependencies

| Phase | Content | Depends on | Rough duration |
|---|---|---|---|
| 1 | Integration (see `UNIFIED_INTEGRATION_PLAN.md`) | approval | 10-11 days |
| 2 | C1 error bars, E1 security matrix | phase 1 | 1 week |
| 3 | C3 baseline gap, C4 capacity match | C1 | 2 weeks |
| 4 | C2 cipher comparison, E2 and E3 | C1, E1 | 2 weeks |
| 5 | C5 key conditioning (with A4, A8) | phase 1, generator decision | 3 weeks |
| 6 | A1-A3, A5-A7, A9, E7 | C2, C5 | 3 weeks |
| 7 | C6 unseen key, final write-up | C5 | 1 week |

---

## 7. Compute budget and constraints

- One GPU: RTX 2050, 4096 MiB, CUDA 12.1. Batch size 64 at 96 px with a 3 M-parameter model
  is the observed working point; 224 px models need care.
- Thermal guards exist on the ananjan branch (`scripts/thermal_guard.py`: pause at 80 C,
  resume at 70 C; `scripts/emergency_pause.py`: hard stop at 90 C with a manual resume file).
  Long runs must use them, and the run log must record the pauses.
- A DermaMNIST row costs 34-68 minutes. The plan above is roughly 60-80 GPU hours including
  repeats. At 8 hours a night this is about two weeks of wall-clock time.
- Dataset sizes on disk: 2.2 GB under `data/`, 171 MB under `experiments/`. No regeneration
  is required for any item in this roadmap, except an optional 224 px `cv_chaos_v3` variant
  (a new design, not a regeneration).

---

## 8. Reporting requirements

Every new result must carry:
1. dataset, split hash, image size, patch size, token count;
2. cipher scheme, key set and key fingerprints, nonce policy;
3. model family, parameter count, checkpoint provenance;
4. seed(s), epoch budget, selection metric;
5. mean and interval, not a single number, for any comparative claim;
6. a `CLAIMS.md` line stating what the run does and does not support.

A results table that mixes any of items 1-3 across rows must be split.

---

## 9. Stop conditions

Stop and report a negative result, rather than extend the experiment, when:
- the key-to-keystream probe (C5, Stage A) shows no learnable relation;
- gates G1-G3 fail at the declared margins;
- a cipher that improves NPCR by a large margin drops balanced accuracy to chance: that is
  the trade-off being measured, not a failure to tune;
- the comparability guard rejects the only runs available.

A documented negative result is a deliverable. Re-running the same configuration with a
different threshold is not.

## Stage 0 — Evidence Freeze (added 2026-12-12)

### Provisional direction for planning

These are **roadmap directions only**. Nothing below was run or implemented in this stage.

**Primary benchmark**

- CIFAR-10, 96×96 input resolution.
- The original Phase 3 hyperchaos-based CryptoViT research: S0 generator, S1 `cv_chaos_v3`, S2 pilot dataset.

**Secondary benchmark**

- DermaMNIST at 224×224, subject to verification of the training configuration and the checkpoint provenance. Today that provenance is **not** available in this clone: ananjan tracks no checkpoint and ignores `experiments/`. The secondary benchmark therefore stays conditional until the artifacts are produced or supplied.

**Encryption implementations**

- Keep `v1`, `v2`, the block scheme and `cv_chaos_v3` independent. Do not replace one with another. Do not change defaults silently.
- Do not claim cryptographic security from classification accuracy.

**Model experiments**

- Standard ViT on plaintext.
- Standard ViT on ciphertext.
- Key-conditioned CryptoViT on ciphertext.
- Correct-key, wrong-key and unseen-key evaluation.

### What the evidence base does and does not support

| Roadmap section | Status after Stage 0 |
|---|---|
| 1.1 CIFAR-10 `v1` numbers (69.11% plaintext, 32.79% CryptoViT) | Existing results with metadata and checkpoint hashes in the original tree. Checkpoints are Git-ignored. |
| 1.2 DermaMNIST, 1.3 MedMix, 1.4 attack tables | Reported in `docs/`. **Not verifiable here**: no checkpoints, no result JSON, no data. |
| 3 C1–C6, 4 E1–E7, 5 ablation matrix | Proposed future work. Unchanged by Stage 0. |
| Any chaos, privacy or security claim | Applies to S0/S1 only as measured properties. No scheme supports a confidentiality claim. |

### New facts that constrain the roadmap

1. The Phase 3 work has no Git history. Every step that ports or runs it must pin golden vectors first.
2. The S2 pilot is reproducible and internally consistent, and it is only 7,200 ciphertexts at 96 px. It supports a pilot, not a full training claim.
3. The S0 generator and the shipped `v1` generator are different systems. Results do not carry across them, and the roadmap must name the generator in every table.
4. The 12 blocked unified tests mean the unified test baseline is 259/271 until `medmnist` is installed. Do not compare 307 with 271 without that note.

### Missing evidence that blocks specific roadmap items

| Item | Blocked until |
|---|---|
| C5 key conditioning at scale | Full-scale `cv_chaos_v3` dataset, plus an approved claim structure (D5) |
| C6 unseen-key generalisation | Same, plus the plan's own statement that it is expected near chance |
| E2 `cv_chaos_v3` cryptographic properties | A separate statistics run and a cipher audit |
| Secondary DermaMNIST track | Checkpoints and run metadata supplied or re-produced |

### Decisions awaiting owner approval

D1 primary benchmark target (recommendation: CIFAR-10 at 96 px, as above), D2 default API privacy mode, D3 install `medmnist`, D4 `cv_chaos_v3` at 96 px only, D5 claim structure, D6/D7 test naming.

> **Warning.** The Phase 3 implementation and the S2 pilot dataset are preserved only in the original working tree. They are not on `feature/cryptovit-unified`. This roadmap describes work on code that has not been ported.

## P3 port status (added 2026-12-12)

The primary-track encryption implementation is now **in the unified tree**, not
only in the original worktree: `src/cryptovit/crypto/chaos_v3/`. The warning at
the end of the Stage 0 section above is therefore partly superseded: the S0/S1
code is ported and its gates reproduce; the S2 dataset and the S2 audit are not.

| Roadmap item | Status after P3 |
|---|---|
| S0 generator (H1–H6, H2f/H5f/H7f/H8f) | VERIFIED in the unified tree, 0 value differences from the recorded run |
| S1 key schedule and transform (E1–E5, E-N, E-Pa/Pb/Pd, E-D1/D2, E4) | TESTED in the unified tree |
| Whole-ciphertext digest pin and S2 dataset (4,800 train key assignments) | PENDING — S2 audit not started |
| E2 `cv_chaos_v3` encryption-quality and cryptographic-security evaluation | PENDING — needs its own statistics run and threat model |
| C5 key conditioning at scale, C6 unseen-key generalisation | PROPOSED — need a full-scale v3 dataset and an approved claim structure (D5) |
| Secondary DermaMNIST track | UNVERIFIED — checkpoints and run metadata still absent |

What does not change: the S0 generator and the shipped `v1` generator are still
different systems, so results never carry across them, and every table must name
the generator. No classification, chaos or statistical result supports a
confidentiality claim. The 12 blocked unified tests still mean the unified test
baseline is 457/469 until `medmnist` is installed (D3).

Every later v3 number must record: key, `split_id`, `index`, the exact transform
in `crypto/chaos_v3/`, and the transient of 2000 steps. A run that names only
"cv_chaos_v3" is not reproducible.
