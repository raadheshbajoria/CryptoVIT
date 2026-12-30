# Research Training Recommendation

Date: 2026-12-30
Basis: `HISTORICAL_ARTIFACT_INVENTORY.md`, `CHECKPOINT_COMPATIBILITY_AUDIT.md`,
`HISTORICAL_RESULTS_REPRODUCIBILITY.md`.

No training, fine-tuning, dataset regeneration, checkpoint conversion or commit
was performed. The recommendation below is evidence-based on the currently
recovered artifacts and is intentionally conservative about what can be reused.

## 1. Executive recommendation

| Decision | Artifact / result | Reason |
|---|---|---|
| **REUSE** | Standard ViT CIFAR-10 improvement checkpoint `5aa44dd6...` (epoch 54, 69.11% test) | Verified SHA-256/provenance, strict load in `vit_standard`, saved split/raw CIFAR data present; strongest verified plaintext baseline |
| **REUSE as secondary reference** | Standard ViT full checkpoint `88ca5204...` (epoch 29, 62.29% test) and review baseline epoch 5 as historical milestone only | Verified load/provenance; full split hashes absent; review baseline used 5k/1k subset and 5 epochs, so not primary baseline |
| **KEEP AS LEGACY EVIDENCE, DO NOT CONVERT** | Fixed-key CryptoViT checkpoint `0f7e8b7f...` (32.79% test); two orphan review blobs if archive completeness is desired | Legacy repeated-digest key conditioning differs from canonical P6-B; structural load into required CryptoViT is not a valid conversion; fixed-key run was largely key-agnostic |
| **DO NOT USE FOR CLAIMS** | CryptoViT smoke checkpoints and smoke results | 200-sample/2-epoch wiring checks only |
| **RECOVER EXTERNALLY FIRST, THEN RE-EVALUATE** | DermaMNIST and MedMix result JSONs/checkpoints | No artifacts found locally/Git/LFS/releases; do not assume missing is unrecoverable until teammate/external storage is checked |
| **REPRODUCE / RETRAIN if recovery fails** | DermaMNIST results (7 rows), MedMix A/B/D and attack claims, canonical P6-B CryptoViT D | Missing medical artifacts; canonical D has no historical checkpoints |
| **REPLACE for all new research** | Legacy key conditioning and legacy D evaluation as primary method | Use `key_contract="required"` + `derive_key_conditioning`; legacy checkpoints stay quarantined |

Overall recommendation: **reuse the verified Standard ViT baseline, attempt
external recovery of missing medical artifacts before spending GPU time, then
retrain only the smallest missing set under the canonical key-conditioning
contract.** Do not train new models yet until the teammate/external artifact
request in section 2 is answered.

## 2. First action: targeted artifact recovery request (no training cost)

Ask the teammate / check external storage for an archive of the ananjan medical
experiments before any retraining. Required minimum:

- `experiments/dermamnist/ablation/` with `result_{A,B,C,D}.json` and
  `variant_{A,B,C,D}/checkpoints/checkpoint_epoch*_acc*.pt` (plus run metadata/logs).
- `experiments/dermamnist_block2/ablation/` with `result_{B,C,D}.json`,
  `variant_{B,C,D}` checkpoints, copied `result_A.json`/`variant_A` if present.
- `experiments/medmix/ablation/` with `result_{A,B,D}.json` and
  `variant_{A,B,D}` checkpoints (plus metadata/logs/manifests).
- SHA-256 list, original branch/commit, and `data/raw/medmnist/` plus encrypted
  manifests if available.
- Any source files for `docs/ATTACKS.md` MedMix attack/key-binding outputs.

Acceptance criteria for recovered artifacts: exact file hash list matches the
archive; result JSON has `accuracy`, `balanced_accuracy`,
`per_class_sensitivity`, `num_samples`, `class_names`; provenance identifies
model family, input geometry, encryption scheme and key conditioning; checkpoint
strict-loads into the appropriate current model family. Historical DermaMNIST/
MedMix D artifacts should be accepted only as `cryptovit_legacy` unless they prove
canonical conditioning (they likely predate P6-B). Do not overwrite the original
worktree; import into a new unified experiments directory with sidecars and
verification records.

If the archive contains only result JSONs but no checkpoints, numbers can be
checked for consistency but the models cannot be reused; retraining remains
required for reusable models.

## 3. Smallest scientifically valid experiment set (if recovery fails or is partial)

### Priority 0 — CIFAR-10 canonical D baseline (1 training run; reuse A)

- Reuse verified Standard ViT improvement checkpoint as plaintext A baseline
  (evaluate once through the unified plaintext evaluation path and record the
  command/result; no retraining).
- Train **one canonical variant D** on the existing fixed-key encrypted CIFAR-10
  v1 dataset using the improvement run's saved split (`split_indices.npz`, seed
  42, 45,000/5,000 + 10,000 test), 96x96, `cryptovit_research`,
  `key_contract="required"`, fixed key `CryptoViT-2026-fixedkey-experiment-A`
  embedded via canonical `derive_key_conditioning(key, "v1", 256)`.
- Use the same/declared training budget and protocol as the historical legacy D
  run (max 60 epochs unless a predeclared change; early stopping 15; AdamW
  3e-4, weight decay 0.05, batch 64, warmup 1, cosine, label smoothing 0.1,
  seed 42), write fresh provenance metadata/sidecar with split and data hashes.
- Why this is the minimum: it establishes the first canonical key-conditioned
  CIFAR baseline on the same data/split as historical legacy D (32.79% test) and
  verified plaintext A (69.11% test), without retraining A or repeating smoke
  work. Report fixed-key only; do not claim unseen-key generalization.
- Add variants B/C on the same encrypted CIFAR data only if the research question
  requires attributing gains to CryptoPatchEmbedding/key conditioning relative to
  plain ViT on ciphertext. Historical CIFAR has no B/C checkpoints; these are
  2 additional runs, not required for the first canonical D baseline.

### Priority 1 — Reproduce the most useful DermaMNIST claim (4 runs, block2 A/B/C/D)

The historical DermaMNIST headline claim is: block2 encryption preserves usable
accuracy, while custom components C/D show no measurable gain over B; per-pixel
v1 degrades badly. The smallest complete test of that claim is the block2
four-variant comparison:

- A: plaintext Standard ViT; B: plaintext Standard ViT on block2 ciphertext;
  C: CryptoPatchEmbedding ViT on block2 ciphertext; D: CryptoViT on block2
  ciphertext (existing legacy contract if reproducing exact historical protocol;
  ideally also plan a canonical D run as a separate research arm).
- Use DermaMNIST official splits (7,007 / 1,003 / 2,005), 7 classes, 28px native
  -> 224px model input, no random crop/flip, balanced class weights, balanced
  accuracy selection/early stopping, seed 42, 60 epochs, same fixed research key
  and block2 scheme, fixed split/seed; save result JSONs, checkpoints, history,
  metadata and split hashes.
- Historical train times were roughly 34 (A), 41 (B), 62 (C), 68 (D) minutes on
  the RTX 2050 for the block2 rows; total about 3.5 GPU-hours, so recover the
  original artifacts first if they exist.
- Optional second tier: per-pixel v1 B/C/D (3 more runs) to reproduce the full
  seven-row `RESULTS.md` table and the scheme contrast. Do not omit A in the
  reproduction unless a recovered A artifact is verified identical.
- If MedMix is required for the thesis/paper, defer it until after DermaMNIST:
  MedMix A/B/D is 3 runs on 9 domains/56 classes with historical times 34+34+95
  minutes, and its data/manifests are entirely absent. Reproduce only after
  confirming compute budget and dataset availability.

### Priority 2 — Key-conditioning and generalization work (only after baselines)

- Do not use new training to "fix" legacy checkpoints. Train canonical D fresh
  with `KeyConditioning`.
- Build a proper multi-key protocol: training keys independent of class;
  held-out keys never seen in training; report seen-key and unseen-key accuracy,
  balanced accuracy, accuracy per key, key-swap diagnostics, and at least 3 seeds
  or confidence intervals. Historical CIFAR multikey has only a protocol doc and
  200-sample smoke checkpoints; MedMix key-binding values are unverified claims.
- Preserve the scheme's actual encryption and threat-model limitations: block2
  is learnable and known-plaintext vulnerable (historical `docs/ATTACKS.md`
  reports 100% exact-pixel recovery from one pair); v1 is harder to learn and has
  weak diffusion; neither is cryptographic security.

## 4. Training strategy details for reproducible runs

1. **Canonical key conditioning only for new models**: `key_contract="required"`,
   `derive_key_conditioning(key, scheme, 256)`; store only key fingerprint in
   metadata/logs, never raw keys in logs/manifests. Do not silently load legacy D
   under variant D. If a legacy evaluation mode is needed, add an explicit
   quarantined mode/guard rather than abusing canonical D.
2. **Fix data/split hashes before training**: save split indices/hashes, dataset
   manifest hash, class counts, preprocessing, plugin/package versions, seed and
   checkpoint role. Use the improvement run's saved CIFAR split for CIFAR
   comparisons; save a fresh explicit split for DermaMNIST/MedMix if any
   stochastic subsetting is used (MedMix caps require saved indices per domain).
3. **Evaluate once on held-out test after checkpoint selection**: select on
   validation balanced accuracy for medical tasks and validation accuracy for
   CIFAR; record test accuracy, balanced accuracy, per-class sensitivity, macro
   AUC/F1 and confusion matrix. Do not tune on test.
4. **Run multiple seeds before claiming improvements**: historical single-seed
   differences in DermaMNIST are within noise for rare classes (23-29 test
   images) and MedMix has uneven domains. Use at least 3 seeds or paired
   bootstrap confidence intervals for any "improvement" claim.
5. **Establish baselines in this order**: verified Standard ViT A -> canonical
   CryptoViT D (same encrypted data/split) -> B/C ablations -> multi-key
   generalization -> MedMix/other domains. This isolates encryption scheme effects
   from custom-component effects.
6. **Provenance discipline**: write checkpoint sidecars with model family,
   architecture, key contract, input spec, data/manifest hashes, metrics and
   checkpoint SHA-256; verify with `load_checkpoint_with_provenance` before
   serving. Keep legacy sidecars clearly labeled `cryptovit_legacy`.

## 5. What not to do

- Do not treat historical DermaMNIST/MedMix README or `RESULTS.md` numbers as
  verified until artifacts are recovered or the runs are reproduced.
- Do not convert legacy fixed-key/DermaMNIST D weights to canonical conditioning
  or report them as canonical D.
- Do not use smoke checkpoints for accuracy or key-conditioning claims.
- Do not compare CIFAR plain accuracy to medical balanced accuracy as if they
  were the same metric.
- Do not claim cryptographic security, privacy guarantees, or key generalization
  from fixed-key legacy/prototype results.
- Do not train before requesting the missing medical artifact archive; recovery
  is cheaper than GPU reproduction and preserves historical comparability.
- Do not commit/push this audit or recovered artifacts as part of this
  investigation (no commit/push performed).

## 6. Decision summary

- **Reuse**: Standard ViT improvement (and secondary full) CIFAR-10 checkpoints
  for plaintext baseline/demo and evaluation reference.
- **Do not convert / keep legacy**: fixed-key CryptoViT legacy checkpoint and
  smoke checkpoints; archive review-baseline checkpoints/orphans only for history.
- **Recover then reproduce**: DermaMNIST and MedMix artifacts; if absent, train
  block2 A/B/C/D DermaMNIST first and one canonical CIFAR D baseline; defer MedMix
  and multi-key/attack work until data and budget are confirmed.
- **Replace for research**: legacy key conditioning becomes quarantined legacy
  compatibility only; new CryptoViT work uses canonical P6-B required conditioning
  with fresh provenance and multi-seed evaluation.

## 7. Unresolved questions requiring owner/teammate input

- Where are the original ananjan DermaMNIST/MedMix artifacts, and can a complete
  checksummed archive be produced?
- What compute budget and deadline are available for reproduction? Historical
  DermaMNIST block2 four-run cost was ~3.5 GPU-hours; MedMix ~2.7 GPU-hours.
- Which results are required for the thesis/paper: DermaMNIST only, MedMix too,
  or CIFAR canonical D first?
- Is a legacy evaluation mode acceptable for reproducing historical numbers, or
  must all new reported numbers use canonical P6-B conditioning?
- Who owns the final decision on adding a pipeline family/key-contract guard for
  variant D before any legacy checkpoint is ever served?
