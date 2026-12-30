# Historical Results Reproducibility

Date: 2026-12-30
Scope: whether historical results from `ananjan` / review-demo / CIFAR-10 work can
be re-verified from available artifacts, and whether the reported comparisons are
scientifically comparable. No new training or evaluation was run in this audit.

Status vocabulary:

- **Verified artifact**: file/hash/provenance checked in this workspace.
- **Recorded, not re-evaluated**: artifact and recorded metrics are consistent, but
  no fresh inference/evaluation was executed in this audit.
- **Historical claim**: reported in documentation; source checkpoint/result JSON
  is absent or unverified.
- **Missing / unverified**: no recoverable source artifact found.

## 1. Summary by result family

| Result family | Source documentation | Source artifacts present | Status |
|---|---|---|---|
| CIFAR-10 Standard ViT improvement: 69.11% test acc, 69.90% val (epoch 54) | `../CryptoVIT/experiments/standard_vit_cifar10_improvement_20261024/EXPERIMENT_REPORT.md`, `test_metrics.json`, `run_metadata.json` | Checkpoint `5aa44dd6...`; metadata; `split_indices.npz`; CIFAR raw data | **Recorded, not re-evaluated**; checkpoint/provenance integrity verified |
| CIFAR-10 Standard ViT full: 62.29% test acc, 62.74% val (epoch 29) | `.../standard_vit_cifar10_full_20261024/EXPERIMENT_REPORT.md`, metadata | Checkpoint `88ca5204...`; metadata; no saved split indices in run directory | **Recorded, not re-evaluated**; exact split identity vs improvement unconfirmed |
| CIFAR-10 review baseline: 31.39% test acc, 31.10% val (epoch 5) | `.../review_baseline_20261022_211230/REVIEW_BASELINE_REPORT.md`, metadata | Checkpoint `e722babf...` (+ intermediate/periodic), metadata | **Recorded, not re-evaluated**; different 5,000/1,000 training subset |
| CIFAR-10 CryptoViT fixed key: 32.79% test acc, 30.62% val (epoch 6) | `.../cryptovit_cifar10_fixedkey_20261114/EXPERIMENT_REPORT.md`, metadata, provenance | Checkpoint `0f7e8b7f...`; encrypted dataset `data/encrypted/cryptovit_cifar10_v1`; split indices; provenance | **Recorded, not re-evaluated**; legacy key contract only; fixed-key single run |
| CIFAR-10 CryptoViT smoke runs: 10.50% test acc | smoke metadata/reports | Two smoke checkpoints; 200/200/200 encrypted subsets | **Smoke only**; not a research result |
| DermaMNIST table (7 rows A/B/C/D v1 + block2) | `docs/RESULTS.md`, `docs/TRAINING_LOG.md` | None: result JSONs and checkpoints absent; raw MedMNIST data absent | **Historical claim, unverified** |
| MedMix table (A/B/D) and `docs/ATTACKS.md` | `README.md`, `docs/ATTACKS.md` | None: result JSONs and checkpoints absent; raw MedMNIST data absent | **Historical claim, unverified** |
| DermaMNIST / MedMix security/key-binding claims | `docs/ATTACKS.md`, README | No attack result JSONs or checkpoints; committed `demo_images/medmix` PNGs only | **Historical claim, unverified** |

## 2. CIFAR-10 results in detail

### 2.1 Standard ViT improvement (`5aa44dd6...`)

- Dataset/protocol: CIFAR-10 official 50,000 train split divided into 45,000 train
  / 5,000 validation using seed 42; official 10,000-image test set evaluated once.
  Saved `split_indices.npz` (SHA-256
  `f5c786b3e1f5cbe93cfee14f46c7dc16dbe050346f4c961089d0e957d451ee87`); metadata
  records train index SHA-256 `d6eeda8f...`, validation `5d6bff19...`, official
  test `f53d8d45...`.
- Model: `vit_standard`, 96x96, patch 16, embed 96, depth 4, 3 heads, 10 classes,
  525,994 params.
- Training: 60 epochs, AdamW, LR 3e-4, weight decay 0.05, batch 64, label
  smoothing 0.1, mixed precision, seed 42; best epoch 54 (val 69.90%); test
  accuracy 69.11%.
- Artifact status: checkpoint SHA-256 matches metadata and committed provenance
  sidecar; registry strict load PASS. The raw CIFAR-10 data and saved split are
  present, so test evaluation is reproducible in principle with the current
  plaintext evaluation path; it was not re-run in this audit.
- Comparability caveat: one seed only; no confidence intervals; latency figures
  vary with runtime/device.

### 2.2 Standard ViT full (`88ca5204...`)

- 45,000/5,000 stratified split, 30 epochs, seed 42, same 525,994-param model;
  best epoch 29 val 62.74%; test accuracy 62.29%.
- Checkpoint SHA-256 matches the provenance sidecar; the improvement metadata's
  `baseline_checkpoint_sha256` independently matches `88ca5204...`.
- The run directory has no `split_indices.npz` and `run_metadata.json` does not
  record split index hashes. The improvement report says seed 42 reproduced the
  same split, but exact index equality between full and improvement cannot be
  independently confirmed from hashes in the full run. Treat the comparison as
  same protocol/seed, not cryptographically proven identical split.
- The checkpoint blob is in the local Git object store via local
  `refs/codex/turn-diffs/...` refs only, not in the HEAD tree of the published
  demo/unified branches; the file is present untracked in the original worktree.

### 2.3 Review baseline (`e722babf...`)

- **Important protocol difference**: the report states training used a strictly
  disjoint **5,000-sample training subset and 1,000-sample validation subset** of
  CIFAR-10, not the 45,000/5,000 split. Only 5 epochs were run. Best checkpoint is
  epoch 5 (val 31.10%); test accuracy on the official 10,000 test set is 31.39%.
- `run_metadata.json` records only index samples (`train_indices_sample`,
  `val_indices_sample`), not full saved split index hashes.
- Checkpoint is tracked on `feature/cryptovit-review-demo` (present at HEAD; also
  in commits `e830ee0`, `58143b8`); Git blob content matches the local file
  SHA-256 `e722babf...`. Its 8 files all pass registry strict load.
- It is not comparable as a full-data baseline because the training subset is 9x
  smaller and the epoch budget is 5 vs 30/60. Use it only as historical milestone
  evidence.

### 2.4 CryptoViT fixed-key (`0f7e8b7f...`)

- Dataset: CIFAR-10 resized to 96x96 and encrypted at 96x96 with v1 hyperchaotic
  scheme (`hyperchaotic_4d`, transient 1000, pixel permutation + DNA XOR diffusion
  + chained byte XOR); fixed key `CryptoViT-2026-fixedkey-experiment-A`,
  fingerprint `6b52c6404c3be9c1`; no augmentation on ciphertext; cached encrypted
  dataset `data/encrypted/cryptovit_cifar10_v1` is present with manifest hash
  `083d6bd5696fa0284684119455db4f9935cb59009e082b5d6466b6a0c648ae94` in
  provenance.
- Split: improvement run's saved 45,000/5,000 plus official 10,000 test;
  provenance records train/val/test split hashes.
- Model: legacy `CryptoViT` + `CryptoPatchEmbedding` + key-aware positions,
  3,042,634 params, 96x96, 10 classes; legacy key embedding (`key_to_embedding`
  repeated digest), not current canonical P6-B conditioning.
- Training: max 60 epochs, early stop at epoch 21; best epoch 6 val 30.62%;
  official test accuracy 32.79%, macro P/R/F1 0.3304/0.3279/0.3228 (one fixed-key
  run).
- Historical diagnostic in the report: mismatched key embedding changes
  predictions for only about 16% of samples and gave test accuracy 33.46% (vs
  32.79% matching key), so the run does **not** support key-conditioned
  generalization; it is largely key-agnostic at this budget. Standard ViT
  plaintext-trained on ciphertext scored 9.81% in the same report.
- Artifact status: checkpoint/metadata/provenance SHA match; registry
  `cryptovit_legacy` strict load PASS. Reproducing its evaluation requires the
  legacy key embedding and the legacy model contract; current canonical D
  embeddings differ (max abs diff 1.9137, only 1/256 dimensions equal for the
  documented key). Therefore historical 32.79% must not be mixed with canonical
  D results.

### 2.5 Smoke runs (`cbf5c641...`, `e6d5a370...`)

- 200 train / 200 validation / 200 test samples, 2 epochs, test accuracy 10.50%.
- `multikey_smoke` uses a multi-key smoke policy with 3 training keys and held-out
  test splits; `smoke` uses a fixed key. Both load as `cryptovit_legacy`.
- They verify wiring only and cannot support accuracy, key-conditioning or
  generalization claims.

## 3. DermaMNIST historical results (unverified)

`docs/RESULTS.md` claims the following are generated by
`scripts/summarize_results.py` from saved `result_*.json` files. Those result
files are absent, as are all checkpoints and MedMNIST raw data.

| Encryption | Variant | Model label in docs | Accuracy | Balanced accuracy | Macro AUC | Melanoma sensitivity | Epochs | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|
| none (plaintext) | A | Plain ViT, plaintext image | 52.2% | 53.3% | 0.788 | 64.1% | 58 | 34 |
| per-pixel (v1) | B | Plain ViT, encrypted image | 12.9% | 19.4% | 0.573 | 48.0% | 51 | 36 |
| per-pixel (v1) | C | CryptoPatchEmbedding, encrypted image | 31.8% | 23.9% | 0.581 | 45.7% | 54 | 53 |
| per-pixel (v1) | D | CryptoViT, encrypted image | 9.1% | 23.0% | 0.627 | 25.6% | 34 | 42 |
| block2 | B | Plain ViT, encrypted image | 46.5% | 53.6% | 0.809 | 65.0% | 60 | 41 |
| block2 | C | CryptoPatchEmbedding, encrypted image | 49.1% | 53.0% | 0.839 | 61.9% | 50 | 62 |
| block2 | D | CryptoViT, encrypted image | 56.1% | 54.9% | 0.815 | 71.3% | 54 | 68 |

Historical protocol evidence from `docs/TRAINING_LOG.md` and original configs:

- DermaMNIST official splits: train 7,007 / val 1,003 / official test 2,005
  images, 7 classes, 28x28 native MedMNIST images; train class counts reported as
  228, 359, 769, 80, 779, 4,693, 99 (melanocytic nevi dominate at ~67%).
- Preprocessing/model: original base config uses 224px model input with `vit_small`
  (192 embed, depth 6, 3 heads); MedMNIST is loaded at size 28 and encrypted
  online at native 28px, then encrypted transform resizes to model input size and
  normalizes with encrypted training statistics. DermaMNIST config disables
  random crop and flip. Config uses balanced class weights and selects/early-stops
  on validation balanced accuracy; one seed (42); 60-epoch budget, patience 20.
- Per-pixel run: scheme v1, `experiments/dermamnist`, variants A,B,C,D. Block run:
  scheme block2, `experiments/dermamnist_block2`, variants B,D,C with A copied
  from the per-pixel run.
- Encryption/key: fixed research key `CryptoViT_Research_Key_2025`; variant D
  passed key embedding from legacy `KeyAwarePositionalEncoding.key_to_embedding`
  (repeated SHA-256 digest); canonical P6-B conditioning was not used.
- `UNIFIED_BRANCH_AUDIT.md:456,463-465` explicitly states these values are
  reported by ananjan but unverified in this clone.

Reproducibility status: **cannot be independently reproduced locally now**.
Result JSONs, checkpoints, metadata, logs and raw MedMNIST data are missing. The
scripts/configs to reproduce exist; reproduction would require data download and
7 training/evaluation runs (plus any missing block A copy). Externally recovered
result JSONs alone would verify the table values but not model loadability; both
results and checkpoints are needed to reuse the models.

## 4. MedMix historical results (unverified)

README/`docs/ATTACKS.md` claims:

| Claim | Reported values | Source artifact status |
|---|---|---|
| MedMix overall (A/B/D, 9 domains, 56 classes, capped 63,341 train subset, official test sets 79,844 images, block2, 30 epochs, seed 42) | A accuracy 61.1%, balanced 70.4%, AUC 0.976, F1 0.672, 34 min; B 57.8%, 66.1%, 0.969, 0.623, 34 min; D 59.3%, 67.9%, 0.968, 0.652, 95 min | No `result_*.json`, checkpoints or metadata found |
| Per-domain balanced accuracy | blood 93.8/92.7/91.9 (A/B/D); chest X-ray 87.7/82.6/84.2; abdominal CT 84.9/76.8/83.4; breast 81.4/78.6/74.8; colon 78.6/78.5/77.5; retina OCT 71.3/59.7/64.3; skin 57.4/56.2/57.9; kidney 41.6/34.4/36.9; fundus 38.6/35.8/35.4 | Same; absent |
| Known-plaintext attack (`docs/ATTACKS.md`) | block2: 1 pair -> 100% exact pixels/recovered; v1/v2: 3.4% pixels, 0% fully recovered | Generated from medmix held-out test images per doc; script/artifacts absent |
| Key binding (`docs/ATTACKS.md`) | B right key 57.8% vs wrong key 8.0%; D right key 58.7% vs wrong key 17.3% | Same; checkpoints absent |

- Config evidence: `configs/medmix.yaml` at `origin/ananjan` and unified specifies
  9 single-label MedMNIST domains, 56 classes, `train_cap: 10000`, `val_cap: 1000`,
  full test sets, 224px model input, balanced class weights, balanced-accuracy
  selection, 30 epochs, patience 8, warmup 2.
- `docs/ATTACKS.md` header says "Generated by `scripts/attack_analysis.py`"; no
  result JSON/generator output or checkpoints exist to regenerate it.
- Reproducibility status: **cannot be independently reproduced locally now**.
  No MedMix checkpoints/result files/metadata or raw MedMNIST data were found.
  The README numbers cannot be tied to a verified checkpoint or test run.
- Even if recovered, comparability to DermaMNIST is limited: MedMix is a 56-class,
  nine-domain mixed task with per-domain capped training subsets and full test
  sets from different modalities; DermaMNIST is a single 7-class skin dataset.
  Both use balanced accuracy/class weighting, but their test composition and
  chance levels differ.

## 5. Comparability assessment

| Aspect | CIFAR-10 Standard ViT | CIFAR-10 CryptoViT fixed key | DermaMNIST | MedMix |
|---|---|---|---|---|
| Task / classes | 10-class object classification, 96x96 | 10-class ciphertext classification, 96x96 | 7-class skin lesion, 28px native -> 224px model | 56-class, 9 domains, 28px -> 224px |
| Splits | review: 5k/1k subset; full/improvement: 45k/5k; test 10k | 45k/5k + 10k, saved split indices | Official 7,007/1,003/2,005 | Capped 10k/domain train, 1k/domain val, full official test (reported 79,844 test) |
| Primary metric | Accuracy (standard CIFAR reports) | Accuracy; macro P/R/F1 reported | Balanced accuracy selected; accuracy, macro AUC, per-class sensitivity also reported | Balanced accuracy / macro AUC / macro F1 / per-domain balanced accuracy |
| Class weighting | None reported for Standard ViT | No class weighting reported | Balanced class weights | Balanced class weights |
| Encryption | Plaintext | v1 per-pixel hyperchaotic, fixed key | v1 per-pixel and block2, fixed key | block2; attack doc also tests v1/v2 known-plaintext | 
| Key conditioning | None | Legacy repeated-digest key embedding, fixed key | Legacy repeated-digest key embedding for D, fixed key | Historical D key binding claimed; artifacts missing; canonical conditioning not used |
| Seed/replicates | Single seed 42 | Single fixed-key run | One seed 42 per row | One seed 42 per row |
| Evidence status | Checkpoints/provenance verified; metrics recorded | Checkpoint/provenance verified; legacy contract only | Missing/unverified | Missing/unverified |

Key comparability conclusions:

1. **Do not compare balanced accuracy directly across DermaMNIST/MedMix and CIFAR
   accuracy.** DermaMNIST/MedMix use balanced class weights and select balanced
   accuracy; CIFAR reports plain accuracy. Chance levels also differ (10% CIFAR,
   14.3% DermaMNIST, 1.8% MedMix per `docs/ATTACKS.md`).
2. **Only improvement and fixed-key CIFAR runs have a saved shared split file**
   (`split_indices.npz`), and fixed-key uses encrypted 96x96 data. Review baseline
   used a much smaller subset; full run's exact index equality with improvement is
   unproven by hashes.
3. **Historical medical D results are legacy key-conditioning results.** They are
   not canonical P6-B variant D and cannot be presented as key-conditioned results
   under the unified research contract without new training/evaluation.
4. **Fixed-key results do not establish key generalization.** The fixed-key report
   itself states the model is largely key-agnostic; the multikey CIFAR experiment
   has only smoke artifacts, and MedMix key-binding claims lack artifacts.
5. **Block2 results are not evidence of cryptographic security.** `docs/ATTACKS.md`
   reports 100% exact-pixel recovery from one known plaintext pair for block2;
   both historical schemes have weak diffusion per the historical security report.
6. **Single-seed, small test-tail caveats**: DermaMNIST rare classes have only
   23-29 test images per the docs; differences of a few points are within noise.
   MedMix has 9 domains with uneven sample counts. No confidence intervals or
   multi-seed estimates exist in the found artifacts.

## 6. What can be reproduced locally, and what cannot

### Can be reproduced from present artifacts (not re-run here)

- **CIFAR-10 Standard ViT evaluation**: model, raw CIFAR-10 data, and for the
  improvement run saved split indices exist; strict load/provenance verified.
  Reproducing the test metric requires only the appropriate plaintext evaluation
  pipeline and deterministic preprocessing (96x96 resize + CIFAR normalization).
- **CIFAR-10 fixed-key legacy CryptoViT evaluation**: legacy checkpoint, encrypted
  data and split indices exist; strict load as `cryptovit_legacy` verified.
  Reproducing it requires the legacy key embedding and legacy model contract;
  canonical P6-B evaluation is not equivalent.
- **Smoke-run tests**: possible with the 200-sample encrypted smoke datasets, but
  scientifically unusable.

### Cannot be reproduced / verified locally now

- **DermaMNIST results (all 7 rows)**: no result JSONs, checkpoints, metadata,
  raw MedMNIST data, or encrypted manifests found.
- **MedMix results (A/B/D and per-domain table)**: no result JSONs, checkpoints,
  metadata, raw MedMNIST data, or encrypted manifests found.
- **`docs/ATTACKS.md` medmix known-plaintext/key-binding table**: source
  checkpoints/test images/result files absent.
- **Exact full-vs-improvement CIFAR split identity**: full run saved no split
  indices/hashes.

Reproduction commands for artifacts that do exist (run from the unified worktree;
these were not executed for this audit):

```bash
# Hash and provenance/strict-load verification for one checkpoint (read-only)
cd "../CryptoVIT-unified"
PYTHONPATH=src .venv/Scripts/python.exe - <<'PY'
import json
from pathlib import Path
from cryptovit.models.registry import load_checkpoint_with_provenance
ckpt = Path("../CryptoVIT/experiments/cryptovit_cifar10_fixedkey_20261114/checkpoints/checkpoint_epoch0006_acc0.3062.pt")
prov = Path("provenance/cryptovit_cifar10_fixedkey_20261114/checkpoints/checkpoint_epoch0006_acc0.3062.pt.provenance.json")
model, info = load_checkpoint_with_provenance(ckpt, json.loads(prov.read_text()))
print(info["model"], info["sha256"])
PY

# Hash the saved split and raw data availability checks
cd "../CryptoVIT"
sha256sum experiments/standard_vit_cifar10_improvement_20261024/split_indices.npz
find data/raw -maxdepth 2 -type d
```

## 7. Unresolved reproducibility questions

- Can the teammate provide the DermaMNIST/MedMix result JSONs and checkpoints? This
  is the shortest path to verifying or reusing those results.
- If result JSONs are recovered without checkpoints, can the numerical claims be
  accepted as reported-only metadata, or does the project require checkpoint-based
  re-evaluation? Current policy should require checkpoint + provenance for reuse.
- Were MedMix/DermaMNIST results computed with the current unified pipeline or the
  `origin/ananjan` legacy branch? Difference matters for key conditioning,
  preprocessing and reproducibility.
- What exact MedMNIST dataset versions/caches and manifests were used, and are
  class-order/class-name mappings identical to the current unified configs?
- Is `docs/ATTACKS.md` based on the same MedMix checkpoints as the README table?
  No result/checkpoint link is present.
- Should new canonical CryptoViT experiments repeat fixed-key CIFAR evaluation with
  the canonical embedding before attempting multi-key generalization? Recommended
  yes; see `RESEARCH_TRAINING_RECOMMENDATION.md`.
