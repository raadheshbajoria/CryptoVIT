# Historical Artifact Inventory

Date: 2026-12-30
Scope: historical `ananjan` / review-demo / CIFAR-10 model artifacts and experiment
claims relevant to `feature/cryptovit-unified` at `8686fd016055b76b8ea42e1b973da330fec88d20`.

No training, fine-tuning, dataset regeneration, checkpoint overwrite or encryption
change was performed during this audit. The original worktree was kept read-only
(pre-existing `git status --short` count remained 73); no commit or push was made.

## 1. Sources checked

| Source | Location / reference | Result |
|---|---|---|
| Unified worktree | `../CryptoVIT-unified` (`feature/cryptovit-unified`) | HEAD `8686fd016055b76b8ea42e1b973da330fec88d20`; no model checkpoints tracked; provenance sidecars only |
| Original worktree | `../CryptoVIT` (`feature/cryptovit-review-demo`) | HEAD `b5f63921ca421e7fb5856db1d97857d3b933e305`; 13 `.pt` files under ignored `experiments/`; one historical checkpoint is Git-tracked on this branch |
| Remote branches | `git show-ref` | `origin/ananjan` `eea10c49d92e600fd63f37377cb1068f6dd9da11`; `origin/feature/cryptovit-review-demo` `b5f6392`; `origin/feature/cryptovit-unified` `8686fd0`; `origin/master` `8000df8` |
| Tags | `git show-ref` | `pre-cleanup` (`db2d6c3`), `pre-docstring-removal` (`bb650ad`); no artifact tag |
| Git LFS | `.git/lfs`, `git lfs ls-files` | No Git LFS objects tracked or present |
| GitHub releases / artifact uploads | GitHub API check | No releases/asset artifacts found; branch history ignores `experiments/` and `data/` |
| Git object database (including unreachable objects) | `git cat-file --batch-all-objects --batch-check` in `../CryptoVIT` | 631 loose objects, 163.34 MiB; 16 blobs >500 KB are accounted for below; no DermaMNIST/MedMix checkpoint-sized blobs |
| Sibling worktrees / folders | `../CryptoVIT`, `../CryptoVIT-p6b-recovery`, `../CryptoVIT-phase3-preservation`, `../CryptoVIT-unified` | All `.pt` files are the 13 CIFAR-10 files in `../CryptoVIT/experiments`; no DermaMNIST/MedMix checkpoints or `result_*.json` found |
| Documented historical audit | `../CryptoVIT-unified/UNIFIED_BRANCH_AUDIT.md:456,463-465,472` | Records that ananjan DermaMNIST/MedMix artifacts are absent from this clone and cannot be re-verified here |

## 2. Recovered local CIFAR-10 checkpoint files (13 files)

All paths below are relative to `../CryptoVIT/`. All 13 files are readable and load
strictly through the current unified registry using their committed provenance
sidecars under `../CryptoVIT-unified/provenance/<experiment>/checkpoints/<file>.provenance.json`.
All sidecar `checkpoint.sha256` values match the actual files.

| Relative path under `../CryptoVIT/experiments/` | Bytes | SHA-256 | Family / params | Epoch (file / selected) | Recorded test accuracy | Source status |
|---|---:|---|---|---|---:|---|
| `review_baseline_20261022_211230/checkpoints/checkpoint_epoch0003_acc0.2880.pt` | 6,384,302 | `d7c1d81666016fb04a123c817aacc18cd4ee0a9824b83ca9c9219466e7e73cef` | `vit_standard` / 525,994 | 3 / intermediate | 31.39% (run best epoch 5) | Untracked local file; sidecar in unified provenance |
| `review_baseline_20261022_211230/checkpoints/checkpoint_epoch0004_acc0.3060.pt` | 6,384,302 | `5ff28c9a914475dd652f59f079c8a69f2243ebcedfd1dc8b15d0882723125081` | `vit_standard` / 525,994 | 4 / intermediate | 31.39% (run best epoch 5) | Untracked local file; sidecar in unified provenance |
| `review_baseline_20261022_211230/checkpoints/checkpoint_epoch0005_acc0.3110.pt` | 6,384,302 | `e722babfa4e901d34d93b37f4a431128894a0aa998e6271a80930d71f1380676` | `vit_standard` / 525,994 | 5 / best | **31.39%** | Git-tracked on `feature/cryptovit-review-demo` (present at HEAD; commits `e830ee0`, `58143b8`; blob `caf6836c2e805ba10d5d5f668b996ff1a89799a2`) |
| `review_baseline_20261022_211230/checkpoints/checkpoint_periodic_epoch0001.pt` | 6,384,010 | `6c6db642fa0a5ed7e0a7fce736c8822fb426a32a27fd7660390fc82dd27b5703` | `vit_standard` / 525,994 | 1 / periodic | n/a | Untracked local file; sidecar in unified provenance |
| `review_baseline_20261022_211230/checkpoints/checkpoint_periodic_epoch0002.pt` | 6,384,010 | `e3a97c60a77c6e6e00c82d27ca1f38d18eab6b367215f1eb2926cdf723c5c45b` | `vit_standard` / 525,994 | 2 / periodic | n/a | Untracked local file; sidecar in unified provenance |
| `review_baseline_20261022_211230/checkpoints/checkpoint_periodic_epoch0003.pt` | 6,384,010 | `ca9165cfc839924fc82a3f89e802a57cc21723b3b0e4aa697dfcec4f8fdd4517` | `vit_standard` / 525,994 | 3 / periodic | n/a | Untracked local file; sidecar in unified provenance |
| `review_baseline_20261022_211230/checkpoints/checkpoint_periodic_epoch0004.pt` | 6,384,010 | `1c4f228d959df81e6cb7d3c8efd4c8843daf83161964a7482cf8a5bb0d190893` | `vit_standard` / 525,994 | 4 / periodic | n/a | Untracked local file; sidecar in unified provenance |
| `review_baseline_20261022_211230/checkpoints/checkpoint_periodic_epoch0005.pt` | 6,384,010 | `f9e55b7c70c36b30395e126af003aa172c38971284c0e9c0d91bf5f888ef824d` | `vit_standard` / 525,994 | 5 / periodic | n/a | Untracked local file; sidecar in unified provenance |
| `standard_vit_cifar10_full_20261024/checkpoints/checkpoint_epoch0029_acc0.6274.pt` | 6,384,302 | `88ca52040be123882daa6a58e5b4cb5985568e3098e3ab1fe5f21a35d6f2862a` | `vit_standard` / 525,994 | 29 / best | 62.29% | Untracked local file; blob `5dc3475f275c35a138baac3bbb0c864b659d0938` is present in local Git object DB via `refs/codex/turn-diffs/checkpoints/...` (not on HEAD of demo/unified branches); sidecar SHA matches, and improvement metadata `baseline_checkpoint_sha256` matches this SHA-256 |
| `standard_vit_cifar10_improvement_20261024/checkpoints/checkpoint_epoch0054_acc0.6990.pt` | 6,384,302 | `5aa44dd64eda36a9f8762a7629829d80466de1f4a7dab8c181aacce170f0493e` | `vit_standard` / 525,994 | 54 / best | 69.11% | Untracked local file; sidecar/manifest SHA match |
| `cryptovit_cifar10_fixedkey_20261114/checkpoints/checkpoint_epoch0006_acc0.3062.pt` | 36,600,244 | `0f7e8b7ff8e5ab0759d170dd18a627c42f0676dae23cefc9c4d0dd8e89bfc7bd` | `cryptovit_legacy` / 3,042,634 | 6 / best (21 epochs ran) | 32.79% | Untracked local file; sidecar and `run_metadata.json` SHA match |
| `cryptovit_multikey_smoke_20261114/checkpoints/checkpoint_epoch0001_acc0.1200.pt` | 36,600,244 | `cbf5c64171df14af6083d3219c0aa18284d8ba3350f695dd6aac8bcbf304865d` | `cryptovit_legacy` / 3,042,634 | 1 / best (2 epochs ran) | 10.50% | Untracked local file; sidecar and metadata SHA match; smoke run |
| `cryptovit_smoke_20261114/checkpoints/checkpoint_epoch0001_acc0.1200.pt` | 36,600,244 | `e6d5a370d1031a72b7f5a0bc07705f12f75526caf071a89b284e87d1f82377ec` | `cryptovit_legacy` / 3,042,634 | 1 / best (2 epochs ran) | 10.50% | Untracked local file; sidecar and metadata SHA match; smoke run |

Notes:

- The original worktree contains 13 `.pt` files, not 14. No other `.pt` files
  were found in the sibling worktrees or project folder.
- The two `cryptovit_*smoke*` runs used only 200 train / 200 validation / 200 test
  samples and 2 epochs; they are smoke tests, not research baselines.
- The 8 best/intermediate checkpoints use top-level keys `epoch`,
  `model_state_dict`, `optimizer_state_dict`, `val_acc`, `train_acc`; the 5
  periodic review checkpoints use `epoch`, `model_state_dict`,
  `optimizer_state_dict`.
- Historical source reports and metadata are under
  `../CryptoVIT/experiments/<experiment>/` (`run_metadata.json`, `test_metrics.json`,
  `history.json`, `training.log`, `EXPERIMENT_REPORT.md` / `REVIEW_BASELINE_REPORT.md`).

## 3. Recoverable orphaned Git blobs (not separate local files)

`git fsck --full --unreachable --no-reflogs` in `../CryptoVIT` exposed two
unreferenced Standard ViT checkpoint blobs in addition to the 13 files above, plus
one large log blob. They are recoverable from the local Git object database, but
their paths are not in any current branch tree.

| Git blob | Bytes | Content SHA-256 | Identity | Content status |
|---|---:|---|---|---|
| `36481eb884193cfb087256875c8f92e3cbf7477a` | 6,384,302 | `4c05095ed09a870b8b627bb0ad641ff77ac2b81a3a171afbb132f7dd255b2c77` | `vit_standard`, 525,994 params, epoch 2, val_acc 0.2800, train_acc 0.2478 | Strict-loads into the `vit_standard` architecture; matches the missing review-baseline epoch 1/2 sequence |
| `eb13d8550601bc6d0346102a20f46c0272afc760` | 6,384,302 | `689527f98d6ecffbd50e43ff9a256e7f2972f191c5bd1223bd436e28e26f218d` | `vit_standard`, 525,994 params, epoch 1, val_acc 0.2320, train_acc 0.1952 | Same; structurally valid Standard ViT checkpoint |
| `d2fc340d919e5bbf76a039c911cf4273fd9a81b1` | 2,301,672 | `4bb6c497bde951ef1a4a717977ceb9b96b93152cfbe89c9923515887f78c6718` | Text training log from `cryptovit_cifar10_fixedkey_20261114` (starts `2026-11-14 16:10:35 ...`) | Not a checkpoint; no model artifact |

These are recoverable only from this local repository's Git object store (or the
same objects if copied elsewhere); they are not on the published demo or unified
branch trees. They were not extracted into the original worktree.

## 4. Missing / unverified DermaMNIST and MedMix artifacts

No DermaMNIST or MedMix `.pt` checkpoint, `run_metadata.json`, `test_metrics.json`
or `result_*.json` was found in any inspected worktree, Git ref, Git object, LFS
store, release, or downloaded data directory.

Expected historical layout (from `scripts/run_ablation.py` behavior and
`scripts/summarize_results.py` defaults; all paths relative to the original
worktree):

| Experiment | Expected artifact paths | Status |
|---|---|---|
| DermaMNIST, per-pixel v1 | `experiments/dermamnist/ablation/variant_{A,B,C,D}/checkpoints/checkpoint_epoch*_acc*.pt` and `experiments/dermamnist/ablation/result_{A,B,C,D}.json` | Absent |
| DermaMNIST, block2 | `experiments/dermamnist_block2/ablation/variant_{B,C,D}/checkpoints/checkpoint_epoch*_acc*.pt` and `experiments/dermamnist_block2/ablation/result_{B,C,D}.json` (plus copied A artifacts from the per-pixel run) | Absent |
| MedMix, block2 | `experiments/medmix/ablation/variant_{A,B,D}/checkpoints/checkpoint_epoch*_acc*.pt` and `experiments/medmix/ablation/result_{A,B,D}.json` | Absent |
| Datasets/manifests | `data/raw/medmnist/` (DermaMNIST and other MedMNIST downloads), encrypted MedMNIST/MedMix manifests under `data/encrypted/` | Absent; original `data/raw/` contains only `cifar-10-batches-py/`; original `data/encrypted/` contains only CIFAR/smoke/phase3-pilot directories |
| Result JSONs | Any `result_*.json` under `../CryptoVIT` (excluding `.venv`) | None found |
| Historical reports | `docs/RESULTS.md`, `README.md` MedMix table, `docs/ATTACKS.md` | Present as historical claims; source result JSONs/checkpoints absent |

Evidence from the historical audit itself:

- `UNIFIED_BRANCH_AUDIT.md:456`: "The ananjan experimental artifacts (DermaMNIST
  and MedMix checkpoints, `experiments/`, `data/`) are not in this repository.
  The branch ignores both directories and tracks no checkpoint. The numbers in
  `docs/RESULTS.md` cannot be re-verified from this clone."
- `UNIFIED_BRANCH_AUDIT.md:463-465`: DermaMNIST and MedMix table values are
  reported by ananjan but unverified in this clone.
- `UNIFIED_BRANCH_AUDIT.md:472`: "Any checkpoint, manifest or result file for the
  ananjan medical experiments."

## 5. Supporting artifacts that are present

| Artifact | Location | Notes |
|---|---|---|
| CIFAR-10 raw data | `../CryptoVIT/data/raw/cifar-10-batches-py/` | No MedMNIST data present |
| Fixed-key encrypted CIFAR-10 v1 data | `../CryptoVIT/data/encrypted/cryptovit_cifar10_v1/` (`manifest.json` 5,164 bytes, `generation.log` 4,264 bytes, `train/`, `val/`, `test/`) | 45,000 / 5,000 / 10,000 encrypted 96x96 samples; manifest SHA recorded in fixed-key provenance as `083d6bd5696fa0284684119455db4f9935cb59009e082b5d6466b6a0c648ae94` |
| Smoke encrypted data | `../CryptoVIT/data/encrypted/smoke_v1/`, `../CryptoVIT/data/encrypted/multikey_smoke_v1/` | 200-sample smoke datasets only |
| Saved CIFAR split indices | `../CryptoVIT/experiments/standard_vit_cifar10_improvement_20261024/split_indices.npz` (141,821 bytes; SHA-256 `f5c786b3e1f5cbe93cfee14f46c7dc16dbe050346f4c961089d0e957d451ee87`) | Used by improvement and fixed-key runs; split hashes are recorded in metadata/provenance |
| Phase 3 pilot encrypted data | `../CryptoVIT/data/encrypted/phase3_pilot_v3/` and docs under `../CryptoVIT/experiments/cryptovit_phase3_20261115/` | No trained checkpoint or result JSON |
| Multikey CIFAR protocol | `../CryptoVIT/experiments/cryptovit_cifar10_multikey_20261114/EXPERIMENT_PROTOCOL.md` | Protocol only; no checkpoints/results; only `cryptovit_multikey_smoke_20261114` smoke artifacts exist |
| Historical configs/scripts | `origin/ananjan` (`configs/dermamnist.yaml`, `configs/medmix.yaml`, `configs/base.yaml`, `scripts/run_ablation.py`, `scripts/attack_analysis.py`, `scripts/summarize_results.py`) and current unified copies | Configs and code are recoverable; data/checkpoints/results are not present |

## 6. What is needed from the teammate/external storage

If the ananjan medical run artifacts still exist on another machine, external
storage, or an untracked archive, request an archive that preserves the original
paths and includes at least:

1. `experiments/dermamnist/ablation/` (all `variant_*/checkpoints/checkpoint_epoch*_acc*.pt`, `result_{A,B,C,D}.json`, any `run_metadata.json`/logs/history files).
2. `experiments/dermamnist_block2/ablation/` (all `variant_{B,C,D}` checkpoints, `result_{B,C,D}.json`, copied `variant_A`/`result_A.json` if present, metadata/logs).
3. `experiments/medmix/ablation/` (all `variant_{A,B,D}` checkpoints, `result_{A,B,D}.json`, metadata/logs).
4. SHA-256 checksums for every recovered file, plus the original branch/commit used
   to produce them and the `run_metadata`/`exclude` context.
5. If available: `data/raw/medmnist/` caches and `data/encrypted/` MedMNIST/MedMix
   manifests (`manifest.json`, score/encryption generation logs). If data are not
   available, reproduction requires downloading official MedMNIST data during
   training (not done in this audit).
6. `experiments/medmix` attack-analysis inputs/outputs if `docs/ATTACKS.md` is to
   be regenerated rather than treated as historical documentation.

Minimum immediate check for a recovered archive: the result JSONs contain
`accuracy`, `balanced_accuracy`, `per_class_sensitivity`, `num_samples` and
`class_names`; each checkpoint must have its matching SHA-256 and provenance
metadata before it is accepted into the unified tree.

## 7. Verification commands and observed results

Commands were run against the original and unified worktrees without modifying
the original worktree:

```bash
# 13 local checkpoints, sizes and SHA-256
cd "../CryptoVIT"
find experiments -name '*.pt' -print0 | sort -z | xargs -0 sha256sum

# Provenance sidecars in unified worktree
cd "../CryptoVIT-unified"
find provenance -name '*.pt.provenance.json' | wc -l   # 13

# Check Git-tracked/recoverable checkpoint objects
cd "../CryptoVIT"
git rev-list --all --objects | grep -E '\.pt$'
# caf6836c... experiments/review_baseline_20261022_211230/checkpoints/checkpoint_epoch0005_acc0.3110.pt
# 5dc3475f... experiments/standard_vit_cifar10_full_20261024/checkpoints/checkpoint_epoch0029_acc0.6274.pt

# Large Git objects (>500 KB) including unreachable objects
git cat-file --batch-all-objects --batch-check='%(objectname) %(objecttype) %(objectsize)' |
  awk '$2=="blob" && $3>500000'
# 16 blobs: 13 local checkpoints + 2 orphan Standard ViT blobs + 1 fixed-key training log blob

# Strict registry load and hash verification for every local checkpoint
cd "../CryptoVIT-unified"
PYTHONPATH=src .venv/Scripts/python.exe <verification script calling load_checkpoint_with_provenance>
# 13/13 PASS; all missing_keys=[] and unexpected_keys=[]; all sidecar SHA-256 match actual files

# Compare tracked historical review-baseline blob content to the local file
cd "../CryptoVIT"
git show e830ee0:experiments/review_baseline_20261022_211230/checkpoints/checkpoint_epoch0005_acc0.3110.pt | sha256sum
sha256sum experiments/review_baseline_20261022_211230/checkpoints/checkpoint_epoch0005_acc0.3110.pt
# both e722babfa4e901d34d93b37f4a431128894a0aa998e6271a80930d71f1380676

# Missing medical artifacts check
find experiments -maxdepth 3 \( -name 'result_*.json' -o -name '*.pt' \) | sort
# only the 13 CIFAR-10 checkpoints listed above; no DermaMNIST/MedMix files
find data/raw -maxdepth 2 -type d
# data/raw/cifar-10-batches-py only; no medmnist directory
```

The independent verification pass re-ran the SHA-256 comparison, registry strict
loads, Git ref/object checks and missing-path checks from a separate script and
confirmed the figures in this document. No local coding/QA subagent tool was
exposed in this environment; the independent pass was performed with separate
verification scripts and cross-source checks (Git blob hash, sidecar hash,
run metadata hash, and checkpoint content inspection) rather than the discovery
script alone.

## 8. Unresolved inventory questions

- Do DermaMNIST/MedMix checkpoints, result JSONs and metadata still exist on the
  teammate's machine or external/cloud storage? This clone has no copy.
- Were those artifacts ever committed in a branch/fork not present in this
  clone's remotes, or were they only ever local ignored files?
- What are the complete dataset manifests/checksums for DermaMNIST and MedMix
  runs (including `data/raw/medmnist/` state)?
- Can the two unreferenced review-baseline Git blobs be matched conclusively to
  epoch 1/2 records? Their epoch/val_acc/train_acc fields match the review
  baseline history, but the original deleted files are not in any tree.
- Which exact per-variant checkpoints correspond to `docs/ATTACKS.md` and the
  README MedMix table? No source result files are present to identify them.
