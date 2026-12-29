# P5 — PROVENANCE AND UNRESOLVED DEPENDENCIES

Date: 2026-12-13. Read-only inspection of `CryptoVIT` (HEAD `b5f6392`) from
`CryptoVIT-unified` (HEAD `eea10c4`). Nothing in the original worktree was written,
moved or regenerated.

Labels: VERIFIED ARTIFACT (I saw the file and its recorded metadata), VERIFIED
CONFIGURATION (it loads and its fields match the implementation), HISTORICAL (exists,
not part of the unified pipeline), UNVERIFIED (referenced, not found here), PENDING
(owner action).

---

## 1. Trained runs and their checkpoints

Read from each `experiments/*/run_metadata.json` and `ls` of the checkpoint files.

| Run | Model | Params | Geometry | Checkpoint in original tree | Test accuracy | Spec |
|---|---|---|---|---|---|---|
| `experiments/review_baseline_20261022_211230` | `vit_tiny` 96/4/3 | 525,994 | 96 px, patch 16 | yes, 8 files | 0.3139 | `cifar10_96` |
| `experiments/standard_vit_cifar10_full_20261024` | `vit_tiny` 96/4/3 | 525,994 | 96 px, patch 16 | yes, 1 file | 0.6229 | `cifar10_96` |
| `experiments/standard_vit_cifar10_improvement_20261024` | `vit_tiny` 96/4/3 | 525,994 | 96 px, patch 16 | yes, 1 file | 0.6911 | `cifar10_96` |
| `experiments/cryptovit_smoke_20261114` | `cryptovit` 96/4/3 | 3,042,634 | 96 px, patch 16 | yes, 1 file | 0.105 | `cifar10_96` |
| `experiments/cryptovit_multikey_smoke_20261114` | `cryptovit` 96/4/3 | 3,042,634 | 96 px, patch 16 | yes, 1 file | 0.105 | `cifar10_96` |
| `experiments/cryptovit_cifar10_fixedkey_20261114` | `cryptovit` 96/4/3 | 3,042,634 | 96 px, patch 16 | yes, 1 file | 0.3279 | `cifar10_96` |

Notes:

- The metadata of the three `vit_tiny` runs and the three `cryptovit` runs records
  `config.dataset.image_size: 96` and `config.model.patch_size: 16`. That is the
  evidence for the `cifar10_96` mapping.
- The run metadata does **not** record an input-spec name. The mapping above is my
  derivation from the recorded geometry, not a recorded field. P6 adds the recorded
  field.
- The two smoke runs are pipeline checks, not results. The fixed-key run is the one
  the original `base.yaml` names for CryptoViT inference.
- I did not load any `.pt` file. Loading and parameter counting is P6 acceptance.
- No checkpoint in this clone has an `*_provenance.json` sidecar. P6 owns it.

### Checkpoint existence versus configuration references

| Reference | Checkpoint file | Status |
|---|---|---|
| Original `base.yaml` -> `standard_vit_cifar10_improvement_20261024/…epoch0054_acc0.6990.pt` | present | VERIFIED ARTIFACT |
| Original `base.yaml` -> `cryptovit_cifar10_fixedkey_20261114/…epoch0006_acc0.3062.pt` | present | VERIFIED ARTIFACT |
| `train_controlled_improvement.py` -> `standard_vit_cifar10_full_20261024/…epoch0029_acc0.6274.pt` | present | VERIFIED ARTIFACT |
| `UNIFIED_ARCHITECTURE.md` -> DermaMNIST 224 px checkpoint, 2,856,583 params | not present in either clone | UNVERIFIED, PENDING |

The last row is the important one: the architecture describes a 224 px medical model,
but no such checkpoint and no MedMNIST data exist in either worktree. Nothing in P5
depends on it. `medmnist_224` and `medmix_224` are validated as specifications and
configurations, not as reproductions of a run.

---

## 2. Dataset provenance

| Dataset | Location | Status | Evidence |
|---|---|---|---|
| CIFAR-10 raw | `CryptoVIT/data/raw/cifar-10-batches-py`, `cifar-10-python.tar.gz` | VERIFIED ARTIFACT | directory listing; loader test read 32 samples |
| CIFAR-10 v1 encrypted | `CryptoVIT/data/encrypted/cryptovit_cifar10_v1` | present, not inspected in P5 | directory listing |
| v1 smoke encrypted | `CryptoVIT/data/encrypted/smoke_v1`, `multikey_smoke_v1` | present, not inspected in P5 | directory listing |
| S2 pilot `cv_chaos_v3` | `CryptoVIT/data/encrypted/phase3_pilot_v3` | VERIFIED ARTIFACT (manifest only) | manifest SHA-256 `b01f10e115171254…` |
| MedMNIST | none | MISSING | no `data/raw/medmnist`; package absent |
| MedMix | none | MISSING | derived from MedMNIST |

The unified worktree has no `data/` directory. P5 read the CIFAR-10 raw files through
an explicit read-only path. No dataset was generated, copied or modified.

---

## 3. S2 pilot (status unchanged)

| Field | Manifest value |
|---|---|
| dataset / stage | cifar10 / S2 |
| transform | `cv_chaos_v3` |
| geometry | 96 px, patch 16, grid 6, 3 channels, uint8 |
| counts | train 4,800; validation 1,200; test 1,200 (600 images x 2 keys) |
| authorized ciphertext limit | 7,200 |
| plaintext | official CIFAR-10, PIL RGB bilinear 32 -> 96, no augmentation |
| split ids | train 0, validation 1, test 2 |
| generation | 11.615 s, not resumed |
| git head at generation | `b5f63921ca421e7fb5856db1d97857d3b933e305` (`b5f6392`) |
| created | 2026-11-22 |

S2's independent audit is still **PENDING**. The pilot was not touched. Its manifest
records geometry but **no ciphertext normalisation statistics**, so a `cv3_96` input
spec cannot be registered from evidence. That is the reason `cv3_96` is absent from the
P5 registry.

---

## 4. Unresolved dependencies and their owners

| Item | Effect on P5 | Owner |
|---|---|---|
| `medmnist` not installed (decision D3) | DermaMNIST and MedMix data-path checks cannot run; the 12 suite failures stay red | owner decision |
| No 224 px checkpoint or metadata in either clone | `cifar10_224`, `medmnist_224`, `medmix_224` are configurations only | P6 (provenance) |
| No recorded input-spec name in any run metadata | The P5 mapping is derived from geometry | P6 |
| No ciphertext normalisation statistics for the S2 pilot | `cv3_96` is not in the registry | P6 or the ciphertext-training stage |
| No S2 independent audit | The pilot's numbers remain unaudited | owner |
| S2 config (`phase3_kca.yaml`) exists only in the original tree | The unified tree cannot regenerate the pilot from a config; P3 planned `cv3_96_pilot.yaml` but it is missing | P6/provenance or a later evidence stage |
| Demo `base.yaml` API checkpoint keys are not in the unified base | The API still reads its own defaults | P7 |
| P4 rows 5, 6 and one row-7 test | Unchanged by P5 | P7, P6 |

---

## 5. What P5 does not claim

- No classification performance. The accuracy values above are copied from recorded
  metadata; P5 re-ran no evaluation.
- No encryption correctness or statistical result. P5 changed no cipher file.
- No cryptographic security claim. The specifications and configurations say nothing
  about the strength of the cipher.
- No reproduction claim for the 224 px medical model. Its artifact is not here.
