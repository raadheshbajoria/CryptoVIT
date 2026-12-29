# P5 — CONFIGURATION INVENTORY AND VALIDATION

Date: 2026-12-13. Worktree `CryptoVIT-unified`, HEAD `eea10c4`.
Every load result below was produced by `load_config` in this worktree, except the
four original-tree files, which were read only.

---

## 1. Unified configuration files

| File | Dataset | Scheme | Model | Geometry | Consumed by | Status |
|---|---|---|---|---|---|---|
| `base.yaml` | cifar10, 10 classes | `v1` | `vit_small` 192/6/3 | dataset 224, model 224/16 | default of every `load_config` call; API, trainer, tests | valid; `image_size` default is documented in P5-D1 |
| `block2.yaml` | inherited | `block2` | inherited | inherited 224/16 | `test_medmix_dataset`, block-scheme tests, medmix runs | valid; partial file by design |
| `cifar100.yaml` | cifar100, 100 classes | `v1` | inherited `vit_small` | inherited 224/16 | `test_config`, `test_medmnist_dataset`, CIFAR-100 runs | valid; no 224 px checkpoint exists |
| `dermamnist.yaml` | dermamnist, 7 classes | `v1` | inherited `vit_small` | native 28, input 224/16 | medical training, API medical tests | valid; `model.image_size: 224` added in P5 |
| `medmix.yaml` | medmix, 56 classes | `v1` or `block2` | inherited `vit_small` | native 28, input 224/16 | MedMix runs and tests | valid; `model.image_size: 224` added in P5 |
| `cifar10_96.yaml` | cifar10, 10 classes | `v1` | `vit_tiny` 96/4/3 | 96/16 | training entry points, `test_input_specs.py` | new in P5; matches the six trained 96 px runs |
| `cifar10_224.yaml` | cifar10, 10 classes | `v1` | `vit_small` 192/6/3 | 224/16 | no run yet | new in P5; proposed geometry, no checkpoint |

There is no `cv3_96.yaml` and no `cifar100_224.yaml`. See P5-D2 in the implementation
report.

### Field checks applied to each file

For every file, `load_config(extra_files=[name])` must succeed, and the effective
config must satisfy:

1. `dataset.image_size == model.image_size`;
2. `model.image_size % model.patch_size == 0`;
3. a registered input spec exists for `(model.image_size, model.patch_size, 3)`;
4. `dataset.num_classes == model.num_classes`;
5. `dataset.name` is one of the names `utils/config.py` validates;
6. `encryption.scheme` resolves through `get_scheme` and is available.

Result: 6 of 6 files pass, including the two merges (`cifar100`, `block2`). The
existing validation in `utils/config.py` (dataset name, class count, patch size in
8/16/32, image size divisible by patch size) is unchanged.

### Scheme identifiers

| Identifier | Resolves | Available | Used by |
|---|---|---|---|
| `v1` | yes | yes | base, cifar10_96, cifar10_224, cifar100, dermamnist, medmix |
| `v2` | yes | yes | P2 tests, evaluation scripts |
| `block2` | yes | yes | `block2.yaml`, block tests |
| `cv_chaos_v3` | yes | yes | P3 facade, S2 pilot, ciphertext scripts |

No config names a scheme that the registry cannot resolve.

---

## 2. Findings

| Finding | Detail | Action |
|---|---|---|
| `base.yaml` model is 224 px, but the trained CIFAR-10 runs are 96 px | Six runs at 96 px; no 96 px config existed before P5 | Added `cifar10_96.yaml`; documented base (P5-D1). Base is unchanged |
| `base.yaml` also sets `dataset.image_size: 224` | The value is a default, not a recorded experiment | Documentation only. A later stage may delete it |
| No config named the 96 px `vit_tiny`, 525,994-parameter model | Recoverable only from `run_metadata.json` | `cifar10_96.yaml` states it |
| Medical configs relied on the inherited 224 px model size | The 224 px value was implicit | Explicit `model.image_size: 224` added |
| `block2.yaml` and `cifar100.yaml` are partial overrides | They mix with base by design; they are not standalone | Verified by loading each one on base; nothing changed |
| No configuration for the S2 pilot exists in the unified tree | `phase3_kca.yaml` exists only in the original tree; P3 planned `cv3_96_pilot.yaml` but it is not present | Not ported in P5 (the P5 list does not include it). Recorded as unresolved in the provenance report |
| The demo `base.yaml` has `baseline.checkpoint` and `cryptovit.checkpoint` keys | The API reads those names; the unified base has no such keys | Not merged. That is P7 API work |
| `experiment_phase1.yaml` is demo-only | Phase 1 sanity check, not part of the unified pipeline | Not ported |

No configuration was changed to make it load. No parameter value changed except the
two explicit `model.image_size: 224` lines, whose effective value equals the inherited
one.

---

## 3. Original-tree configuration files (read only)

| File | Purpose | Geometry | Status |
|---|---|---|---|
| `CryptoVIT/configs/base.yaml` | Demo default; also names the baseline and CryptoViT checkpoints for the API | 224/16 default | historical; not merged |
| `CryptoVIT/configs/cifar100.yaml` | CIFAR-100 overrides | 224/16 | same content as the unified file (except a comment line) |
| `CryptoVIT/configs/experiment_phase1.yaml` | Phase 1 sanity run, 1 epoch | 224/16 | historical; not merged |
| `CryptoVIT/configs/phase3_kca.yaml` | S2 pilot: `phase3_dataset` schema, 96/16, 7,200 cap, split ids, gates | 96/16 | authoritative for S2; not loadable through `load_config` (different schema) |

The original tree was not modified. Its status is identical before and after P5.

---

## 4. Consumption map

| Consumer | Config files | Geometry it needs |
|---|---|---|
| `scripts/train_review_baseline.py` (P4) | base, then overrides to 96 px | 96/16, `vit_tiny` |
| `scripts/train_cryptovit.py` (P4) | base + overrides | 96/16, `cryptovit` |
| `scripts/train_controlled_improvement.py` (P4) | base + overrides | 96/16, `vit_tiny` |
| `scripts/evaluate_ciphertext_diagnostic.py`, `check_decrypt_then_classify.py` | none (CLI arguments) | data-defined |
| API and trainer tests | base, dermamnist, medmix, block2 | 224/16 |
| `tests/unit/test_input_specs.py` | all six merged files | spec check |

The two P4 training scripts keep their own 96 px overrides. They are not changed in P5
and do not read `cifar10_96.yaml` yet. Moving them onto the named config is a training
change, so it is not part of this stage.
