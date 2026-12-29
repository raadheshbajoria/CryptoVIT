# P5 — SPECIFICATIONS AND CONFIGURATION INTEGRATION: IMPLEMENTATION REPORT

Status: **P5 complete for the plan's P5 scope.** The input-specification registry,
the dataset package exports, two explicit CIFAR-10 configurations and the medical
geometry statements are in place.
Worktree: `CryptoVIT-unified`, branch `feature/cryptovit-unified`, HEAD `eea10c4`.
Date: 2026-12-13. No commit, no merge, no branch switch, no push.
P4 was accepted for progression, with its P6/P7 test dependencies deferred.

Evidence labels: VERIFIED (I ran it), IMPLEMENTED (I wrote it), DEFERRED (owner named),
PENDING (not measured).

---

## 1. State at the start (VERIFIED)

| Item | Value |
|---|---|
| Unified HEAD | `eea10c49d92e600fd63f37377cb1068f6dd9da11` |
| Unified branch | `feature/cryptovit-unified` |
| Tracked files modified | 0 |
| Staged files | 0 |
| Untracked entries | 36 |
| P4 deliverables | present: 3 reports, `batch_compat.py`, `crypto/streams.py`, `precomputed_encrypted.py`, 3 training scripts |
| Original HEAD | `b5f6392`, 23 modified, 35 untracked |
| Original diff SHA-256 | `58388788930e372c…` (unchanged) |
| Snapshot | 35/35 hashes match, 37 files, 546,971 bytes |

I measured each value; no earlier count was reused.

---

## 2. Scope taken from the plan

`UNIFIED_INTEGRATION_PLAN.md`, section 2, "P5 - Dataset layer: input specs and
adapters":

- add `datasets/specs.py`;
- adapt `datasets/__init__.py` to the union of the two export lists;
- add `configs/cifar10_96.yaml` and `configs/cifar10_224.yaml`;
- add `model.image_size: 224` to the existing medical configs;
- keep loader behaviour; `build_encrypted_transform` keeps its signature.

Acceptance: a new `test_input_specs.py`; `test_dataset` and `test_medmnist_dataset`
unchanged; 32-sample CIFAR-10 at 96 px and DermaMNIST at 224 px checks.

I did not add anything else from the architecture layout. The architecture lists
`cifar100_224.yaml` and `cv3_96.yaml` as new files, but the P5 section (which the
mission makes authoritative) does not. See section 5.

---

## 3. Files changed

| File | Why | What | Consumer | Validation |
|---|---|---|---|---|
| `src/cryptovit/datasets/specs.py` (new, 288 lines, `4e9221cf…`) | The plan has no single object that names geometry and normalisation | `InputSpec` with derived `tokens`, `transform_args()`, `assert_matches()`, `as_dict()`; registry with `get_input_spec`, `register_input_spec`, `input_spec_names`, `specs_for_geometry`, `spec_for_geometry`, `spec_from_config`; 4 registered specs | tests, training and evaluation entry points, P6 provenance | 50 new tests; model geometry and parameter count checks |
| `src/cryptovit/datasets/__init__.py` (+58 lines, `b3dd8fa8…`) | The plan asks for the union of the ananjan and demo export lists | Adds `PrecomputedEncryptedCIFAR`, `key_embedding_ring`, `load_manifest`, `sha256_indices`; also `get_split_indices`, `build_encrypted_loaders`, `build_encrypted_transform`; adds the P5 spec API | `cryptovit.datasets` importers, P4 scripts | full suite; import smoke |
| `configs/cifar10_96.yaml` (new, 28 lines, `cb9ed897…`) | Base declares 224 px; the trained CIFAR-10 runs are 96 px | Explicit dataset and model geometry, `vit_tiny`, patch 16 | training entry points, `test_input_specs.py` | loads; model builds; 525,994 params; 37 tokens |
| `configs/cifar10_224.yaml` (new, 25 lines, `a39e676a…`) | The base geometry must be nameable without editing base | Explicit 224 px geometry, `vit_small`, patch 16, marked proposed | future runs only | loads; model builds; 197 tokens |
| `configs/dermamnist.yaml` (+2 lines, `cf31a2a8…`) | The plan asks the medical configs to state their model input | `model.image_size: 224` with a comment | medical training and API runs | loads; 224/16; spec exists |
| `configs/medmix.yaml` (+2 lines, `184e71a9…`) | Same | `model.image_size: 224` | MedMix runs | loads; 224/16; spec exists |
| `tests/unit/test_input_specs.py` (new, 305 lines, `1bfa0111…`) | The plan's acceptance test | 50 tests: token derivation, registry, mismatch rejection, trained-run mapping, config consistency, transform arguments, model geometry | CI | 50 of 50 pass |

No loader function, transform and model file changed.

---

## 4. Design of `InputSpec`

Taken from `UNIFIED_ARCHITECTURE.md` section 3.3, with two choices recorded:

1. **`tokens` is a property, not a field.** `(model_size // patch_size) ** 2 + 1`.
   It cannot be stored by hand, so it cannot drift from the model.
2. **Registration is explicit.** A spec is valid only if it is in the registry.
   `spec_for_geometry` refuses an unknown geometry and refuses to choose between
   several matches (`AmbiguousInputSpecError`), so 224 px is never guessed.

Registered specs:

| Name | Native | Model | Patch | Tokens | Normalisation | Encrypted stats |
|---|---|---|---|---|---|---|
| `cifar10_96` | 32 | 96 | 16 | 37 | CIFAR-10 train mean/std | no |
| `cifar10_224` | 32 | 224 | 16 | 197 | CIFAR-10 train mean/std | no |
| `medmnist_224` | 28 | 224 | 16 | 197 | DermaMNIST yaml mean/std | no |
| `medmix_224` | 28 | 224 | 16 | 197 | MedMix plaintext mean/std | no |

`build_encrypted_transform` keeps its signature. `spec.transform_args()` returns
`image_size`, `mean` and `std`, which the caller passes in.

`cv3_96` is **not registered**. The S2 pilot manifest records geometry (96/16/6/3) but
no ciphertext normalisation statistics, and no `cv_chaos_v3` model exists in this
clone. Registering it would require inventing the normalisation values. It stays open
for the stage that owns the ciphertext training run.

---

## 5. Deviations and decisions

| ID | Topic | Decision | Reason |
|---|---|---|---|
| P5-D1 | `configs/base.yaml` | Not changed. The misleading `image_size: 224` is documented instead | The disposition table allows "remove the misleading default, or document it"; the P5 section lists no base change. Documenting keeps the change set inside the P5 list |
| P5-D2 | `cifar100_224.yaml`, `cv3_96.yaml` | Not added | The P5 section does not list them; `cv3_96` has no recorded normalisation and no model |
| P5-D3 | "full epoch ... with 32 samples" | I ran 32 samples through the loader and one forward pass, not a training epoch | The mission forbids training. This checks the same geometry and loader path without an optimizer step or a checkpoint |
| P5-D4 | DermaMNIST 224 sample run | Not possible | `medmnist` is not installed (decision D3). The config, spec and geometry are validated; the data path is not |
| P5-D5 | Medical `model.image_size` | Added as an explicit value that equals the inherited base value | The plan asks the configs to state the truth; the effective value does not change |

None of these conflicts with an earlier approved decision. P5-D1 and P5-D2 are the two
places where the disposition table and the P5 section disagree; I followed the P5
section and record the difference here.

---

## 6. Validation

Commands and results are in `P5_VALIDATION_RESULTS.md`. Summary:

- Full suite: **577 tests, 12 failures, 0 errors, 0 skipped**. Same 12 `medmnist`
  failures as P4; no new failure.
- New P5 module: **50 tests, 0 fail**.
- CIFAR-10 at 96 px, 32 samples: splits 45,000 / 5,000 / 10,000, batch shape
  `(8, 3, 96, 96)`, logits `(8, 10)`, finite, 37 tokens.
- DermaMNIST: blocked with `The 'medmnist' package is required: pip install medmnist`.
- Original worktree and snapshot unchanged.

---

## 7. Acceptance

| Criterion | Result |
|---|---|
| `test_input_specs.py` token count equals `(size//patch)**2 + 1` | MET: 32/96/224 cases and all four registered specs |
| Every trained checkpoint's recorded spec is a valid registry entry | MET for the six recorded 96 px runs. No 224 px checkpoint exists in this clone |
| A mismatched spec raises | MET: `GeometryMismatchError`, plus construction-time rejection of invalid specs |
| `test_dataset` and `test_medmnist_dataset` unchanged | MET: no test edited; only the 2 known `medmnist` failures |
| CIFAR-10 96 px with 32 samples | MET as a loader and forward check, not a training epoch (P5-D3) |
| DermaMNIST 224 px with 32 samples | NOT MET: `medmnist` missing (P5-D4) |

P5 is accepted for progression except the DermaMNIST data check, which is blocked by
the existing environment decision D3, not by P5 code.

---

## 8. Boundaries kept

- No cipher file, constant, key schedule or ciphertext format changed.
- No loader behaviour changed; no transform signature changed.
- No training run, no checkpoint, no dataset generation, no download.
- No S2 file read or written except the read-only manifest hash; S2 is still
  unaudited.
- No dependency installed.
- No P6, P7, P8, P9 or dashboard work.
- No KEEP or HOLD file modified: `datasets/cifar_dataset.py`, `medmnist_dataset.py`,
  `medmix_dataset.py`, `encrypted_dataset.py` are untouched.
- No commit, push, merge, rebase, reset, clean, branch switch or `git add .`.

## 9. Deliverables of this stage

`P5_IMPLEMENTATION_REPORT.md` (this file), `P5_CONFIGURATION_INVENTORY.md`,
`P5_PROVENANCE_REPORT.md`, `P5_VALIDATION_RESULTS.md`, the P5 record in
`UNIFIED_INTEGRATION_PLAN.md`, and the P5 note in `UNIFIED_ARCHITECTURE.md`.
`UNIFIED_RESEARCH_ROADMAP.md` is a claims and experiment roadmap; it has no P5 item,
so I left it unchanged.
