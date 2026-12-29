# P6 — MODEL INTEGRATION: IMPLEMENTATION REPORT

Status: **P6 complete for the plan's scope, with one acceptance row PENDING.**
Worktree: `CryptoVIT-unified`, branch `feature/cryptovit-unified`, HEAD `eea10c4`.
Date: 2026-12-13. No commit, no merge, no branch switch, no push, no training.

Evidence labels: VERIFIED (I ran it), IMPLEMENTED (I wrote it), HISTORICAL (exists,
not produced here), DEFERRED (owner named), PENDING (not measured).

---

## 1. State at the start (VERIFIED)

| Item | Value |
|---|---|
| Unified branch | `feature/cryptovit-unified` |
| Unified HEAD | `eea10c49d92e600fd63f37377cb1068f6dd9da11` |
| Tracked files modified | 3 (the P5 config and export edits) |
| Staged files | 0 |
| Untracked entries | 44 |
| P5 deliverables | present: 4 reports, `specs.py`, `test_input_specs.py`, two configs |
| Original HEAD | `b5f6392`, 23 modified, 35 untracked |
| Original diff SHA-256 | `58388788930e372c…` |
| Snapshot | 35/35 hashes, 37 files, 546,971 bytes |

The expectations in the mission match this state. One wording differs: the mission
names `test_cryptovit_key_contract.py` as an existing failing file. It was never
ported into this tree; P4 recorded it as DEFERRED to P6. P4's temporary copy failed
5 of 13 tests. P6 ports the file and the trainer file now. This is not a discrepancy
in the repository state.

---

## 2. Scope taken from the plan

`UNIFIED_INTEGRATION_PLAN.md` §2, "P6 - Model compatibility and provenance":

- add `models/registry.py` and `evaluation/provenance.py`;
- add the provenance write path to the trainer;
- add sidecars for the existing checkpoints from their `run_metadata.json`, without
  touching any `.pt` file;
- acceptance: the fixed-key checkpoint loads `strict=True` with 3,042,634 params,
  96 px, 37 tokens, `v1`; the DermaMNIST checkpoint loads with 2,856,583 params at
  224 px, 197 tokens; both `CryptoViT` contracts are documented and tested.

The mission adds the key-conditioning contract and the two P6-owned test files.
Nothing else was added.

---

## 3. Files changed

| File | Change | Lines | SHA-256 (first 16) |
|---|---|---|---|
| `src/cryptovit/models/cryptovit.py` | key contract, key validation, image geometry check, `patch_embedding_cls` | 296 | `0b2edbc68032b261` |
| `src/cryptovit/models/__init__.py` | export the contract helpers | 80 | `de5ea3385e757ba7` |
| `src/cryptovit/models/registry.py` | new: families, rebuild, strict load, provenance checks | 272 | `e6698fe5b0eca3f6` |
| `src/cryptovit/evaluation/provenance.py` | new: sidecar builder/reader, comparability guard, CLI | 555 | `650d43de9ecd60b3` |
| `src/cryptovit/training/trainer.py` | three-element batches; provenance write path | 541 | `c7651effac3745c2` |
| `tests/unit/test_model_contract.py` | new: 14 focused contract tests | 244 | `33169de473e2d793` |
| `tests/unit/test_cryptovit_key_contract.py` | new port, 13 tests | 170 | `31f4f680c4456725` |
| `tests/unit/test_trainer_key_embedding.py` | new port, 7 tests | 127 | `5f096db0d7343427` |
| `tests/unit/test_checkpoint_provenance.py` | new: 15 tests | 420 | `de14b0a67d7902e3` |
| `tests/unit/test_comparability_guard.py` | new: 7 tests | 65 | `644a3a0253f9192c` |
| `tests/unit/test_trainer_provenance.py` | new: 3 tests | 125 | `935bc3ef5b7550b2` |
| `provenance/**/*.provenance.json` | new: 13 sidecars, 27,084 bytes total | - | - |

No cipher file, dataset loader, evaluation metric or `KEEP` model file changed.
`models/vit.py`, `models/patch_embedding.py`, `models/positional_encoding.py`,
`evaluation/metrics.py`, `evaluation/batch_compat.py` are untouched.

---

## 4. Model architecture as integrated

Both families already existed. P6 makes them explicit and testable.

| Family | Module | Parameters at 96 px | Parameters at 224 px | Key conditioning |
|---|---|---|---|---|
| `vit_standard` | `models/vit.py::VisionTransformer` | 525,994 (`vit_tiny`) | 2,856,583 (`vit_small`, 7 classes) | none |
| `cryptovit_legacy` | `models/cryptovit.py::CryptoViT` | 3,042,634 | 15,680,263 (built, no artifact) | positional offset |

`kca_film` is still not implemented. It stays proposed future work, as the
architecture document says.

### Forward pass of `CryptoViT` (VERIFIED by tests)

```
x: (B, 3, 96, 96)
  -> validate geometry (96x96, 4-D) and the key
  -> CryptoPatchEmbedding: two 3x3 conv + BN + GELU, then 16x16 conv, stride 16
  -> (B, 36, 96)
  -> prepend cls token                       -> (B, 37, 96)
  -> KeyAwarePositionalEncoding
        key_embedding (1 or B, 256)
        -> Linear(256, 256) + GELU + Linear(256, 37*96)
        -> view (B, 37, 96), scale 0.1
        -> x + pos_embed + 0.1 * offset      -> (B, 37, 96)
  -> 4 TransformerBlocks (embed 96, heads 3, MLP ratio 4)
  -> LayerNorm, cls pooling                  -> (B, 96)
  -> Linear(96, 10)                          -> (B, 10)
```

The key enters at one place only: the additive positional offset. It is not
detached, not overwritten and not concatenated. `get_features` uses the same path.

### Token and parameter facts

| Model | Image / patch | Tokens | Classes | Params |
|---|---|---|---|---|
| `vit_tiny` CIFAR-10 | 96 / 16 | 37 | 10 | 525,994 |
| `cryptovit` fixed key | 96 / 16 | 37 | 10 | 3,042,634 |
| `vit_small` DermaMNIST | 224 / 16 | 197 | 7 | 2,856,583 |

The fixed-key checkpoint's key branch is 978,656 parameters, 32.2% of the total.

---

## 5. Key contract

`CryptoViT(..., key_contract=...)` takes two explicit values:

| Value | Behaviour | Who uses it |
|---|---|---|
| `optional` (default) | a missing key uses the learned positional table only | the legacy ananjan checkpoint and the existing training scripts |
| `required` | a missing key raises `ValueError` | the demo contract, selected in the ported test |

Both values validate a supplied key: rank, width, batch, finiteness, dtype and
device. A malformed key never falls back silently.

`patch_embedding_cls` is now a constructor argument, so the planned ablation
(standard patch embedding with key conditioning) is expressible. `build_cryptovit`
also accepts the names `crypto` and `standard` from a config.

Full contract details, including the measured effects and their limits, are in
`P6_MODEL_CONTRACT_REPORT.md`.

---

## 6. Provenance

### Sidecar format

`schema_version: 1`, five blocks: `checkpoint`, `model`, `cipher`, `data`, `run`,
plus `metrics`, `warnings` and `generated`. The `model` block carries the full
constructor record, so a checkpoint can be rebuilt without a config file.

### Where the sidecars are

`provenance/<run>/checkpoints/<file>.pt.provenance.json` in the unified tree.
Thirteen sidecars, one for each `.pt` in the original tree. They are **not** next
to the `.pt` files, because the original worktree is read-only (P6-D3).

### How they were made

```
PYTHONPATH=src python -m cryptovit.evaluation.provenance \
  --experiments-root ../CryptoVIT/experiments --output-root provenance
```

The command reads each `run_metadata.json`, hashes each `.pt`, writes JSON and
never opens a checkpoint for writing.

### Verified loads

| Checkpoint | Family | Params | Tokens | Spec | Cipher | Strict load |
|---|---|---|---|---|---|---|
| `cryptovit_cifar10_fixedkey_20261114/…acc0.3062.pt` | `cryptovit_legacy` | 3,042,634 | 37 | `cifar10_96` | `v1` | no missing, no unexpected keys |
| `standard_vit_cifar10_improvement_20261024/…acc0.6990.pt` | `vit_standard` | 525,994 | 37 | `cifar10_96` | none (plaintext) | no missing, no unexpected keys |
| DermaMNIST 224 px checkpoint | `vit_standard` | 2,856,583 (rebuild only) | 197 | `medmnist_224` | - | **artifact absent** |

All 13 sidecars verify: hash match and strict load, 0 failures.

### Cipher scheme is derived, not recorded

No `run_metadata.json` records `encryption.scheme`. The fixed-key and multikey runs
record `system: hyperchaotic_4d` and the pipeline
`pixel_permutation, dna_xor_diffusion, chained_byte_xor`, which is exactly the `v1`
pipeline in `encryption/encrypt.py`. The sidecar states `v1` with the evidence
string `derived: recorded pipeline equals the v1 stages`. Any other pipeline stays
`null`, and an encrypted dataset name with no scheme is an error.

The same metadata records `config.encryption.enabled: false` for the encrypted run.
That field is stale; the sidecar records a warning instead of trusting it.

---

## 7. What P6 does not claim

- No accuracy, no improvement and no comparison. The recorded accuracies are copied
  from the original metadata, not re-measured.
- No claim that key conditioning helps. The known negative result stands
  (roadmap §1.1: mean absolute logit shift 0.16 under a swapped key).
- No cryptographic security, confidentiality or generalisation claim.
- No reproduction of the 224 px medical model; its checkpoint does not exist here.

---

## 8. Deviation and decision log

| ID | Topic | Decision | Reason |
|---|---|---|---|
| P6-D1 | Ported key-contract test | `_model()` selects `key_contract="required"`; every assertion is unchanged | The demo model always required a key; the unified model keeps both contracts. Plan R-04 asks to keep and test both |
| P6-D2 | Missing key: raise or fall back? | Both, selected by an explicit constructor argument; the default stays `optional` | Mission requirement 7 and plan R-04 conflict; the default keeps every existing test, config and checkpoint valid |
| P6-D3 | Sidecar location | Unified tree `provenance/`, not beside the `.pt` files | The original worktree and snapshot are read-only |
| P6-D4 | `v1` in provenance | Derived from the exact recorded pipeline, with the evidence string | No metadata records `scheme`; inventing one silently is not acceptable |
| P6-D5 | 224 px acceptance row | Configuration rebuild verified; checkpoint load PENDING | No 224 px checkpoint exists in either clone |
| P6-D6 | Port timing | The two deferred P4 files are ported now | P6 owns them; P4 recorded the intent |
| P6-D7 | Geometry check | `CryptoViT` rejects a wrong image size with a clear message | A conv-shape error was the earlier behaviour; P5 says never resize silently |
| P6-D8 | 12 suite failures | Unchanged, still `medmnist` | Decision D3 |

No approved parameter, cipher or dataset value was changed to make a check pass.

---

## 9. Files created by this stage

`P6_MODEL_INTEGRATION_REPORT.md` (this file), `P6_MODEL_CONTRACT_REPORT.md`,
`P6_VALIDATION_RESULTS.md`, the P6 record in `UNIFIED_INTEGRATION_PLAN.md`, the P6
record in `UNIFIED_ARCHITECTURE.md`, and the 13 sidecars.

P6 stops at the review gate. P7 and training need explicit owner approval.
