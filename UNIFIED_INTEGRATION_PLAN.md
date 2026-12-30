# UNIFIED INTEGRATION PLAN

Status: plan for approval. Nothing in this document has been executed. The only actions
taken so far are the audit, the branch and worktree creation, and read-only probes.

Base: `feature/cryptovit-unified` at `eea10c4` (`origin/ananjan`).
Worktree: `C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT-unified`.

---

## 1. Preconditions

| # | Precondition | Status |
|---|---|---|
| 1 | Exact commit references recorded | done, `UNIFIED_BRANCH_AUDIT.md` section 2 |
| 2 | Ananjan suite measured | done: 271 collected, 259 passed, 12 failed (`medmnist` absent) |
| 3 | Demo suite measured | done: 307 passed in 126.59 s |
| 4 | Cipher compatibility measured | done: `v1` output identical on both branches |
| 5 | Model geometry measured | done: 28 px with patch 16 is rejected |
| 6 | Phase 3 files identified | done: 8 source files, 9 test modules, 1 config, 2 docs, 1 dataset |
| 7 | `medmnist` available in the environment | **open**, decision D3 |
| 8 | Data and checkpoints reachable from the new worktree | **open**, needs a read-only path or a copy |

Precondition 8 matters: the unified worktree has no `data/` and no `experiments/`. Two
options, both non-destructive:

- A: run unified experiments with `paths.data_dir` and `paths.experiments_dir` pointed at the
  main worktree (read-only intent, enforced by a config flag `read_only_evidence: true`);
- B: copy the needed run directories into the worktree (171 MB for `experiments/`, 2.2 GB
  for `data/`).

Recommended: A for analysis and evaluation, B for any new run.

---

## 2. Integration order

Each step ends with a check that must pass before the next step starts. No step changes
existing maths, existing results or existing tests.

### P1 - Evidence freeze (no code change)

Goal: make the uncommitted Phase 3 work an immutable, attributable input.

Actions:
1. Copy the 22 untracked Phase 3 / Phase 2 files from the main worktree into
   `docs/archive/phase3/` (documents and configs) and into the source locations listed in
   P2 and P3 (code and tests).
2. Record `sha256` of every copied file in `docs/archive/phase3/CHECKSUMS.txt`.
3. Copy the demo audit documents to `docs/archive/audits/`.
4. Do not copy `data/` or the `.pt` files.

Acceptance: every copied file matches its recorded hash; `git status` shows only added files
in the unified worktree; the main worktree is unchanged.

Rollback: delete the added files. Nothing else is touched.

### P2 - Cipher facade (additive)

Goal: one place that names schemes, without changing any cipher.

Files:
- add `src/cryptovit/crypto/{__init__,base,legacy}.py`;
- keep `encryption/encrypt.py` as the implementation;
- `legacy.py` wraps `encrypt()` and `decrypt()` and declares `geometry`, `nonce=False`,
  `security_tier` per scheme.

Acceptance:
- `get_cipher("v1").encrypt(img, key)` is byte-identical to `encrypt(img, key, scheme="v1")`
  for two shapes and three keys (new test `test_cipher_facade_equivalence.py`);
- `get_cipher("block2").geometry == (None)` and `block2` still rejects 27x27;
- the 271 existing tests are unaffected: same 12 failures, same causes.

Rollback: remove `crypto/`. No other file changed.

### P3 - Port `cv_chaos_v3` (S0, S1) unchanged

Goal: bring the demo branch's generator, key schedule and transform into the unified branch
without editing their bodies.

Files (copied, then import paths only):
| From (main worktree, untracked) | To (unified) | Edit allowed |
|---|---|---|
| `src/cryptovit/encryption/hyperchaotic.py` | `src/cryptovit/crypto/chaos_v3/generator.py` | module name only |
| `src/cryptovit/encryption/key_schedule.py` | `src/cryptovit/crypto/chaos_v3/key_schedule.py` | `from cryptovit.encryption import hyperchaotic as hc` becomes `. import generator as hc`; `dna` import unchanged |
| `src/cryptovit/encryption/transform_v3.py` | `src/cryptovit/crypto/chaos_v3/transform.py` | `from cryptovit.encryption import key_schedule as ks` becomes `. import key_schedule as ks` |
| `configs/phase3_kca.yaml` | `configs/cv3_96_pilot.yaml` | none |
| `scripts/generate_encrypted_v3.py` | `scripts/generate_encrypted_cv3.py` | import paths, `--config` default |
| `scripts/phase3_verify_encryption.py`, `scripts/verify_generator.py` | `scripts/` | import paths |
| `src/cryptovit/datasets/precomputed_encrypted.py` | `src/cryptovit/datasets/precomputed_encrypted.py` | none |

No function body, constant, or docstring is edited. The S1 golden vectors and the S2 gate
values must reproduce exactly.

Acceptance:
- `test_cv3_transform.py`, `test_cv3_key_schedule.py`, `test_cv3_generator.py` pass
  (ported, renamed per D7);
- `python scripts/verify_generator.py` reproduces the gate values already stored in
  `experiments/cryptovit_phase3_20261115/generator_verification.json` (Lyapunov spectrum,
  limit-cycle period, cross-key correlation);
- `decrypt_image(encrypt_image(x)) == x` for 100 random images at 96x96;
- the pilot dataset `data/encrypted/phase3_pilot_v3` still decrypts sample-by-sample and its
  manifest hashes match.

Rollback: delete `crypto/chaos_v3/`.

### P4 - Port the demo-only tests and scripts

Files: `tests/unit/test_hyperchaotic.py` -> `test_cv3_generator.py`,
`test_key_schedule.py` -> `test_cv3_key_schedule.py`, `test_transform_v3.py` ->
`test_cv3_transform.py`, `test_encrypted_dataset.py` -> `test_precomputed_encrypted.py`,
`test_api_cryptovit.py` -> `test_api_ciphertext.py`, `test_cryptovit_keyed.py` ->
`test_cryptovit_key_contract.py`, `test_trainer_keyed.py` -> `test_trainer_key_embedding.py`.

Scripts: `generate_encrypted_cifar.py`, `train_cryptovit.py`,
`evaluate_ciphertext_diagnostic.py`, `check_decrypt_then_classify.py`,
`train_controlled_improvement.py`, `dashboard/sample_data.py`.

Acceptance: every ported test passes under the unified tree; no assertion is relaxed; where
a test depended on the demo `api/main.py`, the ported test targets the unified route and the
contract is stated in the test docstring.

Rollback: delete the ported files.

### P5 - Dataset layer: input specs and adapters

Files: add `datasets/specs.py`; adapt `datasets/__init__.py` (union of both export lists);
add explicit `configs/cifar10_96.yaml`, `configs/cifar10_224.yaml`; add
`model.image_size: 224` to the existing medical configs so they state the truth.

No change to loader behaviour. `build_encrypted_transform` keeps its signature; the spec
object supplies its arguments.

Acceptance:
- new `test_input_specs.py`: token count equals `(size//patch)**2 + 1`; every trained
  checkpoint's recorded spec is a valid registry entry; a mismatched spec raises;
- `test_dataset` and `test_medmnist_dataset` behaviour unchanged;
- a full epoch of CIFAR-10 at 96 px and of DermaMNIST at 224 px runs on CPU with 32 samples.

Rollback: revert the added files and the config additions.

### P6 - Model compatibility and provenance

Files: add `models/registry.py`, `evaluation/provenance.py`; add the `provenance` write path
to the trainer; add sidecar `*.provenance.json` for the existing checkpoints, generated from
their `run_metadata.json` without touching the `.pt` files.

Acceptance:
- `test_checkpoint_provenance.py`: the fixed-key CryptoViT checkpoint loads with
  `strict=True`, reports 3,042,634 parameters, 96 px, 37 tokens, `v1`; the DermaMNIST
  checkpoint loads with 2,856,583 parameters at 224 px, 197 tokens;
- the legacy ananjan `CryptoViT` and the demo `CryptoViT` both load the fixed-key state
  dict, and the key contract difference (required vs optional key embedding) is documented
  by a test that asserts both behaviours;
- sidecar files do not modify any `.pt` hash (checked before and after).

Rollback: delete the sidecars and the two new modules.

### P7 - API merge

Files: `api/main.py`, `src/cryptovit/inference/pipeline.py`.

Order inside this step:
1. add `privacy_mode` to the service, default `ciphertext_only`;
2. add `/predict_ciphertext` with the demo size and key-policy checks;
3. change `/encrypt` to return JSON (superset), keep a `raw=true` PNG mode;
4. keep `/predict` as a compatibility alias with `encrypt_first` default false;
5. unify `/health`, `/model_info`, `/results`, `/metrics`.

Acceptance (all with `httpx` against the app, as the current tests already do):
- blank key -> 400; missing checkpoint -> 503; wrong size -> 400;
- ciphertext prediction and plaintext prediction return the same schema keys as today;
- `/encrypt` JSON contains `image_png_base64`, `metrics`, `image_shape`, `key_hash`,
  `scheme`, and `raw=true` returns `image/png`;
- both existing API test modules pass after the intended updates, and no test is deleted.

Rollback: restore `api/main.py` and `inference/pipeline.py` from `eea10c4`.

### P8 - CI and packaging

Files: keep `pyproject.toml` as the single source; move `pytest.ini` settings into it or
delete the duplicate (decision D8); keep `setup.cfg` only if a tool needs it; CI matrix runs
ruff and pytest on Linux and Windows, Python 3.10 and 3.12.

Acceptance: `ruff check .` and `ruff format --check .` pass; CI config is valid YAML; the
documented test command works on a clean checkout of the unified branch.

Rollback: revert the config files.

### P9 - Documentation

Files: update `README.md` for the unified system; add `docs/UNIFIED_README.md` that explains
the two studies (CIFAR-10 cipher study, MedMNIST medical study); keep ananjan docs as they
are; archive demo audits.

Acceptance: every number in the new README is traceable to a file in `experiments/` with a
matching manifest.

---

## 3. File disposition

Legend: **KEEP** unchanged, **PORT** copied with import-path edits, **ADAPT** edited with
tests, **NEW** written, **ARCHIVE** moved to `docs/archive/`, **HOLD** not touched now.

| Path | Disposition | Note |
|---|---|---|
| `src/cryptovit/encryption/{permutation,diffusion,dna,chaotic_map,key_generator,block_scheme}.py` | KEEP | `v1` measured byte-identical to demo |
| `src/cryptovit/encryption/encrypt.py` | KEEP | superset signature already |
| `src/cryptovit/encryption/__init__.py` | ADAPT | export the scheme registry |
| `src/cryptovit/crypto/*` | NEW | facade plus adapters |
| `crypto/chaos_v3/{generator,key_schedule,transform}.py` | PORT | bodies unchanged |
| `src/cryptovit/datasets/cifar_dataset.py`, `medmnist_dataset.py`, `medmix_dataset.py` | KEEP | |
| `src/cryptovit/datasets/encrypted_dataset.py` | ADAPT | scheme-aware, same defaults |
| `src/cryptovit/datasets/precomputed_encrypted.py` | PORT | manifest integrity checks |
| `src/cryptovit/datasets/specs.py` | NEW | `InputSpec` |
| `src/cryptovit/models/{vit,patch_embedding,positional_encoding,cryptovit}.py` | KEEP | |
| `src/cryptovit/models/registry.py` | NEW | name, spec and provenance |
| `src/cryptovit/models/keyed/*` | HOLD | KC-AViT-F is a later phase |
| `src/cryptovit/training/trainer.py` | ADAPT | provenance write, resume unchanged |
| `src/cryptovit/evaluation/metrics.py` | KEEP | |
| `src/cryptovit/evaluation/security_metrics.py` | ADAPT | scheme-agnostic entry point |
| `src/cryptovit/evaluation/attacks.py` | KEEP | |
| `src/cryptovit/evaluation/provenance.py` | NEW | comparability guard |
| `src/cryptovit/inference/pipeline.py` | ADAPT | privacy mode, spec check |
| `api/main.py` | ADAPT | P7 |
| `dashboard/*` | HOLD | redesign is a separate task |
| `scripts/*` (ananjan) | KEEP | |
| `scripts/*` (demo untracked) | PORT | renamed per P3 and P4 |
| `tests/unit/*` (ananjan) | KEEP | never overwritten |
| `tests/unit/*` (demo untracked) | PORT | renamed per D7 |
| `configs/base.yaml` | ADAPT | remove the misleading `image_size` default, or document it |
| `configs/{cifar10_96,cifar10_224,cv3_96_pilot}.yaml` | NEW | |
| `configs/{dermamnist,medmix}.yaml` | ADAPT | add `model.image_size: 224` |
| `pyproject.toml` | ADAPT | single test config |
| `pytest.ini`, `setup.cfg` | ADAPT | remove duplication |
| `docs/archive/**` | ARCHIVE | demo audits, Phase 3 plan |
| `data/**`, `experiments/**` | HOLD | read-only evidence, never regenerated |

---

## 4. Tests to add

| # | Test file | What it proves |
|---|---|---|
| 1 | `test_cipher_facade_equivalence.py` | registry output equals `encrypt()` output for `v1`, `v2`, `block2` |
| 2 | `test_cipher_roundtrip_all_schemes.py` | exact round trip for every scheme at two shapes, three keys |
| 3 | `test_cipher_geometry_contract.py` | `cv_chaos_v3` rejects non-96x96; `block3` rejects 28x28; errors are explicit |
| 4 | `test_cv3_nonce.py` | nonce is deterministic per `(key, split, index)`; two indices give different ciphertext for the same image |
| 5 | `test_cv3_golden_vectors.py` | the 2x2 miniature and the S1 pinned digests reproduce |
| 6 | `test_input_specs.py` | token counts, spec registry, mismatch rejection |
| 7 | `test_dataset_integrity.py` | split hashes, no cross-split leakage, label range per dataset |
| 8 | `test_checkpoint_provenance.py` | param counts, spec match, both key contracts |
| 9 | `test_api_privacy_modes.py` | ciphertext-only mode never accepts a key for encryption; server mode works |
| 10 | `test_api_schemas.py` | response keys are stable, errors are 400/503 |
| 11 | `test_comparability_guard.py` | mixed-resolution or mixed-scheme comparisons raise |
| 12 | `test_secret_leak.py` | no key, hash of a full key, or plaintext appears in logs or responses |
| 13 | `test_reproducibility_manifest.py` | re-running evaluation on a saved run reproduces its recorded metrics within tolerance |
| 14 | `test_medical_class_names.py` | the 12 currently blocked assertions, once `medmnist` exists |

No existing assertion is weakened. Where behaviour intentionally changes (API schemas), the
test is updated and the change is listed in the step's acceptance note.

---

## 5. Conflict and risk register

Severity: H = blocks progress or corrupts evidence, M = causes wrong numbers or confusion,
L = cosmetic or local.

| ID | Item | Severity | Likelihood | Mitigation | Needs a decision |
|---|---|---|---|---|---|
| R-01 | `encrypt()` signature divergence (C-01) | H | certain if merged blindly | registry facade; ananjan signature is the superset; equivalence test | no |
| R-02 | Two generators, name collision (C-02) | H | high | separate modules, no shared import, one facade entry per family | no |
| R-03 | Geometry mismatch 96 vs 224 vs 28 (C-03) | H | certain | `InputSpec`, refusal on mismatch, no silent resize | no |
| R-04 | `CryptoViT` key contract (C-04) | M | high | keep both behaviours, test both, provenance names the family | no |
| R-05 | `/encrypt` and `/predict` semantics (C-05, C-06) | H | high | explicit `privacy_mode`, JSON superset, alias with explicit flag | **D2** |
| R-06 | Test file name collisions (C-09) | M | certain | renamed ports, original files untouched | **D7** |
| R-07 | Duplicate test config (C-10) | L | certain | one source in `pyproject.toml` | **D8** |
| R-08 | Config says 224, runs used 96 (C-11) | M | certain | explicit configs, manifest records the truth, README warning | no |
| R-09 | `medmnist` missing (C-12) | M | certain | install it; until then 12 tests stay red and are reported as such | **D3** |
| R-10 | Phase 3 code exists only in a dirty working tree | H | medium | copy first, hash, archive; never rely on Git for it | no |
| R-11 | Porting edits change `cv3` behaviour | H | medium | bodies untouched, import-only edits, golden-vector tests, gate reproduction | no |
| R-12 | Evidence paths unreachable from the new worktree | M | certain | read-only path config or copy of `experiments/` | **D1 / precondition 8** |
| R-13 | Mixing 96 px and 224 px numbers in one table | H | high | comparability guard in `evaluation/provenance.py` | no |
| R-14 | Reporting learnability as security | H | high | fixed claim language per scheme, `CLAIMS.md` per run | **D5** |
| R-15 | Two branches edit the same 23 files, so a later `git merge` is noisy | M | high | accept the copy-based port, do not attempt a Git merge of the branches | no |
| R-16 | The unified branch is based on ananjan, so demo commits `e830ee0..b5f6392` are not ancestors | L | certain | record their content in `docs/archive/audits/`; they add no code the unified branch needs except the demo models/API behaviour described here | no |
| R-17 | Disk: 2.2 GB data plus copies of experiments | L | medium | do not copy `data/`; copy only `experiments/` if needed (171 MB) | no |
| R-18 | CUDA determinism on the RTX 2050 | M | medium | report mean and SD over seeds, never bit-identical claims | no |

---

## 6. Verification gates

| Gate | Condition | Evidence to record |
|---|---|---|
| G-A after P2 | 271 collected, 12 failed for the same reason, 0 new failures | junit XML |
| G-B after P3 | `cv3` golden vectors and gate JSON reproduce exactly | recomputed JSON plus diff |
| G-C after P4 | all ported tests pass, none skipped | junit XML |
| G-D after P5 | one epoch of both dataset regimes runs; spec mismatch raises | logs |
| G-E after P6 | both checkpoints load with provenance; `.pt` hashes unchanged | `sha256sum` before and after |
| G-F after P7 | API tests pass; blank key, wrong size, missing model behave as specified | junit XML plus route table |
| G-G after P8 | ruff clean; CI YAML valid; documented command works | command output |

The plan stops at any gate that fails. A failure is fixed at its cause; no test is skipped
or relaxed to pass a gate.

---

## 7. Effort estimate

Rough, single developer, no GPU training in this scope.

| Step | Effort |
|---|---|
| P1 evidence freeze | 0.5 day |
| P2 cipher facade and equivalence tests | 1 day |
| P3 port `cv3` and reproduce gates | 1.5 days |
| P4 port tests and scripts | 1 day |
| P5 input specs and configs | 1.5 days |
| P6 provenance and checkpoint compat | 1.5 days |
| P7 API merge | 2 days |
| P8 CI and packaging | 0.5 day |
| P9 documentation | 1 day |
| Total | about 10-11 working days |

Frontend redesign and the KC-AViT implementation are explicitly outside this estimate.

---

## 8. Out of scope for this plan

- Any training run, checkpoint change or dataset regeneration.
- The KC-AViT-F implementation.
- The dashboard redesign.
- Any change to the cipher maths.
- Any commit, push or change to the two source branches.

## Stage 0 — Evidence Freeze (added 2026-12-12)

### P1 status

Step P1 in section 2 is **complete as a hash record, not as a copy**.

- Every Phase 3 and artifact file has its path, size and SHA-256 in `STAGE0_ARTIFACT_INVENTORY.csv` (162 rows, about 1.90 GiB).
- No file was copied into this worktree. The brief for this stage forbids porting, and a copy would duplicate 2 GB of datasets into a second OneDrive folder.
- Consequence: the Phase 3 files still exist in one place only. This must be stated in any handover.

P1 acceptance, as met: every Phase 3 file is listed and hashed; the original worktree state is unchanged before and after; the unified worktree holds documentation only.

### Updated preconditions

| Precondition | Stage 0 finding | Change |
|---|---|---|
| 1. Clean base | `eea10c4`, 0 commits on the branch | unchanged |
| 2. Test baseline | 259 pass, 12 blocked by `medmnist` on the unified tree; 307 pass on the original tree | the blocked 12 are now named (report section 7.2) |
| 3. Phase 3 inventory | complete | **met** |
| 4. Golden vectors for `v1` | measured in Stage 0 | still to be encoded as tests |
| 5. Read-only data access | unified worktree has no `data/` or `experiments/` | **open decision** |
| 6. `medmnist` | not installed and declared in `pyproject.toml` of the unified tree only | **open decision D3** |
| 7. No default behaviour change | unchanged | unchanged |
| 8. Owner approval | not given | **blocking** |

### Evidence status that affects later steps

- Steps P3 and P4 port code that has **no Git history**. The golden-vector and round-trip tests are the only protection against a silent change. Stage 0 measured the reference values on the S2 pilot: 12 of 12 decrypt and re-encrypt exact, 4,800 of 4,800 key assignments match.
- Step P6 assumes checkpoint provenance can be recorded. That holds in the original tree only; ananjan has no checkpoints in this clone.
- Step P7 touches the API. The two branches disagree on API semantics already (server-side encryption plus `/predict_ciphertext`, `/compare`, `/results` versus a ciphertext-only flow). This stage changes nothing.

### Unverified items carried forward

- S1 and S2 have no independent audit; S2 is PENDING.
- The `H5-00` chi-square excess is acknowledged but not explained.
- The ananjan medical results cannot be re-verified from this clone.

### Decisions awaiting owner approval

D1 primary benchmark, D2 default API privacy mode, D3 install `medmnist`, D4 `cv_chaos_v3` at 96 px only, D5 claim structure, D6/D7 test naming, plus the read-only data-path choice and whether to make an archive copy of the Phase 3 files.

### Recommended next step

The next step is **P2 (additive cipher facade)**, not a merge and not P3. It is the only step that needs no Phase 3 port and no dataset access. P2 acceptance: the 259 passing unified tests still pass, the facade adds its own tests, and the `v1` golden hashes are unchanged.

> **Warning.** Nothing in this plan has been executed beyond P1's hash record. The Phase 3 files are preserved only in the original working tree and are **not** in `feature/cryptovit-unified`.


---

## 6. P2 completion record (added 2026-12-12)

Status: **P2 COMPLETE**. No commit, no merge, no branch switch.

What was delivered, and where it differs from the text above:

1. **P1 was executed differently.** Stage 0 recorded hashes in place instead of
   copying Phase 3 into `docs/archive/phase3/`. P2 then added the separate
   preservation snapshot
   `CryptoVIT-phase3-preservation` (outside both worktrees): 35 files, 535,699
   bytes, 35/35 source and backup hashes match. Manifest:
   `PHASE3_PRESERVATION_MANIFEST.csv`.
2. **The facade API names are `get_scheme`, `encrypt_image`, `decrypt_image`,
   not `get_cipher`.** Adapters split into `base.py`, `adapters.py`,
   `facade.py`, `errors.py`; there is no `legacy.py`.
3. **Tests:** `tests/unit/test_crypto_facade.py` (37 tests) and
   `tests/unit/test_crypto_v1_compat.py` (6 tests) replace the planned
   `test_cipher_facade_equivalence.py`. Rows 1 and 2 of section 4 are
   delivered; row 3 is partly delivered (`cv_chaos_v3` rejection is tested,
   non-96x96 acceptance is not, because the scheme is unavailable).
4. **Acceptance results:** `v1`, `v2` and `block2` return bytes identical to
   `encrypt(..., scheme=...)`; `block2` still rejects a 27x27 image and
   `block4` rejects 10x10 with an explicit message; the full suite is 314
   tests with the same 12 `medmnist` failures as Stage 0.
5. **Not done in P2, by instruction:** no `cv_chaos_v3` port, no dependency
   change, no `medmnist` install, no dataset access, no API, model or frontend
   change.

P3 preconditions are unchanged. The preservation snapshot is the P1 record
until the owner accepts or replaces it.

---

## 7. P3 completion record (added 2026-12-12)

Status: **P3 COMPLETE**. No commit, no merge, no branch switch, no push.
`src/cryptovit/encryption/` was not edited, renamed or moved.

What was delivered, and where it differs from the text above:

1. **The port lives in `src/cryptovit/crypto/chaos_v3/`**, as planned, with
   `generator.py`, `key_schedule.py`, `transform.py` and `__init__.py`. One
   module was added beyond the plan: `dna.py`. `key_schedule.py` imports it, and
   the unified `encryption/dna.py` is a different artifact (120 lines,
   `663f8c3b…`) from the Phase 3 file (235 lines, `f1a4af20…`). The copy keeps
   the port independent of that divergence.
2. **The P2 interface needed a small change**, which the mission allowed. The
   facade had no way to pass a per-image nonce, so `encrypt_image` and
   `decrypt_image` now accept keyword-only `split_id` and `index`, and
   `CipherText.metadata` carries them. `InputSpec` gained `exact_shape` so the
   fixed 96×96×3 rule is enforced by the contract. `FACADE_VERSION` is `"p3"`.
3. **`cv_chaos_v3` is `available=True`.** The P2 states that it was unavailable
   until P3 are superseded. Four P2 assertions in
   `tests/unit/test_crypto_facade.py` were updated to the new state (available,
   non-empty adapter, no unavailable reason). No other P2 assertion changed.
4. **Tests:** the three original Phase 3 test modules were ported with
   non-colliding names (`test_chaos_v3_*.py`), imports only, all assertions and
   pinned constants intact. `tests/unit/test_crypto_v3_facade.py` adds 18 gate-E
   integration tests. Total new tests: 155.
5. **Validation:** source diff clean (6 program lines), S0 gates 7/7 with 0
   value differences against the recorded reference, S1 golden vectors pass,
   128/128 round trips exact, 18/18 facade tests pass, full suite 469 tests with
   12 failures — the same 12 `medmnist` environment failures as Stage 0.
6. **Not done in P3, by instruction:** no S2 dataset access or regeneration, no
   training, no `medmnist` install, no API, model or frontend change, no
   dependency change, no commit.

P4 preconditions: owner acceptance of this record. The ported implementation is
the authority for all later `cv_chaos_v3` work; S2 remains unaudited.
---

## 8. P4 completion record (finalized 2026-12-13)

Status: **P4 COMPLETE FOR THE AUTHORIZED SCOPE. All KEEP files preserved. Gate G-C not
fully met.** No commit, no merge, no branch switch, no push. HEAD `eea10c4`, 0 tracked
files modified.

### KEEP resolved

`src/cryptovit/evaluation/metrics.py` is a KEEP file, so its P4 change is reverted. The
file now equals `HEAD:src/cryptovit/evaluation/metrics.py` byte for byte (SHA-256
`69741cdc8699aec6...`). No tracked file in the worktree is modified.

The batch support moved to the new `src/cryptovit/evaluation/batch_compat.py` (107
lines, `4aacf0fe...`). It holds `unpack_batch` and `evaluate_model_batched`; the
batched evaluator routes each batch key to the model and then calls the unchanged
`evaluate_model` for every metric. A two-element batch and the fixed `key_embedding=`
fallback behave as before, with identical result keys and values on a deterministic
run. The P4 row-7 evaluator tests now target this module; their assertions are
unchanged.

### P4 supporting dependency, authorized

`scripts/train_review_baseline.py` is authorized as a narrowly scoped P4 supporting
dependency, because P4 scripts 9 and 12 import it. It is copied byte-identical from the
demo tree (414 lines, `2618cc83...`): no refactor, no parameter change, no training
run. This authorization does not widen P4 or any later stage.

| Script | State | Change | SHA-256 (first 16) |
|---|---|---|---|
| 9 `train_cryptovit.py` | MET, `--help` exit 0 | one import line (`key_fingerprint` from `crypto.streams`) | `1c9359da43a8a163` |
| 12 `train_controlled_improvement.py` | MET, `--help` exit 0 | byte-identical | `76179d00af126ed0` |

### Evidence

- Full suite: 527 tests, 12 failures, 0 errors, 0 skipped (51.2 s). Same 12 `medmnist`
  failures as Stage 0; no new failure and no skipped test.
- `test_dependency_closure.py` and `test_precomputed_encrypted.py`: 58 tests, 0 fail.
- P2 and P3 regression modules: 251 tests, 0 fail.
- Six P4 scripts: `--help` exit 0. No training, no dataset generation, no download.
- Original worktree and snapshot unchanged: `b5f6392`, 23 modified / 35 untracked,
  same diff SHA-256, 35/35 hashes, 37 files, 546,971 bytes.

### Rows and owners

| Row | State | Owner if not met |
|---|---|---|
| 1-3 `test_cv3_*` chaos tests | met in P3 as `test_chaos_v3_*` (137 tests) | - |
| 4 `test_precomputed_encrypted.py` | met (15 tests) | - |
| 5 `test_api_ciphertext.py` | deferred | P7 (`api/main.py`) |
| 6 `test_cryptovit_key_contract.py` | deferred | P6 (`models/cryptovit.py`) |
| 7 `test_trainer_key_embedding.py` | 6 of 7 pass; trainer test deferred | P6 (`training/trainer.py` batch loop) |
| 8, 10, 11 scripts | met | - |
| 9, 12 scripts | met, `--help` passes | - |
| 13 `dashboard/sample_data.py` | deferred | HOLD until the dashboard redesign |

### Carried items

`medmnist` is still absent (decision D3), so the 12 failures stay red. S2 has no
independent audit (PENDING). `dashboard/*` stays HOLD. Rows 5, 6 and one row-7 test
need code that P6 and P7 own; they are not mocked.

P4 stops at the review gate. P5 starts only with explicit owner approval.

## 9. P5 completion record (added 2026-12-13)

Status: **P5 COMPLETE FOR THE PLAN'S SCOPE.** No commit, no merge, no branch switch,
no push. HEAD `eea10c4`.

### Delivered

| File | Change | Evidence |
|---|---|---|
| `src/cryptovit/datasets/specs.py` | new, 288 lines | `InputSpec` with derived `tokens`, a registry of 4 specs, explicit refusal of a mismatched geometry |
| `src/cryptovit/datasets/__init__.py` | +58 lines | union of the ananjan and demo export lists, plus the spec API |
| `configs/cifar10_96.yaml` | new | the trained 96 px geometry: `vit_tiny`, 37 tokens, 525,994 params |
| `configs/cifar10_224.yaml` | new | proposed 224 px geometry: `vit_small`, 197 tokens, no checkpoint |
| `configs/{dermamnist,medmix}.yaml` | +2 lines each | `model.image_size: 224` stated explicitly |
| `tests/unit/test_input_specs.py` | new, 50 tests | token derivation, registry, mismatch, trained runs, configs, geometry |

Registered specs: `cifar10_96` (37 tokens), `cifar10_224`, `medmnist_224`,
`medmix_224` (197 tokens each).

No loader, transform or model file changed. `build_encrypted_transform` keeps its
signature and takes its arguments from `InputSpec.transform_args()`.

### Evidence

- Full suite: 527 to **577 tests**, 12 failures, 0 errors, 0 skipped (38.7 s). Same 12
  `medmnist` failures as P4.
- P5 module: 50 tests, 0 fail.
- CIFAR-10 at 96 px: 45,000 / 5,000 / 10,000 splits, 32 samples as `(8, 3, 96, 96)`,
  forward logits `(8, 10)` finite. Loader and forward check only; no training.
- DermaMNIST 224 px: blocked, `The 'medmnist' package is required`.
- Original worktree and snapshot unchanged: `b5f6392`, 23 modified / 35 untracked,
  same diff SHA-256, 35/35 hashes, 37 files, 546,971 bytes.

### Deviations, recorded

1. `configs/base.yaml` was not edited. The misleading `image_size: 224` default is
   documented in `P5_CONFIGURATION_INVENTORY.md`; the disposition table allows
   "remove ... or document it".
2. `cifar100_224.yaml` and `cv3_96.yaml` from the architecture layout were not added;
   the P5 section does not list them. `cv3_96` also has no recorded ciphertext
   normalisation statistics and no trained model.
3. The plan asks for "a full epoch ... with 32 samples". The mission forbids training,
   so the check ran 32 samples through the loader and one forward pass, with no
   optimizer step and no checkpoint.

### Carried items and owners

| Item | Owner |
|---|---|
| `medmnist` absent, 12 failures stay red (decision D3) | owner |
| 224 px checkpoint and its provenance are missing in both clones | P6 |
| No run metadata records an input-spec name | P6 |
| S2 pilot normalisation statistics are not recorded | P6 or the ciphertext-training stage |
| S2 independent audit | PENDING |
| Demo API checkpoint keys are not in the unified base | P7 |

Reports: `P5_IMPLEMENTATION_REPORT.md`, `P5_CONFIGURATION_INVENTORY.md`,
`P5_PROVENANCE_REPORT.md`, `P5_VALIDATION_RESULTS.md`.

P5 stops at the review gate. P6 starts only with explicit owner approval.

## 10. P6 completion record (added 2026-12-13)

Status: **P6 COMPLETE FOR THE PLAN'S SCOPE. Gate G-E is partly met: the 224 px
DermaMNIST checkpoint does not exist in either clone.** No commit, no merge, no
branch switch, no push. HEAD `eea10c4`. 6 tracked files modified, 0 staged.

### Delivered

| File | Change | Evidence |
|---|---|---|
| `src/cryptovit/models/registry.py` | new, 272 lines | two verified families; rebuild from the recorded architecture; strict load; hash, parameter, spec and token checks |
| `src/cryptovit/evaluation/provenance.py` | new, 555 lines | sidecar builder and reader, sidecar CLI, comparability guard |
| `src/cryptovit/models/cryptovit.py` | key contract, validation, geometry check, `patch_embedding_cls` | 13 ported contract tests and 14 new contract tests pass |
| `src/cryptovit/training/trainer.py` | three-element batches; provenance write path | the ported trainer test passes; the sidecar hash equals the written `.pt` |
| `provenance/**/*.provenance.json` | 13 sidecars, 27,084 bytes | `--verify`: 13 checked, 0 failed; 13 `.pt` hashes unchanged |
| 6 new or ported test files | 59 tests | 0 failures |

### Model contract

- `vit_standard` at 96 px: 525,994 parameters, 37 tokens, strict load of the
  improvement checkpoint.
- `cryptovit_legacy` at 96 px: 3,042,634 parameters, 37 tokens, `cifar10_96`,
  cipher `v1`, strict load of the fixed-key checkpoint.
- `vit_small` at 224 px: 2,856,583 parameters, 197 tokens, rebuilt from the
  recorded architecture only.
- The key enters through one additive positional offset, scaled by 0.1. Both key
  contracts exist: `optional` (legacy default) and `required` (demo behaviour,
  used by the ported test). A present key is always validated.

### Acceptance

| Criterion | Result |
|---|---|
| Fixed-key CryptoViT loads `strict=True`, 3,042,634 params, 96 px, 37 tokens, `v1` | MET |
| DermaMNIST checkpoint loads with 2,856,583 params at 224 px, 197 tokens | **PENDING**: no such checkpoint in either clone; the model rebuild is MET |
| Both `CryptoViT` contracts documented by tests | MET |
| Sidecars do not modify any `.pt` hash | MET: 13/13 before and after |
| Full suite | 636 tests, 12 failures, 0 errors, 0 skipped (same 12 `medmnist` failures) |
| P2/P3 regression | 327 crypto tests, 0 failures |

### Deviations, recorded

1. The sidecars are written under `provenance/` in the unified tree, not beside the
   `.pt` files, because the original worktree is read-only.
2. The demo key-contract test selects `key_contract="required"`. The unified model
   keeps both contracts explicitly, as risk R-04 asks; every assertion is unchanged.
3. The `v1` label in a sidecar is derived from the exact recorded pipeline and
   carries an evidence string; no run metadata records `encryption.scheme`.
4. The fixed-key metadata records `config.encryption.enabled: false` for an
   encrypted run. The sidecar records a warning and uses the run-level block.
5. `CryptoViT` now rejects a wrong image size with a clear message instead of a
   convolution-shape error.
6. The two P4-deferred test files are ported at P6, as P4 recorded.
7. `medmnist` is still absent, so the 12 environment failures stay red.

### Carried items and owners

| Item | Owner |
|---|---|
| 224 px DermaMNIST checkpoint and its provenance | owner |
| `medmnist` install, 12 failures | owner (decision D3) |
| S2 pilot normalisation statistics, `cv3_96` spec | ciphertext-training stage |
| S2 independent audit | owner (PENDING) |
| Demo API checkpoint keys | P7 |
| P6-owned rows 6 and 7 | **closed**: 13/13 and 7/7 pass |

Reports: `P6_MODEL_INTEGRATION_REPORT.md`, `P6_MODEL_CONTRACT_REPORT.md`,
`P6_VALIDATION_RESULTS.md`.

P6 stops at the review gate. P7 starts only with explicit owner approval.

### P6-B key-conditioning remediation (added 2026-12-18)

Status: **P6-B implementation complete; review gate reached. P7 not started.**
Worktree `CryptoVIT-unified`, branch `feature/cryptovit-unified`, HEAD `eea10c4`.
No commit, no training, no cipher change, no checkpoint change.

Audit findings resolved (VERIFIED unless stated):

- F1 (MAJOR): the strict research contract accepts only a `KeyConditioning`
  derived from the actual key; raw tensors raise. Dataset and inference bind the
  conditioning to the trusted ciphertext fingerprint.
- F2 (MAJOR): `inference/pipeline.py` no longer uses `key or self.train_key`.
  Variant D is built with `key_contract="required"`; a missing/blank key raises.
- F3 (MAJOR): `models/key_conditioning.py` derives the 256-value input from the
  established cipher schedule root (`v1`/`v2` perm seed, `block<N>` block seed,
  `cv_chaos_v3` `derive_root`) with explicit domain separation.
- F4 (MINOR): empty and whitespace-only keys are rejected by all derivation
  helpers, including `KeyAwarePositionalEncoding.key_to_embedding`.

Key contract:

- `vit_standard` remains keyless.
- `cryptovit_legacy` / model name `cryptovit` / `key_contract="optional"` is the
  explicit legacy interface for historical checkpoints.
- `cryptovit_research` / `key_contract="required"` is the research interface.
- `KeyConditioning` carries scheme, 16-hex fingerprint and embedding. The raw
  key is not stored or logged.
- `PrecomputedEncryptedCIFAR` returns per-sample `KeyConditioning` verified
  against manifest fingerprints; `collate_key_conditioned_batch` preserves
  sample order; `Trainer` and `evaluate_model_batched` move it to the device.
- `evaluation/key_conditions.py` builds correct/wrong/unseen conditions from
  actual keys and trusted fingerprints; it rejects tensors/embeddings as input.

Validation:

- New P6-B tests: 44 passed, 0 failed.
- Full suite: 680 tests, 12 known `medmnist` failures, 0 errors, 0 skipped.
- Provenance sidecars: 13 checked, 0 failed.
- Fixed-key checkpoint loads strictly under legacy and required contracts;
  forward returns finite `(2, 10)` logits.
- Original worktree and preservation snapshot unchanged.

Limits recorded: the model cannot independently prove which key encrypted an
arbitrary ciphertext; trusted metadata is required. Historical weights were
trained with the legacy embedding and need a new run for canonical conditioning.
The 224 px DermaMNIST checkpoint is still absent (PENDING). F6/F7/F9 remain as
recorded; F8 is partly addressed at the input, not in model output.

Reports: `P6B_KEY_CONDITIONING_REMEDIATION_REPORT.md`,
`P6B_KEY_CONTRACT_REPORT.md`, `P6B_VALIDATION_RESULTS.md`.

P6-B stops at the review gate. P7 starts only with explicit owner approval.
### P6-B recovery record (added 2026-12-29)

Status: **P6-B RECOVERY COMPLETE. No code change was needed; no port was made.**
Worktree `CryptoVIT-unified`, branch `feature/cryptovit-unified`, HEAD `eea10c4`.
No commit, no push, no training, no cipher change, no checkpoint change.
This record is appended to the plan. The plan text above is not replaced or
edited.

What happened:

1. The earlier builder report said P6-B was implemented on
   `feature/cryptovit-review-demo` at `b5f6392` instead of this branch. That
   report came from an inventory of the original worktree only.
2. The authorized worktree already held a complete P6-B implementation dated
   2026-12-18, with `P6B_KEY_CONDITIONING_REMEDIATION_REPORT.md`,
   `P6B_KEY_CONTRACT_REPORT.md`, `P6B_VALIDATION_RESULTS.md`,
   `P6_INDEPENDENT_AUDIT_REPORT.md` and this plan.
3. `P6_INDEPENDENT_AUDIT_REPORT.md` and the authoritative
   `UNIFIED_INTEGRATION_PLAN.md` were therefore never missing; they are untracked
   files in this worktree (`9092fc5f...` and `66d9ca88...`). The
   `UNIFIED_INTEGRATION_PLAN.md` that was created in the original worktree is an
   incomplete duplicate and is **not** authoritative.
4. The original worktree also holds a second, divergent P6-B implementation.
   It imports `cryptovit.encryption.key_schedule`, which does not exist on this
   branch. Copying it here would raise `ModuleNotFoundError` and would overwrite
   tested unified behaviour (`KeyConditioning`, `key_conditions.py`, the F2
   pipeline fix, the manifest fingerprint gate).
5. Decision: keep the unified P6-B implementation as the only implementation.
   Port nothing. The original copy is preserved outside both worktrees in
   `CryptoVIT-p6b-recovery/` with 29 verified hashes and a 412-line patch, so no
   work is lost.

Recovery verification:

- Independent audit harness, re-implementing the derivation from the
  specification: 122 checks, 0 failed (roots, determinism, domain separation,
  rejection, model contract, manifest binding, image/key correspondence under
  shuffling, exposure scan).
- Focused P6-B and key-contract tests: 93 passed, 0 failed.
- Cipher, model, trainer and provenance regression set: 337 passed, 0 failed.
- Full suite: 680 tests, 668 passed, 12 failed. The 12 are the known
  `medmnist` environment failures (11 `ModuleNotFoundError`, 1 cascade), the same
  cause as the pre-P6-B baseline.
- Preservation: 29 of 29 copies match their sources; both worktrees unchanged
  in tracked content.

Records: `P6B_RECOVERY_REPORT.md`, `P6B_KEY_DERIVATION_AUDIT.md`,
`P6B_RECOVERY_VALIDATION_RESULTS.md`.

Open items: no independent QA agent tool is available in this environment (own
harness plus existing suite used instead); DermaMNIST 224 px checkpoint still
absent; `medmnist` still absent; historical weights need a new run for canonical
conditioning; `scripts/evaluate_ciphertext_diagnostic.py` still uses the legacy
raw-tensor contract.

P6-B recovery stops here. Publication and P7 wait for explicit owner approval.

---

## 10. P7 completion record (added 2026-12-29)

Status: **P7 COMPLETE — review gate reached; P8 not started.**
Worktree `CryptoVIT-unified`, branch `feature/cryptovit-unified`. No training, no
checkpoint regeneration, no dataset generation, no dashboard work and no cipher
change.

Delivered:

- `src/cryptovit/inference/pipeline.py`: `privacy_mode` (`ciphertext_only`
  default, `server_encrypts` explicit), strict variant resolution with no silent
  substitution, facade encryption, explicit key-binding metadata for correct /
  wrong / unseen / unverified conditions, `ciphertext_authenticated: false`,
  optional sidecar provenance check, and the shared prediction schema.
- `api/main.py`: unified routes `/health`, `/model_info`, `/schemes`,
  `/experiments`, `/experiments/{name}`, `/encrypt` (JSON superset plus
  `raw=true` PNG), `/decrypt`, `/predict_plaintext`, `/predict_ciphertext`,
  `/predict` (alias, `encrypt_first` default false), `/compare`, `/results`,
  `/metrics`. Input validation, 4xx client errors, generic 500 errors, no raw
  key or full key hash in responses or logs.
- Tests: updated `test_api.py`, `test_api_medical.py` and the API path of
  `test_encryption_scheme_block.py` to the new contract with no test deleted;
  added `test_api_privacy_modes.py`, `test_api_schemas.py`, `test_secret_leak.py`
  and `test_api_workflow.py` (real demo fixture plus saved state dict, no
  training).
- Docs: `docs/API.md`, README API section, `P7_IMPLEMENTATION_REPORT.md`,
  `P7_VALIDATION_RESULTS.md`.

Validation: full suite 704 tests, 0 failures, 0 errors, 0 skipped (isolation
environment with declared dependencies and `medmnist` installed in the worktree
`.venv`); P2-P6 regression set 471 tests, 0 failures; live uvicorn QA 52 checks
per privacy mode, 0 failed. QA was performed with an independent HTTP-only
harness because this environment exposes no coding/QA subagent tool.

P7 stops at the review gate. P8 is not started.

---

## 11. P8 completion record (added 2026-12-29)

Status: **P8 COMPLETE — CI and packaging reviewed, tested, and pushed.**
Worktree `CryptoVIT-unified`, branch `feature/cryptovit-unified`.

Delivered:

- `.github/workflows/ci.yml`: updated CI workflow with `medmnist` install,
  YAML validation step, branch name fix; matrix `os: [ubuntu-latest, windows-latest]`,
  `python-version: ["3.10", "3.12"]`; lint (`ruff check`, `ruff format --check`);
  test (`pytest`) with `CRYPTOVIT_DEVICE: cpu`.
- `P8_IMPLEMENTATION_REPORT.md`: detailed evidence of dependency reproducibility,
  CI validation, test results, lint/format checks, and acceptance mapping.
- `P8_VALIDATION_RESULTS.md`: per-decision validation outputs, per-check
  outcomes, and open items carry-forward.

Validation: full suite 704 tests, 0 failures, 0 errors, 0 skipped; P2-P6 regression
471 tests, 0 failures; ruff check/format both pass; CI YAML valid; documented test
command works on clean checkout.

Acceptance criteria all met (see P8_VALIDATION_RESULTS.md table).

P8 stops at the review gate. P9 is not started.

### P8 closure addendum (added 2026-12-30)

P8 independent audit was CONDITIONAL PASS pending actual GitHub Actions runs.
The workflow was run and fixed through three pushes:

- run 52579900725 (`4a3c094`): failure at Lint on all four jobs because ruff
  0.17 formats Python code blocks in Markdown; fixed in `ce4bd38`;
- run 52749947350 (`ce4bd38`): Ubuntu tests failed `test_trainer_provenance`
  because `glob("*.pt")` could select `last.pt` without a sidecar; fixed in
  `496957d`;
- run 52750797111 (`496957d`): **success**, all four jobs pass — ubuntu-latest
  and windows-latest, Python 3.10 and 3.12. Job IDs: 163266954471,
  163266954153, 163266954254, 163266953652. Clean-runner logs show 702 passed,
  2 skipped (explicitly marked optional artefact-gated checkpoint tests).

**P8 closure verdict: PASS.** Evidence is recorded in
`P8_VALIDATION_RESULTS.md` section 7 and `P9_IMPLEMENTATION_REPORT.md` section 1.

---

## 12. P9 completion record (added 2026-12-30)

Status: **P9 COMPLETE — end-to-end backend verified and documentation updated.**
Worktree `CryptoVIT-unified`, branch `feature/cryptovit-unified`.

Delivered:

- Backend prediction and compare responses now report `provenance_verified` and
  explicit `warnings` for untrained models or checkpoints without a verified
  provenance sidecar; API tests cover the fields (`d292ef9`).
- `docs/UNIFIED_README.md` added; `README.md` and `docs/API.md` updated for the
  unified branch and P9 workflow guidance.
- Demo audit documents archived read-only under `docs/archive/audits/` with
  SHA-256 records; `.gitattributes` preserves their original bytes (`e58e66f`).
- `P9_IMPLEMENTATION_REPORT.md` and `P9_VALIDATION_RESULTS.md` record evidence.

Validation: full suite 704 passed; P2–P8 regression 471 passed; ruff check and
format pass (163 files); live HTTP QA 93 checks on the default ciphertext-only
server and 22 checks on a server with a read-only validated Standard ViT
checkpoint and `server_encrypts` mode, both 0 failures; server log scans found
0 key matches. No validated canonical CryptoViT variant D checkpoint exists in
the unified worktree; the API reports this explicitly and uses no substitution.

Research integrity preserved: no training, dataset generation, checkpoint
modification, cipher change or original-worktree change. P9 stops at the review
gate; no P10/training/frontend work started.
