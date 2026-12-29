# UNIFIED BRANCH AUDIT

Status: read-only audit. No source file, configuration, dataset, checkpoint, test or API
was changed. No training was started. Nothing was committed or pushed.

Audit date: 2026-12-12
Auditor environment: Windows, Git Bash, Python 3.11.9, PyTorch 2.5.1+cu121, CUDA available
(NVIDIA RTX 2050, 4096 MiB).

---

## 1. Method

Every statement below comes from repository inspection or a read-only probe. There are no
assumptions about what a file "probably" contains.

| Step | Command / tool | Result |
|---|---|---|
| Branch and working-tree state | `git status --porcelain=v1 -b`, `git branch -vv` | see section 2 |
| Exact commit references | `git rev-parse`, `git rev-list --left-right --count` | see section 2 |
| File inventory per branch | `git ls-tree -r --name-only` | see section 4 |
| Source reading | direct file reads of both trees | sections 4 and 5 |
| Cipher compatibility probe | same key and random image through both `encrypt()` implementations | section 6.1 |
| Model geometry probe | instantiate both model families and forward a batch | section 6.2 |
| Test suites | `pytest -q` on both trees, same interpreter | section 7 |

The `ananjan` branch was read from a detached temporary worktree at
`C:/Users/User/AppData/Local/Temp/cv-ananjan-audit` (at `eea10c4`). The user's main
working tree was never switched, reset or cleaned. The temporary worktree can be removed
with `git worktree remove --force C:/Users/User/AppData/Local/Temp/cv-ananjan-audit`.

---

## 2. Git state (measured)

| Item | Value |
|---|---|
| Current branch of the main worktree | `feature/cryptovit-review-demo` |
| Current HEAD | `b5f63921ca421e7fb5856db1d97857d3b933e305` |
| `origin/feature/cryptovit-review-demo` | `b5f6392` (identical to HEAD) |
| `origin/ananjan` | `eea10c49d92e600fd63f37377cb1068f6dd9da11` |
| Local branch `ananjan` | does not exist (remote-only) |
| Merge base | `8000df8755926557159a7a520197b6e8d4d44959` |
| Divergence | `ananjan` 44 commits ahead / demo 3 commits ahead of the merge base |
| Commits unique to demo | `e830ee0`, `47fc0d1`, `b5f6392` |
| Stashes | none |
| Other worktrees before this task | none |

The two branches share no commit after `8000df8`. `ananjan` does not contain the demo
branch's three commits, and the demo branch does not contain any of the 44 `ananjan`
commits. This is a true divergence, not a fast-forward.

### 2.1 Uncommitted state of the main worktree

| Kind | Count | Contents |
|---|---|---|
| Modified tracked files | 23 | see below |
| Staged changes | 0 | nothing staged |
| Untracked files | 87 | inside 34 top-level entries |

Modified tracked files: `DASHBOARD_REVIEW_GUIDE.md`, `README.md`, `api/main.py`,
`configs/base.yaml`, `dashboard/app.py`, `dashboard/state_helpers.py`, `pytest.ini`,
`scripts/run_ablation.py`, `scripts/train_review_baseline.py`,
`src/cryptovit/datasets/__init__.py`, `src/cryptovit/encryption/__init__.py`,
`src/cryptovit/encryption/diffusion.py`, `src/cryptovit/encryption/dna.py`,
`src/cryptovit/encryption/encrypt.py`, `src/cryptovit/encryption/permutation.py`,
`src/cryptovit/evaluation/metrics.py`, `src/cryptovit/evaluation/security_metrics.py`,
`src/cryptovit/models/cryptovit.py`, `src/cryptovit/models/positional_encoding.py`,
`src/cryptovit/training/trainer.py`, `tests/unit/test_api_endpoints.py`,
`tests/unit/test_dashboard_state.py`, `tests/unit/test_encryption.py`.

Note: the task text reported 24 uncommitted changes. The measured number is 23 modified
tracked files plus 87 untracked files.

### 2.2 The Phase 3 / S1 / S2 work is uncommitted

The complete Phase 3 work exists only as untracked files in the main worktree. It is not
in any commit, on any branch, local or remote:

- `CRYPTO_VIT_PHASE3_ARCHITECTURE_PROPOSAL.md`
- `CRYPTO_VIT_POST_IMPLEMENTATION_AUDIT.md`
- `configs/phase3_kca.yaml`
- `src/cryptovit/encryption/hyperchaotic.py` (S0 generator)
- `src/cryptovit/encryption/key_schedule.py` (S1 key schedule)
- `src/cryptovit/encryption/transform_v3.py` (S1 `cv_chaos_v3` transform)
- `src/cryptovit/datasets/precomputed_encrypted.py`
- `scripts/generate_encrypted_cifar.py`, `scripts/generate_encrypted_v3.py`,
  `scripts/phase3_verify_encryption.py`, `scripts/verify_generator.py`,
  `scripts/train_cryptovit.py`, `scripts/evaluate_ciphertext_diagnostic.py`,
  `scripts/check_decrypt_then_classify.py`, `scripts/train_controlled_improvement.py`
- nine untracked test modules
- `experiments/cryptovit_phase3_20261115/` (plan, gate evidence, probe JSON)
- `data/encrypted/phase3_pilot_v3/` (191 MB, 7,200 ciphertexts)

Consequence for integration: the source of truth for Phase 3 is the working tree, not a
Git object. Any port must copy from the working tree, and the copy must be verified by
hash. Losing this working tree would lose the Phase 3 code.

---

## 3. What each branch actually is

`ananjan` is a medical-imaging research branch. It changes the target dataset from CIFAR-10
to DermaMNIST and MedMix (nine MedMNIST sets, 56 classes), adds two encryption schemes
(`v2`, `block<B>`), trains seven DermaMNIST model variants, adds a security and attack
analysis, a resumable trainer, thermal guards, a FastAPI service, a Streamlit demo,
29 test modules and a CI workflow. It removes all code comments and docstrings.

`feature/cryptovit-review-demo` is the original research direction. It keeps CIFAR-10 at
96x96, keeps the hyperchaotic generator and the S1 key schedule, and adds the Phase 3
design: a key schedule with a per-image nonce, a patch-level transform `cv_chaos_v3`, a
3,042,634-parameter CryptoViT checkpoint at 32.79% encrypted-test accuracy, an audit that
shows the key-conditioning mechanism does not work, and a pre-registered plan for a
replacement architecture (KC-AViT-F, adaLN-Zero FiLM).

The two branches answer different questions and their numbers are not comparable:

| Aspect | `ananjan` | `feature/cryptovit-review-demo` |
|---|---|---|
| Dataset | DermaMNIST, MedMix (28 px source, 224 px model input) | CIFAR-10 (32 px source, 96 px model input) |
| Best plaintext baseline | DermaMNIST balanced accuracy 53.3% | CIFAR-10 accuracy 69.11% (Standard ViT, 96x96) |
| Encrypted-domain result | block2 D: 54.9% balanced accuracy on DermaMNIST | fixed-key CryptoViT: 32.79% accuracy on CIFAR-10 |
| Key conditioning | not tested as a mechanism | tested and measured ineffective |
| Encryption | v1, v2, block<B>, all reversible, no nonce | v1 (same math) plus `cv_chaos_v3` with per-image nonce |
| Security analysis | NPCR/UACI/entropy/correlation plus a known-plaintext attack | generator verification (Lyapunov spectrum, limit cycle), cipher analysis |
| Model input | 224x224, patch 16, 192-d, depth 6 | 96x96, patch 16, 96-d, depth 4 |

---

## 4. Component inventory

Legend for "Reuse": **Direct** = copy without change; **Adapt** = small interface change;
**Redesign** = new code, keep the idea; **Keep** = already on the base branch, keep as is.

### 4.1 Dataset layer

| Component | Branch | Files | Status | Dependencies | Reuse | Conflict |
|---|---|---|---|---|---|---|
| CIFAR-10/100 loader, split indices, transforms, stats | ananjan (also demo) | `datasets/cifar_dataset.py` | working, tested | torchvision, omegaconf | Keep | `get_split_indices` exists only on ananjan |
| MedMNIST adapter and splits | ananjan | `datasets/medmnist_dataset.py` | working, 12 tests need `medmnist` | `medmnist>=3.0` (not installed) | Adapt | new dataset names in `configs` validation |
| MedMix 9-domain, 56-class mix | ananjan | `datasets/medmix_dataset.py` | working, tested | medmnist | Adapt | domain label space must not be merged with CIFAR |
| Encrypted dataset (online/precomputed), encrypted stats | ananjan | `datasets/encrypted_dataset.py` | working | `encrypt(scheme=...)` | Adapt | demo has a different class of the same name |
| Precomputed manifest dataset | demo (untracked) | `datasets/precomputed_encrypted.py` | working, tested | manifest JSON | Port | assumes 96x96 and `key_embedding_ring` |
| Dataset package exports | both | `datasets/__init__.py` | divergent | - | Adapt | C-07 |

### 4.2 Encryption layer

| Component | Branch | Files | Status | Reuse | Conflict |
|---|---|---|---|---|---|
| `v1` per-pixel permutation + DNA diffusion + chain XOR | both | `encryption/{encrypt,permutation,diffusion,dna}.py` | working, byte-identical output on both branches (section 6.1) | Keep ananjan | C-01 (signature) |
| `v2` per-channel streams | ananjan | `encryption/encrypt.py`, `key_generator.py` | working, tested | Keep | - |
| `block<B>` shuffle/invert scheme | ananjan | `encryption/block_scheme.py` | working, tested, known-plaintext broken | Keep, label as insecure | - |
| Legacy 4-D generator | both | `chaotic_map.py` (ananjan, demo) | working, documented as a stable limit cycle | Keep ananjan | C-02 |
| S0 generator `cv_chaos_v3` | demo (untracked) | `encryption/hyperchaotic.py` | working, 27 tests, gate evidence | Port | C-02 (name/API) |
| S1 key schedule | demo (untracked) | `encryption/key_schedule.py` | working, 39 tests, golden vectors | Port | none (new) |
| S1 transform `cv_chaos_v3` | demo (untracked) | `encryption/transform_v3.py` | working, 27 tests, invertible | Port | C-03 (geometry fixed at 96x96) |
| Encryption package exports | both | `encryption/__init__.py` | divergent | Adapt | C-01 |

### 4.3 Models

| Component | Branch | Files | Status | Measured size | Reuse |
|---|---|---|---|---|---|
| ViT trunk, blocks, attention, MLP, DropPath | ananjan (demo has a longer variant with keyed PE helpers) | `models/vit.py` | working | 2,856,583 params at 224/16/192-d/6L, 7 classes | Keep ananjan |
| `PatchEmbedding`, `StandardPatchEmbedding`, `CryptoPatchEmbedding` | ananjan | `models/patch_embedding.py` | working | - | Keep |
| `KeyAwarePositionalEncoding` | ananjan and demo | `models/positional_encoding.py` | working | key MLP 978,656 params | Keep, do not extend |
| `CryptoViT` | ananjan and demo | `models/cryptovit.py` | working, two different key contracts | 3,042,634 params at 96/16/96-d/4L | Adapt (C-04) |
| KC-AViT-F (adaLN-Zero FiLM) | demo (design only) | `CRYPTO_VIT_PHASE3_ARCHITECTURE_PROPOSAL.md` | not implemented, spec with exact parameter budget 774,834 | - | Redesign later |

### 4.4 Training and experiment management

| Component | Branch | Files | Status | Reuse |
|---|---|---|---|---|
| Trainer, AMP, grad clip, checkpointing | both, divergent | `training/trainer.py` | working | Keep ananjan |
| Resumable training and resume tests | ananjan | `trainer.py`, `tests/unit/test_trainer_resume.py` | working | Keep |
| Key-embedding training path | ananjan and demo | `trainer.py`, `scripts/train_cryptovit.py` | working | Keep ananjan, port demo script as an experiment entry point |
| Thermal guard / emergency pause | ananjan | `scripts/thermal_guard.py`, `scripts/emergency_pause.py` | working | Keep |
| Ablation driver | both, divergent | `scripts/run_ablation.py` | working (demo version writes variant checkpoints) | Adapt |
| Dataset generation for encrypted CIFAR | both, divergent | `scripts/generate_encrypted_cifar.py` (many-branch scheme set) vs demo (fixed key set) | working | Port demo version as one driver, keep ananjan flags |

### 4.5 Evaluation and security analysis

| Component | Branch | Files | Status | Reuse | Notes |
|---|---|---|---|---|---|
| Accuracy, per-class, macro AUC, balanced accuracy | both | `evaluation/metrics.py` | working | Keep ananjan | demo adds balanced-accuracy selection |
| Security metrics (entropy, NPCR, UACI, correlation, key sensitivity, timing) | both | `evaluation/security_metrics.py` | working | Keep ananjan | demo signature adds `key=`/`encrypt_fn=` hooks |
| Attack analysis (known-plaintext recovery) | ananjan | `evaluation/attacks.py` | working | Keep | only tests `block<B>` |
| Generator verification (Lyapunov spectrum, Poincare returns, cross-key correlation) | demo (untracked) | `scripts/phase3_verify_encryption.py`, `scripts/verify_generator.py` | working, gate evidence in `experiments/cryptovit_phase3_20261115/generator_verification.json` | Port | critical evidence, keep |
| Results summariser | ananjan | `scripts/summarize_results.py` | working | Keep | reads `result_*.json` |

### 4.6 Inference, API and dashboard

| Component | Branch | Files | Status | Reuse | Conflict |
|---|---|---|---|---|---|
| Shared inference service | ananjan | `inference/pipeline.py` | working | Keep and extend | demo has no service; logic lives in `api/main.py` |
| FastAPI app | both, very different | `api/main.py` | working, tests pass | Adapt | C-05, C-06 |
| Streamlit dashboard | both, different | `dashboard/app.py` (+ `state_helpers.py`, `sample_data.py` on demo) | working | Redesign later | C-08 |
| Client demo script | ananjan | `scripts/client_demo.py` | working | Keep | - |

### 4.7 Tests, CI, packaging

| Component | Branch | Status | Notes |
|---|---|---|---|
| ananjan test kit | ananjan | 29 modules, 271 collected | 12 fail only because `medmnist` is missing |
| demo test kit | demo working tree | 307 collected and passing | 85 committed at `b5f6392`, 222 from untracked modules |
| CI workflow | ananjan only | `.github/workflows/ci.yml`, ruff + pytest, Linux and Windows, Py 3.10 and 3.12 | demo has none |
| `pyproject.toml` | ananjan only | setuptools, extras `dev`/`api`/`dashboard`, ruff config, pytest config | demo uses `pytest.ini` and `setup.cfg` |
| Dependency gap | shared `.venv` | `medmnist` is not installed | 12 ananjan tests cannot run |

### 4.8 Documentation and evidence

| Item | Branch | Content |
|---|---|---|
| `docs/RESULTS.md` | ananjan | 7 DermaMNIST rows, per-class sensitivity, generated by script |
| `docs/SECURITY.md` | ananjan | entropy, correlation, NPCR/UACI, histogram distance |
| `docs/ATTACKS.md` | ananjan | known-plaintext results, key binding |
| `docs/TRAINING_LOG.md`, `docs/REVIEW_GUIDE.md` | ananjan | run log, review script with honest limitations |
| `BASELINE_TRAINING_AUDIT.md`, `CRYPTOVIT_EXISTING_IMPLEMENTATION_AUDIT.md`, `DASHBOARD_REVIEW_GUIDE.md` | demo | baseline and implementation audits |
| `CRYPTO_VIT_POST_IMPLEMENTATION_AUDIT.md` | demo (untracked) | verification of the fixed-key checkpoint and the generator |
| `CRYPTO_VIT_PHASE3_ARCHITECTURE_PROPOSAL.md` | demo (untracked) | 782 lines: cipher analysis, seven conditioning options, pre-registered gates |
| `experiments/cryptovit_phase3_20261115/*.md` | demo (untracked) | plan (95 KB), encryption decision, S2 pilot report, state record |

---

## 5. Interface conflicts

These are the places where a blind file merge would break the build or, worse, silently
change results.

**C-01 `encrypt()` signature and return value.**
- ananjan: `encrypt(image, key, transient_steps=1000, scheme="v1") -> (array, meta)`,
  `meta = {"shape", "key_hash", "scheme"}`.
- demo: `encrypt(image, key, transient_steps=1000) -> (array, meta)`, `meta = {"shape"}`,
  no `scheme` parameter, no `key_hash`.
- Both compute identical ciphertext for `v1` (section 6.1). The ananjan signature is a
  strict superset except for one detail: `meta` gained keys, which is additive and safe.

**C-02 Two 4-D generators with different APIs and different evidence.**
- ananjan `chaotic_map.HyperchaosSystem`: `generate`, `byte_stream`, `generate_permutation`,
  `generate_uniform`, `sensitivity_test`.
- demo `hyperchaotic`: module-level `derivatives`, `jacobian`, `integrate_states`,
  `map_ic`, `sample_to_byte`, `byte_stream`, `GeneratorDivergenceError`, plus key-fixed
  stream roles. It is the same ODE, verified to be a stable limit cycle.
- Name collision risk: `cryptovit.encryption.hyperchaotic` vs `.chaotic_map`.

**C-03 Geometry.**
- `cv_chaos_v3` is fixed to 96x96x3 with 16x16 patches (36 patches). It rejects other
  shapes by design.
- The ananjan pipeline feeds 224x224 (upsampled 28 px MedMNIST) or 96x96 (CIFAR).
- No shared code path may assume one geometry. An explicit `InputSpec` is required.

**C-04 `CryptoViT` key contract.**
- ananjan `forward(x, key_embedding=None)` allows `None` and falls back to positional
  encoding only. `build_cryptovit` has no `patch_embedding_cls`.
- demo `forward` calls `pos_encoding.validate_key_embedding()` and raises `ValueError`
  when the key is missing; `build_cryptovit` accepts `patch_embedding_cls`.
- Parameter names and shapes are the same, so a demo checkpoint may load into the ananjan
  class. That must be verified per checkpoint, not assumed.

**C-05 `/encrypt` response type.**
- ananjan: PNG bytes plus `X-Encryption-KeyHash` header; key defaults to a research key.
- demo: JSON with base64 PNG and metrics; key is a required form field; blank keys are
  rejected with HTTP 400.

**C-06 `/predict` semantics.**
- ananjan: server encrypts the upload (`encrypt_first=True` by default), then classifies.
  It also offers `/predict_ciphertext`, `/compare`, `/results`.
- demo: ciphertext only, never resizes the input, enforces a 96x96 size and a
  checkpoint key-policy fingerprint, returns 503 when no validated checkpoint exists,
  and `/metrics` returns 410.
- These are different security postures: "the server holds the key" vs "the server never
  sees the key". They must not be merged into one endpoint without an explicit parameter.

**C-07 Dataset package exports.** `datasets/__init__.py` exports different symbols on each
branch. Merging both lists is required, but name-by-name verification is needed because
ananjan adds `get_split_indices`.

**C-08 Dashboard.** Demo: five review tabs plus `state_helpers.py` and `sample_data.py`
(CIFAR-10 samples). ananjan: one page with three steps (upload, encrypt, predict), a model
comparison table and a results table. Neither is a research platform UI.

**C-09 Test module name collision.** `tests/unit/test_security_metrics.py` exists on both
branches with different content. Same for `tests/unit/test_encrypted_dataset.py` and
`tests/unit/test_api.py` vs `test_api_endpoints.py`. Porting must not overwrite either
file.

**C-10 Duplicate test configuration.** `pyproject.toml` (ananjan), `pytest.ini` and
`setup.cfg` (demo). Two sources of truth for `addopts` and `testpaths`.

**C-11 Configuration hazard.** `configs/base.yaml` on both branches and every saved
`experiments/*/config.yaml` record `model.image_size: 224` while the runs used 96. The
training scripts override the value at runtime, and `run_metadata.json` correctly records
96. A config file alone therefore does not describe the run. `configs/phase3_kca.yaml` is
the exception: it pins `image_size: 96` in its own `phase3_dataset` block.

**C-12 Missing dependency.** `medmnist` is declared in ananjan's `pyproject.toml` but is
not installed in the shared `.venv`. Twelve ananjan tests fail because of this, not because
of a code defect.

---

## 6. Measured compatibility probes

### 6.1 Ciphertext equality of `v1`

Random `uint8` image from `numpy.random.default_rng(0)`, key `testkey`, both trees:
`cryptovit.encryption.encrypt(image, "testkey")`, SHA-256 of the ciphertext bytes.

| Shape | demo branch | ananjan | Identical |
|---|---|---|---|
| 28x28x3 | `811d30749b75c3e6` | `811d30749b75c3e6` | yes |
| 96x96x3 | `8c15c326dcab87c3` | `8c15c326dcab87c3` | yes |

Conclusion: `v1` is bit-compatible across the branches. Datasets and checkpoints generated
by one branch remain valid for the other. This is the single most important compatibility
fact in this audit.

### 6.2 Model geometry (ananjan classes, measured params)

| Configuration | Parameters | Forward pass |
|---|---|---|
| `VisionTransformer` 224x224, patch 16, 192-d, depth 6, 7 classes | 2,856,583 | (2, 7) |
| `VisionTransformer` 96x96, patch 16, 96-d, depth 4, 10 classes | 525,994 | (2, 10) |
| `CryptoViT` 96x96, patch 16, 96-d, depth 4, 10 classes | 3,042,634 | (2, 10) |
| `VisionTransformer` 28x28, patch 16 | rejected: `image_size (28) must be divisible by patch_size (16)` | - |
| `VisionTransformer` 28x28, patch 4 | built, 7x7 = 49 tokens | - |

Conclusion: the 28 px MedMNIST images cannot go through the 16 px patch embedding. Every
existing ananjan medical run upsamples to 224 px first, which is why its models have 197
tokens. The unified system must make this explicit and must never compare a 96 px token
count with a 224 px token count.

---

## 7. Test results

Both runs used the same interpreter:
`C:/Users/User/OneDrive/Desktop/Capstone Project/CryptoVIT/.venv/Scripts/python.exe`
(Python 3.11.9, torch 2.5.1+cu121).

### 7.1 ananjan (`feature/cryptovit-unified` worktree, `PYTHONPATH=<worktree>/src`)

Command: `python -m pytest -q --tb=no -p no:cacheprovider --junit-xml=...`

| Metric | Value |
|---|---|
| Collected | 271 |
| Passed | 259 |
| Failed | 12 |
| Errors | 0 |
| Exit status | 1 |

All 12 failures share one cause: `ModuleNotFoundError: No module named 'medmnist'`.
Affected modules: `tests/unit/test_api_medical.py` (5), `test_medical_smoke.py` (4
parametrised cases), `test_medmnist_dataset.py` (1), `test_medmix_dataset.py` (1),
`test_encryption_scheme_block.py` (1, through the API).

The package is imported through an editable install that points at the main worktree
(`cryptovit-0.1.0.pth`), so `PYTHONPATH` was set explicitly to make the worktree import
its own source. Without it, the tests would have exercised the demo branch code.

### 7.2 demo branch (main worktree, including uncommitted files)

Command: `python -m pytest -q --tb=no -p no:cacheprovider`

| Metric | Value |
|---|---|
| Passed | 307 |
| Failed | 0 |
| Duration | 126.59 s |

`CRYPTO_VIT_POST_IMPLEMENTATION_AUDIT.md` records 170 passed at `b5f6392`. The difference
is the untracked Phase 3 and Phase 2 test modules, which are present in the working tree
but not committed.

---

## 8. Artifacts that must be preserved

| Path | Size | Content | Branch |
|---|---|---|---|
| `data/encrypted/cryptovit_cifar10_v1/` | 1.6 GB | fixed-key encrypted CIFAR-10, 96 px | demo working tree |
| `data/encrypted/phase3_pilot_v3/` | 191 MB | S2 pilot, 7,200 ciphertexts, 2 keys per split | demo working tree |
| `data/encrypted/smoke_v1/`, `multikey_smoke_v1/` | 43 MB | smoke sets | demo working tree |
| `data/raw/` | remainder of 2.2 GB | CIFAR-10 and MedMNIST raw | shared |
| `experiments/cryptovit_cifar10_fixedkey_20261114/` | - | 32.79% checkpoint, report, diagnostics | demo working tree |
| `experiments/standard_vit_cifar10_improvement_20261024/` | - | 69.11% baseline checkpoint and `split_indices.npz` | demo working tree |
| `experiments/standard_vit_cifar10_full_20261024/`, `review_baseline_.../` | - | earlier baselines | both |
| `experiments/cryptovit_phase3_20261115/` | - | plan, encryption decision, S2 report, gate JSON | demo working tree |
| `experiments/cryptovit_multikey_smoke_20261114/`, `cryptovit_smoke_.../` | - | smoke runs | demo working tree |
| `data/` and `experiments/` as a whole | 2.2 GB + 171 MB | all measured evidence | shared |

The new worktree does not contain `data/` or `experiments/`, because those paths are
ignored and live only in the main worktree. Unified runs must point at them explicitly
(read-only) or copy them. Do not regenerate them.

---

## 9. What is strong on each side

`ananjan` is strong in: a second and third dataset, two extra encryption schemes, seven
trained and measured variants, a quantitative security and attack section, resumable
training with thermal safety, a shared inference service, a CI workflow, and honest
reporting documents.

The demo branch is strong in: a nonce-based patch transform with a formal specification and
golden vectors, a verified generator analysis that overturned the "hyperchaotic" claim, an
independent audit of the key-conditioning failure, a pre-registered experiment design with
explicit gates, and a fixed-key checkpoint whose provenance is recorded.

Neither branch is strong in: comparing the schemes on one dataset and one protocol, key
generalisation (never demonstrated), statistical significance (one seed per row), and
frontend quality.

---

## 10. Open questions for the reviewer

1. Which dataset is the primary scientific target for the unified branch: CIFAR-10 (keeps
   continuity with the Phase 3 pilot and its 96x96 transform) or DermaMNIST/MedMix (keeps
   the medical contribution and its 224x224 models)?
2. Is the unified API allowed to hold the encryption key, or must it stay ciphertext-only
   as on the demo branch? These are different privacy claims.
3. Is installing `medmnist` into the shared virtual environment acceptable, so that the 12
   blocked tests can run?
4. Should Phase 3 code keep the 96x96 geometry as its only domain, or gain a documented
   adapter for 224x224?
5. Are the two encryption families (legacy v1/v2/block and `cv_chaos_v3`) to be presented
   as one comparison table, or kept as separate studies with separate claims?

The proposed answers are in `UNIFIED_ARCHITECTURE.md` and
`UNIFIED_INTEGRATION_PLAN.md`.

## Stage 0 — Evidence Freeze (added 2026-12-12)

This section records what Stage 0 measured and how to read the rest of this audit.

### Status of the Git facts in sections 2 and 7

Re-measured at Stage 0, unchanged:

| Item | Section 2 value | Stage 0 value |
|---|---|---|
| Original branch / HEAD | `feature/cryptovit-review-demo` / `b5f6392` | same |
| Unified branch / HEAD | `feature/cryptovit-unified` / `eea10c4` | same |
| Merge base | `8000df8` | same |
| Original modified / staged / untracked | 23 / 0 / 87 files | same |
| Unified commits since `eea10c4` | 0 | 0 |

Nothing was committed, pushed, stashed, reset or cleaned. The original worktree was not switched.

### Verified facts

- Every file of the Phase 3 work is **untracked** in the original worktree. There is no Git history for S0, S1 or S2.
- All 137 S0/S1 tests pass in the original worktree (307 passed in total, 139.50 s).
- The unified tree runs 271 collected tests: 259 pass, 12 fail because `medmnist` is not installed. One of the 12 reports `KeyError: 'plaintext'`; it is a cascade of the same missing dependency (see `STAGE0_EVIDENCE_FREEZE_REPORT.md`, section 7).
- The ananjan experimental artifacts (DermaMNIST and MedMix checkpoints, `experiments/`, `data/`) are **not in this repository**. The branch ignores both directories and tracks no checkpoint. The numbers in `docs/RESULTS.md` cannot be re-verified from this clone.
- `v1` ciphertext is byte-identical on both branches for the probe inputs already recorded in section 6.1.

### Existing experimental results versus unverified claims

| Result | Status |
|---|---|
| CIFAR-10 plaintext 69.11%, encrypted-domain CryptoViT 32.79% | Existing results with `run_metadata.json` provenance and checkpoint hashes in the original tree. The checkpoints are not in Git. |
| DermaMNIST table in `docs/RESULTS.md` (A 53.3%, v1 B/C/D 19.4/23.9/23.0, block2 53.6/53.0/54.9) | Reported by ananjan; the checkpoints and result JSON are absent, so the values are **unverified** in this clone. |
| MedMix (79,844 test images) and block2 key-recovery claims | Same status: reported, not verifiable here. |
| `cv_chaos_v3` test and gate results | Verified by inspection, by the 137 tests, and by the Stage 0 S2 re-check. Not independently audited. |
| Any cryptographic security or privacy guarantee | **Unsupported.** No scheme in either branch has authentication, a threat model or a reduction. |

### Missing evidence

- Independent S1 code audit and independent S2 audit. Only a design audit exists (`FINAL_DESIGN_AUDIT.md`, approved with conditions).
- Any checkpoint, manifest or result file for the ananjan medical experiments.
- Any Git record of the Phase 3 work.

### Proposed future work (not done in this stage)

- Porting starts only after owner approval. The first step is the additive cipher facade, not a merge.
- The Phase 3 files stay in the original working tree until then.

### Decisions awaiting owner approval

D1 primary benchmark target, D2 default API privacy mode, D3 install `medmnist`, D4 `cv_chaos_v3` at 96 px only, D5 claim structure, D6/D7 test naming. In addition: whether to make a read-only archive copy of the Phase 3 files.

> **Warning.** The Phase 3 files (S0 generator, S1 key schedule and transform, S1 tests, S2 generator, S2 configuration and the S2 pilot dataset) exist **only in the original working tree**. They have not been ported to `feature/cryptovit-unified`. A `git clean` or a lost folder destroys them. Their path, size and SHA-256 are recorded in `STAGE0_ARTIFACT_INVENTORY.csv`.
