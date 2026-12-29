# P6-B — VALIDATION RESULTS

Date: 2026-12-18. Worktree `CryptoVIT-unified`, branch `feature/cryptovit-unified`,
HEAD `eea10c4`. Python `CryptoVIT/.venv/Scripts/python.exe` 3.11.9,
torch 2.5.1+cu121, CUDA available (RTX 2050).

All commands ran from `CryptoVIT-unified`. `PYTHONPATH="$(pwd)/src"`.
No training, no epoch, no optimizer run except the single-step unit tests.
No dataset generation, no download, no dependency install, no commit.

---

## 1. Preflight (VERIFIED)

| Check | Value |
|---|---|
| Unified branch | `feature/cryptovit-unified` |
| Unified HEAD | `eea10c4` |
| Unified staged | 0 |
| Unified tracked modified at start | 6 (the P6 files) |
| Unified untracked at start | 56 |
| Original branch | `feature/cryptovit-review-demo` |
| Original HEAD | `b5f6392` |
| Original status | 23 modified, 35 untracked, 0 staged |
| Original diff SHA-256 | `58388788930e372cd0efc86ae6c31854db67e0244a81a9987b9c5150f2cb5a5b` |
| Original cached diff | empty |
| Preservation snapshot | 35/35 manifest rows match, 0 mismatches, 0 missing |

Cipher files inspected: `encryption/key_generator.py`, `encryption/encrypt.py`,
`encryption/block_scheme.py`, `crypto/chaos_v3/key_schedule.py`,
`crypto/facade.py`, `crypto/streams.py`, `crypto/adapters.py`.
None was changed.

---

## 2. Focused tests

Command:

```
PYTHONPATH="$(pwd)/src" "$PY" -m pytest -q --tb=short -p no:cacheprovider \
  tests/unit/test_api.py::test_predict_ciphertext_needs_no_key \
  tests/unit/test_key_conditioning.py \
  tests/unit/test_inference_key_contract.py
```

Result: **45 passed, 0 failed** (1 updated API contract test + 44 new P6-B tests).

Earlier focused run (before the API test update):

```
tests/unit/test_key_conditioning.py tests/unit/test_inference_key_contract.py \
tests/unit/test_cryptovit_key_contract.py tests/unit/test_model_contract.py \
tests/unit/test_precomputed_encrypted.py tests/unit/test_trainer_key_embedding.py \
tests/unit/test_models.py tests/unit/test_input_specs.py
```

Result after fixes: all passed (only the old `/predict_ciphertext` expectation
failed in the full run and was corrected to the F2 contract).

### What the new P6-B tests cover

Key derivation:

- deterministic same key for `v1`, `v2`, `block2`, `block8`, `cv_chaos_v3`;
- `(1, 256)` float32, bounded values, formula recomputed independently;
- distinct valid keys give distinct embeddings;
- `str` and UTF-8 bytes agree;
- schedule roots equal the established cipher hashes and `derive_root`;
- scheme is bound into the representation;
- empty and whitespace-only keys rejected (all helpers);
- unsupported key types rejected;
- malformed scheme, dimensions, fingerprints and conditioning fields rejected;
- conditioning does not contain the raw key in `repr`;
- expected ciphertext fingerprint mismatch rejected;
- legacy embedding is separate and also rejects blank keys.

Key contract:

- required accepts `KeyConditioning`, rejects raw tensor, `None`, wrong type,
  wrong width, wrong batch;
- optional legacy still runs without key and accepts raw tensors;
- Standard ViT has no key argument;
- registry and model selection distinguish legacy vs research families.

Training and batches:

- dataset creates each sample's conditioning from its actual encryption key;
- ciphertext decrypts with its key and not with the other key;
- dataset rejects a key that does not match the manifest fingerprint;
- collate preserves per-sample order and multiple keys;
- batched per-sample keys equal single-image calls; no leakage;
- gradients flow through both key-MLP layers with bound conditioning;
- trainer passes matching conditioning for 4 samples alternating two keys and
  updates the key-MLP weights;
- device handling on CPU, and on CUDA when available.

Evaluation semantics:

- correct, wrong and unseen roles use actual key fingerprints;
- unseen key is not in the training fingerprint set;
- arbitrary tensors/embeddings/conditioning objects/None are rejected as input
  to `make_key_condition`;
- tampered conditioning and wrong key fail key-bound verification.

Inference:

- variant D is built with `key_contract="required"`;
- missing, empty and whitespace keys raise with "no fallback";
- training key is not used; a request key works;
- expected fingerprint is checked;
- `predict_encrypted(..., key=None, variant="D", encrypt_first=False)` fails
  before inference.

---

## 3. Full suite

Command:

```
PYTHONPATH="$(pwd)/src" "$PY" -m pytest -q --tb=no -p no:cacheprovider \
  --junit-xml=<junit>
```

Counts read from the JUnit XML:

| Metric | Value |
|---|---|
| Tests | **680** |
| Failures | **12** |
| Errors | 0 |
| Skipped | 0 |
| Exit code | 1 |

Difference from P6: 680 - 636 = **+44 tests**, same 12 failures.

The 12 failures are the known `medmnist` environment failures (decision D3):

| Module | Failures |
|---|---|
| `test_api_medical.py` | 5 |
| `test_medical_smoke.py` | 4 |
| `test_medmix_dataset.py` | 1 |
| `test_medmnist_dataset.py` | 1 |
| `test_encryption_scheme_block.py` (API path) | 1 |

No new failure remains. The only P6-B-caused failure was
`test_api.py::test_predict_ciphertext_needs_no_key`, which asserted the old
training-key fallback. It now asserts the explicit F2 rejection and passes. No
API code was changed; mission prohibits P7/API work.

---

## 4. Provenance and real artifact checks (VERIFIED)

```
PYTHONPATH="$(pwd)/src" "$PY" -m cryptovit.evaluation.provenance \
  --experiments-root ../CryptoVIT/experiments --output-root provenance --verify
```

Output: `verified 13 sidecars, 0 failed`, exit 0.

Live check output (no raw key printed):

```
load legacy contract: optional 3042634 37 {'missing_keys': [], 'unexpected_keys': []}
strict-contract load: required (2, 10) True
params strict: 3042634
protocol fingerprint matches manifest: True
v3 root matches derive_root: True
conditioning bound to protocol fingerprint: True (1, 256)
```

Meaning:

- the fixed-key checkpoint loads strictly under the legacy contract;
- the same state dict loads strictly into a `key_contract="required"` rebuild
  with 3,042,634 parameters;
- forward with a `KeyConditioning` returns finite `(2, 10)` logits;
- the documented protocol key reproduces the recorded 16-hex fingerprint in
  the provenance sidecar (the raw key is not shown or stored);
- `cv_chaos_v3` root equals the existing `derive_root` function;
- `derive_key_conditioning(..., expected_fingerprint=recorded)` succeeds.

---

## 5. Regression and preservation checks (VERIFIED)

| Check | Before | After | Verdict |
|---|---|---|---|
| Original HEAD / branch | `b5f6392` / `feature/cryptovit-review-demo` | same | unchanged |
| Original status | 23 M, 35 ??, 0 staged | same | unchanged |
| Original diff SHA-256 | `58388788930e372c…` | same | unchanged |
| Original cached diff | empty | empty | unchanged |
| Snapshot manifest rows | 35/35 match | 35/35 match, 0 missing | unchanged |
| Unified branch / HEAD | `feature/cryptovit-unified` / `eea10c4` | same | unchanged |
| Unified staged | 0 | 0 | unchanged |
| `.pt` files | 13 hashes verified by sidecars | 13 verified, no writes | unchanged |
| Cipher files | - | untouched | unchanged |
| Standard ViT | - | untouched | unchanged |
| S2 pilot and data | read-only/absent | untouched | unchanged |

Unified tree after P6-B: branch `feature/cryptovit-unified`, HEAD `eea10c4`,
staged 0, 10 tracked modified, 64 untracked entries (includes the P6-B new files
and reports). Nothing committed or pushed.

Modified tracked files after P6-B:

```
configs/dermamnist.yaml
configs/medmix.yaml
src/cryptovit/datasets/__init__.py
src/cryptovit/evaluation/__init__.py
src/cryptovit/inference/pipeline.py
src/cryptovit/models/__init__.py
src/cryptovit/models/cryptovit.py
src/cryptovit/models/positional_encoding.py
src/cryptovit/training/trainer.py
tests/unit/test_api.py
```

New P6-B files among the untracked entries:

```
src/cryptovit/models/key_conditioning.py
src/cryptovit/evaluation/key_conditions.py
tests/unit/test_key_conditioning.py
tests/unit/test_inference_key_contract.py
P6B_KEY_CONDITIONING_REMEDIATION_REPORT.md
P6B_KEY_CONTRACT_REPORT.md
P6B_VALIDATION_RESULTS.md
```

Other modified untracked P6/P4 files: `models/registry.py`,
`evaluation/provenance.py`, `evaluation/batch_compat.py`,
`datasets/precomputed_encrypted.py`, `scripts/train_cryptovit.py`.

---

## 6. Commands not run, and why

- No training or model quality run: prohibited; P6-B is a contract correction.
- No dataset generation, download or `medmnist` install: prohibited; decision D3.
- No P7 API implementation, P8 CI, P9 documentation or dashboard work.
- No commit, push, merge, rebase, reset, clean or branch switch.

---

## 7. Verdict

| Criterion | Result |
|---|---|
| F1 binding | MET for strict research path |
| F2 missing-key inference fallback | MET: removed; explicit error |
| F3 cipher-schedule derivation | MET: scheme roots reused; domain separated |
| F4 empty/whitespace keys | MET: rejected |
| New P6-B tests | 44 passed, 0 failed |
| Full suite | 680 tests, 12 known `medmnist` failures, 0 errors, 0 skipped |
| Provenance sidecars | 13 checked, 0 failed |
| Real checkpoint strict load | MET under legacy and required contracts |
| Encryption regression | None; cipher files untouched |
| Original tree and snapshot | Unchanged |
| P7 started | No |

P6-B stops at the review gate. P7 needs explicit owner approval.
