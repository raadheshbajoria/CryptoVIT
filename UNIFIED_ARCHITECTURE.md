# UNIFIED ARCHITECTURE

Status: design proposal for review. No source file is changed by this document. It describes
the target structure of `feature/cryptovit-unified`, which is based on `eea10c4`
(`origin/ananjan`).

Companion documents: `UNIFIED_BRANCH_AUDIT.md` (evidence),
`UNIFIED_INTEGRATION_PLAN.md` (order of work), `UNIFIED_RESEARCH_ROADMAP.md` (experiments).

---

## 1. Design principles

1. **Additive first.** The ananjan package stays in place. New capabilities are added as new
   modules and as supersets of existing signatures. No file is renamed without a recorded
   reason, because 271 tests and every saved experiment depend on the current paths.
2. **One behaviour per name.** A scheme name resolves to exactly one implementation. The
   name `v1` means the same bytes on both branches, which is measured, not assumed.
3. **Explicit geometry.** Image size, patch size, token count and normalisation statistics
   are properties of a named input specification, never of a global default.
4. **No silent comparison.** Two runs can only be compared if they share dataset, split,
   resolution, protocol and seed policy. The comparison layer must refuse otherwise.
5. **Learnability is not security.** Accuracy on ciphertext and resistance to attack are
   reported in separate sections with separate language. A reversible or learnable
   transform is never described as secure.
6. **Evidence is immutable.** Saved results, gate JSON, manifests and checkpoints are
   inputs to the unified branch, not files to regenerate.
7. **The UI holds no model logic.** The frontend talks to the inference API only.

---

## 2. Target repository layout

```
src/cryptovit/
  crypto/                      NEW  scheme registry and adapters
    __init__.py                     get_cipher(name), available_schemes()
    base.py                         CipherAdapter and NonceCipherAdapter protocols
    legacy.py                       v1, v2, block<B>  (wraps encryption/*, no math change)
    chaos_v3/                       cv_chaos_v3 family (ported from the demo branch)
      __init__.py
      generator.py                  was encryption/hyperchaotic.py (S0)
      key_schedule.py               was encryption/key_schedule.py (S1)
      transform.py                  was encryption/transform_v3.py (S1)
    reference/
      aes_gcm.py                    NEW  standard cipher for metric comparison only
  encryption/                   KEEP  public home of the cipher math (no rename)
    __init__.py                     re-exports encrypt/decrypt, now scheme-aware
    encrypt.py                      v1/v2/block dispatch (ananjan version)
    permutation.py diffusion.py dna.py chaotic_map.py key_generator.py block_scheme.py
  datasets/
    cifar_dataset.py            KEEP
    medmnist_dataset.py         KEEP
    medmix_dataset.py           KEEP
    encrypted_dataset.py        ADAPT  scheme-aware, unchanged behaviour for v1
    precomputed_encrypted.py    PORT   manifest-backed ciphertext dataset
    specs.py                    NEW    InputSpec registry, no silent resizing
  models/
    vit.py patch_embedding.py positional_encoding.py cryptovit.py   KEEP
    keyed/                       NEW  KC-AViT-F (adaLN-Zero FiLM), later phase
    registry.py                  NEW  name -> builder + checkpoint provenance check
  training/                     KEEP  trainer, resume, thermal hooks
  evaluation/
    metrics.py                  KEEP
    security_metrics.py         KEEP  extended with scheme-agnostic entry point
    attacks.py                  KEEP  plus chaos_v3 attack stubs
    provenance.py               NEW   manifest reader and comparability checks
  inference/pipeline.py         EXTEND  variant registry, input spec per model
  utils/                        KEEP
api/main.py                     MERGE   one service, explicit privacy mode
dashboard/                      REDESIGN in a later task
configs/
  base.yaml                     KEEP but stop storing a misleading image_size
  cifar10_96.yaml               NEW   explicit, matches the demo runs
  cifar10_224.yaml, cifar100_224.yaml      NEW
  dermamnist.yaml medmix.yaml   KEEP, add explicit model.image_size 224
  block2.yaml                   KEEP
  cv3_96.yaml                   NEW   cv_chaos_v3 pilot geometry
docs/                           KEEP ananjan docs, archive demo audits under docs/archive/
tests/                          ADD, never overwrite (C-09)
```

Why not a top-level `cryptovit.crypto` rewrite: the ananjan `encryption` package is imported
by the API, the inference service, the datasets and 271 tests. A registry that wraps it
gives the same modularity with a fraction of the risk. `crypto/` is the facade; `encryption/`
stays the implementation.

---

## 3. Component contracts

### 3.1 Cipher adapter (deterministic, key plus shape)

```python
class CipherAdapter(Protocol):
    name: str                      # "v1", "v2", "block2"
    geometry: tuple[int, int] | None   # None = any H, W divisible by block size
    security_tier: str             # "research-baseline" | "not-confidential"

    def encrypt(self, image: np.ndarray, key: str, **params) -> tuple[np.ndarray, dict]: ...
    def decrypt(self, cipher: np.ndarray, key: str, meta: dict | None = None) -> np.ndarray: ...
```

Contract rules:
- Input is `uint8`, `(H, W)` or `(H, W, 3)`; a wrong dtype or shape raises `TypeError` or
  `ValueError` before any maths.
- `encrypt` returns the same shape and dtype, plus a `meta` dict that contains at least
  `shape`, `scheme` and `key_hash`. This is the ananjan signature; the demo branch's
  `meta` is a subset of it, so the union is backward compatible (C-01).
- `decrypt` is exact for the matching key. A round trip is asserted in tests for every
  scheme, at two shapes.

### 3.2 Nonce transform (`cv_chaos_v3`)

`cv_chaos_v3` is not a drop-in replacement for `encrypt()`. It needs a per-image nonce
`(split_id, index)` and it fixes the image geometry.

```python
class NonceCipherAdapter(Protocol):
    name: str                      # "cv_chaos_v3"
    image_size: int                # 96
    patch_size: int                # 16
    def encrypt_image(self, image: np.ndarray, key: str, split_id: int, index: int) -> np.ndarray: ...
    def decrypt_image(self, cipher: np.ndarray, key: str, split_id: int, index: int) -> np.ndarray: ...
```

Rules:
- The nonce is derived, not random: `HMAC-SHA256(K0, "CryptoViT/v3/nonce" || split || index)`.
  Reproducibility depends on this. It is not a freshness guarantee and must not be described
  as one.
- The same plaintext under two nonces gives two different ciphertexts. Under the legacy
  schemes, the same plaintext under one key gives one ciphertext. That difference is a
  reported property, not an implementation detail.
- The transform operates on 96x96x3 only. Other sizes are rejected, not resized.

### 3.3 Input specification

```python
@dataclass(frozen=True)
class InputSpec:
    name: str              # "cifar10_96", "medmnist_224", "cv3_96"
    native_size: int       # 32, 28, 96
    model_size: int        # 96 or 224
    patch_size: int        # 16
    tokens: int            # (model_size // patch_size) ** 2 + 1
    channels: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    resize: str            # "bilinear" | "none"
    encrypted_stats: bool  # True when normalisation stats are measured on ciphertext
```

Rules:
- The token count is derived, not stored by hand.
- A checkpoint stores its `InputSpec` name. Loading a checkpoint with a different spec is a
  hard error.
- `encrypted_stats: True` means the normalisation statistics were measured on ciphertext
  produced with the training key. Using plaintext statistics on ciphertext is a different
  experiment and must be named as such.

### 3.4 Dataset matrix

| Spec | Dataset | Native | Model input | Patch | Tokens | Normalisation source | Split source |
|---|---|---|---|---|---|---|---|
| `cifar10_96` | CIFAR-10 | 32 | 96 | 16 | 37 | CIFAR-10 train statistics | seeded 90/10 of the 50k train, `split_indices.npz` |
| `cifar100_224` | CIFAR-100 | 32 | 224 | 16 | 197 | CIFAR-100 statistics | seeded 90/10 |
| `medmnist_224` | any single MedMNIST set | 28 | 224 | 16 | 197 | dataset `augmentation.mean/std` in its yaml | official train/val/test |
| `medmix_224` | 9 MedMNIST sets, 56 classes | 28 | 224 | 16 | 197 | per-task statistics or measured plaintext stats | official splits, capped per domain |
| `cv3_96` | CIFAR-10, `cv_chaos_v3` | 32 | 96 | 16 | 37 | measured on the pilot ciphertext | frozen pilot manifest |

Two consequences that the code must enforce:
- CIFAR-10 at 96 px and MedMNIST at 224 px are different experiments. A comparison table
  that mixes them is invalid, and `evaluation/provenance.py` must refuse to build one.
- MedMNIST at 28 px with a 16 px patch is impossible (measured: assertion). Any 28 px path
  must either upsample to 224 or use patch size 4 with a 7x7 grid and a new architecture
  entry. The second option exists in principle and has no trained model.

### 3.5 Model families and checkpoint provenance

| Family | Module | Status | Used by |
|---|---|---|---|
| `vit_standard` | `models/vit.py` | trained: 525,994 params at 96 px, 2,856,583 at 224 px | all baselines |
| `cryptovit_legacy` | `models/cryptovit.py` + `CryptoPatchEmbedding` + `KeyAwarePositionalEncoding` | trained: 3,042,634 params at 96 px, key contract not operative (measured) | demo branch evidence |
| `kca_film` | `models/keyed/film.py` (new) | not implemented; spec: 774,834 params at 96 px | planned Phase 3 |

Checkpoint provenance. Every checkpoint written by the unified branch carries a
`provenance` block:

```json
{
  "model": {"name": "cryptovit_legacy", "input_spec": "cifar10_96", "params": 3042634},
  "cipher": {"scheme": "v1", "key_fingerprints": ["<sha256[:16]>"]},
  "data": {"manifest_sha256": "...", "split_indices_sha256": "..."},
  "run": {"git_commit": "...", "seed": 42, "epochs": 60, "protocol": "fixed-key"},
  "metrics": {"test_accuracy": 0.3279, "test_balanced_accuracy": null}
}
```

The API and the inference service validate this block before they serve a prediction. A
checkpoint without provenance is loadable for analysis and never for the demo API.

Legacy compatibility: the demo checkpoints do not have this block. A small sidecar file
`checkpoint_epochNNNN_accX.pt.provenance.json` can be written from the existing
`run_metadata.json` without touching the `.pt` file. This is a documented, non-destructive
addition.

### 3.6 Experiment record

Each run directory keeps the current ananjan layout (`config.yaml`, `history.json`,
`test_metrics.json`, `run_metadata.json`, `checkpoints/`) and adds:

- `MANIFEST.json`: dataset name, split hashes, cipher scheme, key fingerprints, input spec,
  seed, code commit, library versions.
- `CLAIMS.md`: what this run does and does not support, one page, written at run time.

The second file is the cheapest defence against over-claiming later.

### 3.7 Inference service

`inference/pipeline.py` remains the only place that loads a model and runs a forward pass.
It gains:

- a variant registry that maps a variant letter to (model family, input spec, cipher scheme);
- an explicit `privacy_mode` value: `server_encrypts` or `ciphertext_only`;
- per-variant provenance validation;
- refusal to serve a variant whose checkpoint provenance is missing or does not match the
  requested input spec.

The API and the dashboard call this service. No route and no page runs a model directly.

### 3.8 API surface (proposal)

| Route | Semantics | Change from today |
|---|---|---|
| `GET /health` | service and model readiness, dataset, input spec, schemes | unify fields from both branches |
| `POST /encrypt` | canonical JSON: `image_png_base64`, `metrics`, `image_shape`, `key_hash`, `scheme` | ananjan returns PNG bytes, demo returns JSON; JSON is the superset |
| `GET /encrypt/{id}.png` or `?raw=true` | raw PNG bytes for display paths that need it | new, thin |
| `POST /decrypt` | PNG bytes, exact inverse | keep |
| `POST /predict_plaintext` | baseline ViT on plaintext | keep |
| `POST /predict_ciphertext` | ciphertext in, no key required for the transform, key policy enforced | merge demo `/predict` and ananjan `/predict_ciphertext` |
| `POST /predict` | legacy alias: `encrypt_first` flag, default false | behaviour change, needs approval (C-06) |
| `POST /compare` | variant comparison for one key | keep ananjan |
| `GET /results`, `GET /metrics` | saved results, last computed metrics | keep; `/metrics` returns 404 when empty, not 410 |
| `GET /model_info` | parameters, provenance, spec, encryption scheme | keep and extend |

Key handling rule: a key is accepted in a form field only when the mode needs it. A blank
key is rejected with 400. The key is never logged and never returned; only its 16-hex
fingerprint is echoed.

### 3.9 Encryption strategy and claim boundaries

| Scheme | Family | Geometry | Nonce | Measured plaintext sensitivity (NPCR) | Allowed claim |
|---|---|---|---|---|---|
| `v1` | per-pixel permutation + DNA diffusion + chain | any | no | 20.52% | "scrambles strongly, weak diffusion, learnable only partly" |
| `v2` | per-channel streams | any | no | not measured separately | same as v1, per-channel variant |
| `block<B>` | block shuffle + inversion | divisible by B | no | 0.04% | "visual protection only; fully broken by one known plaintext" |
| `cv_chaos_v3` | patch permutation + DNA table + intra-patch chaining + patch shuffle | 96x96x3 | yes, per image | not yet measured | "research candidate; no confidentiality claim" |
| AES-GCM | reference | any | yes | ~99.6% (ideal) | "reference point for diffusion and for an unlearnable control; never a classification target for a learned model" |

Rules:
- Every metric table names the scheme, the image size and the number of images.
- NPCR/UACI values are reported with the ideal value next to them (99.6 / 33.5).
- `block<B>` is never presented as an encryption scheme that protects patient data. Its
  documented known-plaintext break from one pair stands.
- AES-GCM appears in the security section and in one control experiment: "a ViT trained on
  AES-GCM output" is not a research result, it is a demonstration that the cipher destroys
  the learnable signal. It must not be framed as a competing method.

### 3.10 Reproducibility

- One seed per saved row today. The unified protocol requires three seeds for any claim
  that a difference exists.
- `utils/seed.py` already exists; the trainer must call it, and the dataloader workers must
  be seeded.
- Deterministic flags for CUDA are not guaranteed on the RTX 2050 for every kernel. The
  protocol therefore reports mean and standard deviation, not "bit-identical".
- `evaluation/provenance.py` compares two run manifests and returns a list of
  incompatibilities: dataset, split hash, input spec, cipher, key set, seed policy,
  protocol. A comparison table built from incompatible runs is an error, not a warning.

---

## 4. Frontend architecture (plan only, not implemented)

Current state: the demo branch has five review tabs; ananjan has one page with three steps.
Both put presentation, state and API calls in a single `app.py`.

Target: a small package.

```
dashboard/
  app.py                  entry point, page config, navigation only
  api_client.py           one typed wrapper per API route, timeouts, error mapping
  state.py                session-state keys, cache policy, no business logic
  sections/
    overview.py           section 1
    upload_classify.py    section 2
    crypto_lab.py         section 3
    evaluation.py         section 4
    key_study.py          section 5
    diagnostics.py        section 6
    comparison.py         section 7
    monitoring.py         section 8
    methods.py            section 9
  components/
    metric_card.py, image_pair.py, chart.py, status_badge.py, run_selector.py
```

| Section | Content | Data source |
|---|---|---|
| 1 Overview and status | project state, loaded models, dataset, last run, claim summary | `/health`, `/model_info`, `/results` |
| 2 Upload and classify | upload, plaintext prediction, ciphertext prediction, top-5, confidence | `/predict_plaintext`, `/predict_ciphertext` |
| 3 Encryption lab | encrypt, decrypt, wrong-key decrypt, side-by-side, entropy histogram | `/encrypt`, `/decrypt` |
| 4 Evaluation | accuracy, balanced accuracy, per-class recall, confusion matrix, run selector | `/results` plus saved artifacts |
| 5 Key study | correct key, wrong key, unseen key, agreement and logit shift | `/compare` and a key-sweep route |
| 6 Diagnostics | NPCR, UACI, correlation, histogram distance, timing, attack summary | `/metrics` |
| 7 Comparison | variant table and charts, with comparability guard | `/results`, provenance check |
| 8 Monitoring | API latency, device, memory, last request, thermal state | `/health`, process metrics |
| 9 Methods | design decisions, protocol, limitations, citation list | static markdown in the repo |

Rules: no model import in `dashboard/`; no encryption call except through the API; every
chart states its dataset, resolution, scheme and seed count; empty or missing data shows an
explicit message instead of a blank panel.

---

## 5. What the unified system supports on day one

| Capability | Status after integration (target) |
|---|---|
| CIFAR-10 at 96 px, plaintext and ciphertext | yes, existing checkpoints |
| DermaMNIST and MedMix at 224 px | yes, existing checkpoints |
| `v1`, `v2`, `block<B>` | yes, unchanged maths, one registry |
| `cv_chaos_v3` on 96x96 pilot data | yes, read-only access to the existing pilot |
| Key-conditioned model (KC-AViT-F) | no, design only |
| Multi-seed claims | no, single seed per row today |
| AES-GCM reference | yes, for security metrics and one control |
| Unified dashboard | no, planned |

---

## 6. Risks in this architecture

| Risk | Consequence | Control |
|---|---|---|
| Two cipher families with different nonce models confuse reporting | invalid cross-scheme tables | scheme metadata carries `nonce: yes/no`; comparison guard checks it |
| The `crypto/` facade drifts from `encryption/` | two implementations | facade may only call `encryption/*`; a test asserts identical output on fixtures |
| Provenance block is optional in practice | unverifiable demo | API refuses unprovenanced checkpoints |
| 96 px and 224 px results get mixed in one table | false comparisons | `InputSpec` in every manifest, comparability guard |
| The dashboard grows business logic again | duplicated processing | section modules may only call `api_client.py` |
| Porting Phase 3 code changes its behaviour | evidence no longer matches the pilot | port files unchanged; import-path-only edits; hash check before and after |

---

## 7. Decisions that need approval before implementation

| # | Decision | Proposed answer |
|---|---|---|
| D1 | Primary scientific target | CIFAR-10 at 96 px for the cipher study, MedMNIST at 224 px for the medical study; two separate result tables, never pooled |
| D2 | API privacy mode | ciphertext-only is the default; server-side encryption is an explicit opt-in flag |
| D3 | `medmnist` dependency | install it (additive, already declared) so the 12 blocked tests run |
| D4 | `cv_chaos_v3` geometry | keep 96x96 only; a 224 px variant is a separate design with new golden vectors |
| D5 | Claim structure | two encryption families reported separately; `block<B>` labelled as visual protection only |
| D6 | Phase 3 code location | `src/cryptovit/crypto/chaos_v3/`, original module files unchanged inside |
| D7 | Test name collisions | port demo tests under new names (`test_cv3_transform.py`, `test_cv3_key_schedule.py`, ...) and keep the ananjan files untouched |

## Stage 0 — Evidence Freeze (added 2026-12-12)

This section records the evidence status of the components that this architecture proposes to wrap or port. It does not change any contract in sections 3 and 4.

### Verified facts

- The `v1` cipher is byte-identical on both branches for the probe inputs in `UNIFIED_BRANCH_AUDIT.md` section 6.1. The facade in section 3.1 can therefore pin those hashes as regression vectors.
- `cv_chaos_v3` (`hyperchaotic.py`, `key_schedule.py`, `transform_v3.py`) exists, passes 137 tests in the original tree, and its S2 pilot dataset is internally consistent: file hashes match the manifest, 12 of 12 sampled ciphertexts decrypt exactly and re-encrypt byte-identically, and all 4,800 training key assignments match the recorded rule.
- The S0 generator is bounded and dissipative and has two positive Lyapunov exponents in two separate computations. The `v1` generator shipped today is a different system and a stable limit cycle.
- The unified worktree has **no** `data/` and **no** `experiments/` directory; ananjan ignores both and tracks no checkpoint.

### Existing experimental results

The checkpoint-provenance schema in section 3.5 assumes that a checkpoint can be tied to a run. That holds only for the original worktree, where `run_metadata.json` records model, geometry, dataset, split hashes, scheme, key fingerprint, epochs and metrics. The five CIFAR-10 checkpoints can be described that way today.

### Unverified claims and missing evidence

- No S1 code audit and no S2 audit. `FINAL_DESIGN_AUDIT.md` audits the design only and approves it with conditions.
- No ananjan checkpoint or result file is available, so the DermaMNIST, MedMix and attack tables cannot be tied to a model object in this clone.
- No `cv_chaos_v3` ciphertext statistics table (NPCR, UACI, entropy) from a separate run.
- Two `config.yaml` files in saved experiment folders say `image_size: 224` while the runs used 96. The architecture must take geometry from `run_metadata.json`, never from those `config.yaml` files.

### Consequences for this architecture

1. Section 3.2's `NonceCipherAdapter` can be built from the existing S1 code with import-path-only edits, because the code and its tests are stable and verified. It must ship with golden vectors, since the files have no Git history.
2. Section 3.5 must treat "checkpoint present" as a runtime condition, not an assumption. A checkpoint that is not on disk must produce a recorded "unavailable" provenance record, never a silent guess.
3. Section 3.9 stands unchanged: no scheme here supports a confidentiality or security claim.
4. No default encryption behaviour changes in this stage.

### Proposed future work

Porting order and acceptance criteria are in `UNIFIED_INTEGRATION_PLAN.md`. The Stage 0 record is in `STAGE0_EVIDENCE_FREEZE_REPORT.md` and `STAGE0_S0_S1_S2_EVIDENCE_MATRIX.md`.

### Decisions awaiting owner approval

D1 benchmark target, D2 default API privacy mode, D4 whether `cv_chaos_v3` stays 96 px only, and the read-only data-path decision (the unified worktree cannot see `data/` or `experiments/`).

> **Warning.** The Phase 3 implementation named in section 3.2 is **not in this worktree**. It lives only as untracked files in the original working tree on `feature/cryptovit-review-demo`. Any statement in this document about `cv_chaos_v3` describes code that has not been ported yet.


---

## 8. P2 facade as built (added 2026-12-12)

`src/cryptovit/crypto/` now exists and is additive. No file in
`src/cryptovit/encryption/` was edited, renamed or moved in P2.

| File | Contents |
|---|---|
| `crypto/errors.py` | `CryptoFacadeError` plus `UnknownSchemeError`, `SchemeUnavailableError`, `MissingKeyError`, `InvalidKeyError`, `UnsupportedInputError`, `MetadataError` |
| `crypto/base.py` | `InputSpec`, `CipherSpec`, `SchemeInfo`, the scheme registry, `get_scheme`, `available_schemes`, `describe_schemes` |
| `crypto/adapters.py` | `CipherAdapter`, `NonceCipherAdapter` (abstract, PROPOSED for v3), `CoreSchemeAdapter` (v1/v2), `BlockSchemeAdapter` (block<B>) |
| `crypto/facade.py` | `CipherText`, `encrypt_image`, `decrypt_image`, `roundtrip_ok`, `key_fingerprint` |

Scheme identifiers: `v1`, `v2`, `block<B>` (any `B >= 1`; `block2`, `block4`,
`block8` pre-registered), and `cv_chaos_v3`, registered with
`available=False` until P3. A call to an unavailable scheme raises
`SchemeUnavailableError`; it never falls back to another cipher.

Entry points:

```python
encrypt_image(image, key, scheme="v1", transient_steps=1000) -> CipherText
decrypt_image(cipher, key, scheme=None, transient_steps=None) -> np.ndarray
```

Metadata decision, which supersedes the `key_hash` wording of section 3.1 for
the facade: `CipherText.metadata` carries `key_fingerprint` (SHA-256[:16]),
`scheme`, `scheme_family`, `shape`, `dtype`, `transient_steps`,
`deterministic`, `requires_nonce` and the algorithm description. It carries no
key and no full `key_hash`. The core `encrypt()` still returns `key_hash`; that
behaviour is unchanged, and P7 must decide whether the API keeps it.

Compatibility: `v1` reproduces the demo branch byte-for-byte. The golden
hashes were produced by the original worktree and are pinned in
`tests/unit/test_crypto_v1_compat.py`.

The layout in section 2 remains the plan. The file names actually used are the
four above; `crypto/legacy.py`, `crypto/chaos_v3/` and `crypto/reference/` are
still PROPOSED.

---

## 9. P3 hyperchaos port as built (added 2026-12-12)

`src/cryptovit/crypto/chaos_v3/` now holds the original Phase 3 S0/S1 code. This
replaces the earlier statement that `cv_chaos_v3` is only planned.

| File | Contents | Status |
|---|---|---|
| `chaos_v3/generator.py` | 4-D hyperchaotic system, RK4, `map_ic`, byte extraction, Lyapunov spectrum (S0) | IMPLEMENTED, TESTED |
| `chaos_v3/key_schedule.py` | `derive_root`, `derive_nonce`, the 15 streams, unbounded word supplies, Fisher-Yates, DNA table (S1) | IMPLEMENTED, TESTED |
| `chaos_v3/transform.py` | patchify, key permutation, DNA substitution, row/column diffusion, patch shuffle (S1) | IMPLEMENTED, TESTED |
| `chaos_v3/dna.py` | DNA encoding and the XOR/ADD/SUB tables | IMPLEMENTED, byte-identical to the snapshot |
| `chaos_v3/__init__.py` | name map only, imports no submodule | IMPLEMENTED |

`crypto/adapters.py` registers the scheme as `available=True` with
`ChaosV3Adapter`, `requires_nonce=True` and `exact_shape=(96, 96, 3)`.
`crypto/base.py` gained `InputSpec.exact_shape`. `crypto/facade.py` gained
optional keyword-only nonce identifiers:

```python
encrypt_image(image, key, scheme="cv_chaos_v3", split_id=0, index=7) -> CipherText
decrypt_image(cipher, key) -> np.ndarray            # nonce ids come from metadata
decrypt_image(array, key, scheme="cv_chaos_v3", split_id=0, index=7) -> np.ndarray
```

Metadata adds `split_id` and `index` (public identifiers) and reports the
transform's own `transient_steps = 2000`. The nonce bytes are never stored, and
no key or `key_hash` appears. A scheme with no nonce rejects `split_id`/`index`.

Geometry rule: `cv_chaos_v3` accepts 96×96×3 only and never resizes. Every other
shape raises `UnsupportedInputError` from the facade before any work starts. This
applies the pending decision D4 rather than deciding it.

The port keeps the algorithm identical and none of the following is changed:
equations, parameters, `h = 0.005`, transient 2000, RK4, IC mapping, the
24-bit extraction rule, HMAC domains, the nonce rule, Fisher-Yates with
rejection, the DNA table, the AES S-box, the diffusion equations, the shuffle
convention `out[j] = in[Q[j]]` and the encrypt/decrypt order. Evidence:
`P3_SOURCE_COMPARISON.md` and `P3_VALIDATION_RESULTS.md`.

Still open on this component: the S2 dataset audit (PENDING), encryption-quality
and cryptographic-security evaluation (PENDING), model, API and frontend wiring
(P7, P8 — untouched). `scripts/generate_encrypted_v3.py` and
`scripts/phase3_verify_encryption.py` remain unported (PROPOSED for S2), and
`configs/phase3_kca.yaml` is not read by any P3 code (PROPOSED for P6).

---

## P5 implementation record (added 2026-12-13)

Section 3.3 is implemented in `src/cryptovit/datasets/specs.py`. The token count is a
derived property, not a stored field, and a geometry outside the registry is refused
instead of resized.

| Registered spec | Native | Model | Patch | Tokens | Normalisation |
|---|---|---|---|---|---|
| `cifar10_96` | 32 | 96 | 16 | 37 | CIFAR-10 train mean/std |
| `cifar10_224` | 32 | 224 | 16 | 197 | CIFAR-10 train mean/std |
| `medmnist_224` | 28 | 224 | 16 | 197 | DermaMNIST yaml mean/std |
| `medmix_224` | 28 | 224 | 16 | 197 | MedMix plaintext mean/std |

`cv3_96` is not registered. The S2 manifest records the geometry (96/16/6/3) but no
ciphertext normalisation statistics, and no `cv_chaos_v3` model exists in this clone.

Changes against this document:

1. `configs/base.yaml` still carries `image_size: 224`. The value is documented as a
   default in `P5_CONFIGURATION_INVENTORY.md` instead of being removed, because the P5
   section does not list a base change.
2. `configs/cifar100_224.yaml` and `configs/cv3_96.yaml` are not created; the P5
   section lists only `cifar10_96.yaml` and `cifar10_224.yaml`.
3. The 224 px DermaMNIST checkpoint and the 2,856,583-parameter model described in
   section 3.5 are still absent from both clones. They stay PENDING for P6.

No loader behaviour changed. `tests/unit/test_input_specs.py` holds 50 tests.

## P6 implementation record (added 2026-12-13)

Verified in this worktree at HEAD `eea10c4`.

### Model families

| Family | Module | 96 px params | Key conditioning | Status |
|---|---|---|---|---|
| `vit_standard` | `models/vit.py` | 525,994 | none | verified: strict checkpoint load |
| `cryptovit_legacy` | `models/cryptovit.py` | 3,042,634 | positional offset | verified: strict checkpoint load |
| `kca_film` | `models/keyed/film.py` | - | adaLN-Zero FiLM | not implemented |

`src/cryptovit/models/registry.py` maps each family to a builder, rebuilds a model
from a recorded architecture, and refuses a checkpoint whose recorded hash,
parameter count, input spec or state dict does not agree.

### Key contract

The key enters at one point: `KeyAwarePositionalEncoding` maps a `key_embed_dim`
vector to `num_tokens * embed_dim` values and adds them, scaled by 0.1, to the
positional embedding. `CryptoViT` validates a supplied key (rank, width, batch,
finiteness, dtype, device) and takes an explicit `key_contract`:

- `optional` (default): a missing key uses the positional table only. This is the
  legacy checkpoint's behaviour.
- `required`: a missing key raises `ValueError`. This is the demo behaviour.

`patch_embedding_cls` is a constructor argument, so the planned ablation uses
`StandardPatchEmbedding` with the same key contract.

Verified interface facts: the key MLP receives gradients; different keys give
different features and logits; one key broadcasts over a batch; per-sample keys do
not mix; a batch equals the same samples run one by one; the Standard ViT takes no
key argument.

Not claimed: that key conditioning improves accuracy. The historical audit's
negative result (mean absolute logit shift 0.16, key branch effectively
one-dimensional) still stands and was not re-measured.

### Provenance

Every sidecar has `schema_version: 1` and the blocks `checkpoint`, `model`,
`cipher`, `data`, `run`, plus `metrics`, `warnings` and `generated`. The `model`
block carries the complete constructor record, so no config file is needed to
rebuild a checkpoint.

The 13 sidecars for the existing checkpoints live under
`provenance/<run>/checkpoints/` in the unified tree. The `.pt` files are not
touched. All 13 verify by hash and strict load. The trainer writes
`provenance.json` and a checkpoint sidecar only when it is given a provenance
record, so existing training paths are unchanged.

### Changes against this document

1. Section 3.5 lists `models/{vit,patch_embedding,positional_encoding,cryptovit}.py`
   as KEEP. They remain functionally unchanged, but `cryptovit.py` now has the
   explicit key contract, key validation and a selectable patch embedding. The
   default keeps the previous behaviour.
2. The sidecar location is `provenance/` in the unified tree, not
   `checkpoint_epochNNNN_accX.pt.provenance.json` beside the `.pt` file, because the
   original worktree is read-only.
3. The 224 px DermaMNIST checkpoint is still absent. Its 2,856,583 parameters and
   197 tokens are verified by rebuilding the recorded architecture, not by loading
   an artifact. Loading that checkpoint stays PENDING for its owner.
4. `kca_film` is still unimplemented and unregistered.

The full record is in `P6_MODEL_INTEGRATION_REPORT.md`,
`P6_MODEL_CONTRACT_REPORT.md` and `P6_VALIDATION_RESULTS.md`.

## P6-B key-conditioning remediation record (added 2026-12-18)

Verified in this worktree at HEAD `eea10c4`.

### Canonical key input

`models/key_conditioning.py` derives `KeyConditioning` from the actual key:

- canonical root: established cipher schedule root per scheme
  (`v1`/`v2`: `SHA-256(key + b"perm")`; `block<N>`: `SHA-256(key + b"block")`;
  `cv_chaos_v3`: existing `derive_root`);
- embedding: 256 values from eight domain-separated SHA-256 counter blocks with
  domain `CryptoViT/model/key-conditioning/v1`;
- identity: scheme, established 16-hex fingerprint, `embed_dim`, version;
- raw key is not stored, logged or written to metadata;
- empty, whitespace-only and malformed keys are rejected.

### Contract and data flow

- `CryptoViT(key_contract="required")` (research family `cryptovit_research`)
  accepts only `KeyConditioning`; missing key and raw tensors raise.
- `CryptoViT(key_contract="optional")` (legacy family `cryptovit_legacy`) keeps
  the historical raw-tensor and keyless behaviour explicitly.
- Standard ViT remains keyless.
- `PrecomputedEncryptedCIFAR` returns per-sample `KeyConditioning` bound to
  manifest key fingerprints; collate preserves batch order.
- `Trainer` and `evaluate_model_batched` move the conditioning to the device.
- Inference variant D uses `key_contract="required"`; the training-key fallback
  is removed. Missing/blank request keys raise.
- `evaluation/key_conditions.py` classifies correct/wrong/unseen conditions only
  from actual keys and trusted fingerprints.

### Compatibility and limits

- State-dict shapes are unchanged; all 13 sidecars verify and the fixed-key
  checkpoint loads strictly under both contracts.
- Historical weights were trained with the old repeated-SHA-256 embedding;
  canonical conditioning needs a new training run. The old helper remains only
  as `legacy_key_to_embedding` under the legacy interface.
- The model cannot prove which key encrypted arbitrary ciphertext without
  trusted metadata; a forged Python `KeyConditioning` is detected by
  `verify_key_conditioning(key=...)`, not by the model alone.
- Full suite: 680 tests, 12 known `medmnist` failures. P7 not started.

The full record is in `P6B_KEY_CONDITIONING_REMEDIATION_REPORT.md`,
`P6B_KEY_CONTRACT_REPORT.md` and `P6B_VALIDATION_RESULTS.md`.
