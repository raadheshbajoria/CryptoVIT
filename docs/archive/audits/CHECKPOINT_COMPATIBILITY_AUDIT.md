# Checkpoint Compatibility Audit

Date: 2026-12-30
Unified HEAD: `8686fd016055b76b8ea42e1b973da330fec88d20` (`feature/cryptovit-unified`)
Original worktree HEAD: `b5f63921ca421e7fb5856db1d97857d3b933e305` (`feature/cryptovit-review-demo`)

This audit checks whether recovered historical checkpoints can be loaded by the
current unified model registry and inference pipeline. It does not train or
convert any checkpoint and does not stage historical checkpoints in the unified
worktree.

## 1. Current unified model/key contracts

Relevant files:

- `src/cryptovit/models/registry.py`
- `src/cryptovit/models/cryptovit.py`
- `src/cryptovit/models/key_conditioning.py`
- `src/cryptovit/models/positional_encoding.py`
- `src/cryptovit/inference/pipeline.py`

| Registry family | Implementation | Key contract | Params (96 px, 10-class config) | Intended use |
|---|---|---|---:|---|
| `vit_standard` | `VisionTransformer` (`models/vit.py`) | No key argument; `key_conditioned=False` | 525,994 for `cifar10_96` | Variants A/B architecture; A is plaintext Standard ViT; B must be trained on ciphertext |
| `cryptovit_legacy` | `CryptoViT` with `key_contract="optional"` | Legacy ananjan interface: raw tensor accepted, `None` falls back to positional table; historical embedding used a repeated SHA-256 digest | 3,042,634 | Historical checkpoint load/evaluation compatibility only |
| `cryptovit_research` | `CryptoViT` with `key_contract="required"` | `KeyConditioning` required; domain-separated canonical derivation `derive_key_conditioning(key, scheme, 256)` | 3,042,634 | Canonical P6-B research variant D; current `build_variant_model("D")` uses this |

The current inference pipeline (`ClassifierService`) builds variants as follows
(`src/cryptovit/inference/pipeline.py:build_variant_model`):

- `A` / `B`: `VisionTransformer(...)`, 525,994 params on the 96 px/10-class config.
- `C`: `VisionTransformer(..., patch_embedding_cls=CryptoPatchEmbedding)`, 2,063,978 params.
- `D`: `CryptoViT(..., hidden_dim=64, key_embed_dim=256, key_contract="required")`, 3,042,634 params.

Checkpoint discovery uses the layout:

```
<experiments_dir>/ablation/variant_<A|B|C|D>/checkpoints/checkpoint_epoch*_acc*.pt
```

The pipeline reads a sidecar `<checkpoint>.provenance.json` next to the checkpoint;
without it the variant is loaded but `provenance_verified` is false. The current
pipeline does **not** verify that the sidecar model family matches the selected
variant's canonical model family before loading (see section 4).

## 2. Local recovered checkpoint compatibility results

All 13 local checkpoints were loaded with `torch.load(..., map_location="cpu",
weights_only=False)` and checked against their committed provenance records with
`load_checkpoint_with_provenance(..., strict=True)`. All 13 passed with
`missing_keys=[]` and `unexpected_keys=[]`.

| Checkpoint group | Files | Registry family | Architecture / geometry | Dataset/classes | Encryption / key conditioning | Registry strict load | Current pipeline compatibility |
|---|---:|---|---|---|---|---|---|
| `standard_vit_cifar10_improvement_20261024` | 1 | `vit_standard` | `VisionTransformer`, 525,994 params, 96x96, patch 16, 37 tokens | CIFAR-10, 10 classes | Plaintext, no key conditioning | PASS | Direct variant A checkpoint candidate; has sidecar; split/data available |
| `standard_vit_cifar10_full_20261024` | 1 | `vit_standard` | Same | CIFAR-10, 10 classes | Plaintext | PASS | Direct variant A candidate; sidecar; exact split indices not saved with this run |
| `review_baseline_20261022_211230` | 8 | `vit_standard` | Same | CIFAR-10, 10 classes | Plaintext | PASS | Direct variant A candidate; historical 5,000/1,000 subset run, not primary baseline |
| `cryptovit_cifar10_fixedkey_20261114` | 1 | `cryptovit_legacy` | `CryptoViT`, 3,042,634 params, 96x96, patch 16, 37 tokens, key embed 256 | CIFAR-10 encrypted, 10 classes | v1 per-pixel hyperchaotic_4d; fixed key fingerprint `6b52c6404c3be9c1`; legacy key embedding | PASS (legacy family) | NOT canonical variant D; see section 3. Structurally loads into required `CryptoViT`, but key semantics differ |
| `cryptovit_multikey_smoke_20261114` | 1 | `cryptovit_legacy` | Same | CIFAR-10 smoke 200/200/200 | Multi-key smoke policy, 3 training keys; legacy key embedding | PASS (legacy) | Smoke artifact only; not research baseline |
| `cryptovit_smoke_20261114` | 1 | `cryptovit_legacy` | Same | CIFAR-10 smoke 200/200/200 | Fixed-key smoke; legacy key embedding | PASS (legacy) | Smoke artifact only; not research baseline |
| DermaMNIST / MedMix historical | 0 found | Expected historical families: A/B `vit_standard`, C `VisionTransformer` + `CryptoPatchEmbedding`, D legacy `CryptoViT` (`optional`) | Historical config uses base `vit_small` at 224 px (192 embed, depth 6, 3 heads) with 7 / 56 classes; expected per-checkpoint verification required after recovery | DermaMNIST 7 classes; MedMix 56 classes | Historical v1 or block2; fixed research key `CryptoViT_Research_Key_2025`; historical D used legacy repeated-digest embedding | Not testable (absent) | Cannot be loaded until recovered; historical D will be legacy, not canonical D |

Checkpoint content details verified for the three CryptoViT files: top-level keys
`epoch`, `model_state_dict`, `optimizer_state_dict`, `val_acc`, `train_acc`;
parameter count derived from state dict is 3,042,634; `pos_encoding.key_mlp`
parameters are present (978,656 parameters of the total), so these are genuinely
key-aware architecture checkpoints, not plain ViTs.

## 3. Legacy key conditioning is not canonical variant D

Historical fixed-key training used `KeyAwarePositionalEncoding.key_to_embedding`
from the ananjan/demo contract (a single SHA-256 digest mapped to bytes and
repeated to fill 256 dimensions). Current unified `key_to_embedding` delegates to
the P6-B canonical `derive_key_embedding(key, scheme, embed_dim)`, which produces
a domain-separated multi-block SHA-256 expansion.

Measured on the documented fixed key `CryptoViT-2026-fixedkey-experiment-A`
(256-wide embedding):

| Quantity | Legacy repeated-digest embedding | Canonical P6-B embedding |
|---|---:|---:|
| Unique values in 256 dims | 29 | 161 |
| First 8 values | `[-0.1607843, -0.3568628, 0.5529412, -0.4980392, -0.4039216, -0.5372549, 0.8274510, 0.5137255]` | `[0.1372549, 0.4509804, 0.0666667, -0.8666667, 0.5607843, -0.6862745, -0.3490196, 0.6862745]` |
| Max absolute difference | — | **1.9137255** |
| Mean absolute difference | — | **0.7450980** |
| Equal dimensions | — | **1 / 256** |

Consequences:

- `cryptovit_legacy` checkpoints can be evaluated only with the legacy key
  embedding/semantics they were trained with. The current registry preserves
  `cryptovit_legacy` for that explicit compatibility purpose.
- Loading a legacy checkpoint into `cryptovit_research` is structurally possible
  because parameter names and shapes are identical, but it is **not** a valid
  conversion to canonical key conditioning. The key MLP weights learned offsets
  for a repeated-digest embedding; feeding a canonical embedding produces
  out-of-distribution conditioning and changes the model's input semantics.
- Historical DermaMNIST/MedMix variant D training on `origin/ananjan` likewise
  used `KeyAwarePositionalEncoding.key_to_embedding(ENCRYPTION_KEY, 256)` with
  `ENCRYPTION_KEY = "CryptoViT_Research_Key_2025"` and the default `optional`
  `CryptoViT` contract. Any recovered D checkpoints must be labeled legacy and
  must not be represented as P6-B canonical D.
- No adapter exists in the current tree that converts a legacy checkpoint into a
  canonical model; retraining under the canonical conditioning contract is
  required for new research results.

## 4. Current inference pipeline load behavior and risk

Strict load tests using the unified `build_variant_model` with `config=cifar10_96`
gave:

| Variant | Standard ViT improvement checkpoint | Legacy CryptoViT fixed-key checkpoint |
|---|---|---|
| A (`VisionTransformer`, 525,994 params) | **PASS**, missing `[]`, unexpected `[]` | FAIL (missing `pos_embed`; unexpected `pos_encoding.*` and CryptoPatchEmbedding keys) |
| B (`VisionTransformer`, 525,994 params) | PASS structurally, but not trained as encrypted-image B; do not treat as B baseline | FAIL (same key mismatch) |
| C (`VisionTransformer` + `CryptoPatchEmbedding`, 2,063,978 params) | FAIL (missing `patch_embed.conv_front.*` etc.) | FAIL (missing `pos_embed`; unexpected `pos_encoding.*`) |
| D (`CryptoViT`, `key_contract="required"`, 3,042,634 params) | FAIL (missing CryptoPatchEmbedding/key-MLP keys etc.) | **PASS structurally**; semantics invalid as canonical D |

Important pipeline behavior verified in `ClassifierService.load`:

1. It builds variant D as canonical `CryptoViT(key_contract="required")`.
2. It reads a sidecar beside the checkpoint only to verify the checkpoint SHA-256
   and attach provenance; it does not reject a sidecar whose `model.architecture.family`
   is `cryptovit_legacy` when the selected variant is D.
3. Therefore, if a legacy fixed-key checkpoint and its legacy sidecar were copied
   into `ablation/variant_D/checkpoints/`, the pipeline would strict-load it and
   report `provenance_verified: true` even though the key conditioning is not the
   canonical P6-B contract.

This audit did not stage any checkpoint and did not change pipeline code. Do not
place legacy checkpoints under `variant_D` as if they were canonical D. Before
any future legacy import into the inference service, add an explicit family and
key-contract check (or a separate explicit legacy-evaluation mode) rather than
relying on state-dict shape compatibility.

Checkpoint source/tracked durability detail:

- `review_baseline...checkpoint_epoch0005_acc0.3110.pt` is present in the
  `feature/cryptovit-review-demo` tree and in commits `e830ee0`/`58143b8`; its
  Git blob is `caf6836c2e805ba10d5d5f668b996ff1a89799a2`.
- The `standard_vit_cifar10_full...checkpoint_epoch0029_acc0.6274.pt` blob
  (`5dc3475f275c35a138baac3bbb0c864b659d0938`) is reachable in the local object
  store from local `refs/codex/turn-diffs/checkpoints/...` refs, not from the
  HEAD tree of the demo or unified branches. It exists as an untracked file in
  the original worktree.
- The two orphan Standard ViT blobs (`36481e...`, `eb13d8...`) strict-load into
  the same 525,994-parameter `vit_standard` architecture (epoch 2 val 0.2800,
  epoch 1 val 0.2320).

## 5. Architecture comparison vs historical models

| Aspect | Historical ananjan / review-demo | Current unified | Compatibility consequence |
|---|---|---|---|
| Standard ViT CIFAR-10 | `vit_tiny`, 96px, patch 16, embed 96, depth 4, 3 heads, 10 classes, 525,994 params | `vit_standard` with same constructor fields | Direct load verified; A baseline reusable |
| CryptoViT CIFAR-10 | `CryptoViT` + `CryptoPatchEmbedding` + key-aware positions, 96px, 3,042,634 params; optional legacy key contract | `cryptovit_legacy` preserves this; `cryptovit_research` adds required canonical `KeyConditioning` | Legacy load works in legacy contract; canonical D needs retraining |
| CryptoPatchEmbedding C | `VisionTransformer` with `CryptoPatchEmbedding`, 96px | Variant C builds same class (2,063,978 params on 96px) | No recovered CIFAR C checkpoint to test; Derma C missing |
| Medical image geometry | DermaMNIST/MedMix `28px` native MedMNIST, model input `224px` (`configs/base.yaml` `dataset.image_size: 224`, `model.image_size: 224`, `vit_small` embed 192, depth 6); encrypted online at native 28px then encrypted transform (`Resize` to model size) | Unified `configs/dermamnist.yaml` and `medmix.yaml` specify 224px model; `medmnist_224` input spec | Historical Derma/MedMix checkpoints, if recovered, require per-file provenance/architecture verification; do not assume they match current configs |
| Key conditioning | Legacy fixed research key embedding, repeated SHA-256 digest; scheme-unaware key embedding for D | Domain-separated canonical embedding bound to key and scheme; strict `KeyConditioning` | Not interchangeable; legacy results are not canonical D results |
| Encryption | Hyperchaotic v1 (pixel permutation + DNA XOR diffusion + chained byte XOR); block2 (weak learnable block permutation/inversion) | Same cipher families preserved in unified; no encryption changes made | Historical v1/block2 results can be compared only within the same scheme; block2 is not cryptographic diffusion |
| Provenance | Original run metadata/provenance; sidecars committed under unified `provenance/` for 13 CIFAR checkpoints | `load_checkpoint_with_provenance` verifies file hash, params, input spec, tokens and strict state dict | All 13 local checkpoints pass this path; missing medical artifacts have no provenance sidecar to verify |

## 6. Compatibility verdict by artifact

| Artifact | Verdict | Action |
|---|---|---|
| Standard ViT improvement epoch 54 (`5aa44dd6...`) | **Reuse directly** as verified plaintext CIFAR-10 baseline / variant A | Keep out of Git until deliberately imported; ensure sidecar is beside checkpoint if served by unified pipeline |
| Standard ViT full epoch 29 (`88ca5204...`) | **Reuse as secondary/reference** plaintext checkpoint | Same; note split-index provenance weaker than improvement |
| Review baseline epoch 3/4/5 + periodic 1-5 + two orphan blobs | **Archive / historical only** | Same architecture as A, but trained on 5,000/1,000 subset for 5 epochs; not primary baseline |
| Fixed-key CryptoViT `0f7e8b7f...` | **Legacy-compatible evaluation only; not canonical D** | Retain as historical evidence; do not stage under variant D; no silent conversion |
| CryptoViT smoke checkpoints | **Do not use for research claims** | Keep only as smoke/regression artifacts |
| DermaMNIST / MedMix historical checkpoints | **Missing / unverified; compatibility unknown until recovered** | Recover external artifacts first; then verify hashes/architecture/provenance; expect legacy D contract and require retraining for canonical D |
| DermaMNIST / MedMix new canonical D | **Requires retraining** | Use `key_contract="required"` and `derive_key_conditioning`; new provenance sidecar and fixed split hashes |

## 7. Verification commands and observed results

The audit used temporary helper scripts under `.audit_tmp/` (removed after the
independent verification pass). The essential checks can be re-run directly:

```bash
cd "../CryptoVIT-unified"

# Strict-load all 13 checkpoints through the unified registry + sidecar hashes
PYTHONPATH=src .venv/Scripts/python.exe - <<'PY'
import json
from pathlib import Path
from cryptovit.models.registry import load_checkpoint_with_provenance
prov_root = Path("provenance")
for sidecar in sorted(prov_root.glob("**/*.pt.provenance.json")):
    rel = sidecar.relative_to(prov_root)
    exp, fname = rel.parts[0], rel.name[:-len(".provenance.json")]
    ckpt = Path("../CryptoVIT/experiments") / exp / "checkpoints" / fname
    model, info = load_checkpoint_with_provenance(ckpt, json.loads(sidecar.read_text()))
    print(fname, info["model"]["family"], info["model"]["params"])
PY
# observed: 13/13 PASS; all missing_keys=[], unexpected_keys=[]; sidecar SHA matches

# Current variant compatibility (config=cifar10_96)
PYTHONPATH=src .venv/Scripts/python.exe - <<'PY'
import torch
from cryptovit.inference.pipeline import build_variant_model
from cryptovit.utils.config import load_config
cfg = load_config(overrides=["config=cifar10_96"])
std = torch.load("../CryptoVIT/experiments/standard_vit_cifar10_improvement_20261024/checkpoints/checkpoint_epoch0054_acc0.6990.pt", map_location="cpu", weights_only=False)["model_state_dict"]
legacy = torch.load("../CryptoVIT/experiments/cryptovit_cifar10_fixedkey_20261114/checkpoints/checkpoint_epoch0006_acc0.3062.pt", map_location="cpu", weights_only=False)["model_state_dict"]
for variant in ("A", "B", "C", "D"):
    for name, sd in (("standard", std), ("legacy", legacy)):
        try:
            build_variant_model(variant, cfg).load_state_dict(sd, strict=True)
            print(variant, name, "PASS")
        except Exception as exc:
            print(variant, name, "FAIL", str(exc).splitlines()[0])
PY
# observed: A/B+standard PASS; C/D+standard FAIL; D+legacy PASS structurally
# (NOT canonical semantics); A/B/C+legacy FAIL

# Legacy vs canonical embedding for the documented fixed key
# observed: 29 vs 161 unique values; max abs diff 1.9137255; mean 0.7450980;
# 1/256 equal dimensions
PYTHONPATH=src .venv/Scripts/python.exe - <<'PY'
from cryptovit.models.key_conditioning import derive_key_embedding
from cryptovit.models.positional_encoding import KeyAwarePositionalEncoding
key = "CryptoViT-2026-fixedkey-experiment-A"
legacy = KeyAwarePositionalEncoding.legacy_key_to_embedding(key, 256).reshape(-1)
canonical = derive_key_embedding(key, "v1", 256).reshape(-1)
diff = (legacy - canonical).abs()
print(int((diff == 0).sum()), float(diff.max()), float(diff.mean()))
PY

# Orphan blobs: content hash and strict-load check
git -C ../CryptoVIT cat-file blob 36481eb884193cfb087256875c8f92e3cbf7477a | sha256sum
# observed: 4c05095ed09a870b8b627bb0ad641ff77ac2b81a3a171afbb132f7dd255b2c77
# both orphan blobs strict-load into the 525,994-param vit_standard architecture
```

The independent verification pass re-ran these compatibility checks and confirmed
the pass/fail matrix and embedding differences. No local QA subagent tool was
available; verification used separate scripts and direct inspection of the
pipeline and registry code.

## 8. Unresolved compatibility questions

- Will recovered DermaMNIST/MedMix checkpoints match the `origin/ananjan` base
  `vit_small`/224px architecture and the exact variant-D key embedding? This can
  only be confirmed after recovery and per-file strict-load/provenance checks.
- Should the unified pipeline add an explicit family/key-contract guard for
  variant D before any legacy checkpoint import? Currently it does not reject a
  legacy sidecar under variant D.
- Should a read-only legacy evaluation mode be added, or should legacy checkpoints
  remain outside the canonical inference service? No code changes were made in
  this audit.
- Exact split identity for the full 30-epoch Standard ViT run versus the
  improvement run is not independently confirmable from saved hashes because the
  full run did not save split indices/hashes.
