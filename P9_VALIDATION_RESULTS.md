# P9 — VALIDATION RESULTS

Date: 2026-12-30. Worktree `CryptoVIT-unified`, branch
`feature/cryptovit-unified`. Local commands used `.venv` (Python 3.11.9,
torch 2.7.0+cpu, torchvision 0.22.0+cpu, fastapi, httpx, medmnist 3.0.2).
The original worktree was read-only.

---

## 1. P8 GitHub Actions matrix evidence

Workflow `.github/workflows/ci.yml`, branch `feature/cryptovit-unified`.
Run `52750797111` at commit `496957d`:

| Job ID | Matrix entry | Lint | Test | Conclusion |
|---|---|---|---|---|
| 163266954471 | ubuntu-latest, Python 3.10 | success | success | success |
| 163266954153 | ubuntu-latest, Python 3.12 | success | success (702 passed, 2 skipped) | success |
| 163266954254 | windows-latest, Python 3.10 | success | success | success |
| 163266953652 | windows-latest, Python 3.12 | success | success (702 passed, 2 skipped) | success |

Earlier failing runs and fixes are recorded in `P9_IMPLEMENTATION_REPORT.md`
(runs `52579900725` and `52749947350`). P8 closure: **PASS**.

The two skips on a clean runner are the explicitly marked optional
artefact-gated tests in `tests/unit/test_checkpoint_provenance.py` (historical
checkpoints are absent). They are not hidden or weakened.

## 2. Local full suite and regressions

| Check | Command scope | Result |
|---|---|---|
| Full suite | `pytest --tb=short` | **704 passed**, 4 warnings, 55.40 s, exit 0 |
| P2–P8 regression set | 20 core modules listed in P7 validation | **471 passed**, 2 warnings, 37.99 s, exit 0 |
| `ruff check .` | whole repository | All checks passed |
| `ruff format --check .` | whole repository | 163 files already formatted |

## 3. Live HTTP QA

Two live servers were started with `.venv` uvicorn on `127.0.0.1` and exercised
with `httpx` only.

### Server 1: default worktree, `ciphertext_only`

Config `cifar10_96`, device cpu, no experiments directory (so A/D untrained and
B/C not loaded). **93 checks, 0 failures**:

- `/health`, `/model_info`, `/schemes`, `/experiments`,
  `/experiments/{name}`, unknown experiment 404, `/results` 404, `/metrics` 404
  before `/encrypt`;
- available schemes `v1`, `v2`, `block2`, `block4`, `block8`, `cv_chaos_v3`;
- `/encrypt` + `/decrypt` exact recovery and wrong-key mismatch for all six
  schemes; `cv_chaos_v3` requires 96x96x3 and `split_id`/`index`; 16-hex
  fingerprint; no raw key in responses; `raw=true` PNG; missing/blank key,
  malformed image, unknown scheme and wrong geometry return 400;
- `/predict_plaintext` schema, variant A, finite logits,
  `trained=false`, `provenance_verified=false`, untrained warning;
- `/predict_ciphertext`: missing key 400, missing variant B 503, untrained D
  warning and `provenance_verified=false`, `key_binding.ciphertext_authenticated
  = false`, wrong ciphertext size 400, no raw key leak;
- key-condition experiments: correct role, mismatch rejected 400, explicit
  `wrong` and `unseen` roles with `allow_key_mismatch=true`;
- `/compare` schema, untrained warnings, scheme mismatch 400; `/metrics` after
  encrypt; `encrypt_first=true` refused in `ciphertext_only`.

### Server 2: validated checkpoint, `server_encrypts`

Temporary experiments directory with a read-only copy of the historical
Standard ViT checkpoint `checkpoint_epoch0054_acc0.6990.pt` and its committed
provenance sidecar (SHA-256 verified). **22 checks, 0 failures**:

- `/health` and `/model_info`: A loaded/trained/provenance_verified, family
  `vit_standard`, 525994 parameters, provenance checkpoint SHA-256 matches;
  D untrained; privacy mode `server_encrypts`;
- `/predict_plaintext`: variant A trained, provenance verified, empty warnings,
  finite logits and top5;
- encrypt/decrypt exact recovery and `X-CryptoViT-Integrity:
  not-authenticated` on decrypt;
- `/predict_ciphertext` with untrained D: explicit untrained warning,
  provenance false, key binding unverified, no authentication claim;
- `/predict` with `encrypt_first=true`: server encryption succeeds and binds
  the correct key fingerprint; `ciphertext_authenticated=false`;
- `/compare`: validated A has no warnings, top-level warnings surface D;
  `/results` 404 (no saved validated results); `/experiments` and detail include
  the committed provenance records.

### Log scan

Server stdout/stderr logs were scanned for the QA keys: 0 matches in all four log
files. No raw key or full key hash was written.

## 4. Defects found and fixed

- CI Markdown formatting failure: three report files were formatted and the
  workflow rerun.
- Linux-only test failure: `test_trainer_provenance` glob order fixed.
- P9 new `provenance` access broke two `test_inference_key_contract.py` tests
  that use a lightweight fake service; changed to a safe `getattr` lookup and
  reran the module (4 passed) plus the full suite (704 passed).
- Archived audit copies were LF-normalised by Git after copying CRLF originals;
  `.gitattributes` now marks them `-text` and their staged hashes match the
  original and recorded SHA-256 values.

## 5. Limitations and unavailable checkpoints

- No validated canonical CryptoViT variant `D` checkpoint exists in the unified
  worktree. Historical CryptoViT checkpoints use the legacy repeated-hash
  conditioning and were not substituted; classification with a validated D
  model is therefore unavailable.
- `B` and `C` without a checkpoint are reported not loaded and return 503.
- `A` and `D` without checkpoints load untrained for existing API tests, but
  responses now warn and report `trained=false`, `provenance_verified=false`.
- `cv_chaos_v3` has no trained classifier; only encrypt/decrypt is exercised.
- No saved `/results` exist in this worktree, so `/results` returns 404 and
  `/compare` is per-request live inference.
- The original worktree contains the historical checkpoints; they were used
  read-only only for the temporary validated smoke check.
