# P9 — FINAL END-TO-END INTEGRATION IMPLEMENTATION REPORT

Date: 2026-12-30. Worktree `CryptoVIT-unified`, branch
`feature/cryptovit-unified`.

P9 followed the integration plan's P9 documentation items and the final P9 brief:
make the existing encryption, datasets, models, inference pipeline and P7 API a
reliable, demonstrable end-to-end backend. No training, dataset generation,
checkpoint modification, cipher change or frontend redesign was done.

---

## 1. P8 closure

P8 was CONDITIONAL PASS because actual GitHub Actions runs were not verified.
Actual workflow runs were inspected through the GitHub Actions API and logs:

| Run ID | Commit | Result | Cause / note |
|---|---|---|---|
| 52579900725 | `4a3c094` | failure | `ruff format --check` failed on three Markdown reports whose Python code blocks ruff 0.17 now formats; all four jobs failed at Lint |
| 52749947350 | `ce4bd38` | failure | Lint passed; `test_trainer_provenance` failed on Ubuntu because `glob("*.pt")` selected `last.pt` (no sidecar); 701 passed, 1 failed, 2 skipped |
| 52750797111 | `496957d` | **success** | All four matrix jobs pass: ubuntu-latest/windows-latest × Python 3.10/3.12 |

Fixes delivered for CI:

- `ce4bd38`: formatted the Python code blocks in `P6B_KEY_CONTRACT_REPORT.md`,
  `P6_MODEL_CONTRACT_REPORT.md` and `UNIFIED_ARCHITECTURE.md`; published the P7
  and P8 independent audit reports.
- `496957d`: select the `checkpoint_epoch*.pt` checkpoint that has the sidecar
  instead of `next(glob("*.pt"))`.
- Verified clean-runner test result: 702 passed, 2 skipped on Ubuntu 3.12 and
  Windows 3.12. The two skips are explicitly marked optional artifact-gated tests
  in `test_checkpoint_provenance.py` because the read-only historical checkpoints
  are absent on a clean runner. No test was hidden or weakened.

P8 closure verdict: **PASS — all four OS/Python matrix jobs ran and succeeded.**

---

## 2. P9 backend implementation

The P7 API already provided the required routes. P9 added explicit honesty and
provenance signalling so a caller can never mistake an untrained or unverified
model for a validated result:

- `src/cryptovit/inference/pipeline.py`:
  - prediction responses now include `provenance_verified` and `warnings`;
  - an untrained model warns that predictions are not research results;
  - a trained checkpoint without a matching provenance sidecar warns that
    checkpoint integrity and run metadata are not validated;
  - `/compare` includes a top-level `warnings` list with variant-prefixed
    notices for untrained/unverified models;
  - new fields are additive; no existing key, scheme, model or key-conditioning
    contract was changed.
- `tests/unit/test_api_schemas.py`, `tests/unit/test_api_workflow.py`:
  assertions for `provenance_verified` and warnings on plaintext, ciphertext and
  compare responses.
- `docs/API.md`: prediction schema, warnings/provenance fields and `/compare`
  live-vs-saved-results distinction documented.
- `docs/UNIFIED_README.md`: unified architecture, two studies, backend workflow
  table, privacy modes, checkpoint availability and evidence traceability.
- `README.md`: unified branch overview, API warning/provenance note and link to
  `docs/UNIFIED_README.md`.
- `docs/archive/audits/`: read-only copies of four demo audit documents with
  recorded SHA-256 values; `.gitattributes` marks them `-text` so CRLF originals
  stay byte-identical in Git; `pyproject.toml` excludes the archive from ruff.
- `docs/RESULTS.md`, `docs/SECURITY.md`, `docs/ATTACKS.md`,
  `docs/REVIEW_GUIDE.md`, `docs/TRAINING_LOG.md` were kept unchanged.

### Commit references

- P9 backend/docs: `d292ef9`
- Archive byte-preservation fix: `e58e66f`
- P8 CI fixes: `ce4bd38`, `496957d`

---

## 3. Research integrity and restrictions

- No model was trained and no checkpoint was regenerated or modified.
- No dataset was generated or downloaded.
- v1, v2, block schemes and `cv_chaos_v3` were not changed.
- The original worktree `../CryptoVIT` on `feature/cryptovit-review-demo` was
  read-only; it was not modified.
- The historical Standard ViT checkpoint used for the validated smoke check was
  copied read-only into a temporary directory with its committed provenance
  sidecar; the temporary copy was removed after QA.
- No validated canonical CryptoViT variant `D` checkpoint exists in the unified
  tree. The historical CryptoViT checkpoint uses the legacy repeated-hash
  conditioning and was not substituted for the canonical contract.
- No accuracy improvement, key-generalisation or cryptographic-security claim
  was added.

---

## 4. Documentation numbers and traceability

No new experimental number was introduced. `docs/UNIFIED_README.md` points to
`provenance/` sidecars and `STAGE0_ARTIFACT_INVENTORY.csv` for checkpoint hashes
and recorded metrics; the medical study tables remain in `docs/RESULTS.md`,
`docs/SECURITY.md` and `docs/ATTACKS.md` as before. Demo audits are preserved
with SHA-256 values in `docs/archive/audits/README.md`.

---

## 5. Process note

The available agent interface exposes only a web-research agent, not coding or
QA subagents. CI verification used the GitHub Actions API and job logs. Backend
integration review used a separate code/route audit pass, and independent
end-to-end QA used separate HTTP-only live-server scripts and log scans. No claim
of coding/QA subagent execution is made.
