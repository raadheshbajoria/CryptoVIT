# P6-B — RECOVERY REPORT

Date: 2026-12-29. Recovery stage only. No commit, no push, no training, no
dataset or checkpoint change, no cipher change, no P7 work.

Labels: VERIFIED (ran or measured in this stage), REVIEWED (read and checked),
HISTORICAL (recorded earlier), BLOCKED.

---

## 1. Verdict

The P6-B implementation exists and is complete in the **authorized** worktree:
`CryptoVIT-unified`, branch `feature/cryptovit-unified`, HEAD `eea10c4`.

The earlier builder report was wrong about the location. That report was based
on an inventory of the original worktree only. The unified worktree already held
a full P6-B implementation (dated 2026-12-18), its reports, the authoritative
`P6_INDEPENDENT_AUDIT_REPORT.md` and the authoritative
`UNIFIED_INTEGRATION_PLAN.md`.

Result: **no code port was needed and no code port was safe**. The
review-demo copy is a second, divergent implementation that cannot run on the
unified branch. It is preserved as evidence and is not integrated.

---

## 2. Inventory

| Item | Original worktree | Unified worktree |
|---|---|---|
| Path | `CryptoVIT` | `CryptoVIT-unified` |
| Branch | `feature/cryptovit-review-demo` | `feature/cryptovit-unified` |
| HEAD | `b5f63921ca421e7fb5856db1d97857d3b933e305` | `eea10c49d92e600fd63f37377cb1068f6dd9da11` |
| Staged | 0 | 0 |
| Tracked modifications | 24 | 10 |
| Untracked entries | 41 | 64 (before this stage's reports) |
| Working diff SHA-256 | `f0dc93ab101a6c30c44d95fc7707c97c143a3fa6e5bf3463e57cced01ce34d2f` | not needed (P6-B files are untracked) |

Unified tracked modifications (unchanged by this stage):
`configs/dermamnist.yaml`, `configs/medmix.yaml`,
`src/cryptovit/datasets/__init__.py`, `src/cryptovit/evaluation/__init__.py`,
`src/cryptovit/inference/pipeline.py`, `src/cryptovit/models/__init__.py`,
`src/cryptovit/models/cryptovit.py`,
`src/cryptovit/models/positional_encoding.py`,
`src/cryptovit/training/trainer.py`, `tests/unit/test_api.py`.

Those 10 files are P6/P6-B work from earlier stages, not from this stage.

### 2.1 P6-B file set in the unified worktree (the authoritative one)

| Path | Status | SHA-256 |
|---|---|---|
| `src/cryptovit/models/key_conditioning.py` | untracked, new | `bb5aea854bfed3212a78df6a07661d1b848828a7ddf15405a1e47752f9903688` |
| `src/cryptovit/models/positional_encoding.py` | modified | `5effcd84bc620b844aef0e96cc851122ed6041743c41171d07449aabb6aa8b1a` |
| `src/cryptovit/models/cryptovit.py` | modified | `f81672a061b0ace5e9a45eb6a86f58261002cc6e036538df543d46cd96dcf655` |
| `src/cryptovit/evaluation/key_conditions.py` | untracked, new | `1ef232282a83d048f2fafbcb9132932a76ae15ae165bd4eda88f53e28b058a90` |
| `src/cryptovit/inference/pipeline.py` | modified | `c5ef9c95c49cdd327e5cb877c2c4dffcce00ca7be611d05d61036e65bcb1825c` |
| `src/cryptovit/training/trainer.py` | modified | `26130870e2284345876f51a0152dfede1cbffdc04fb6ede115e102c2ffd5ec4b` |
| `src/cryptovit/datasets/precomputed_encrypted.py` | untracked, new | `8763bf07be6e9e2b1f2a3c39e6952837a3d6ee28e08f08c60cf9e3d812c81d62` |
| `tests/unit/test_key_conditioning.py` | untracked, new | `f7f2fe829360d47db227da24ff138531f9677cd3cdd8645c523a69e93f00e4e0` |
| `tests/unit/test_cryptovit_key_contract.py` | untracked | ported P6 |
| `tests/unit/test_inference_key_contract.py` | untracked | P6-B |
| `tests/unit/test_precomputed_encrypted.py` | untracked | P4/P6-B |
| `tests/unit/test_trainer_key_embedding.py` | untracked | P4/P6 |
| `P6B_*.md` (3 reports) | untracked | P6-B |

### 2.2 P6-B file set in the original worktree (the divergent copy)

Modified: `src/cryptovit/models/{__init__,cryptovit,positional_encoding}.py`.
Untracked: `src/cryptovit/models/key_conditioning.py`,
`src/cryptovit/datasets/precomputed_encrypted.py`,
`tests/unit/test_key_conditioning.py`, `P6B_*.md` (3),
`UNIFIED_INTEGRATION_PLAN.md`.

Pre-existing files not caused by P6-B: the encryption ports, scripts, other
tests, `experiments/`, `dashboard/sample_data.py`, `configs/phase3_kca.yaml`.

---

## 3. Root cause of the "missing" documents

`P6_INDEPENDENT_AUDIT_REPORT.md` and `UNIFIED_INTEGRATION_PLAN.md` were never
missing. Both exist in `CryptoVIT-unified` as untracked files:

| File | Lines | SHA-256 |
|---|---|---|
| `P6_INDEPENDENT_AUDIT_REPORT.md` | 358 | `9092fc5f561b9fe8657a85342b43c8f30d72f682867293733778dbe244b304cd` |
| `UNIFIED_INTEGRATION_PLAN.md` (authoritative, 707 lines, P1-P6 records and the P6-B record) | 707 | `66d9ca880b340d9f96efd214635b12ca237f23d95eb15e28ac8634effe5c3617` |

Cause: the earlier stage read the original worktree only. Those two files are
not present there, because P2-P6 were executed in the unified worktree.

Consequence to correct in the record: the `UNIFIED_INTEGRATION_PLAN.md` created
in the original worktree is an **incomplete duplicate** written without the
authoritative text. It must not be used as the roadmap. The authoritative plan
is the 707-line file in `CryptoVIT-unified`, and this stage appends to it; it
does not replace it.

---

## 4. Why the review-demo P6-B copy is not integrated

| Check | Review-demo copy | Unified copy |
|---|---|---|
| Root source for `cv_chaos_v3` | `cryptovit.encryption.key_schedule` (line 77, function-local import) | `cryptovit.crypto.chaos_v3.key_schedule` |
| Does that module exist in unified? | No (`src/cryptovit/encryption/` has no `key_schedule.py`) | yes |
| Result on unified branch | `ModuleNotFoundError` on first derivation | runs |
| Identity binding | full scheme-tagged 64-hex fingerprint inside the embedding path | `KeyConditioning` object + established 16-hex fingerprint |
| F2 fix present | not in unified pipeline | yes (`inference/pipeline.py`) |
| Dataset fingerprint gate | own `validate_manifest_keys` design | `key_conditioning_ring` + manifest fingerprints |
| Correct/wrong/unseen interface | no | `evaluation/key_conditions.py` |
| Test count | 42 | 44 (in the unified P6-B suite) |

The two implementations also use different embedding maths (HMAC counter stream
vs domain-separated SHA-256 counter blocks) and different key-identity
representations. Copying the review-demo files over the unified files would
delete working, tested unified behaviour and break the `cv_chaos_v3` import.

Decision (recorded): keep the unified P6-B implementation as the only
implementation. Do not port. Do not overwrite. No conflict was resolved because
no conflicting change was required.

This decision satisfies the mission constraint "preserve existing unified
changes" and "do not discard existing work". The original work is preserved in
place and in the evidence snapshot (section 5).

---

## 5. Preservation evidence

Created outside both worktrees, so neither Git state changes:

`CryptoVIT-p6b-recovery/`

- `review-demo/` — verbatim copies of the 10 P6-B files from the original
  worktree, plus `p6b_tracked_changes.patch` (412 lines, `git diff` of the three
  modified model files).
- `unified/` — verbatim copies of the 19 P6-B files from the unified worktree.
- `HASHES.sha256` — 29 rows.
- `audit_p6b.py`, `audit_p6b_output.json` — the independent audit harness and
  its 122-check result.
- `full_suite_unified.txt`, `focused_unified.txt` — raw test output.

Copy integrity: 29 of 29 copies re-hashed equal to their sources (10 review-demo,
19 unified).

Note: the copies are of the working-tree versions. P6-B is uncommitted in both
worktrees, so Git alone cannot recover it.

---

## 6. Changes made by this stage

| Change | Where | Reason |
|---|---|---|
| `P6B_RECOVERY_REPORT.md` | unified worktree | this report |
| `P6B_KEY_DERIVATION_AUDIT.md` | unified worktree | independent derivation audit |
| `P6B_RECOVERY_VALIDATION_RESULTS.md` | unified worktree | commands and results |
| P6-B recovery record appended to `UNIFIED_INTEGRATION_PLAN.md` | unified worktree | correct the plan record without replacing it |
| Evidence snapshot | `CryptoVIT-p6b-recovery/` | preservation |

No source file, test, config, dataset, checkpoint or cipher was modified. No
file was deleted, staged, reset or cleaned. HEAD is unchanged in both worktrees.

---

## 7. Acceptance criteria

| # | Criterion | State |
|---|---|---|
| 1 | Inventory both worktrees | MET (section 2) |
| 2 | Preserve P6-B independently, with hashes | MET (section 5, 29/29) |
| 3 | Independent derivation audit | MET (`P6B_KEY_DERIVATION_AUDIT.md`, 122 checks, 0 failed) |
| 4 | Manifest fingerprints vs ciphertext claiming | MET: fingerprints bind a key to trusted manifest metadata; the reports state that a raw ciphertext carries no key identity |
| 5 | Image/key correspondence through batching, shuffling, training, inference | MET for batching, shuffling, forward and inference; training-step key flow is covered by the existing trainer tests (this stage ran no optimizer step) |
| 6 | Why the two documents were "missing" | MET (section 3); authoritative plan kept and appended to, not replaced |
| 7 | Integrate the verified changes into the unified worktree | NOT REQUIRED: already present and verified; a port would break imports (section 4) |
| 8 | Focused, model/trainer, P2/P3 and full suite | MET (section 8 of the validation report) |
| 9 | Independent QA agent | BLOCKED: no separate QA agent tool is available in this environment. Independent verification was done by a separately written harness that re-implements the derivation from the specification and checks real artifacts, plus the existing test suite. This is weaker than a separate reviewer and is stated as such. |

---

## 8. Blockers and open items

1. No independent QA agent tool is available. See criterion 9.
2. DermaMNIST 224 px checkpoint is still absent (F9, PENDING).
3. 12 `medmnist` environment failures stay red (decision D3).
4. Historical CryptoViT weights were trained with the old repeated-digest
   embedding. They load strictly, but canonical conditioning needs a new run.
5. `scripts/evaluate_ciphertext_diagnostic.py` still passes a raw tensor, so it
   works only with the legacy `optional` contract. On a `required` model it
   raises; it does not fall back silently. Recorded for the owner.
6. `normalize_scheme("block0")` surfaces the cipher's plain `ValueError`
   ("Block size must be >= 1") rather than `KeyConditioningError`. The scheme is
   rejected explicitly; only the exception class differs. Recorded, not changed.
7. The original worktree still holds the divergent P6-B copy and the incomplete
   duplicate plan. They are preserved and marked unusable in this report; no
   file was edited there.

No blocker prevents the P6-B recovery from being accepted on the unified
branch. Publication and P7 wait for owner approval.
