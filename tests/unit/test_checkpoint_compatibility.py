"""Checkpoint conditioning compatibility: fail closed, never relabel.

These tests use small 96 px fixture models saved to ``tmp_path``. They do not
train, convert or modify any checkpoint. The real historical checkpoint test is
artefact-gated and read-only.
"""

from __future__ import annotations

import copy
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from PIL import Image

import api.main as api_module
from cryptovit.crypto.streams import key_fingerprint
from cryptovit.evaluation.provenance import read_provenance, write_provenance
from cryptovit.inference.pipeline import (
    LEGACY_VARIANT,
    ClassifierService,
    build_legacy_variant_model,
    build_variant_model,
)
from cryptovit.models.registry import (
    ProvenanceMismatchError,
    architecture_from_config,
    checkpoint_sha256,
    conditioning_record_for_family,
    load_checkpoint_with_provenance,
    model_summary,
    validate_conditioning_provenance,
)
from cryptovit.utils import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KEY = "checkpoint-compat-test-key"
CIFAR10_96 = "cifar10_96"
EXPERIMENTS = Path(
    os.environ.get("CRYPTOVIT_EXPERIMENTS", PROJECT_ROOT.parent / "CryptoVIT" / "experiments")
)
SIDECARS = Path(os.environ.get("CRYPTOVIT_SIDECARS", PROJECT_ROOT / "provenance"))
REAL_FIXEDKEY_CKPT = (
    EXPERIMENTS
    / "cryptovit_cifar10_fixedkey_20261114/checkpoints/checkpoint_epoch0006_acc0.3062.pt"
)
REAL_FIXEDKEY_SIDECAR = (
    SIDECARS / "cryptovit_cifar10_fixedkey_20261114/checkpoints/"
    "checkpoint_epoch0006_acc0.3062.pt.provenance.json"
)


def _small_cfg():
    cfg = load_config(overrides=["config=cifar10_96"])
    return OmegaConf.merge(
        cfg,
        OmegaConf.create(
            {
                "model": {
                    "embed_dim": 16,
                    "depth": 1,
                    "num_heads": 1,
                    "hidden_dim": 64,
                    "key_embed_dim": 256,
                }
            }
        ),
    )


def _arch_cfg(cfg, family: str):
    update = {"embed_dim": 16, "depth": 1, "num_heads": 1}
    if family == "vit_standard":
        update["name"] = "vit_tiny"
    elif family == "cryptovit_legacy":
        update.update(
            {
                "name": "cryptovit",
                "key_contract": "optional",
                "hidden_dim": 64,
                "key_embed_dim": 256,
            }
        )
    elif family == "cryptovit_research":
        update.update(
            {
                "name": "cryptovit_research",
                "key_contract": "required",
                "hidden_dim": 64,
                "key_embed_dim": 256,
            }
        )
    else:
        raise AssertionError(family)
    return OmegaConf.merge(cfg, OmegaConf.create({"model": update}))


def _write_sidecar(ckpt: Path, cfg, family: str, *, scheme, mutate=None):
    model_cfg = _arch_cfg(cfg, family)
    architecture = architecture_from_config(model_cfg)
    if family == "vit_standard":
        cfg = load_config(overrides=["config=cifar10_96"])
        cfg = OmegaConf.merge(
            cfg,
            OmegaConf.create({"model": {"embed_dim": 16, "depth": 1, "num_heads": 1}}),
        )
        model = build_variant_model("A", cfg)
    elif family == "cryptovit_legacy":
        model = build_legacy_variant_model(cfg)
    else:
        model = build_variant_model("D", cfg)
    summary = model_summary(model)
    record = {
        "schema_version": 1,
        "checkpoint": {
            "path": str(ckpt),
            "sha256": checkpoint_sha256(ckpt),
            "bytes": ckpt.stat().st_size,
        },
        "model": {
            "name": architecture["family"],
            "family": summary["family"],
            "input_spec": CIFAR10_96,
            "params": summary["params"],
            "image_size": summary["image_size"],
            "patch_size": summary["patch_size"],
            "tokens": summary["tokens"],
            "num_classes": summary["num_classes"],
            "architecture": architecture,
            "key_conditioning": conditioning_record_for_family(summary["family"]),
        },
        "cipher": {
            "scheme": scheme,
            "scheme_evidence": "test fixture" if scheme else "plaintext test fixture",
        },
        "data": {"dataset": "cifar10-encrypted" if scheme else "cifar10"},
        "run": {"protocol": "fixed_key" if scheme else "plaintext", "smoke": False},
        "metrics": {},
    }
    if mutate is not None:
        mutate(record)
    return record


def _save_fixture(
    root: Path,
    directory_variant: str,
    model_family: str,
    cfg,
    *,
    scheme="v1",
    sidecar: str = "write",
    mutate=None,
):
    """Save a small model checkpoint and a sidecar under a variant directory.

    ``sidecar='write'`` writes through validation; ``'raw'`` writes JSON
    directly to model malformed or ambiguous records; ``'none'`` omits it.
    """
    if model_family == "vit_standard":
        model = build_variant_model(
            "A",
            load_config(
                overrides=[
                    "config=cifar10_96",
                    "model.embed_dim=16",
                    "model.depth=1",
                    "model.num_heads=1",
                ]
            ),
        )
    elif model_family == "cryptovit_legacy":
        model = build_legacy_variant_model(cfg)
    else:
        model = build_variant_model("D", cfg)
    ckpt_dir = root / "ablation" / f"variant_{directory_variant}" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / "checkpoint_epoch0001_acc0.5000.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt)
    if sidecar == "none":
        return ckpt
    record = _write_sidecar(ckpt, cfg, model_family, scheme=scheme, mutate=mutate)
    sidecar_path = ckpt.with_name(ckpt.name + ".provenance.json")
    if sidecar == "write":
        write_provenance(record, sidecar_path)
    else:
        sidecar_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return ckpt


def _service(root: Path, cfg=None, scheme: str = "v1") -> ClassifierService:
    if cfg is None:
        cfg = _small_cfg()
    cfg = OmegaConf.merge(cfg, OmegaConf.create({"encryption": {"scheme": scheme}}))
    return ClassifierService(
        cfg,
        torch.device("cpu"),
        root / "ablation",
        "train-key-never-used-as-request-default",
        preferred_variant="D",
    )


def _ciphertext_np() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)


def test_legacy_checkpoint_is_rejected_under_canonical_variant_d(tmp_path):
    cfg = _small_cfg()
    ckpt = _save_fixture(tmp_path, "D", "cryptovit_legacy", cfg)
    service = _service(tmp_path, cfg)
    service.load()

    assert "D" not in service.models
    assert service.checkpoints.get("D") is None
    assert service.provenance.get("D") is None
    assert "cryptovit_legacy" in service.provenance_errors["D"]
    assert ckpt.exists(), "rejection must not delete or modify the checkpoint"
    with pytest.raises(Exception, match="not loaded"):
        service.resolve_variant("D")


def test_valid_canonical_variant_d_loads_and_predicts(tmp_path):
    cfg = _small_cfg()
    _save_fixture(tmp_path, "D", "cryptovit_research", cfg, scheme="v1")
    service = _service(tmp_path, cfg)
    service.load()

    assert "D" in service.models
    assert service.trained["D"] is True
    assert service.provenance_errors["D"] is None
    record = service.provenance["D"]
    assert record is not None
    assert record["model"]["family"] == "cryptovit_research"
    assert record["model"]["key_conditioning"]["method"] == "canonical"
    assert service.models["D"].key_contract == "required"
    assert service.status()["D"]["provenance_verified"] is True

    result = service.predict_encrypted(_ciphertext_np(), KEY, variant="D", encrypt_first=False)
    assert result["variant"] == "D"
    assert result["key_conditioning_method"] == "canonical"
    assert result["key_binding"]["ciphertext_authenticated"] is False
    assert result["warnings"] == []


def test_standard_vit_without_or_with_legacy_style_sidecar_still_loads(tmp_path):
    cfg = _small_cfg()
    _save_fixture(tmp_path, "A", "vit_standard", cfg, scheme=None, sidecar="none")
    service = _service(tmp_path, cfg)
    service.load()
    assert "A" in service.models and service.trained["A"] is True
    assert service.provenance["A"] is None
    assert service.status()["A"]["provenance_verified"] is False
    plain = service.predict_plaintext(_ciphertext_np())
    assert plain["variant"] == "A"
    assert plain["key_binding"] is None

    root2 = tmp_path / "with_sidecar"
    cfg2 = _small_cfg()
    _save_fixture(root2, "A", "vit_standard", cfg2, scheme=None)
    service2 = _service(root2, cfg2)
    service2.load()
    assert "A" in service2.models and service2.trained["A"] is True
    assert service2.status()["A"]["provenance_verified"] is True


def test_missing_sidecar_fails_closed_for_variant_d(tmp_path):
    cfg = _small_cfg()
    _save_fixture(tmp_path, "D", "cryptovit_research", cfg, sidecar="none")
    service = _service(tmp_path, cfg)
    service.load()
    assert "D" not in service.models
    assert "sidecar" in service.provenance_errors["D"]


def test_malformed_and_ambiguous_provenance_fails_closed(tmp_path):
    cfg = _small_cfg()
    _save_fixture(tmp_path, "D", "cryptovit_research", cfg, sidecar="none")
    ckpt = tmp_path / "ablation" / "variant_D" / "checkpoints" / "checkpoint_epoch0001_acc0.5000.pt"
    record = _write_sidecar(ckpt, cfg, "cryptovit_research", scheme="v1")
    sidecar = ckpt.with_name(ckpt.name + ".provenance.json")

    # Malformed JSON.
    sidecar.write_text("{not valid json", encoding="utf-8")
    service = _service(tmp_path, cfg)
    service.load()
    assert "D" not in service.models

    # Missing explicit conditioning declaration on a canonical record.
    missing = copy.deepcopy(record)
    missing["model"].pop("key_conditioning")
    sidecar.write_text(json.dumps(missing), encoding="utf-8")
    service.load()
    assert "D" not in service.models
    assert "key_conditioning" in service.provenance_errors["D"]

    # Ambiguous contradictory families.
    ambiguous = copy.deepcopy(record)
    ambiguous["model"]["architecture"]["family"] = "cryptovit_legacy"
    sidecar.write_text(json.dumps(ambiguous), encoding="utf-8")
    service.load()
    assert "D" not in service.models
    assert "contradicts" in service.provenance_errors["D"]

    # Incompatible conditioning method.
    wrong_method = copy.deepcopy(record)
    wrong_method["model"]["key_conditioning"]["method"] = "legacy_repeated_digest"
    sidecar.write_text(json.dumps(wrong_method), encoding="utf-8")
    service.load()
    assert "D" not in service.models
    assert "key-conditioning method" in service.provenance_errors["D"]


def test_scheme_mismatch_rejects_canonical_d(tmp_path):
    cfg = _small_cfg()
    _save_fixture(tmp_path, "D", "cryptovit_research", cfg, scheme="block2")
    service = _service(tmp_path, cfg, scheme="v1")
    service.load()
    assert "D" not in service.models
    assert "block2" in service.provenance_errors["D"]


def test_smoke_run_rejects_canonical_d(tmp_path):
    cfg = _small_cfg()

    def mark_smoke(record):
        record["run"]["smoke"] = True

    _save_fixture(tmp_path, "D", "cryptovit_research", cfg, scheme="v1", mutate=mark_smoke)
    service = _service(tmp_path, cfg)
    service.load()
    assert "D" not in service.models
    assert "smoke" in service.provenance_errors["D"]


def test_explicit_legacy_path_loads_historical_sidecar_without_relabeling(tmp_path):
    cfg = _small_cfg()

    def drop_declaration(record):
        record["model"].pop("key_conditioning")

    ckpt = _save_fixture(
        tmp_path,
        LEGACY_VARIANT,
        "cryptovit_legacy",
        cfg,
        scheme="v1",
        mutate=drop_declaration,
    )
    service = _service(tmp_path, cfg)
    service.load()

    assert LEGACY_VARIANT in service.models
    assert service.models[LEGACY_VARIANT].key_contract == "optional"
    assert service.trained["D"] is False
    assert service.provenance["D"] is None
    assert service.status()["D"]["provenance_verified"] is False
    record = service.provenance[LEGACY_VARIANT]
    assert record["model"]["family"] == "cryptovit_legacy"
    assert "key_conditioning" not in record["model"], "record must not be rewritten"

    result = service.predict_encrypted(
        _ciphertext_np(), KEY, variant=LEGACY_VARIANT, encrypt_first=False
    )
    assert result["variant"] == LEGACY_VARIANT
    assert result["key_conditioning_method"] == "legacy_repeated_digest"
    assert result["key_binding"]["ciphertext_authenticated"] is False
    assert any("not canonical variant D" in item for item in result["warnings"])
    assert ckpt.exists()


def test_legacy_path_refuses_canonical_checkpoint(tmp_path):
    cfg = _small_cfg()
    _save_fixture(tmp_path, LEGACY_VARIANT, "cryptovit_research", cfg, scheme="v1")
    service = _service(tmp_path, cfg)
    service.load()
    assert LEGACY_VARIANT not in service.models
    assert "cryptovit_research" in service.provenance_errors[LEGACY_VARIANT]


def test_registry_guards_match_the_service_rule(tmp_path):
    cfg = _small_cfg()
    ckpt = _save_fixture(tmp_path, "D", "cryptovit_research", cfg, scheme="v1")
    record = read_provenance(ckpt.with_name(ckpt.name + ".provenance.json"))
    summary = validate_conditioning_provenance(
        record,
        expected_family="cryptovit_research",
        expected_scheme="v1",
        require_declared=True,
    )
    assert summary["method"] == "canonical"
    with pytest.raises(ProvenanceMismatchError, match="scheme"):
        validate_conditioning_provenance(
            record,
            expected_family="cryptovit_research",
            expected_scheme="block2",
            require_declared=True,
        )
    # Strict registry load can enforce the same expected family/scheme.
    model, report = load_checkpoint_with_provenance(
        ckpt,
        record,
        expected_family="cryptovit_research",
        expected_scheme="v1",
        require_conditioning_declaration=True,
    )
    assert report["model"]["family"] == "cryptovit_research"
    with pytest.raises(ProvenanceMismatchError, match="family"):
        load_checkpoint_with_provenance(
            ckpt,
            record,
            expected_family="cryptovit_legacy",
        )


@contextmanager
def _api_client(tmp_path, monkeypatch, cfg):
    names = (
        "CRYPTOVIT_CONFIG",
        "CRYPTOVIT_EXPERIMENTS",
        "CRYPTOVIT_DEVICE",
        "CRYPTOVIT_PRIVACY_MODE",
    )
    old = {name: os.environ.get(name) for name in names}
    os.environ.update(
        {
            "CRYPTOVIT_CONFIG": "cifar10_96",
            "CRYPTOVIT_EXPERIMENTS": str(tmp_path),
            "CRYPTOVIT_DEVICE": "cpu",
            "CRYPTOVIT_PRIVACY_MODE": "ciphertext_only",
        }
    )
    api_cfg = OmegaConf.merge(
        cfg,
        OmegaConf.create({"paths": {"experiments_dir": str(tmp_path)}}),
    )
    monkeypatch.setattr(api_module, "load_config", lambda *a, **k: api_cfg)
    try:
        with TestClient(api_module.app, raise_server_exceptions=False) as client:
            yield client
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _png_bytes(size=32):
    rng = np.random.default_rng(3)
    array = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


def test_api_accepts_valid_canonical_d_and_rejects_legacy_under_d(tmp_path, monkeypatch):
    cfg = _small_cfg()
    # Same checkpoint shapes in both worlds: canonical D works.
    _save_fixture(tmp_path, "D", "cryptovit_research", cfg, scheme="v1")
    with _api_client(tmp_path, monkeypatch, cfg) as client:
        health = client.get("/health").json()
        assert health["variants"]["D"]["loaded"] is True
        assert health["variants"]["D"]["provenance_verified"] is True
        resp = client.post(
            "/predict_ciphertext",
            files={"file": ("enc.png", _png_bytes(), "image/png")},
            data={"key": KEY, "variant": "D"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["variant"] == "D"
        assert data["provenance_verified"] is True
        assert data["key_conditioning_method"] == "canonical"
        assert data["key_binding"]["ciphertext_authenticated"] is False

    # Replace with a legacy checkpoint and legacy sidecar under variant_D.
    bad_root = tmp_path / "legacy_under_d"
    _save_fixture(bad_root, "D", "cryptovit_legacy", cfg, scheme="v1")
    with _api_client(bad_root, monkeypatch, cfg) as client:
        health = client.get("/health").json()
        assert health["variants"]["D"]["loaded"] is False
        assert "cryptovit_legacy" in health["variants"]["D"]["load_error"]
        resp = client.post(
            "/predict_ciphertext",
            files={"file": ("enc.png", _png_bytes(), "image/png")},
            data={"key": KEY, "variant": "D"},
        )
        assert resp.status_code == 503
        assert "not loaded" in resp.json()["detail"]


def test_api_explicit_legacy_path_succeeds(tmp_path, monkeypatch):
    cfg = _small_cfg()
    _save_fixture(tmp_path, LEGACY_VARIANT, "cryptovit_legacy", cfg, scheme="v1")
    with _api_client(tmp_path, monkeypatch, cfg) as client:
        resp = client.post(
            "/predict_ciphertext",
            files={"file": ("enc.png", _png_bytes(), "image/png")},
            data={"key": KEY, "variant": "D_LEGACY"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["variant"] == LEGACY_VARIANT
        assert data["provenance_verified"] is True
        assert data["key_conditioning_method"] == "legacy_repeated_digest"
        assert any("not canonical variant D" in item for item in data["warnings"])
        # Default variant D has no checkpoint here; it must never select the legacy model.
        default = client.post(
            "/predict_ciphertext",
            files={"file": ("enc.png", _png_bytes(), "image/png")},
            data={"key": KEY},
        )
        assert default.status_code == 200
        default_data = default.json()
        assert default_data["variant"] == "D"
        assert default_data["trained"] is False
        assert default_data["key_conditioning_method"] == "canonical"
        assert any("untrained" in item for item in default_data["warnings"])


def test_api_standard_vit_remains_unaffected(tmp_path, monkeypatch):
    cfg = _small_cfg()
    _save_fixture(tmp_path, "A", "vit_standard", cfg, scheme=None, sidecar="none")
    with _api_client(tmp_path, monkeypatch, cfg) as client:
        resp = client.post(
            "/predict_plaintext",
            files={"file": ("img.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["variant"] == "A"
        assert data["trained"] is True
        assert data["key_conditioning_method"] == "none"


@pytest.mark.skipif(
    not (REAL_FIXEDKEY_CKPT.exists() and REAL_FIXEDKEY_SIDECAR.exists()),
    reason="historical fixed-key checkpoint or sidecar is not present",
)
def test_real_historical_legacy_checkpoint_only_loads_on_explicit_path(tmp_path):
    ckpt = _save_real_legacy_copy(tmp_path)
    record = read_provenance(REAL_FIXEDKEY_SIDECAR)
    assert record["model"]["family"] == "cryptovit_legacy"
    assert key_fingerprint("CryptoViT-2026-fixedkey-experiment-A") == "6b52c6404c3be9c1"
    assert ckpt.exists()


def _save_real_legacy_copy(root: Path) -> Path:
    """Copy the read-only historical checkpoint + sidecar into a temp legacy dir."""
    import shutil

    target_dir = root / "ablation" / f"variant_{LEGACY_VARIANT}" / "checkpoints"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / REAL_FIXEDKEY_CKPT.name
    shutil.copy2(REAL_FIXEDKEY_CKPT, target)
    shutil.copy2(
        REAL_FIXEDKEY_SIDECAR,
        target.with_name(target.name + ".provenance.json"),
    )
    full_cfg = load_config(overrides=["config=cifar10_96"])
    service = _service(root, full_cfg)
    service.load()
    assert LEGACY_VARIANT in service.models
    assert service.trained["D"] is False
    assert service.provenance["D"] is None
    assert service.status()["D"]["provenance_verified"] is False
    assert service.provenance[LEGACY_VARIANT]["model"]["family"] == "cryptovit_legacy"
    result = service.predict_encrypted(
        _ciphertext_np(),
        "CryptoViT-2026-fixedkey-experiment-A",
        variant=LEGACY_VARIANT,
        encrypt_first=False,
    )
    assert result["variant"] == LEGACY_VARIANT
    assert result["provenance_verified"] is True
    assert result["key_conditioning_method"] == "legacy_repeated_digest"
    assert result["key_binding"]["ciphertext_authenticated"] is False
    return target
