"""Checkpoint provenance, sidecars and the registry (P6).

Two kinds of test:

* self-contained tests build a 96 px checkpoint in `tmp_path` and check the
  provenance record, the registry rebuild and the strict load;
* two artefact-gated tests load the real CIFAR-10 checkpoints from the original
  worktree. They skip only when that read-only artefact is absent (a clean clone
  has no `experiments/`). No assertion is weakened.

Nothing here trains a model or changes a `.pt` file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from cryptovit.evaluation.provenance import (
    ProvenanceError,
    build_model_provenance,
    checkpoint_sha256,
    derive_cipher_scheme,
    input_spec_for_run,
    provenance_from_run_metadata,
    read_provenance,
    write_provenance,
)
from cryptovit.models import build_model
from cryptovit.models.registry import (
    ProvenanceMismatchError,
    build_from_architecture,
    load_checkpoint_with_provenance,
    model_summary,
)

_PROJECT = Path(__file__).resolve().parents[2]
_EXPERIMENTS = Path(
    os.environ.get("CRYPTOVIT_EXPERIMENTS", _PROJECT.parent / "CryptoVIT" / "experiments")
)
_SIDECARS = Path(os.environ.get("CRYPTOVIT_SIDECARS", _PROJECT / "provenance"))

_FIXEDKEY_CKPT = (
    _EXPERIMENTS
    / "cryptovit_cifar10_fixedkey_20261114/checkpoints/checkpoint_epoch0006_acc0.3062.pt"
)
_FIXEDKEY_SIDECAR = (
    _SIDECARS / "cryptovit_cifar10_fixedkey_20261114/checkpoints/"
    "checkpoint_epoch0006_acc0.3062.pt.provenance.json"
)
_VIT_CKPT = (
    _EXPERIMENTS
    / "standard_vit_cifar10_improvement_20261024/checkpoints/checkpoint_epoch0054_acc0.6990.pt"
)
_VIT_SIDECAR = (
    _SIDECARS / "standard_vit_cifar10_improvement_20261024/checkpoints/"
    "checkpoint_epoch0054_acc0.6990.pt.provenance.json"
)

needs_fixedkey = pytest.mark.skipif(
    not (_FIXEDKEY_CKPT.exists() and _FIXEDKEY_SIDECAR.exists()),
    reason="fixed-key checkpoint or its P6 sidecar is not present",
)
needs_vit = pytest.mark.skipif(
    not (_VIT_CKPT.exists() and _VIT_SIDECAR.exists()),
    reason="standard ViT checkpoint or its P6 sidecar is not present",
)


def _model_block(**overrides):
    block = {
        "name": "cryptovit",
        "image_size": 96,
        "patch_size": 16,
        "in_channels": 3,
        "num_classes": 10,
        "embed_dim": 96,
        "depth": 4,
        "num_heads": 3,
        "mlp_ratio": 4.0,
        "dropout": 0.1,
        "attn_dropout": 0.0,
        "drop_path_rate": 0.1,
        "pool": "cls",
        "hidden_dim": 64,
        "key_embed_dim": 256,
    }
    block.update(overrides)
    return block


def _fixedkey_metadata():
    return {
        "created_utc": "2026-11-14T11:24:56+00:00",
        "smoke": False,
        "seed": 42,
        "epochs_completed": 21,
        "best_epoch": 6,
        "total_parameters": 3_042_634,
        "best_checkpoint": "experiments/cryptovit_cifar10_fixedkey_20261114/checkpoints/x.pt",
        "data_manifest_sha256": "083d6bd5696fa0284684119455db4f9935cb59009e082b5d6466b6a0c648ae94",
        "samples_per_split": {"train": 45000, "val": 5000, "test": 10000},
        "encryption": {
            "system": "hyperchaotic_4d",
            "transient_steps": 1000,
            "pipeline": ["pixel_permutation", "dna_xor_diffusion", "chained_byte_xor"],
        },
        "key_policy": {
            "mode": "fixed_key",
            "key_ids": [{"key_id": 0, "fingerprint": "6b52c6404c3be9c1", "role": "fixed_key"}],
            "held_out_test_sets": [],
        },
        "config": {
            "model": _model_block(),
            "encryption": {"enabled": False},
            "dataset": {"name": "cifar10"},
        },
        "test_metrics": {"dataset_name": "cifar10-encrypted", "accuracy": 0.3279},
    }


def _derma_metadata():
    return {
        "seed": 42,
        "epochs_completed": 58,
        "best_epoch": 48,
        "total_parameters": 2_856_583,
        "best_checkpoint": "experiments/dermamnist/checkpoints/x.pt",
        "config": {
            "model": _model_block(
                name="vit_small",
                image_size=224,
                num_classes=7,
                embed_dim=192,
                depth=6,
                num_heads=3,
                hidden_dim=64,
                key_embed_dim=256,
            ),
            "dataset": {"name": "dermamnist"},
        },
        "test_metrics": {"dataset_name": "dermamnist", "accuracy": None},
    }


@pytest.fixture
def dummy_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"not a real checkpoint; this test reads the hash only")
    return path


def test_fixedkey_metadata_maps_to_cifar10_96_and_v1(dummy_checkpoint):
    record = provenance_from_run_metadata(_fixedkey_metadata(), dummy_checkpoint)
    assert record["model"]["family"] == "cryptovit_legacy"
    assert record["model"]["input_spec"] == "cifar10_96"
    assert record["model"]["tokens"] == 37
    assert record["model"]["params"] == 3_042_634
    assert record["cipher"]["scheme"] == "v1"
    assert record["cipher"]["scheme_evidence"].startswith("derived:")
    assert record["cipher"]["key_fingerprints"] == ["6b52c6404c3be9c1"]
    assert record["run"]["protocol"] == "fixed_key"
    assert record["checkpoint"]["sha256"] == checkpoint_sha256(dummy_checkpoint)
    assert any("encryption.enabled is false" in w for w in record["warnings"])


def test_the_224_record_rebuilds_2856583_params_and_197_tokens(tmp_path):
    checkpoint = tmp_path / "derma.pt"
    checkpoint.write_bytes(b"x")
    record = provenance_from_run_metadata(_derma_metadata(), checkpoint)
    assert record["model"]["input_spec"] == "medmnist_224"
    assert record["model"]["tokens"] == 197

    model = build_from_architecture(record["model"]["architecture"])
    summary = model_summary(model)
    assert summary["params"] == 2_856_583
    assert summary["tokens"] == 197
    assert summary["num_classes"] == 7


def test_an_encrypted_dataset_without_a_scheme_is_refused(tmp_path):
    checkpoint = tmp_path / "x.pt"
    checkpoint.write_bytes(b"x")
    metadata = _fixedkey_metadata()
    metadata["encryption"] = {"system": "hyperchaotic_4d", "pipeline": ["unknown_stage"]}
    with pytest.raises(ProvenanceError, match="encrypted"):
        provenance_from_run_metadata(metadata, checkpoint)


def test_plaintext_run_has_no_scheme_and_no_error(tmp_path):
    checkpoint = tmp_path / "x.pt"
    checkpoint.write_bytes(b"x")
    metadata = _derma_metadata()
    metadata.pop("encryption", None)
    record = provenance_from_run_metadata(metadata, checkpoint)
    assert record["cipher"]["scheme"] is None
    assert "plaintext" in record["cipher"]["scheme_evidence"]


def test_geometry_without_a_registered_spec_is_refused(tmp_path):
    checkpoint = tmp_path / "x.pt"
    checkpoint.write_bytes(b"x")
    metadata = _derma_metadata()
    metadata["config"]["model"]["image_size"] = 128
    with pytest.raises(ProvenanceError, match="no registered input spec"):
        provenance_from_run_metadata(metadata, checkpoint)


def test_input_spec_for_run_needs_the_dataset_name():
    assert input_spec_for_run("cifar10", 96).name == "cifar10_96"
    assert input_spec_for_run("dermamnist", 224).name == "medmnist_224"
    assert input_spec_for_run("medmix", 224).name == "medmix_224"
    with pytest.raises(ProvenanceError):
        input_spec_for_run("unknown", 224)


def test_cipher_scheme_is_only_derived_for_the_exact_v1_pipeline():
    scheme, evidence = derive_cipher_scheme(
        {
            "encryption": {
                "system": "hyperchaotic_4d",
                "pipeline": ["pixel_permutation", "dna_xor_diffusion", "chained_byte_xor"],
            }
        }
    )
    assert scheme == "v1"
    assert "derived" in evidence
    assert derive_cipher_scheme({"encryption": {"scheme": "v2"}})[0] == "v2"
    assert derive_cipher_scheme({})[0] is None


def test_sidecar_round_trip_is_valid_json(tmp_path, dummy_checkpoint):
    record = provenance_from_run_metadata(_fixedkey_metadata(), dummy_checkpoint)
    target = write_provenance(record, tmp_path / "nested" / "c.pt.provenance.json")
    assert json.loads(target.read_text(encoding="utf-8"))["schema_version"] == 1
    assert read_provenance(target)["model"]["input_spec"] == "cifar10_96"


def test_a_built_model_loads_its_own_checkpoint_with_provenance(tmp_path):
    cfg = OmegaConf.create(
        {
            "model": {
                "name": "vit_tiny",
                "image_size": 96,
                "patch_size": 16,
                "in_channels": 3,
                "num_classes": 10,
                "embed_dim": 96,
                "depth": 4,
                "num_heads": 3,
                "mlp_ratio": 4.0,
                "dropout": 0.0,
                "attn_dropout": 0.0,
                "drop_path_rate": 0.0,
                "pool": "cls",
            }
        }
    )
    model = build_model(cfg).eval()
    record = build_model_provenance(
        model,
        cfg,
        input_spec="cifar10_96",
        cipher={"scheme": None},
        data={"dataset": "cifar10"},
        run={"protocol": "plaintext"},
    )
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"model_state_dict": model.state_dict()}, checkpoint)
    record["checkpoint"] = {
        "path": str(checkpoint),
        "sha256": checkpoint_sha256(checkpoint),
        "bytes": checkpoint.stat().st_size,
    }

    loaded, report = load_checkpoint_with_provenance(checkpoint, record)
    assert report["model"]["params"] == 525_994
    assert report["model"]["tokens"] == 37
    assert report["load_state_dict"] == {"missing_keys": [], "unexpected_keys": []}
    with torch.no_grad():
        out = loaded(torch.randn(2, 3, 96, 96))
    assert out.shape == (2, 10)


def test_a_recorded_hash_mismatch_is_refused(tmp_path):
    cfg = OmegaConf.create(
        {
            "model": {
                "name": "vit_tiny",
                "image_size": 96,
                "patch_size": 16,
                "in_channels": 3,
                "num_classes": 10,
                "embed_dim": 96,
                "depth": 4,
                "num_heads": 3,
                "mlp_ratio": 4.0,
                "dropout": 0.0,
                "attn_dropout": 0.0,
                "drop_path_rate": 0.0,
                "pool": "cls",
            }
        }
    )
    model = build_model(cfg)
    record = build_model_provenance(
        model,
        cfg,
        input_spec="cifar10_96",
        cipher={"scheme": None},
        data={"dataset": "cifar10"},
        run={"protocol": "plaintext"},
    )
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"model_state_dict": model.state_dict()}, checkpoint)
    record["checkpoint"] = {"path": str(checkpoint), "sha256": "0" * 64, "bytes": 1}
    with pytest.raises(ProvenanceMismatchError, match="SHA-256"):
        load_checkpoint_with_provenance(checkpoint, record)


def test_a_wrong_parameter_count_is_refused(tmp_path):
    cfg = OmegaConf.create(
        {
            "model": {
                "name": "vit_tiny",
                "image_size": 96,
                "patch_size": 16,
                "in_channels": 3,
                "num_classes": 10,
                "embed_dim": 96,
                "depth": 4,
                "num_heads": 3,
                "mlp_ratio": 4.0,
                "dropout": 0.0,
                "attn_dropout": 0.0,
                "drop_path_rate": 0.0,
                "pool": "cls",
            }
        }
    )
    model = build_model(cfg)
    record = build_model_provenance(
        model,
        cfg,
        input_spec="cifar10_96",
        cipher={"scheme": None},
        data={"dataset": "cifar10"},
        run={"protocol": "plaintext"},
    )
    record["model"]["params"] += 1
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"model_state_dict": model.state_dict()}, checkpoint)
    record["checkpoint"] = {"path": str(checkpoint), "sha256": checkpoint_sha256(checkpoint)}
    with pytest.raises(ProvenanceMismatchError, match="parameters"):
        load_checkpoint_with_provenance(checkpoint, record)


def test_an_incomplete_architecture_is_refused():
    with pytest.raises(ProvenanceMismatchError, match="missing"):
        build_from_architecture({"family": "vit_standard", "image_size": 96})


def test_an_unknown_architecture_field_is_refused():
    arch = {
        "family": "vit_standard",
        "image_size": 96,
        "patch_size": 16,
        "in_channels": 3,
        "num_classes": 10,
        "embed_dim": 96,
        "depth": 4,
        "num_heads": 3,
        "mlp_ratio": 4.0,
        "dropout": 0.0,
        "attn_dropout": 0.0,
        "drop_path_rate": 0.0,
        "pool": "cls",
        "mystery_field": 1,
    }
    with pytest.raises(ProvenanceMismatchError, match="not constructor arguments"):
        build_from_architecture(arch)


@needs_fixedkey
def test_fixedkey_cryptovit_checkpoint_loads_with_provenance():
    record = read_provenance(_FIXEDKEY_SIDECAR)
    assert record["model"]["family"] == "cryptovit_legacy"
    assert record["model"]["input_spec"] == "cifar10_96"
    assert record["model"]["params"] == 3_042_634
    assert record["model"]["tokens"] == 37
    assert record["cipher"]["scheme"] == "v1"

    model, report = load_checkpoint_with_provenance(_FIXEDKEY_CKPT, record, strict=True)
    assert report["model"]["params"] == 3_042_634
    assert report["load_state_dict"]["missing_keys"] == []
    assert report["load_state_dict"]["unexpected_keys"] == []

    key = torch.linspace(-1.0, 1.0, 256).unsqueeze(0)
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 96, 96), key_embedding=key)
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()


@needs_vit
def test_standard_vit_checkpoint_loads_with_provenance():
    record = read_provenance(_VIT_SIDECAR)
    assert record["model"]["family"] == "vit_standard"
    assert record["model"]["params"] == 525_994
    assert record["model"]["tokens"] == 37
    assert record["cipher"]["scheme"] is None

    model, report = load_checkpoint_with_provenance(_VIT_CKPT, record, strict=True)
    assert report["load_state_dict"]["missing_keys"] == []
    with torch.no_grad():
        logits = model(torch.randn(1, 3, 96, 96))
    assert logits.shape == (1, 10)
