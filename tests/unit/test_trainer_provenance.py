"""The trainer writes a run record and checkpoint sidecars (P6).

The write path is optional: a Trainer without a provenance record writes
nothing, so every existing training entry point keeps its behaviour.
"""

from __future__ import annotations

import json

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from cryptovit.evaluation.provenance import (
    build_model_provenance,
    checkpoint_sha256,
    read_provenance,
    validate_run_provenance,
)
from cryptovit.models import build_model
from cryptovit.models.registry import model_summary
from cryptovit.training import Trainer


def _cfg() -> OmegaConf:
    return OmegaConf.create(
        {
            "model": {
                "name": "vit_tiny",
                "image_size": 96,
                "patch_size": 16,
                "in_channels": 3,
                "num_classes": 2,
                "embed_dim": 32,
                "depth": 1,
                "num_heads": 2,
                "mlp_ratio": 2.0,
                "dropout": 0.0,
                "attn_dropout": 0.0,
                "drop_path_rate": 0.0,
                "pool": "cls",
            },
            "training": {
                "epochs": 1,
                "batch_size": 4,
                "accumulation_steps": 1,
                "mixed_precision": False,
                "learning_rate": 1e-3,
                "weight_decay": 0.01,
                "betas": [0.9, 0.999],
                "warmup_epochs": 0,
                "min_lr": 1e-5,
                "label_smoothing": 0.0,
                "clip_grad_norm": 1.0,
                "save_every_n_epochs": 100,
                "keep_best_k": 1,
                "early_stopping_patience": 5,
            },
            "logging": {"use_tensorboard": False},
        }
    )


def _loader(n: int = 32) -> DataLoader:
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(n, 3, 96, 96, generator=generator)
    y = torch.arange(n) % 2
    return DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)


def _provenance(model, cfg):
    return build_model_provenance(
        model,
        cfg,
        input_spec="cifar10_96",
        cipher={"scheme": None},
        data={"dataset": "cifar10"},
        run={"protocol": "plaintext", "seed": 0},
    )


def test_trainer_writes_a_run_record_and_a_checkpoint_sidecar(tmp_path):
    cfg = _cfg()
    model = build_model(cfg)
    trainer = Trainer(
        model, cfg, torch.device("cpu"), tmp_path, provenance=_provenance(model, cfg)
    )
    trainer.fit(_loader(), _loader())

    run_record = json.loads((tmp_path / "provenance.json").read_text(encoding="utf-8"))
    validate_run_provenance(run_record)
    assert run_record["run"]["status"] == "finished"
    assert run_record["run"]["epochs_completed"] == 1
    assert run_record["model"]["input_spec"] == "cifar10_96"

    sidecars = sorted((tmp_path / "checkpoints").glob("*.pt.provenance.json"))
    assert len(sidecars) == 1
    record = read_provenance(sidecars[0])
    checkpoint = sidecars[0].with_name(sidecars[0].name[: -len(".provenance.json")])
    assert record["checkpoint"]["sha256"] == checkpoint_sha256(checkpoint)
    assert record["checkpoint"]["bytes"] == checkpoint.stat().st_size
    assert record["run"]["status"] == "running"
    assert record["model"]["params"] == model_summary(model)["params"]


def test_writing_a_sidecar_does_not_change_the_checkpoint(tmp_path):
    cfg = _cfg()
    model = build_model(cfg)
    trainer = Trainer(
        model, cfg, torch.device("cpu"), tmp_path, provenance=_provenance(model, cfg)
    )
    trainer.fit(_loader(), _loader())
    checkpoint = next((tmp_path / "checkpoints").glob("*.pt"))
    before = checkpoint_sha256(checkpoint)
    sidecar = checkpoint.with_name(checkpoint.name + ".provenance.json")
    read_provenance(sidecar)
    assert checkpoint_sha256(checkpoint) == before


def test_a_trainer_without_provenance_writes_no_record(tmp_path):
    cfg = _cfg()
    Trainer(build_model(cfg), cfg, torch.device("cpu"), tmp_path).fit(_loader(), _loader())
    assert not (tmp_path / "provenance.json").exists()
    assert not list((tmp_path / "checkpoints").glob("*.provenance.json"))
