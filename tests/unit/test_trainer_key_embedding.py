"""Trainer/evaluator batch contract for key-conditioned data (P6).

Ported from the demo branch `tests/unit/test_trainer_keyed.py`. The assertions
are unchanged. Two imports follow the P4 decision: `unpack_batch` and the
evaluator come from `cryptovit.evaluation.batch_compat`, because
`cryptovit.evaluation.metrics` is a KEEP file.

Uses a tiny spy model rather than a real CryptoViT so the tests verify exactly
what the training loop forwards, independent of model internals.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from cryptovit.evaluation.batch_compat import evaluate_model_batched, unpack_batch
from cryptovit.training import Trainer
from cryptovit.utils.config import load_config


class SpyModel(nn.Module):
    """Records whether a key embedding reached forward()."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3 * 8 * 8, 10)
        self.seen_keys = []
        self.seen_batches = []

    def forward(self, x, key_embedding=None):
        if key_embedding is not None:
            x = x + key_embedding.mean() * 0.0  # keep the key in the graph
        self.seen_keys.append(None if key_embedding is None else key_embedding.detach().clone())
        self.seen_batches.append(x.shape[0])
        return self.linear(x.flatten(1))


def _cfg(tmp_path: Path):
    cfg = load_config()
    cfg.training.epochs = 1
    cfg.training.batch_size = 4
    cfg.training.learning_rate = 1e-3
    cfg.training.warmup_epochs = 0
    cfg.training.save_every_n_epochs = 5
    cfg.training.keep_best_k = 1
    cfg.training.early_stopping_patience = 5
    cfg.training.mixed_precision = False
    return cfg


def _dataset(with_key: bool, n: int = 8):
    x = torch.randn(n, 3, 8, 8)
    y = torch.randint(0, 10, (n,))
    if with_key:
        keys = torch.randn(n, 16)
        return TensorDataset(x, y, keys)
    return TensorDataset(x, y)


def test_unpack_batch_contract():
    x, y = torch.zeros(2, 3), torch.zeros(2, dtype=torch.long)
    k = torch.zeros(2, 4)
    assert unpack_batch((x, y))[2] is None
    assert unpack_batch((x, y, k))[2] is k


def test_unpack_batch_rejects_other_lengths():
    with pytest.raises(ValueError, match="2- or 3-element batch"):
        unpack_batch((torch.zeros(1),))


def test_trainer_passes_key_embeddings(tmp_path):
    model = SpyModel()
    cfg = _cfg(tmp_path)
    loader = DataLoader(_dataset(with_key=True), batch_size=4, shuffle=False)
    trainer = Trainer(model, cfg, torch.device("cpu"), tmp_path / "exp")
    trainer.fit(loader, loader)

    assert len(model.seen_keys) == 4  # 2 train batches + 2 val batches
    assert all(k is not None for k in model.seen_keys)
    assert all(tuple(k.shape) == (4, 16) for k in model.seen_keys)


def test_trainer_keeps_plaintext_contract(tmp_path):
    model = SpyModel()
    cfg = _cfg(tmp_path)
    loader = DataLoader(_dataset(with_key=False), batch_size=4, shuffle=False)
    trainer = Trainer(model, cfg, torch.device("cpu"), tmp_path / "exp")
    trainer.fit(loader, loader)
    assert all(k is None for k in model.seen_keys)


def test_trainer_does_not_silently_drop_keys_for_strict_models(tmp_path):
    class StrictModel(SpyModel):
        def forward(self, x, key_embedding=None):
            if key_embedding is None:
                raise ValueError("key required")
            return super().forward(x, key_embedding)

    cfg = _cfg(tmp_path)
    loader = DataLoader(_dataset(with_key=False), batch_size=4, shuffle=False)
    trainer = Trainer(StrictModel(), cfg, torch.device("cpu"), tmp_path / "exp")
    with pytest.raises(ValueError, match="key required"):
        trainer.fit(loader, loader)


def test_evaluator_passes_key_embeddings(tmp_path):
    model = SpyModel().eval()
    loader = DataLoader(_dataset(with_key=True), batch_size=4, shuffle=False)
    results = evaluate_model_batched(model, loader, torch.device("cpu"), num_classes=10)
    assert results["num_samples"] == 8
    assert all(k is not None for k in model.seen_keys)


def test_evaluator_plain_batches_have_no_key(tmp_path):
    model = SpyModel().eval()
    loader = DataLoader(_dataset(with_key=False), batch_size=4, shuffle=False)
    evaluate_model_batched(model, loader, torch.device("cpu"), num_classes=10)
    assert all(k is None for k in model.seen_keys)
